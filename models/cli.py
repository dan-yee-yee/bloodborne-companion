"""Common model CLI. Every command takes a model spec dir[@backend[:port]] (see models/common/specs.py).

  python models/cli.py list                                    # specs found under models/*/weights
  python models/cli.py serve qwen3.5-4b@bobcat --port 8081     # OpenAI-compatible server (bobcat | mlx-lm)
  python models/cli.py chat qwen3-4b [--draft DIR|off] [--chat-dir D] [engine flags]   # interactive / in-game chat;
                                                               # qwen3 models use speculative decoding by default
  python models/cli.py spec-dec-chat qwen3-14b qwen3-0.6b [engine flags]   # same as chat, draft model named explicitly
  python models/cli.py ask qwen3.5-4b@bobcat:8081 -p "Do I have a Saw Cleaver?" [-p ...]"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "common"))
import specs  # noqa: E402


def serve_command(spec, port=None, gguf=None, concurrency=None, ctx=8192):
    """argv that serves this spec (bobcat | mlx_lm.server), as a list; raises SystemExit for specs that cannot be served."""
    name, backend, p = specs.parse_spec(spec)
    port = str(port or p or 8080)
    wdir = specs.weights_dir(name)
    if backend == "bobcat":
        g = specs.pick_gguf(wdir, gguf)
        if not g:
            sys.exit(f"no .gguf in {wdir}")
        return ["bobcat", "serve", "-m", g, "--port", port, "-c", str(ctx)]
    if backend == "mlx-lm":
        if not os.path.isfile(os.path.join(wdir, "config.json")):
            sys.exit(f"no MLX weights (config.json) in {wdir}")
        cmd = [sys.executable, "-m", "mlx_lm.server", "--model", wdir, "--port", port,
               "--chat-template-args", '{"enable_thinking": false}']
        if concurrency:
            cmd += ["--decode-concurrency", str(concurrency), "--prompt-concurrency", str(concurrency)]
        return cmd

    sys.exit("backend 'mlx' (our in-process engine) has no server: use @bobcat or @mlx-lm, or `chat` / `ask`")


def cmd_list(args):
    for spec, note in specs.available():
        print(f"{spec:32} {note}")


def cmd_serve(args):
    cmd = serve_command(args.spec, args.port, args.gguf, args.concurrency, args.ctx)
    print("+ " + " ".join(cmd), flush=True)
    if args.dry_run:
        return
    os.execvp(cmd[0], cmd)


def pick_draft(spec, draft):
    """--draft value -> draft model dir or None (plain engine). None = the default, 'off' = plain."""
    if draft is None:
        return specs.default_draft(spec)
    if draft == "off":
        return None
    name, backend, port = specs.parse_spec(spec)
    if backend != "mlx" or port:
        sys.exit(f"--draft needs our in-process mlx engine, not {spec!r}")
    return specs.parse_spec(draft)[0]


def split_draft(rest):
    """Take --draft out of the engine flags: (draft or None, other flags)."""
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--draft")
    known, other = p.parse_known_args(rest)
    return known.draft, other


def cmd_chat(args):
    draft, argv = split_draft(args.rest)
    plain = any(a.split("=")[0] in ("--backend", "--teal", "--teal-model") for a in argv)  # these belong to the plain engine
    if plain and draft not in (None, "off"):
        sys.exit("--draft does not combine with --backend / --teal*")
    draft = None if plain else pick_draft(args.spec, draft)
    if draft:
        return cmd_spec_dec_chat(argparse.Namespace(spec=args.spec, draft=draft, rest=argv))
    import engine
    name, backend, port = specs.parse_spec(args.spec)
    agent_cls = None
    url = specs.server_url(args.spec)
    if url:  # a running server: HTTP client agent
        import functools
        from bobcat_agent import BobcatAgent
        agent_cls = functools.partial(BobcatAgent, base_url=url)
    elif "--backend" not in argv:
        argv = ["--backend", backend] + argv
    engine.run(specs.weights_dir(name), name, argv=argv, agent_cls=agent_cls)


def cmd_spec_dec_chat(args):
    import spec_dec_engine as sd_engine
    name, _, _ = specs.parse_spec(args.spec)
    draft_name, _, _ = specs.parse_spec(args.draft)
    sd_engine.run(specs.weights_dir(name), name, specs.weights_dir(draft_name), draft_name, argv=list(args.rest))



def cmd_ask(args):
    import json
    from types import SimpleNamespace
    import tools_api
    from engine import SYSTEM_PROMPT
    if args.tools:
        tools_api.set_enabled(None if args.tools == "default" else args.tools.split(","))
    name, backend, port = specs.parse_spec(args.spec)
    ns = SimpleNamespace(model=args.spec, max_tokens=args.max_tokens, teal_sparsity=None, teal_thresholds="", teal_model=False, teal=None)
    draft = pick_draft(args.spec, args.draft)
    if draft:
        import spec_dec_engine
        agent = spec_dec_engine.Agent(specs.weights_dir(name), specs.weights_dir(draft), name, draft,
                                      max_tokens=args.max_tokens, verbose=False)
    else:
        agent = specs.make_agent(ns, name, backend, port, specs.weights_dir(name))
    agent.debug_file = None
    for text in args.prompt:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
        trace = agent.turn(messages)
        print(f"> {text}")
        for c in trace["tool_calls"]:
            print(f"  tool {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)}) -> {json.dumps(c['result'], ensure_ascii=False)[:200]}")
        print(f"  {trace['final_text'] or trace['error'] or '(no answer)'}  [{trace['wall_s']}s]")
        tools_api.stop_nav()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="model specs found under models/*/weights").set_defaults(fn=cmd_list)
    p = sub.add_parser("serve", help="start an OpenAI-compatible server for SPEC (bobcat | mlx-lm)")
    p.add_argument("spec")
    p.add_argument("--port", type=int, help="default: the spec's port, else 8080")
    p.add_argument("--gguf", help="bobcat: GGUF file name (or part of it) in weights/; default Q4_K_M, else the largest")
    p.add_argument("--concurrency", type=int, help="mlx-lm: --decode-concurrency / --prompt-concurrency")
    p.add_argument("--ctx", type=int, default=8192, help="bobcat: context size (-c)")
    p.add_argument("--dry-run", action="store_true", help="print the command, do not run it")
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("chat", help="chat with SPEC (stdin, or --chat-dir for the in-game bridge); speculative decoding by default")
    p.add_argument("spec")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="--draft DIR|off (default qwen3-0.6b for qwen3 models), engine flags: [first message] --chat-dir D --max-tokens N --show-all ...")
    p.set_defaults(fn=cmd_chat)
    p = sub.add_parser("spec-dec-chat", help="chat with SPEC verified against a DRAFT model (spec_dec_engine)")
    p.add_argument("spec", help="main model, e.g. qwen3-14b")
    p.add_argument("draft", help="draft model, e.g. qwen3-0.6b")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="engine flags: [first message] --max-tokens N --show-all ...")
    p.set_defaults(fn=cmd_spec_dec_chat)
    p = sub.add_parser("ask", help="one-shot: each -p is a fresh question; prints tool calls and the answer")
    p.add_argument("spec")
    p.add_argument("-p", "--prompt", action="append", required=True)
    p.add_argument("--tools", help="enabled tools: comma list | all | default")
    p.add_argument("--draft", metavar="DIR|off", help="draft model (default qwen3-0.6b for qwen3 models); off = plain engine")
    p.add_argument("--max-tokens", type=int, default=300)
    p.set_defaults(fn=cmd_ask)
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
