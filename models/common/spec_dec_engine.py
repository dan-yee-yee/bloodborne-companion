"""Shared chat engine for every Qwen3 size. Each model directory (models/qwen3-4b/, ...) holds its weights and a
tiny run.py that calls run(); everything else (layers, KV cache, tool loop, in-game chat bridge) lives here.

  cd models/qwen3-4b && ../../.venv/bin/python run.py [first message] [--chat-dir DIR] [--max-tokens N]

Agent is also used directly by the benchmark (models/bench): Agent(...).turn(messages) returns a trace of
every generation (with timing/token stats) and tool call, so a run can be scored.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import mlx.core as mx
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3  # noqa: E402
import speedlog  # noqa: E402
from cache import KVCache  # noqa: E402
from tools_api import TOOLS, call_tool, set_chat_dir, write_chat  # noqa: E402
from chat_commands import handle_command  # noqa: E402

from engine import SYSTEM_PROMPT, find_tool_calls, looks_like_call  # noqa: E402  (one prompt for every engine, bench and distill)

MAX_ROUNDS = 5  # generations per user message (tool call -> result -> next generation ...)


def load_model(model_dir, teal_model=False):
    """Build the right architecture for <model_dir>/config.json and load all its safetensors shards."""
    if teal_model:
        import qwen3_teal
        arch = qwen3_teal
    else:
        arch = qwen3
    cfg = arch.configure(model_dir)
    weights = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        weights.update(mx.load(path))
    if not weights:
        sys.exit(f"no .safetensors in {model_dir}")
    if teal_model and cfg.model_type != "qwen3":
        sys.exit("--teal-model supports dense qwen3 only")
    elif cfg.model_type == "qwen3_moe":
        import qwen3_moe
        model = qwen3.Model(make_block=qwen3_moe.make_moe_block(weights))
    elif cfg.model_type == "qwen3":
        model = arch.Model()
    else:
        sys.exit(f"unsupported model_type {cfg.model_type!r}")
    weights = model.sanitize(weights)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    return model, cfg


def parse_teal(value):
    """'off' | '0.40' | 0.4 -> None (off) or a sparsity float. Raises ValueError on anything else."""
    if value is None:
        return None
    if str(value).strip().lower() in ("off", "dense", "none", "0"):
        return None
    f = float(value)
    if not 0 < f < 1:
        raise ValueError(f"teal sparsity {value!r}: use off or a value in (0, 1)")
    return f


def clean_reply(text):
    """Small models sometimes emit <think> blocks even with thinking off: not for the player."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).replace("<think>", "").strip()


def common_prefix(a, b):
    """Number of leading tokens that a and b share."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Agent:
    def __init__(self, model_dir, draft_model_dir, name, draft_model_name, max_tokens=300, draft_max_tokens=5, verbose=True, debug_file=None, show_all=False,
                 teal_collect=False, teal_thresholds=None, teal_sparsity=None, teal_kernel=False, teal_model=False, meter=None,
                 speed=None, teal=None):
        self.name, self.max_tokens, self.verbose, self.show_all = name, max_tokens, verbose, show_all
        self.stream = None  # optional callback(text so far), called once per verify round (in-game chat streaming)
        model_dir = os.path.abspath(model_dir)
        teal = teal if teal is not None else os.environ.get("BB_TEAL")  # 'off' | '0.40' | None (= qwen3_teal default)
        if teal is not None:  # dense/TEAL switch: set before load_model builds the gates
            import qwen3_teal
            qwen3_teal.TEAL_SPARSITY = parse_teal(teal)
            teal_model = True
        self.speed_path = speedlog.resolve(speed, os.path.dirname(model_dir))  # None = speed logging off
        self.speed = speedlog.Writer(self.speed_path) if self.speed_path else None
        t0 = time.time()
        self.model, self.cfg = load_model(model_dir, teal_model)
        self.draft_model, self.draft_cfg = load_model(draft_model_dir)
        self.draft_max_tokens = draft_max_tokens
        self.draft_cache = [KVCache() for _ in range(self.draft_cfg.num_hidden_layers)]
        self.cache = [KVCache() for _ in range(self.cfg.num_hidden_layers)]
        
        self.teal = None  # TEAL activation sparsity (quality test only, see teal.py)
        # OLD plumbing (masking path: wraps layers after load; would double-wrap with qwen3_teal.py)
        # if teal_collect or teal_sparsity is not None:
        #     import teal
        #     self.teal = teal.attach(self.model)
        #     if teal_collect:
        #         self.teal.set_collect(True)
        #     if teal_sparsity is not None:
        #         self.teal.apply_file(teal_thresholds, teal_sparsity)
        #     self.teal.set_kernel(teal_kernel)
        self.meter = meter  # mbu.Meter: bytes and tok/s per decode step (see mbu.py)
        if meter:
            meter.attach(self.model)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.load_s = time.time() - t0
        self.weights_gb = mx.get_active_memory() / 1e9
        self.debug_file = debug_file or os.path.join(os.path.dirname(model_dir), "debug.json")
        self.events = []
        # the shared prefill prompt (system prompt + tools, identical every call): text and token ids
        self.prefix_text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}], tools=TOOLS, tokenize=False, add_generation_prompt=False,
            enable_thinking=False)
        self.prefix_ids = self.tokenizer.encode(self.prefix_text)
        self.model(mx.array([self.prefix_ids]), self.cache)
        # adding the prefix to the draft model cache
        self.draft_model(mx.array([self.prefix_ids]), self.draft_cache)
        self.cached_ids = list(self.prefix_ids)  # token ids the caches hold (valid up to each cache's offset)
        if verbose:
            print(f"[{name}] loaded in {self.load_s:.1f}s, {self.weights_gb:.2f} GB on the GPU", flush=True)
        self.log("run_start", model=name)
        self.log("running w/ draft model", model=draft_model_name)

    def log(self, kind, **data):
        self.events.append({"t": time.strftime("%H:%M:%S"), "type": kind, **data})
        if self.debug_file:
            with open(self.debug_file, "w") as f:
                json.dump(self.events, f, indent=2, default=str)

    def reset_history(self):
        """Forget the chat: the next generate() re-reads everything after the static prompt."""
        self.cached_ids = list(self.prefix_ids)

    def generate(self, messages):
        """One generation (greedy, speculative). The draft model proposes draft_max_tokens tokens; the main model
        checks them in one pass; keep the matching prefix plus the main model's own token at the first mismatch.
        The caches keep the previous chat: only the tokens after the longest prefix shared with cached_ids are read."""
        text = self.tokenizer.apply_chat_template(
            messages, tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full = self.tokenizer.encode(text)
        common = min(common_prefix(full, self.cached_ids), len(full) - 1)  # always feed at least one token
        main_keep = min(common, min(c.offset for c in self.cache))  # each model keeps what still matches
        for c in self.cache:
            c.trim(c.offset - main_keep)
        draft_keep = min(common, min(c.offset for c in self.draft_cache))  # the draft cache can lag the main one
        for c in self.draft_cache:
            c.trim(c.offset - draft_keep)
        self.cached_ids = full[:common]  # set before generating: an exception midway leaves consistent state
        eos = self.cfg.eos_token_id
        seq = list(full)  # all tokens so far; a cache holds seq[:cache.offset]
        out, shown, n, done = "", False, 0, False
        t_gen0 = time.perf_counter()
        t_first, n_first = None, 0  # end of the first round (prefill + first verify) and tokens emitted by then
        while not done:
            # 1. draft: feed the tokens the draft cache is missing, then propose tokens one at a time
            d_in = seq[self.draft_cache[0].offset:]
            drafts = []
            for _ in range(self.draft_max_tokens):
                logits = self.draft_model(mx.array([d_in]), self.draft_cache)
                t = mx.argmax(logits[0, -1]).item()
                drafts.append(t)
                if t == eos:
                    break
                d_in = [t]
            # 2. verify: one main pass over its missing tokens + all drafts; row j = main's token after drafts[:j]
            m_in = seq[self.cache[0].offset:] + drafts
            logits = self.model(mx.array([m_in]), self.cache)
            main_toks = mx.argmax(logits[0, -(len(drafts) + 1):], axis=-1).tolist()
            # 3. accept the matching prefix, then main's token at the first mismatch (bonus token if all matched)
            k = 0
            while k < len(drafts) and drafts[k] == main_toks[k]:
                k += 1
            new = drafts[:k] + [main_toks[k]]
            # 4. roll back: drop rejected drafts from both caches (main's new token is fed next round)
            for c in self.cache:
                c.trim(len(drafts) - k)
            keep = self.cache[0].offset
            for c in self.draft_cache:
                c.trim(max(c.offset - keep, 0))
            for t in new:
                if t == eos or n >= self.max_tokens:
                    done = True
                    break
                seq.append(t)
                n += 1
                piece = self.tokenizer.decode([t])
                out += piece
                if self.verbose and (self.show_all or not looks_like_call(out)):  # hide tool calls unless --show-all
                    print(piece, end="", flush=True)
                    shown = True
            if t_first is None:
                t_first, n_first = time.perf_counter(), n
            if self.stream and not looks_like_call(out):  # one update per round; never tool-call text
                partial = clean_reply(out)
                if partial:
                    self.stream(partial)
        if shown:
            print()
        self.cached_ids = seq  # the caches may hold a few more (EOS, max-token cut): the next call trims them
        self.log("raw_reply", text=out)
        t_end = time.perf_counter()
        g = {"total_s": round(t_end - t_gen0, 4), "prompt_tokens": len(full) - main_keep, "new_tokens": n,
             "cached_tokens": main_keep}
        if t_first is not None:  # TTFT = prefill + first speculative round; decode rate counts the rest
            ttft = t_first - t_gen0
            g.update(ttft_s=round(ttft, 4), prefill_tok_s=round(g["prompt_tokens"] / ttft, 1) if ttft > 0 else None,
                     decode_tok_s=round((n - n_first) / (t_end - t_first), 1) if n > n_first and t_end > t_first else None)
        self.last_gen = g
        if self.speed:
            self.speed.write(type="gen", model=self.name, t_start=round(time.time() - g["total_s"], 3), t_end=round(time.time(), 3), **g)
        return out


    def turn(self, messages, max_rounds=MAX_ROUNDS):
        """Answer the last user message in `messages` (which is extended in place): generate, run any tool
        calls, generate again, up to max_rounds. Returns a trace dict for scoring / logging."""
        trace = {"final_text": "", "tool_calls": [], "gens": [], "rounds": 0, "parse_failed": False,
                 "hit_round_limit": False, "error": None}
        t0 = time.time()
        try:
            for _ in range(max_rounds):
                reply = self.generate(messages)
                trace["gens"].append(self.last_gen)
                trace["rounds"] += 1
                calls = find_tool_calls(reply)
                if not calls:
                    messages.append({"role": "assistant", "content": reply})
                    trace["final_text"] = clean_reply(reply)
                    break
                try:
                    parsed = [json.loads(c) for c in calls]
                    for c in parsed:  # small models omit or mangle "arguments": the chat template needs a dict
                        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                            raise ValueError("tool call without a name")
                        if not isinstance(c.get("arguments"), dict):
                            c["arguments"] = {}
                except (json.JSONDecodeError, ValueError) as e:
                    self.log("error", where="parse_tool_call", error=str(e), calls=calls)
                    messages.append({"role": "assistant", "content": reply})
                    trace["parse_failed"] = True
                    trace["final_text"] = clean_reply(re.sub(r"<tool_call>.*?</tool_call>", "", reply, flags=re.DOTALL))
                    if self.verbose:
                        print("(tool call failed, see debug.json)")
                    break
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": c} for c in parsed],
                })
                for c in parsed:
                    self.log("tool_call", name=c.get("name"), arguments=c.get("arguments"))
                    result = call_tool(c.get("name"), c.get("arguments"))
                    if self.show_all:
                        print(f"[tool] {c.get('name')}({json.dumps(c.get('arguments'))}) -> {json.dumps(result)}", flush=True)
                    self.log("tool_error" if "error" in result else "tool_result", name=c.get("name"), result=result)
                    trace["tool_calls"].append({"name": c.get("name"), "arguments": c.get("arguments") or {},
                                                "result": result})
                    messages.append({"role": "tool", "content": json.dumps(result)})
            else:
                trace["hit_round_limit"] = True
        except Exception as e:  # keep the caller alive
            import traceback
            print(f"[{self.name}] turn failed: {e!r}", flush=True)
            traceback.print_exc()
            self.log("error", where="turn", error=repr(e))
            trace["error"] = repr(e)
        trace["wall_s"] = round(time.time() - t0, 3)
        if self.speed:
            gen_s = sum(g["total_s"] for g in trace["gens"])
            self.speed.write(type="turn", model=self.name, t_start=round(t0, 3), t_end=round(t0 + trace["wall_s"], 3),
                             wall_s=trace["wall_s"], gen_s=round(gen_s, 3),
                             tool_s=round(max(0.0, trace["wall_s"] - gen_s), 3), rounds=trace["rounds"])
        return trace


def run(model_dir, name, draft_model_dir, draft_model_name, argv=None, agent_cls=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", help="optional first message; chat continues after")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--chat-dir", help="in-game chat: read chat_in.jsonl / write chat_out.jsonl in this dir "
                                           "(BB_CHAT_DIR) instead of stdin")
    parser.add_argument("--show-all", action="store_true", help="print raw model output incl. tool calls, plus tool args and results")
    parser.add_argument("--teal-model", action="store_true", help="build the model from qwen3_teal.py (Gated layers) instead of qwen3.py")
    parser.add_argument("--speed", nargs="?", const=True, default=None, metavar="PATH",
                        help="log per-generation speed (JSONL) to PATH (default <model>/speed_log.jsonl); env BB_SPEED=<path|1>")
    parser.add_argument("--teal", default=None, metavar="off|0.25|0.40|0.50",
                        help="dense (off) or TEAL sparsity; implies --teal-model; env BB_TEAL")
    parser.add_argument("--backend", choices=["mlx", "mlx-lm", "bobcat"], default=os.environ.get("BB_BACKEND", "mlx"),
                        help="mlx = our qwen3.py engine (default); mlx-lm = the mlx_lm package; bobcat = `bobcat serve`; env BB_BACKEND")
    parser.add_argument("--no-voice", dest="voice", action="store_false",
                        help="turn voice OFF (default ON). Voice: stdin chat = Enter on an empty 'you>' line to talk; "
                             "--chat-dir = runs tools/voice/voice.py --daemon for the in-game Mic button. "
                             "tools/voice is found via env BB_VOICE_DIR, else <repo>/tools/voice")
    args = parser.parse_args(argv)
    # if agent_cls is None:
    #     if args.backend == "mlx-lm":
    #         from mlx_lm_agent import MlxLmAgent as agent_cls
    #     elif args.backend == "bobcat":
    #         from bobcat_agent import BobcatAgent as agent_cls
    agent = (agent_cls or Agent)(model_dir=model_dir, draft_model_dir=draft_model_dir, name=name,
                                 draft_model_name=draft_model_name, max_tokens=args.max_tokens, show_all=args.show_all,
                                 teal_model=args.teal_model, speed=args.speed, teal=args.teal)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print('parsing done')

    def chat_loop(chat_dir):
        """In-game chat bridge: one JSON line per message in chat_in.jsonl, replies to chat_out.jsonl."""
        in_path = os.path.join(chat_dir, "chat_in.jsonl")
        os.makedirs(chat_dir, exist_ok=True)
        set_chat_dir(chat_dir)
        offset = os.path.getsize(in_path) if os.path.exists(in_path) else 0  # skip messages from before this start
        print(f"[{name}] chat bridge: waiting for messages in {in_path}", flush=True)
        while True:
            time.sleep(0.2)
            if not os.path.exists(in_path) or os.path.getsize(in_path) <= offset:
                continue
            with open(in_path, "rb") as f:
                f.seek(offset)
                data = f.read()
            end = data.rfind(b"\n") + 1  # whole lines only
            offset += end
            for raw in data[:end].splitlines():
                try:
                    msg = json.loads(raw)
                    text = msg["text"].strip()
                except (ValueError, KeyError):
                    continue
                if not text:
                    continue
                if agent.speed and msg.get("t_sent"):  # voice: time from chat_in write to the bridge picking it up
                    agent.speed.write(type="chat_in", t_sent=msg["t_sent"], t_read=round(time.time(), 3),
                                      queue_ms=round((time.time() - msg["t_sent"]) * 1000, 1))
                cmd_reply = handle_command(text, messages)  # e.g. /clear
                if cmd_reply is not None:
                    write_chat("assistant", cmd_reply)
                    continue
                messages.append({"role": "user", "content": text})
                agent.stream = lambda t: write_chat("assistant_partial", t)  # reply grows in place; "assistant" closes it
                try:
                    trace = agent.turn(messages)
                finally:
                    agent.stream = None
                reply = trace["final_text"] or (f"(error: {trace['error']})" if trace["error"]
                                                else "(no answer, see debug.json)")
                write_chat("assistant", reply)

    vdir = os.environ.get("BB_VOICE_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "tools", "voice")

    if args.chat_dir:
        daemon = None
        if args.voice:  # separate process: Whisper's MLX work stays off this process's model thread
            import subprocess
            daemon = subprocess.Popen([sys.executable, os.path.join(vdir, "voice.py"), "--daemon",
                                       "--chat-dir", args.chat_dir]
                                      + (["--speed", agent.speed_path] if agent.speed_path else []))
            print(f"[voice] daemon pid {daemon.pid} (Mic button in the F4 chat); --no-voice turns it off", flush=True)
        try:
            chat_loop(args.chat_dir)
        finally:
            if daemon:
                daemon.terminate()
        return

    voice = None
    if args.voice:
        sys.path.insert(0, vdir)
        import voice  # noqa: E402
        voice_prompt = voice.build_prompt(voice.load_terms(os.path.join(vdir, "terms.txt")))
        print("[voice] loading Whisper...", flush=True)
        voice.transcribe(voice.np_silence(), voice_prompt)  # warm-up: model download/load happens now, not on first question
        print("[voice] ready: Enter on an empty line = talk, Enter again = stop", flush=True)

    user_input = args.prompt
    while True:
        if user_input is None:
            try:
                user_input = input("you> ").strip()
                if voice and not user_input:
                    audio = voice.record(wait_start=False)
                    user_input = voice.transcribe(audio, voice_prompt) if len(audio) else ""
                    print(f"you (voice)> {user_input}", flush=True)
            except (EOFError, KeyboardInterrupt):
                break
        if user_input in ("quit", "exit"):
            break
        cmd_reply = handle_command(user_input, messages) if user_input else None  # e.g. /clear
        if cmd_reply is not None:
            print(cmd_reply, flush=True)
        elif user_input:
            messages.append({"role": "user", "content": user_input})
            agent.turn(messages)
        user_input = None
