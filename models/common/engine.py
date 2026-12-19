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

SYSTEM_PROMPT = (
    "You are a Bloodborne game companion running locally next to the game. "
    "Use the tools to read the player's live state (position, map, stats) instead of guessing. "
    "If a tool says in_world is false, tell the user the game is not in the world. "
    "Moving vs guiding: 'take me to / go to / send me to / teleport me to <lamp>' = teleport (moves the player). "
    "start_nav only GUIDES (live directions in the game chat, the player walks): use it when the user asks for "
    "directions / guide me / how do I get to, or 'take me to <item>' (weapons, armor, items are never lamps: only names in teleport's lamp list are lamps); "
    "call stop_nav when asked to stop. Never poll get_player in a loop. "
    "Never invent game data.\n"
    "Answer ONLY what was asked, in as few words as possible. Tools return more than the question needs: "
    "use it, but never read back fields the user did not ask about (coordinates, facing, HP, stamina, "
    "enemy type/team/HP/distance). No offers, no sign-offs, no 'let me know'.\n"
    "How to reply AFTER the tool call returns (make the real tool call first; <...> = value from its result; "
    "never write a tool name as your reply):\n"
    "- 'Where am I?' / 'Which map is this?' / 'Where am I now?': ALWAYS call get_player again (earlier results are "
    "stale, a teleport result has no map name), then reply with the map name ONLY: 'Central Yharnam.' "
    "NOT 'x -619.2, y 1594.9, z -817.2.' (coordinates only when the user says coordinates / exact position).\n"
    "- 'What are my coordinates?' (get_player): 'x <x>, y <y>, z <z>.' with 1 decimal\n"
    "- 'How much HP do I have?' (get_player): '<hp>/<max_hp> HP.'\n"
    "- 'Am I hurt?' (get_player): 'No, full HP.' or 'Yes, <hp>/<max_hp> HP.'\n"
    "- 'How's my stamina?' (get_player): '<stamina>/<max_stamina> stamina.'\n"
    "- 'Which way am I facing?' (get_player): '<yaw in degrees> degrees.'\n"
    "Actions only happen through a tool call: never say 'Done' unless that call's result came back ok.\n"
    "Gear changes (equip, unequip, swap, quick slots) use equip. Irreversible actions (use_item confirm, discard, sell, upgrade) "
    "only when the user explicitly asks; otherwise ask first.\n"
    "- 'Kill this guy.': <tool_call>{\"name\": \"kill_nearest\", \"arguments\": {}}</tool_call> then 'Done.'\n"
    "- 'Take me to <lamp>.' / 'Teleport me to <lamp>.': <tool_call>{\"name\": \"teleport\", \"arguments\": "
    "{\"lamp\": \"<lamp>\"}}</tool_call> then 'Done.'\n"
    "- 'Guide me to <lamp>.': <tool_call>{\"name\": \"start_nav\", \"arguments\": {\"lamp\": \"<lamp>\"}}</tool_call> "
    "then 'Directions to <lamp> are on screen.'\n"
    "- 'Take me to the <item>.': <tool_call>{\"name\": \"start_nav\", \"arguments\": {\"item\": \"<item>\"}}</tool_call> "
    "then 'Directions to <item> are on screen.'\n"
    "- ANY question about a button, key, menu or how the player does something by hand ('How do I attack?', 'how can I change my clothes', "
    "'how do I open a door', 'what does L1 do'): <tool_call>{\"name\": \"get_controls\", \"arguments\": {\"query\": \"<action or button>\"}}"
    "</tool_call> then the button and key from 'how', e.g. 'R1 (left click).' ALWAYS call it, never from memory: keys can be remapped. "
    "'How do I ...' asks for an explanation: never do the action for them.\n"
    "- 'Bye.' (no tool): 'Bye.'"
)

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


def _known_call(obj):
    from tools_api import FUNCTIONS
    return isinstance(obj, dict) and obj.get("name") in FUNCTIONS and set(obj) <= {"name", "arguments"}


def find_tool_calls(reply):
    """JSON strings of the tool calls in a reply. Normal form: <tool_call>{json}</tool_call>. Fallback: the 4B sometimes drops
    the tags after an earlier tool turn (seen live 2026-12-05) and the reply is ONLY bare {"name": <enabled tool>, "arguments": {...}}
    objects; those count too. Any other text = a normal answer."""
    calls = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", reply, re.DOTALL)
    if calls:
        return calls
    body, dec, out, i = clean_reply(reply), json.JSONDecoder(), [], 0
    while i < len(body):
        if body[i].isspace():
            i += 1
            continue
        try:
            obj, j = dec.raw_decode(body, i)
        except ValueError:
            return []
        if not _known_call(obj):
            return []
        out.append(body[i:j])
        i = j
    return out


def looks_like_call(out):
    """Text being generated that must not be shown/streamed to the player: a tagged or a bare (untagged) tool call."""
    return "<tool_call>" in out or clean_reply(out).startswith("{")


def clean_reply(text):
    """Small models sometimes emit <think> blocks even with thinking off: not for the player."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).replace("<think>", "").strip()


class Agent:
    def __init__(self, model_dir, name, max_tokens=300, verbose=True, debug_file=None, show_all=False,
                 teal_collect=False, teal_thresholds=None, teal_sparsity=None, teal_kernel=False, teal_model=False, meter=None,
                 speed=None, teal=None):
        self.name, self.max_tokens, self.verbose, self.show_all = name, max_tokens, verbose, show_all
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
        self.prefill_cache_size = self.cache[0].offset
        if verbose:
            print(f"[{name}] loaded in {self.load_s:.1f}s, {self.weights_gb:.2f} GB on the GPU", flush=True)
        self.log("run_start", model=name)

    def log(self, kind, **data):
        self.events.append({"t": time.strftime("%H:%M:%S"), "type": kind, **data})
        if self.debug_file:
            with open(self.debug_file, "w") as f:
                json.dump(self.events, f, indent=2, default=str)

    def generate(self, messages):
        """One generation (greedy). Returns (raw text, stats)."""
        text = self.tokenizer.apply_chat_template(
            messages, tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.tokenizer.encode(text)[len(self.prefix_ids):]
        inputs = mx.array([ids])
        # cache = [KVCache() for _ in range(self.cfg.num_hidden_layers)]
        for c in self.cache:
            c.offset = self.prefill_cache_size
        mx.reset_peak_memory()
        out, shown, n, t_first = "", False, 0, None
        m = self.meter
        if m:
            m.reset()
        t_start = time.time()
        stamps = [time.perf_counter()] if self.speed else None  # speed log: one stamp per token, at its .item() sync
        for _ in range(self.max_tokens):
            decode = m and inputs.shape[1] == 1  # prefill (whole prompt) is not metered
            if decode:
                m.begin_step()
            logits = self.model(inputs, self.cache)
            next_id = mx.argmax(logits[0, -1]).item()
            if stamps is not None:
                stamps.append(time.perf_counter())
            if decode:
                m.end_step(self.cache)
            if t_first is None:
                t_first = time.time()  # prompt processed + first token
            if next_id == self.cfg.eos_token_id:
                break
            n += 1
            piece = self.tokenizer.decode([next_id])
            out += piece
            if self.verbose and (self.show_all or not looks_like_call(out)):  # hide tool calls unless --show-all
                print(piece, end="", flush=True)
                shown = True
            inputs = mx.array([[next_id]])
        if shown:
            print()
        t_end = time.time()
        decode_s = max(t_end - t_first, 1e-9) if t_first else 0
        stats = {"prompt_tokens": len(ids), "new_tokens": n, "first_token_s": round((t_first or t_end) - t_start, 3),
                 "decode_tok_s": round((n - 1) / decode_s, 1) if n > 1 else None,
                 "total_s": round(t_end - t_start, 3), "peak_gpu_gb": round(mx.get_peak_memory() / 1e9, 2),
                 "hit_max_tokens": n >= self.max_tokens}
        if m:
            stats["mbu"] = m.summary()
        if self.speed:
            sp = speedlog.summarize(stamps, t_start, len(ids))
            sp.update(t_start=round(t_start, 3), t_end=round(t_end, 3), prompt_tokens=len(ids), new_tokens=n,
                      **speedlog.mode_info())
            stats["speed"] = sp
            self.speed.write(type="gen", model=self.name, **sp)
        if self.verbose:
            print(f"[{self.name}] {stats}", flush=True)
        self.log("gen_stats", **stats)
        self.log("raw_reply", text=out)
        return out, stats

    def turn(self, messages, max_rounds=MAX_ROUNDS):
        """Answer the last user message in `messages` (which is extended in place): generate, run any tool
        calls, generate again, up to max_rounds. Returns a trace dict for scoring / logging."""
        trace = {"final_text": "", "tool_calls": [], "gens": [], "rounds": 0, "parse_failed": False,
                 "hit_round_limit": False, "error": None}
        t0 = time.time()
        try:
            for _ in range(max_rounds):
                reply, stats = self.generate(messages)
                trace["gens"].append(stats)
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


def run(model_dir, name, argv=None, agent_cls=None):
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
    if agent_cls is None:
        if args.backend == "mlx-lm":
            from mlx_lm_agent import MlxLmAgent as agent_cls
        elif args.backend == "bobcat":
            from bobcat_agent import BobcatAgent as agent_cls
    agent = (agent_cls or Agent)(model_dir, name, max_tokens=args.max_tokens, show_all=args.show_all,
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
                    text = json.loads(raw)["text"].strip()
                except (ValueError, KeyError):
                    continue
                if not text:
                    continue
                cmd_reply = handle_command(text, messages)  # e.g. /clear
                if cmd_reply is not None:
                    write_chat("assistant", cmd_reply)
                    continue
                messages.append({"role": "user", "content": text})
                trace = agent.turn(messages)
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
                                       "--chat-dir", args.chat_dir])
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
