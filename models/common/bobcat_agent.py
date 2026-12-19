"""Drop-in engine.Agent backed by a running `bobcat serve` (OpenAI-compatible, streaming) instead of the MLX engine.
Inherits turn()/log() from Agent, so tool loop, parse-failure handling, debug.json, --show-all, --speed, the benchmark
and the in-game chat bridge behave the same. generate() returns the same (raw text, stats) shape: tool calls come back
from the server as structured calls and are re-wrapped as <tool_call>{json}</tool_call> text for turn() to parse.

Start the server first:  bobcat serve -m qwen3.5:4b -c 8192      (BOBCAT_URL overrides http://127.0.0.1:8080)
Not applicable (MLX-internal, rejected if set): TEAL, meter/MBU, shared KV prefix cache (the server owns its cache).
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speedlog  # noqa: E402
from engine import Agent  # noqa: E402
from tools_api import TOOLS  # noqa: E402

BASE = os.environ.get("BOBCAT_URL", "http://127.0.0.1:8080")


class BobcatAgent(Agent):
    def __init__(self, model_dir, name, max_tokens=300, verbose=True, debug_file=None, show_all=False,
                 teal_collect=False, teal_thresholds=None, teal_sparsity=None, teal_kernel=False, teal_model=False,
                 meter=None, speed=None, teal=None, model_id="qwen3.5:4b", base_url=None):
        if teal_collect or teal_sparsity is not None or teal_kernel or teal_model or meter or teal not in (None, "off"):
            sys.exit("bobcat backend: TEAL / MBU meter are MLX-only, not supported")
        self.name, self.max_tokens, self.verbose, self.show_all = name, max_tokens, verbose, show_all
        # any OpenAI-compatible server (bobcat serve, mlx_lm.server, ...): base_url, else $BOBCAT_URL, else :8080
        self.base_url = (base_url or BASE).rstrip("/")
        model_dir = os.path.abspath(model_dir)
        self.speed_path = speedlog.resolve(speed, os.path.dirname(model_dir))
        self.speed = speedlog.Writer(self.speed_path) if self.speed_path else None
        t0 = time.time()
        try:
            served = json.load(urllib.request.urlopen(self.base_url + "/v1/models", timeout=5))["data"][0]["id"]
        except Exception as e:
            sys.exit(f"bobcat server not reachable at {self.base_url}: start `bobcat serve -m {model_id} -c 8192` ({e})")
        self.load_s = time.time() - t0
        self.teal, self.meter, self.cfg, self.cache = None, None, None, None
        # the GGUF the server is serving (its id is the file path when started with -m <file>); else the dir's Q4_K_M
        # (what `bobcat pull` gives) or the largest .gguf there
        self.model_id = served
        ggufs = sorted((os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".gguf")),
                       key=os.path.getsize)
        km = [g for g in ggufs if "Q4_K_M" in g]
        gguf = served if os.path.isfile(served) else (km or ggufs or [None])[0]
        self.weights_file = gguf
        self.weights_gb = os.path.getsize(gguf) / 1e9 if gguf else 0.0
        # None = <models>/debug.json; False/"" = no debug log (parallel eval: the file rewrite is not thread-safe)
        self.debug_file = os.path.join(os.path.dirname(model_dir), "debug.json") if debug_file is None else debug_file
        self.events = []
        if verbose:
            print(f"[{name}] server {self.base_url}, {os.path.basename(self.weights_file or '?')} {self.weights_gb:.2f} GB", flush=True)
        self.log("run_start", model=name, backend="bobcat")

    def generate(self, messages):
        """One generation (greedy, thinking off, streamed). Returns (raw text, stats) like Agent.generate."""
        body = {"model": self.model_id, "messages": messages, "tools": TOOLS, "max_tokens": self.max_tokens,
                "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t_start = time.time()
        stamps = [time.perf_counter()]  # [begin, first token, ...]: one per streamed content chunk
        out, shown, n, t_first, calls, finish, usage = "", False, 0, None, [], None, {}
        t_any, n_any = None, 0  # first chunk of ANY kind (content or tool-call delta) and their count: tool_profile phases
        with urllib.request.urlopen(req, timeout=300) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[5:])
                usage = chunk.get("usage") or usage  # last chunk: prompt/completion token counts (empty choices)
                if not chunk.get("choices"):
                    continue
                ch = chunk["choices"][0]
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta", {})
                if d.get("content") or d.get("tool_calls"):
                    n_any += 1
                    t_any = t_any or time.time()
                for tc in d.get("tool_calls") or []:
                    fn = tc["function"]
                    args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(args) if isinstance(args, str) else args
                    except json.JSONDecodeError:
                        args = {}
                    calls.append({"name": fn.get("name"), "arguments": args})
                piece = d.get("content") or ""
                if piece:
                    stamps.append(time.perf_counter())
                    if t_first is None:
                        t_first = time.time()
                    n += 1
                    out += piece
                    if self.verbose:
                        print(piece, end="", flush=True)
                        shown = True
        if calls:
            out += "".join(f"<tool_call>\n{json.dumps(c)}\n</tool_call>" for c in calls)
            n += 1
            if self.show_all and self.verbose:
                print(out, end="", flush=True)
                shown = True
        if shown:
            print()
        t_end = time.time()
        t_first = t_first or t_end
        decode_s = max(t_end - t_first, 1e-9)
        n_chunks = n
        n = usage.get("completion_tokens", n)  # incl. tokens the server does not stream (thinking, tool-call syntax)
        stats = {"prompt_tokens": usage.get("prompt_tokens"), "new_tokens": n, "first_token_s": round(t_first - t_start, 3),
                 "decode_tok_s": round((n_chunks - 1) / decode_s, 1) if n_chunks > 1 else None,
                 "total_s": round(t_end - t_start, 3), "peak_gpu_gb": None,
                 "hit_max_tokens": finish == "length", "backend": "bobcat",
                 "ttft_s": round((t_any or t_end) - t_start, 4), "stream_chunks": n_any}
        if self.speed:
            sp = speedlog.summarize(stamps, t_start, usage.get("prompt_tokens") or 0)
            sp.update(t_start=round(t_start, 3), t_end=round(t_end, 3), prompt_tokens=usage.get("prompt_tokens"), new_tokens=n,
                      **speedlog.mode_info())
            stats["speed"] = sp
            self.speed.write(type="gen", model=self.name, **sp)
        if self.verbose:
            print(f"[{self.name}] {stats}", flush=True)
        self.log("gen_stats", **stats)
        self.log("raw_reply", text=out)
        return out, stats
