"""Drop-in engine.Agent backed by the `mlx_lm` package (its own model classes, loader and generate loop) instead of
our qwen3.py. Inherits turn()/log() from Agent; generate() returns the same (raw text, stats).
Works for any architecture mlx_lm supports (Qwen3, Qwen3.5, ...) from an MLX-format dir (config.json + *.safetensors;
GGUF is not supported). Qwen3.5's XML tool calls are rewritten to the <tool_call>{json}</tool_call> form turn() parses.
Not applicable (rejected if set): TEAL, MBU meter. No shared prefix cache: each generation prefills its full prompt.
"""
import json
import os
import re
import sys
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speedlog  # noqa: E402
from engine import Agent  # noqa: E402
from tools_api import TOOLS  # noqa: E402

_XML_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def _val(s):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def xml_to_json_calls(text):
    """Qwen3.5 '<tool_call><function=f><parameter=k>v</parameter></function></tool_call>' -> Qwen3 JSON form."""
    def one(m):
        args = {k: _val(v) for k, v in _XML_PARAM.findall(m.group(2))}
        return f"<tool_call>\n{json.dumps({'name': m.group(1), 'arguments': args})}\n</tool_call>"
    return _XML_CALL.sub(one, text)


class MlxLmAgent(Agent):
    def __init__(self, model_dir, name, max_tokens=300, verbose=True, debug_file=None, show_all=False,
                 teal_collect=False, teal_thresholds=None, teal_sparsity=None, teal_kernel=False, teal_model=False,
                 meter=None, speed=None, teal=None):
        if teal_collect or teal_sparsity is not None or teal_kernel or teal_model or meter or teal not in (None, "off"):
            sys.exit("mlx-lm backend: TEAL / MBU meter are not supported")
        self.name, self.max_tokens, self.verbose, self.show_all = name, max_tokens, verbose, show_all
        model_dir = os.path.abspath(model_dir)
        self.speed_path = speedlog.resolve(speed, os.path.dirname(model_dir))
        self.speed = speedlog.Writer(self.speed_path) if self.speed_path else None
        t0 = time.time()
        self.model, self.tokenizer = load(model_dir)
        self.load_s = time.time() - t0
        self.teal, self.meter, self.cfg, self.cache = None, None, None, None
        self.sampler = make_sampler(temp=0.0)  # greedy, like the MLX engine
        self.weights_gb = mx.get_active_memory() / 1e9
        self.debug_file = debug_file or os.path.join(os.path.dirname(model_dir), "debug.json")
        self.events = []
        if verbose:
            print(f"[{name}] mlx_lm loaded in {self.load_s:.1f}s, {self.weights_gb:.2f} GB on the GPU", flush=True)
        self.log("run_start", model=name, backend="mlx-lm")

    def generate(self, messages):
        """One generation (greedy, thinking off). Returns (raw text, stats) like Agent.generate."""
        prompt = self.tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False)
        mx.reset_peak_memory()
        t_start = time.time()
        stamps = [time.perf_counter()]
        out, t_first, n_prompt, n, finish = "", None, 0, 0, None
        for r in stream_generate(self.model, self.tokenizer, prompt, max_tokens=self.max_tokens, sampler=self.sampler):
            stamps.append(time.perf_counter())
            if t_first is None:
                t_first = time.time()
            n_prompt, n, finish = r.prompt_tokens, r.generation_tokens, r.finish_reason
            out += r.text
            if self.verbose and (self.show_all or "<tool_call>" not in out):
                print(r.text, end="", flush=True)
        if self.verbose and out:
            print()
        out = xml_to_json_calls(out)
        t_end = time.time()
        t_first = t_first or t_end
        decode_s = max(t_end - t_first, 1e-9)
        stats = {"prompt_tokens": n_prompt, "new_tokens": n, "first_token_s": round(t_first - t_start, 3),
                 "decode_tok_s": round((n - 1) / decode_s, 1) if n > 1 else None,
                 "total_s": round(t_end - t_start, 3), "peak_gpu_gb": round(mx.get_peak_memory() / 1e9, 2),
                 "hit_max_tokens": finish == "length", "backend": "mlx-lm",
                 "stream_chunks": len(stamps) - 1}
        if self.speed:
            sp = speedlog.summarize(stamps, t_start, n_prompt)
            sp.update(t_start=round(t_start, 3), t_end=round(t_end, 3), prompt_tokens=n_prompt, new_tokens=n,
                      **speedlog.mode_info())
            stats["speed"] = sp
            self.speed.write(type="gen", model=self.name, **sp)
        if self.verbose:
            print(f"[{self.name}] {stats}", flush=True)
        self.log("gen_stats", **stats)
        self.log("raw_reply", text=out)
        return out, stats
