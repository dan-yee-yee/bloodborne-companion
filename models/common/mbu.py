"""MBU (model bandwidth utilization) meter for any MLX model. Import it, attach it, run decode, read summary().

  MBU = (weight bytes read per token + KV-cache bytes read per token) x decode tok/s / peak bandwidth

  meter = mbu.Meter(count=False)      # count=False: timing only; count=True: also counts TEAL-skipped columns
  meter.attach(model)                 # swaps module classes in place; parameter names/weights are unchanged
  ... per decode step:  meter.begin_step(); logits = model(x, cache); tok = ....item(); meter.end_step(cache)
  meter.summary()                     # per-token bytes, tok/s, achieved GB/s, MBU

What is metered (decode steps only; a step with more than one input row is prefill and is ignored):
  Gated (qwen3_teal.py)      weight+scales+biases of its .layer, when it runs dense (prefill is not metered).
  TEAL kernel calls          teal.CALL_HOOKS (single and fused calls alike): dense-equivalent bytes of the ColMajor
                             copy; with count=True also the bytes the column-major kernel reads (see GRANULARITIES).
  nn.QuantizedLinear         full weight+scales+biases (skipped when it is the .layer of a Gated).
  nn.QuantizedEmbedding      lookup = one row; as_linear (tied lm_head) = the whole table.
  everything else (norms)    counted once per token from the parameter tree.
Bytes are MODELED from shapes (software count), not read from hardware. The hardware check is mactop DRAM GB/s
(bench/gpu_sampler.py). KV bytes = every K and V entry the attention reads each step (cache.offset x per-token size).
"""
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

import qwen3  # noqa: F401  (first: qwen3 and teal import each other)
import teal

PEAK_MEASURED_GBS = 228.0  # tools/mem_bw_test.py, M4 Pro, 2026-11-13 (docs/proj_history.md)
PEAK_SPEC_GBS = 273.0  # Apple spec, M4 Pro

# "ideal": every byte of the layer x fraction of kept input columns.
# "colmajor": what the column-major kernel reads: weight bytes x kept-column fraction (a column is N/2 contiguous bytes,
#   a whole number of 32 B units when N % 64 == 0) + scale/bias bytes x fraction of quantization groups with any kept
#   column (it reads a group's scales/biases only if one of its columns is kept).
GRANULARITIES = ("ideal", "colmajor")


def param_bytes(module):
    """Bytes of every array in the module's parameter tree (weights, scales, biases, bias)."""
    return sum(v.nbytes for _, v in tree_flatten(module.parameters()))


def kv_bytes_read(caches):
    """Bytes the attention reads from the KV caches in one decode step (all layers, K and V, offset tokens)."""
    total = 0
    for c in caches:
        if c is None or c.keys is None:
            continue
        per_tok = c.keys.shape[1] * c.keys.shape[3] * c.keys.itemsize + c.values.shape[1] * c.values.shape[3] * c.values.itemsize
        total += c.offset * per_tok
    return total


def _is_gated(m):
    return hasattr(m, "layer") and hasattr(m, "gate") and hasattr(m.gate, "t") and isinstance(m, nn.Module)


def _rows(x):
    return x.size // x.shape[-1]


class Meter:
    def __init__(self, count=False):
        self.count = count  # True: compute TEAL kept-column fractions (extra GPU work; use for bytes, not for tok/s)
        self._undo = []  # (module, original class)
        self._bytes = {}  # id(module) -> param bytes (tree_flatten per call would cost ms per token)
        self.other_bytes = 0
        self.steps = []
        self._frac = None  # (x, t, fractions, GS): the same x and t come back (unfused q/k/v), compute once
        self._t0 = self._w0 = None
        self._reset_step()

    # ---- attach -----------------------------------------------------------------------------------------------
    def attach(self, model):
        """Swap the class of every metered module for a metering subclass. Returns self."""
        mods = [m for _, m in model.named_modules()]
        inside_gated = {id(m.layer) for m in mods if _is_gated(m)}
        metered = []
        for m in mods:
            if _is_gated(m):
                self._wrap(m, self._on_gated)
                metered.append(m)
            elif isinstance(m, nn.QuantizedLinear) and id(m) not in inside_gated:
                self._wrap(m, self._on_linear)
                metered.append(m)
            elif isinstance(m, nn.QuantizedEmbedding):
                self._wrap(m, self._on_embed_lookup, as_linear=self._on_embed_as_linear)
                metered.append(m)
        metered_bytes = sum(param_bytes(m) for m in metered)
        self.other_bytes = param_bytes(model) - metered_bytes  # norms etc.: read once per token
        if self._on_kernel not in teal.CALL_HOOKS:
            teal.CALL_HOOKS.append(self._on_kernel)
        return self

    def _b(self, mod):
        b = self._bytes.get(id(mod))
        if b is None:
            b = self._bytes[id(mod)] = param_bytes(mod)
        return b

    def detach(self):
        if self._on_kernel in teal.CALL_HOOKS:
            teal.CALL_HOOKS.remove(self._on_kernel)
        for m, cls in self._undo:
            m.__class__ = cls
        self._undo = []

    def _wrap(self, mod, on_call, as_linear=None):
        base = type(mod)
        outer = self

        class Metered(base):
            def __call__(s, x, *a, **k):
                on_call(s, x)
                return base.__call__(s, x, *a, **k)

        if as_linear is not None:
            def _as_linear(s, x):
                as_linear(s, x)
                return base.as_linear(s, x)
            Metered.as_linear = _as_linear
        Metered.__name__ = f"Metered{base.__name__}"
        self._undo.append((mod, base))
        mod.__class__ = Metered

    # ---- hooks (run on every call; shape checks only, no GPU work unless count=True) -----------------------------
    def _on_linear(self, mod, x):
        if _rows(x) == 1:
            self._nongated += self._b(mod)

    def _on_embed_lookup(self, mod, x):
        if x.size == 1:
            self._nongated += self._b(mod) / mod.weight.shape[0]

    def _on_embed_as_linear(self, mod, x):
        if _rows(x) == 1:
            self._nongated += self._b(mod)

    def _on_gated(self, mod, x):
        if _rows(x) != 1:
            return
        g = mod.gate
        if g.kernel and g.t is not None:
            return  # runs the TEAL kernel (alone or fused): _on_kernel counts it
        self._nongated += self._b(mod.layer)

    def _on_kernel(self, x, cm, t):
        """teal.CALL_HOOKS: one sparse kernel call over the ColMajor `cm` (a fused call covers several layers)."""
        if _rows(x) != 1:
            return
        self._gated_dense += cm.nbytes
        if not self.count:
            return
        fr = self._fractions(x, t, cm)
        w, sb = cm.wt.nbytes, cm.st.nbytes + cm.bt.nbytes
        self._acc[0] = self._acc[0] + fr[0] * (w + sb)  # lazy mx scalars; evaluated in end_step
        self._acc[1] = self._acc[1] + fr[0] * w + fr[1] * sb

    def _fractions(self, x, t, cm):
        """(fraction of kept columns, fraction of quantization groups with any kept column)."""
        if self._frac is not None and self._frac[0] is x and self._frac[1] == t and self._frac[3] == cm.GS:
            return self._frac[2]
        kept = mx.abs(x).reshape(-1) >= t
        out = (kept.astype(mx.float32).mean(), kept.reshape(-1, cm.GS).any(axis=1).astype(mx.float32).mean())
        self._frac = (x, t, out, cm.GS)
        return out

    # ---- steps --------------------------------------------------------------------------------------------------
    def _reset_step(self):
        self._nongated = 0.0
        self._gated_dense = 0.0
        self._acc = [0.0, 0.0]

    def reset(self):
        self.steps = []

    def begin_step(self):
        self._reset_step()
        self._t0 = time.perf_counter()
        self._w0 = time.time()  # wall clock, to line the step up with mactop samples

    def end_step(self, caches):
        """Call right after the token was read back with .item() (that sync ends the timed region)."""
        dt = time.perf_counter() - self._t0
        rec = {"dt": dt, "w0": self._w0, "w1": self._w0 + dt, "kv": kv_bytes_read(caches),
               "w_dense": self.other_bytes + self._nongated + self._gated_dense}
        if self.count:
            acc = [a for a in self._acc if isinstance(a, mx.array)]
            if acc:
                mx.eval(*acc)  # outside the timed region
            for i, g in enumerate(GRANULARITIES):
                a = self._acc[i]
                rec["w_" + g] = self.other_bytes + self._nongated + (a.item() if isinstance(a, mx.array) else a)
        self.steps.append(rec)
        self._frac = None  # drop the reference to the step's x

    def summary(self, peak_gbs=PEAK_MEASURED_GBS):
        n = len(self.steps)
        if n == 0:
            return {"tokens": 0}
        dec_s = sum(s["dt"] for s in self.steps)
        tok_s = n / dec_s
        kv = sum(s["kv"] for s in self.steps) / n
        out = {"tokens": n, "decode_s": round(dec_s, 4), "decode_tok_s": round(tok_s, 2),
               "kv_bytes_per_tok": round(kv), "peak_gbs": peak_gbs, "peak_spec_gbs": PEAK_SPEC_GBS,
               "window": [self.steps[0]["w0"], self.steps[-1]["w1"]]}  # decode-only wall-clock window (no prefill)
        for g in ("dense",) + (GRANULARITIES if self.count else ()):
            w = sum(s["w_" + g] for s in self.steps) / n
            gbs = (w + kv) * tok_s / 1e9
            out[g] = {"weight_bytes_per_tok": round(w), "achieved_gbs": round(gbs, 1),
                      "mbu": round(gbs / peak_gbs, 4), "mbu_spec": round(gbs / PEAK_SPEC_GBS, 4)}
        return out


def combine(timing, counted, peak_gbs=PEAK_MEASURED_GBS):
    """MBU from two runs of the same greedy generation: tok/s from `timing` (count=False, no extra GPU work),
    bytes from `counted` (count=True). Both are Meter.summary() dicts. Returns a summary-like dict."""
    tok_s = timing["decode_tok_s"]
    kv = counted["kv_bytes_per_tok"]
    out = {"tokens": counted["tokens"], "timing_tokens": timing["tokens"], "decode_tok_s": tok_s,
           "decode_tok_s_counting_pass": counted["decode_tok_s"], "kv_bytes_per_tok": kv,
           "peak_gbs": peak_gbs, "peak_spec_gbs": PEAK_SPEC_GBS}
    for g in ("dense",) + GRANULARITIES:
        if g not in counted:
            continue
        w = counted[g]["weight_bytes_per_tok"]
        gbs = (w + kv) * tok_s / 1e9
        out[g] = {"weight_bytes_per_tok": w, "achieved_gbs": round(gbs, 1),
                  "mbu": round(gbs / peak_gbs, 4), "mbu_spec": round(gbs / PEAK_SPEC_GBS, 4)}
    return out
