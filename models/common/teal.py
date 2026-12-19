"""TEAL: training-free activation sparsity (arXiv 2408.14690), quality test only.

Zeroes small-magnitude values of the INPUT x of each weight matrix during decode (one token at a time), so the
matching weight columns would not need reading. In MLX this masking gives NO speedup (the full weights are still
read); it only measures whether the model still answers correctly. A real saving needs a sparse Metal kernel.

Four distinct inputs per transformer block (36 blocks -> 144 gates):
  qkv  = input of q_proj, k_proj, v_proj (shared)    o    = input of o_proj (attention output)
  mlp  = input of gate_proj, up_proj (shared)        down = input of down_proj (swiglu output)
Threshold t of a gate = the s-th quantile of |x| over calibration decode tokens, so a fraction s of the values
falls below t. Prefill (more than one token per forward) stays dense. lm_head / embedding are never sparsified.
Dense blocks only (Qwen3 0.6B-14B, 32B); the MoE block of 30B-A3B is not supported.

LOG (newest first):
- 2026-11-19 ROUND 2 (docs/teal.md "Round 2"): ablations show the kernel is load bound at big shapes (188 GB/s vs qmv 217), not ALU bound (mode="shiftless" no-shift dequant ~0 gain, kept as option). Small shapes were latency bound: new SP=8 (threads of a threadgroup split each group's columns, threadgroup-memory sum, one atomic per output): k 0.026->0.014 ms, o 0.031->0.024, fused gate/up 0.092->0.085. qwen3-4b 40%: 82.4 tok/s vs dense 76.1 (1.08x), MBU 59% vs 81%. 90 tok/s gate not met.
- 2026-11-19 VERIFIED + TUNED (details in docs/teal.md, "Kernel improvements: status"): column-major kernel matches dense (tests + bench/teal_check.py). Final config V=2 words/thread, UNROLL=4, float atomics, SPLIT=1, q/k/v and gate/up fused (FusedProj). qwen3-4b 40%: 79.6 tok/s vs dense 77.2 (was 15.7 vs 47.8), weights 1322 vs 2137 MB/token, MBU 56% vs 82%. Second weight copy: +1.93 GB active. Not bandwidth bound yet.
- 2026-11-18 REWRITE (untested when written; verified 2026-11-19): kernel is now column-major 4-bit (class ColMajor repacks weight/scales/biases on the first decode call; second copy of the weights in memory). Thread per 8 outputs x K-partition, uniform skip per SIMD group, scales/biases once per group via s*sum(x q) + b*sum(x), partials summed with partial.sum(0), kernel object built once, output cast to x.dtype. Old row-major kernel is in git history. TODO: run bench/test_bench.py test_kernel_matches_masked_quantized_matmul, then bench/mbu_run.py. mbu.py sector/line fractions assume the OLD row-major layout: with column-major, real bytes ~= the 'ideal' column.
- 2026-11-18 ORIGINAL TEAL (arXiv 2408.14690, github FasterDecoding/TEAL kernels/sparse_gemv.py): Triton SplitK gemv, fp16 weights stored COLUMN-major (input column j = contiguous N values), mask fused in-kernel (tl.load mask = |x|>t, skipped columns never fetched), tiled loads, atomic_add across K splits, x kept in L2. Speedups (single batch, fp16, CUDA): A6000 Llama-3-8B 1.22x/1.42x/1.63x at 25/40/50%; A100 1.11x/1.25x/1.33x. Paper did NOT build a sparse+QUANTIZED kernel ("future work"; quantization tested for perplexity only). Their kernel is slower than dense at 0% on A100.
- 2026-11-18 SLOWDOWN CAUSE (microbench, GPU ms/call vs MLX qmv): gate/up 0.217 vs 0.056, down 0.213 vs 0.047, q 0.096 vs 0.026, k 0.028 vs 0.011. Kernel is instruction-bound: skip-ALL columns still 0.104 ms (2x qmv); skip 40% (0.227) == skip none (0.217). Likely cause: SIMD lanes skip different columns, group runs every iteration (not profiled). Scalar loop: 1 column/lane/iter, ~4 loads/column. Python rebuild of kernel + t per call ~0.011 ms (2.8 ms/token of 42.7 extra). ~16 ms/token unexplained (guess: DRAM latency). Fix idea: vectorized loads, x in registers; hoist kernel object.
- 2026-11-18 MBU (qwen3-4b, 40% sparsity, bench/mbu_run.py): dense 47.8 tok/s MBU 50.5%; TEAL 15.7 tok/s MBU 16.6%. Weights read/token: dense 2137 MB, TEAL ideal 1315 (-38%), 32 B sector 2135 (-0.1%), 128 B line 2137. KV 276 MB both. Per-column skipping saves ~0 real bytes at 40%.
- 2026-11-18 FIX: kernel returned float32, which upcast the KV cache bf16 -> float32 at its first growth in decode (KV bytes 1.8x). Now `out.astype(x.dtype)`; KV 489 -> 276 MB/token, tok/s 14.7 -> 15.7.
- 2026-11-17 EVAL STATUS: full evals with new tool descriptions NOT done. Dense and TEAL runs (models/bench/run_one.py, --no-gpu) were stopped when the session ended; dense log has no results, TEAL never started. No results/*newdesc* folders written.
- 2026-11-17 EVAL (before new descriptions): TEAL 4B 109/124 pass (results/teal_4b); dense 111/124 (results/tealset_dense_4b). McNemar p=0.688. TEAL lost 4, won 2; losses cluster on HP questions (get_stats vs get_player).
- 2026-11-17 EVAL (failing cases rerun, new tool descriptions): TEAL 6/16 pass on the 14 previously failing cases (results/teal_4b_fails_rerun). Not a full-set result.
- 2026-11-17: fixed K: was x.shape[1] (=1 at decode, so kernel read only column 0); now x.shape[-1]. Output shape now x.shape[:-1] + (N,).
- 2026-11-17: kernel grid changed from (32,1,1) to (32, N, 1) so every output row i gets a thread group (was: only row 0 computed).
- 2026-11-17: kernel now sums the 32 lane partials with simd_sum before lane 0 writes out[i] (was: only lane 0's partial written).
- 2026-11-17 RUN (run.py --teal-model): loads and generates, no crash. Prompt 954 tokens, 300 new (hit max), decode 55.7 tok/s, peak GPU 3.32 GB.
- 2026-11-17 RUN OUTPUT: reply is garbage ("Helloaráaráá..."), not a correct answer. Decode goes through the kernel, so the kernel is the suspect (cause NOT verified).
- 2026-11-17: Gated sends prefill (x.shape[1] != 1) to the dense layer; kernel is decode-only.
- 2026-11-17: kernel call gets output_shapes=[(M, N)] and output_dtypes=[float32].
- 2026-11-17: kernel takes layer.weight/scales/biases (nn.quantize removed); t wrapped as mx.array.
- 2026-11-17: kernel reads s/b per group: g = i*(K/GS) + j/GS, GS passed as template.
- 2026-11-17: kernel is one loop over j: word = w_q[i*(K/8) + j/8], nibble = j%8.
- 2026-11-17: fixed circular import: `import qwen3_teal` moved into TealKernel.__call__.
- OPEN: simd_sum missing (only lane 0's partial is written).
- OPEN: kernel not run or checked against dense output.
- OPEN: Teal controller not wired into qwen3_teal.py.
"""
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.core.fast import metal_kernel

import qwen3

SAMPLES_PER_GATE = 200_000  # |x| values kept per gate during calibration
DIMS_PER_CALL = 40  # random dimensions sampled from each decode token



class ColMajor:
    """One QuantizedLinear (4-bit affine) re-laid out COLUMN-major, so input column j is contiguous in memory.

    MLX stores weight as (N, K/8) uint32: row i = output i, nibble j%8 of word j/8 = input column j. Here:
      wt (K, N/8) uint32  nibble n%8 of word n/8 of row j = W[n, j]   (all N outputs of column j side by side)
      st, bt (K/GS, N)    scale / bias of group g for every output n      (group = GS consecutive input columns)
    A skipped column j then skips the N/2 contiguous bytes of wt[j] (a whole number of 32 B units when N % 64 == 0).
    Built once, on the first decode call (after load_weights). Costs a second copy of the weights in memory:
    prefill still uses the row-major layer."""

    @classmethod
    def from_layers(cls, layers):
        """One ColMajor whose outputs are the outputs of `layers` back to back (same K and group size): one kernel
        call computes all of them, the caller slices the result. wt/st/bt are concatenated along N."""
        parts = [cls(l) for l in layers]
        assert len({(p.K, p.GS) for p in parts}) == 1, "fused layers must share K and group size"
        self = cls.__new__(cls)
        self.wt = mx.concatenate([p.wt for p in parts], axis=1)
        self.st = mx.concatenate([p.st for p in parts], axis=1)
        self.bt = mx.concatenate([p.bt for p in parts], axis=1)
        self.N, self.K, self.GS = sum(p.N for p in parts), parts[0].K, parts[0].GS
        self.sizes = [p.N for p in parts]
        mx.eval(self.wt, self.st, self.bt)
        return self

    @property
    def nbytes(self):
        return self.wt.nbytes + self.st.nbytes + self.bt.nbytes

    def __init__(self, layer):
        assert layer.bits == 4, "TEAL kernel supports 4-bit only"
        w = layer.weight  # (N, K/8) uint32
        N, K = w.shape[0], w.shape[1] * 8
        assert N % 8 == 0, "N must be a multiple of 8"
        shifts = mx.arange(8, dtype=mx.uint32) * 4
        q = ((w[:, :, None] >> shifts) & 0xF).reshape(N, K)  # q[n, j] in 0..15
        qt = q.T.reshape(K, N // 8, 8)  # qt[j, w, k] = q[8w + k, j]
        self.wt = mx.contiguous((qt << shifts).sum(axis=-1).astype(mx.uint32))  # nibbles are disjoint: sum == or
        self.st = mx.contiguous(layer.scales.T)  # (K/GS, N)
        self.bt = mx.contiguous(layer.biases.T)
        self.N, self.K, self.GS = N, K, K // layer.scales.shape[1]
        self.sizes = [N]
        mx.eval(self.wt, self.st, self.bt)


class TealKernel:
    """y = W @ (x with |x| < t zeroed), one decode token, W column-major 4-bit (ColMajor).

    Thread (w, p): outputs 8*V*w .. 8*V*w + 8*V - 1 (V words of a column, one vector load), input-column partition p
    (GPP quantization groups). It walks its columns j; all threads of a SIMD group share p and so share j, so
    `|x_j| < t` is the same for the whole group (a skipped column skips its instructions as well as its bytes). Per
    group of GS columns it keeps acc[k] = sum x_j * q_jk and xs = sum x_j, then adds s*acc + b*xs once
    (sum_j x_j (s q_j + b) = s sum x_j q_j + b sum x_j), so scales and biases are read once per group, not per column.
    Partitions either write partial[p, n] (summed over p afterwards) or atomically add into out[n] (atomic=True).

    V = 1, 2 or 4 (uint / uint2 / uint4 loads; needs N % (8 V) == 0, else falls back to the largest V that divides)."""

    TARGET_THREADS = 32768  # enough threads to keep the GPU busy; fewer partitions = fewer partial sums
    V = 2
    SPLIT = 1  # chunks per quantization group (a partition can be a part of a group: more threads, more scale reads)
    UNROLL = 4  # columns whose loads are issued together (GS must be a multiple)
    ATOMIC = True  # float atomics into one (N,) output: ~3% faster than partials + sum; summation order varies run to run

    MODE = "base"  # base | shiftless (no-shift dequant, as MLX qmv) | noalu / noload (microbench ablations: wrong results)

    SP = 8  # threads per (output, partition): each takes 1/SP of every group's columns, summed in threadgroup memory

    def __init__(self, V=None, atomic=None, target_threads=None, unroll=None, split=None, mode=None, sp=None):
        self.sp = sp or self.SP
        self.V = V or self.V
        self.mode = mode or self.MODE
        self.unroll = unroll or self.UNROLL
        self.split = split or self.SPLIT
        self.atomic = self.ATOMIC if atomic is None else atomic
        self.target_threads = target_threads or self.TARGET_THREADS
        self._kernels = {}  # (V, atomic) -> metal kernel (built once)

    def _kernel(self, V):
        if (V, self.atomic) in self._kernels:
            return self._kernels[(V, self.atomic)]
        mode = self.mode
        deq = {"base": "float((wd[v] >> (4 * k)) & 0xF)",
               # nibble k stays in place (word & (0xF << 4k) = q * 16^k, exact in float32): no shift; acc[k] is
               # divided by 16^k (a power of two: exact) once per group. Same trick as MLX qmv's pre-scaled x.
               "shiftless": "float(wd[v] & (0xFu << (4 * k)))",
               "noalu": "float(wd[v])", "noload": "float((wd[v] >> (4 * k)) & 0xF)"}[mode]
        unscale = "acc[k] * (1.0f / float(1u << (4 * (k & 7))))" if mode == "shiftless" else "acc[k]"
        load = "wtv[(j0 + u) * nwv + w]"
        if mode == "noload":  # no memory traffic: words computed from the indices (components differ: no CSE)
            a = "((j0 + u) * 2654435761u + w)"
            load = {1: f"uint({a})", 2: f"uint2({a}, {a} ^ 0x12345u)",
                    4: f"uint4({a}, {a} ^ 0x12345u, {a} ^ 0x2345u, {a} ^ 0x345u)"}[V]
        vt ={1: "uint", 2: "uint2", 4: "uint4"}[V]
        # words = {1: "uint wd[1] = {r[mi % 4]};", 2: "uint wd[2] = {r[mi%4].x, r[mi%4].y};", 4: "uint wd[4] = {r[mi % 4].x, r[mi % 4].y, r[mi % 4].z, r[mi % 4].w};"}[V]
        words = {1: "uint wd[1] = {wtv[(j0 + mi) * nwv + w]};", 2: "uint wd[2] = {wtv[(j0 + mi) * nwv + w].x, wtv[(j0 + mi) * nwv + w].y};", 4: "uint wd[4] = {wtv[(j0 + mi) * nwv + w].x, wtv[(j0 + mi) * nwv + w].y, wtv[(j0 + mi) * nwv + w].z, wtv[(j0 + mi) * nwv + w].w};"}[V]

        if self.atomic:
            write = """for (uint k = 0; k < 8 * V; k++)
                atomic_fetch_add_explicit(&partial[8 * V * w + k], out[k], memory_order_relaxed);"""
        else:
            write = "for (uint k = 0; k < 8 * V; k++) partial[p * n_out + 8 * V * w + k] = out[k];"
        source = f"""
            const uint nwv = NW / V, n_out = N, gs = C, n_groups = G, gpp = GPP;  // gs, n_groups: chunk size / count
            
            uint w = thread_position_in_grid.x;
            
            
            bool valid = w < nwv;  // the grid is padded to whole SIMD groups; padded threads compute w = last and write nothing
            w = metal::min(w, nwv - 1);
            uint p = threadgroup_position_in_grid.y;  // partition (grid y = P * SP, threadgroup y = SP)
            uint lx = thread_position_in_threadgroup.x, sp = thread_position_in_threadgroup.y;  // sp: this thread's index (0..SP-1) among the SP threads that split a group's columns
            threadgroup float red[SP * LX * 8 * V];
            const device {vt}* wtv = (const device {vt}*)wt;
            
            float thr = t[0];
            // uint mask = (uint)(uint64_t)metal::simd_ballot(metal::abs(float(x[w])) > thr);

            float out[8 * V];
            for (uint k = 0; k < 8 * V; k++) out[k] = 0.0f;
            uint g_end = metal::min(p * gpp + gpp, n_groups);
            for (uint g = p * gpp; g < g_end; g++) {{
                float acc[8 * V];
                for (uint k = 0; k < 8 * V; k++) acc[k] = 0.0f;
                float xs = 0.0f;
                bool kept = false;
                uint sg = (g * gs) / GS;  // quantization group of this chunk
                for (uint j0 = g * gs + sp * (gs / SP); j0 < g * gs + (sp + 1) * (gs / SP); j0 += U) {{
                    // issue the loads of U columns first (memory-level parallelism), then do the arithmetic
                    {vt} r[U];
                    float xv[U];
                    // bool kp[U];
                    
                    // for (uint u = 0; u < U; u++) {{
                        // if (!(mask >> (j0+u) & 1)) continue;
                        // xv[u] = float(x[j0 + u]);
                        // kp[u] = metal::abs(xv[u]) >= thr;
                        // if (kp[u]) r[u] = {load};
                    // }}
                    // for (uint u = 0; u < U; u++) {{
                        // if (!kp[u]) continue;
                        // kept = true;
                        // xs += xv[u];
                        // {words}
                        // for (uint v = 0; v < V; v++)
                            // for (uint k = 0; k < 8; k++) acc[8 * v + k] += xv[u] * {deq};
                    // 
                    // }}

                    uint mask = 0;
                    for (uint i = 0; i < U; i++)
                        mask |= (uint)(metal::abs(float(x[j0 + i])) >= thr) << i;

                    while (mask != 0) {{
                        uint mi = ctz(mask);
                        mask &= mask - 1;
                        float xj = float(x[j0 + mi]);
                        kept = true;
                        xs += xj;
                        {words}
                        for (uint v = 0; v < V; v++)
                            for (uint k = 0; k < 8; k++) acc[8 * v + k] += xj * {deq};
                    }}

                }}
                if (kept) {{
                    for (uint k = 0; k < 8 * V; k++) {{
                        uint n = 8 * V * w + k;
                        out[k] += float(s[sg * n_out + n]) * ({unscale}) +float(b[sg * n_out + n]) * xs;
                    }}
                }}
            }}
            if (SP > 1) {{  // sum the SP chunk-threads of this output through threadgroup memory: one write (atomic) per output
                for (uint k = 0; k < 8 * V; k++) red[(sp * LX + lx) * 8 * V + k] = out[k];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sp != 0) return;
                for (uint k = 0; k < 8 * V; k++) {{
                    float a = 0.0f;
                    for (uint q = 0; q < SP; q++) a += red[(q * LX + lx) * 8 * V + k];
                    out[k] = a;
                }}
            }}
            if (valid) {{
                {write}
            }}
        """
        kern = metal_kernel(  # built once, not per call
            name=f"teal_colmajor_v{V}_{mode}{'_atomic' if self.atomic else ''}",
            input_names=["x", "wt", "s", "b", "t"], output_names=["partial"], source=source,
            atomic_outputs=self.atomic)
        self._kernels[(V, self.atomic)] = kern
        return kern

    def __call__(self, x, cm, t):
        # cm = ColMajor of the layer; t = threshold as a 1-element float32 mx.array. Returns x.dtype, shape x.shape[:-1] + (N,).
        N, K, GS = cm.N, cm.K, cm.GS
        NW = N // 8
        C = GS // max(s for s in (1, 2, 4, 8) if s <= self.split and GS % (s * self.unroll) == 0)  # chunk columns
        G = K // C  # chunks (== quantization groups when split == 1)
        V = max(v for v in (1, 2, 4) if v <= self.V and NW % v == 0)
        U = max(u for u in (1, 2, 4, 8, 16) if u <= self.unroll and C % u == 0)
        SP = max(q for q in (1, 2, 4, 8, 16) if q <= self.sp and C % (q * U) == 0)  # threads per quant-group
        LX = min(32, NW // V)
        p_target = max(1, self.target_threads // ((NW // V) * SP))
        GPP = -(-G // min(G, p_target))  # quantization groups per partition
        P = -(-G // GPP)
        kw = dict(inputs=[x, cm.wt, cm.st, cm.bt, t], output_dtypes=[mx.float32],
                  template=[("NW", NW), ("N", N), ("GS", GS), ("C", C), ("G", G), ("GPP", GPP), ("V", V),
                            ("U", U), ("SP", SP), ("LX", LX)],
                  grid=(-(-(NW // V) // LX) * LX, P * SP, 1), threadgroup=(LX, SP, 1))
        if self.atomic:
            y = self._kernel(V)(output_shapes=[(N,)], init_value=0, **kw)[0]
        else:
            y = self._kernel(V)(output_shapes=[(P, N)], **kw)[0].sum(axis=0)  # float32 sum over partitions
        return y.reshape(*x.shape[:-1], N).astype(x.dtype)  # back to the input dtype


TEAL_KERNEL = TealKernel()


CALL_HOOKS = []  # hook(x, cm, t) runs on every sparse kernel call (mbu.Meter uses it to count bytes)
FUSE = True  # q/k/v and gate/up each in ONE kernel call (FusedProj); False = one call per projection


def sparse_matmul(x, cm, gate):
    """One TEAL kernel call: ColMajor `cm` times x with |x| < gate.t zeroed."""
    for h in CALL_HOOKS:
        h(x, cm, gate.t)
    return TEAL_KERNEL(x, cm, gate.t_array())


class FusedProj:
    """Projections that share one input x and one gate (q,k,v / gate,up), run as ONE kernel call (fewer launches, one
    mask decision). NOT an nn.Module (it holds the Gated modules by reference; as a child it would duplicate their
    parameter keys). Call it with x: returns a tuple, one output per projection. Builds the concatenated ColMajor on
    the first decode call; that copy replaces the per-layer ones (the Gated modules never build theirs)."""

    def __init__(self, gated):
        self.gated = list(gated)
        self.gate = self.gated[0].gate
        self.cm = None

    def __call__(self, x):
        g = self.gate
        if not FUSE or x.shape[1] != 1 or not g.kernel or g.t is None:  # prefill / masking / dense: as separate layers
            return tuple(p(x) for p in self.gated)
        if self.cm is None:
            self.cm = ColMajor.from_layers([p.layer for p in self.gated])
        y = sparse_matmul(x, self.cm, g)
        return tuple(mx.split(y, list(np.cumsum(self.cm.sizes)[:-1]), axis=-1))


class Gate:
    def __init__(self, name, t=None, kernel=False):
        self.name = name
        self.t = t  # None = off (identical to dense); set from teal_thresholds.json by qwen3_teal.py
        self.collect = False
        self.track = False
        self.kernel = kernel  # True: Gated uses the sparse Metal kernel instead of masking
        self._t_arr = None  # (t, mx.array([t])): the kernel's threshold input, rebuilt only when t changes
        self.samples, self.n_samples = [], 0
        self.zeros = self.total = 0
        self._last_in = self._last_out = None  # q/k/v (and gate/up) get the same x: compute once

    def t_array(self):
        """mx.array([t]) for the kernel, cached (a fresh mx.array per call costs ~0.01 ms of host time)."""
        if self._t_arr is None or self._t_arr[0] != self.t:
            self._t_arr = (self.t, mx.array([self.t], dtype=mx.float32))
        return self._t_arr[1]

    def __call__(self, x):
        if x.shape[1] != 1:  # prefill stays dense
            return x
        if x is self._last_in:
            return self._last_out
        if self.collect and self.n_samples < SAMPLES_PER_GATE:
            idx = mx.array(np.random.randint(0, x.shape[-1], DIMS_PER_CALL))
            v = np.array(mx.abs(x.reshape(-1)[idx]).astype(mx.float32))
            self.samples.append(v)
            self.n_samples += v.size
        out = x
        if self.t is not None:
            keep = mx.abs(x) >= self.t
            out = mx.where(keep, x, mx.zeros_like(x))
            if self.track:
                self.zeros += int((~keep).sum().item())
                self.total += keep.size
        self._last_in, self._last_out = x, out
        return out


class Gated(nn.Module):
    """A projection whose input first passes through a (possibly shared) Gate. With the gate's kernel mode on
    (Teal.set_kernel), decode tokens go through the sparse TealKernel instead (it does its own skipping)."""

    def __init__(self, layer, gate):
        super().__init__()
        self.layer = layer
        self.gate = gate
        self._cm = None  # ColMajor copy of the layer, built on the first decode call (plain attribute: not a parameter)

    def __call__(self, x):
        g = self.gate
        if x.shape[1] != 1:  # prefill (whole prompt at once): the kernel is decode-only, so run the dense layer
            return self.layer(x)
        if not g.kernel:  # masking path (calibration, quality tests): gate zeroes x, then the normal quantized matmul
            return self.layer(g(x))
        if g.t is None:  # TEAL off: dense
            return self.layer(x)
        if self._cm is None:
            self._cm = ColMajor(self.layer)
        return sparse_matmul(x, self._cm, g)

class Teal:
    def __init__(self, gates):
        self.gates = gates  # name -> Gate

    def set_collect(self, on):
        for g in self.gates.values():
            g.collect = on
            if on:
                g.samples, g.n_samples = [], 0

    def set_kernel(self, on):
        for g in self.gates.values():
            g.kernel = on

    def set_track(self, on):
        for g in self.gates.values():
            g.track = on
            g.zeros = g.total = 0

    def off(self):
        for g in self.gates.values():
            g.t = None

    def apply(self, thresholds):
        """thresholds: {gate name: t}. A missing gate is an error (partial sparsity would be silent)."""
        for name, g in self.gates.items():
            g.t = float(thresholds[name])

    def quantiles(self, sparsities):
        """{s: {gate name: t}} from the collected |x| samples."""
        out = {}
        for s in sparsities:
            out[f"{s:.2f}"] = {n: float(np.quantile(np.concatenate(g.samples), s)) for n, g in self.gates.items()}
        return out

    def achieved(self):
        """Fraction of zeroed values per gate over decode tokens seen while tracking (needs set_track(True))."""
        return {n: (g.zeros / g.total if g.total else None) for n, g in self.gates.items()}

    def save(self, path, model_name, sparsities):
        n = min(g.n_samples for g in self.gates.values())
        with open(path, "w") as f:
            json.dump({"model": model_name, "min_samples_per_gate": n, "dims_per_call": DIMS_PER_CALL,
                       "sparsities": self.quantiles(sparsities)}, f, indent=1)

    def apply_file(self, path, s):
        """s == 0 sets t = 0 (identity: nothing falls below 0) so the wrapper path is exercised."""
        if s == 0:
            return self.apply({n: 0.0 for n in self.gates})
        with open(path) as f:
            table = json.load(f)["sparsities"]
        key = f"{s:.2f}"
        if key not in table:
            raise ValueError(f"{path} has no thresholds for sparsity {key}: has {sorted(table)}")
        self.apply(table[key])


def attach(model):
    """Wrap the projection inputs of every dense block of `model` (a qwen3.Model). Returns a Teal controller."""
    gates = {}
    for i, layer in enumerate(model.layers):
        a, m = layer.self_attn, layer.mlp
        if not hasattr(m, "gate_proj"):
            raise ValueError("TEAL supports dense Qwen3 blocks only (this model has a MoE feed-forward)")
        g = {k: Gate(f"L{i}.{k}") for k in ("qkv", "o", "mlp", "down")}
        gates.update({x.name: x for x in g.values()})
        a.q_proj, a.k_proj, a.v_proj = (Gated(p, g["qkv"]) for p in (a.q_proj, a.k_proj, a.v_proj))
        a.o_proj = Gated(a.o_proj, g["o"])
        m.gate_proj, m.up_proj = Gated(m.gate_proj, g["mlp"]), Gated(m.up_proj, g["mlp"])
        m.down_proj = Gated(m.down_proj, g["down"])
    return Teal(gates)


