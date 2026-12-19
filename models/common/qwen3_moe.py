"""Qwen3 mixture-of-experts (Qwen3-30B-A3B): reuses the dense model in qwen3.py (attention, norms, embeddings,
KV cache) and only swaps the feed-forward of each layer for a sparse block: a router picks the top-k experts per
token, so only ~3B of the 30B parameters are read per token."""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import SwitchGLU

import qwen3
from qwen3 import TransformerBlock


def _bits_of(packed_weight, in_features, default):
    """Bits per weight of a quantized matrix, from its packed shape (32 / bits values per uint32)."""
    if packed_weight is None:
        return default
    return packed_weight.shape[-1] * 32 // in_features


class SparseMoeBlock(nn.Module):
    def __init__(self, gate_bits):
        super().__init__()
        cfg = qwen3.cfg
        q = cfg.quantization
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        # router: one score per expert
        self.gate = nn.QuantizedLinear(cfg.hidden_size, cfg.num_experts, bias=False,
                                       group_size=q["group_size"], bits=gate_bits)
        # all experts' gate/up/down weights stacked (E, out, in); quantized like the rest of the model
        self.switch_mlp = SwitchGLU(cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts)
        nn.quantize(self.switch_mlp, group_size=q["group_size"], bits=q["bits"])

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)


def make_moe_block(weights):
    """Layer factory for qwen3.Model(make_block=...): sparse feed-forward in layers the config lists as MoE
    (all of them for 30B-A3B: decoder_sparse_step 1, mlp_only_layers empty), dense MLP otherwise."""
    cfg = qwen3.cfg
    gate_w = weights.get("model.layers.0.mlp.gate.weight")
    gate_bits = _bits_of(gate_w, cfg.hidden_size, cfg.quantization["bits"])
    mlp_only = set(getattr(cfg, "mlp_only_layers", []) or [])
    step = getattr(cfg, "decoder_sparse_step", 1)

    def make(i):
        if i in mlp_only or cfg.num_experts <= 0 or (i + 1) % step != 0:
            return TransformerBlock()
        return TransformerBlock(mlp=SparseMoeBlock(gate_bits))

    return make
