import mlx.core as mx
import mlx.nn as nn
# from mlx_lm import load
import json
import os
from typing import Any, Optional
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.activations import swiglu
from mlx_lm.models.rope_utils import initialize_rope
from types import SimpleNamespace
from teal import FusedProj, Gate, Gated

# Model config of the model being built. Every layer class below reads it when it is constructed, so
# call configure(model_dir) once (engine.py does) before creating Model(). Shared by all Qwen3 sizes.
cfg = None

# TEAL: which row of teal_thresholds.json (models/<model>/, one level above the weights dir) gates use.
TEAL_SPARSITY = 0.40  # None = TEAL off: no thresholds loaded, every Gate has t=None (dense path, no ColMajor copy)
_teal_table = {}  # gate name -> t, filled by configure()


def teal_t(name):
    """Threshold t of gate `name` (e.g. 'L0.qkv') at TEAL_SPARSITY, or None if no thresholds file."""
    return _teal_table.get(name)


def configure(model_dir):
    """Load <model_dir>/config.json into the module-level cfg and return it. Also loads the TEAL thresholds."""
    global cfg, _teal_table
    with open(f"{model_dir}/config.json") as f:
        cfg = SimpleNamespace(**json.load(f))
    path = os.path.join(os.path.dirname(os.path.abspath(model_dir)), "teal_thresholds.json")
    _teal_table = {}
    if TEAL_SPARSITY is not None and os.path.exists(path):
        with open(path) as f:
            _teal_table = json.load(f)["sparsities"][f"{TEAL_SPARSITY:.2f}"]
    return cfg


class Attention(nn.Module):
    def __init__(self, i=0):
        super().__init__()
        qkv_gate, o_gate = Gate(f"L{i}.qkv", teal_t(f"L{i}.qkv"), kernel=True), Gate(f"L{i}.o", teal_t(f"L{i}.o"), kernel=True)
        dim = cfg.hidden_size

        # num splits in q vector
        # each split = a head
        self.n_heads = n_heads = cfg.num_attention_heads

        # kv heads => num splits/heads in k,v vectors
        assert cfg.num_key_value_heads is not None
        self.n_kv_heads = n_kv_heads = cfg.num_key_value_heads

        # head_dim => size of a head vector slice (ex. 128)
        head_dim = cfg.head_dim
        # scale => stops k,v scores from growing too large 
        self.scale = head_dim**-0.5



        # proj => projects a vector (changes it into a new vector)
        # norm => normalizes a vector (keeps it within a scale / range)

        # query
        self.q_proj = Gated(nn.QuantizedLinear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=cfg.attention_bias, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits']), qkv_gate)

        # key
        self.k_proj = Gated(nn.QuantizedLinear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=cfg.attention_bias, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits']), qkv_gate)
        # value 
        self.v_proj = Gated(nn.QuantizedLinear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=cfg.attention_bias, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits']), qkv_gate)

        # output
        self.o_proj = Gated(nn.QuantizedLinear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=cfg.attention_bias, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits']), o_gate)
        self._qkv = FusedProj([self.q_proj, self.k_proj, self.v_proj])  # plain object: q/k/v in one TEAL kernel call
        # query
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        # key
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)

        self.rope = initialize_rope(
            head_dim,
            base=cfg.rope_theta,
            traditional=False,
            scaling_config=cfg.rope_scaling,
            max_position_embeddings=cfg.max_position_embeddings,
        )
    
    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        
        B, L, D = x.shape

        queries, keys, values = self._qkv(x)
        
        queries = self.q_norm(queries.reshape(B, L, self.n_heads, -1)).transpose(
            0,2,1,3
        )

        keys = self.k_norm(keys.reshape(B, L, self.n_kv_heads, -1)).transpose(
            0,2,1,3
        )
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0,2,1,3)

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys,values = cache.update_and_fetch(keys,values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)
        
        output = scaled_dot_product_attention(
            queries,keys,values,cache = cache,scale=self.scale, mask=mask
        )
        output = output.transpose(0,2,1,3).reshape(B, L, -1)
        return self.o_proj(output)



class MLP(nn.Module):
    def __init__(self, i=0):
        super().__init__()
        mlp_gate, down_gate = Gate(f"L{i}.mlp", teal_t(f"L{i}.mlp"), kernel=True), Gate(f"L{i}.down", teal_t(f"L{i}.down"), kernel=True)
        
        # Linear layer + SiLU; decides how much of each num to pass
        self.gate_proj = Gated(nn.QuantizedLinear(cfg.hidden_size, cfg.intermediate_size, bias=False, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits']), mlp_gate)
        # print('gate proj layer weight size', self.gate_proj.layer.weight.shape)

        # Lin layer; up projecting for larger feature space
        self.up_proj = Gated(nn.QuantizedLinear(cfg.hidden_size, cfg.intermediate_size, bias=False, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits']), mlp_gate)
        # print('up proj weight size', self.gate_proj.layer.weight.shape)

        # Lin Layer; back to og feature space
        self.down_proj = Gated(nn.QuantizedLinear(cfg.intermediate_size, cfg.hidden_size, bias=False, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits']), down_gate)
        # print('down proj weight size', self.down_proj.layer.weight.shape)
        self._gate_up = FusedProj([self.gate_proj, self.up_proj])  # plain object: one TEAL kernel call for both

    def __call__(self,x) -> mx.array:
        gate, up = self._gate_up(x)
        return self.down_proj(swiglu(gate, up))


class TransformerBlock(nn.Module):
    def __init__(self, i=0, mlp=None):
        super().__init__()

        self.self_attn = Attention(i)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        # a different feed-forward (the MoE block of Qwen3-30B-A3B) can be passed in
        self.mlp = mlp if mlp is not None else MLP(i)

        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.hidden_size = cfg.hidden_size

        self.num_attention_heads = cfg.num_attention_heads

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        out = h + r
        return out




class Qwen(nn.Module):
    def __init__(self, make_block=None):
        super().__init__()

        self.vocab_size = cfg.vocab_size
        self.num_hidden_layers = cfg.num_hidden_layers

        self.embed_tokens = nn.QuantizedEmbedding(cfg.vocab_size, cfg.hidden_size, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits'])

        make_block = make_block or (lambda i: TransformerBlock(i))
        self.layers = [
            make_block(i) for i in range(cfg.num_hidden_layers)
        ]
        
        # make_block = make_block or (lambda i: Gated())
        # self.layer = [
        #     make_block(i) for i in range(cfg.num_hidden_layers)
        # ]

        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None
    ):
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)
        
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h,cache[0])

        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)

        return self.norm(h)


class Model(nn.Module):

    def __init__(self, make_block=None):
        super().__init__()

        self.model = Qwen(make_block)
        # Own copy of the config: the module-level cfg is replaced when another model (e.g. a draft) is loaded.
        self.cfg = cfg

        # Tied embeddings (Qwen3 0.6B / 1.7B / 4B): the output projection reuses embed_tokens, no lm_head.
        if not cfg.tie_word_embeddings:
            self.lm_head = nn.QuantizedLinear(cfg.hidden_size, cfg.vocab_size, bias=False, group_size=cfg.quantization['group_size'], bits=cfg.quantization['bits'])

    def __call__(
        self,
        inputs: mx.array,
        cache = None,
        input_embeddings: Optional[mx.array] = None
    ):
        out = self.model(inputs, cache, input_embeddings)
        if self.cfg.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return out

    def sanitize(self, weights):
        if self.cfg.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        projs = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        for w in list(weights.keys()):
            parts = w.split('.')
            if parts[-2] in projs:  # e.g. model.layers.0.self_attn.q_proj.weight
                parts.insert(-1, 'layer')
                weights['.'.join(parts)] = weights.pop(w)
        return weights

    # def shard(self, group: Optional[mx.distributed.Group] = None):
    #     group = group or mx.distributed.init()
    #     N = group.size()
    #     for layer in self.model.layers:

    @property
    def layers(self):
        return self.model.layers
