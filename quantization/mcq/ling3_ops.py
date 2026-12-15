"""Ling-3.2-flash block arithmetic for the MCQ calibration forward, in IEEE FP32.

No vendor module backs this family: the upstream modeling file is remote code, read as text and
never imported or run. The operators here follow the layer-major reference of L1 (#497,
``python/reference/families/ling3``) formula for formula, on the ``[T, features]`` rows of one
prompt from a zero state. FP8 weights arrive dequantized to FP32 (``source.dequantized``), BF16
and FP32 tensors widened; activations stay FP32 throughout.

Every open numerical question of that reference which this text-only forward reaches is a switch
of ``Numerics``, with the reference's name, choices and default. They are provisional until L1b
(#514) freezes them against the pinned upstream backend; a change of any of them changes the
numeric identity (``Adapter.pins``). Three reference switches are absent because nothing here
executes them: ``mrope_layout`` (text carries T = H = W, so every layout is plain 1-D RoPE),
``mtp_main_hidden`` and ``mtp_concat`` (the MTP layer is kept native and is not calibrated).

Layouts: hidden states ``[T, hidden]``; KDA tensors ``[T, heads, head_dim]``; MLA tensors
``[T, heads, *]``; weights are keyed by their name inside ``model.layers.N.``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import kda
from .grouped import group_eligibility

FP8_BLOCK = 128
GROUP_TOP = 2           # the router scores a group by the sum of its two best experts
ATTENTION_ROWS = 256    # query rows per causal softmax tile

# name -> (default, choices or None for a positive float, what it selects). Names, choices and
# defaults are those of the L1 reference's ``sources.NUMERICS_DOC``, frozen by L1b (#514) against the
# pinned upstream backend.
NUMERICS_DOC = {
    "swiglu_limit": ("vllm", ("vllm", "none"),
                     "D2: silu(gate).clamp(max=limit) * up.clamp(-limit, limit) on the layers whose "
                     "config limit is set (vLLM, SGLang); 'none' ignores the lists (HF remote code)"),
    "kda_gate": ("lower_bound", ("lower_bound", "softplus"),
                 "L1b-2: lower_bound * sigmoid(exp(A_log) * (f + dt_bias)); 'softplus' is FLA's unbounded gate"),
    "kda_beta": ("f32", ("f32", "bf16"), "L1b-1: beta = sigmoid(b_proj(x)) kept FP32; 'bf16' rounds it"),
    "kda_conv_round": ("bf16", ("f32", "bf16"),
                       "L1b-3: the short convolution output before the in-kernel L2 norm; 'bf16' rounds it"),
    "kda_l2_eps": (1e-6, None, "L1b-3: epsilon of the in-kernel query/key L2 norm"),
    "kda_qk_round": ("bf16", ("f32", "bf16"),
                     "L1b-3: the normalized query and key fed to the recurrence; 'bf16' rounds them"),
    "kda_onorm_eps": ("config", None, "L1b-4: epsilon of the gated output RMSNorm; 'config' is rms_norm_eps"),
    "kda_onorm_gate": ("sigmoid", ("sigmoid", "silu"), "L1b-4: activation of the output gate g_proj(x)"),
    "mla_norm_round": ("f32", ("f32", "bf16"),
                       "L1b-6: 'bf16' rounds the normalized q_a/kv_a latents before the norm weight"),
    "rope_pairing": ("interleaved", ("interleaved", "half"),
                     "L1b-7d: rotary pairs (2k, 2k+1); 'half' pairs (k, k + dim/2)"),
    "rope_phase_round": ("bf16", ("f32", "bf16"), "L1b-7e: 'bf16' rounds the cos/sin table"),
    "mla_softmax_scale": ("qk_head_dim", None, "L1b-8: (nope + rope)^-0.5, or an explicit float"),
    "mla_gate_input": ("normed", ("normed", "residual"),
                       "L1b-9: the head gate reads the attention input after input_layernorm; 'residual' "
                       "reads the hidden state before it"),
    "mla_gate_round": ("bf16", ("f32", "bf16"), "L1b-9: 'bf16' rounds the head gate"),
}


@dataclass(frozen=True)
class Numerics:
    """One explicit choice per numerical question; ``Numerics()`` is the default frozen by L1b (#514)."""
    swiglu_limit: str = NUMERICS_DOC["swiglu_limit"][0]
    kda_gate: str = NUMERICS_DOC["kda_gate"][0]
    kda_beta: str = NUMERICS_DOC["kda_beta"][0]
    kda_conv_round: str = NUMERICS_DOC["kda_conv_round"][0]
    kda_l2_eps: float = NUMERICS_DOC["kda_l2_eps"][0]
    kda_qk_round: str = NUMERICS_DOC["kda_qk_round"][0]
    kda_onorm_eps: str | float = NUMERICS_DOC["kda_onorm_eps"][0]
    kda_onorm_gate: str = NUMERICS_DOC["kda_onorm_gate"][0]
    mla_norm_round: str = NUMERICS_DOC["mla_norm_round"][0]
    rope_pairing: str = NUMERICS_DOC["rope_pairing"][0]
    rope_phase_round: str = NUMERICS_DOC["rope_phase_round"][0]
    mla_softmax_scale: str | float = NUMERICS_DOC["mla_softmax_scale"][0]
    mla_gate_input: str = NUMERICS_DOC["mla_gate_input"][0]
    mla_gate_round: str = NUMERICS_DOC["mla_gate_round"][0]

    def __post_init__(self):
        for name, (default, choices, _) in NUMERICS_DOC.items():
            value = getattr(self, name)
            if choices is not None:
                if value not in choices:
                    raise ValueError(f"numerics {name}={value!r}; expected one of {choices}")
            elif value != default and (isinstance(value, bool) or not isinstance(value, (int, float))
                                       or not value > 0):
                raise ValueError(f"numerics {name}={value!r}; expected {default!r} or a positive float")

    def as_dict(self):
        return {name: getattr(self, name) for name in NUMERICS_DOC}


class Geometry:
    """The reviewed ``config.json`` contract; ``text_config`` fields read as attributes."""

    def __init__(self, document):
        text, vision = dict(document.get("text_config") or {}), dict(document.get("vision_config") or {})
        for key, value in (("hidden_act", "silu"), ("use_qkv_bias", False), ("use_bias", False),
                           ("num_shared_experts", 1), ("rope_interleave", True), ("rope_scaling", None)):
            text.setdefault(key, value)
        mrope = list(text.get("mrope_section") or [])
        try:
            layers = int(text["num_hidden_layers"])
            supported = not (
                document.get("model_type") != "bailing_moe_v3_vl" or text.get("model_type") != "bailing_hybrid"
                or document.get("tie_word_embeddings") or text.get("tie_word_embeddings")
                or text.get("quantization_config")
                or text["hidden_act"] != "silu" or text["use_qkv_bias"] or text["use_bias"]
                or not text["rope_interleave"] or text["rope_scaling"] is not None
                or not text.get("no_kda_lora") or text.get("use_kda_lora") or not text.get("kda_safe_gate")
                or text.get("gated_attention_proj_granularity_type") != "head_wise"
                or text.get("score_function") != "sigmoid" or text.get("router_dtype") != "fp32"
                or not text.get("moe_router_enable_expert_bias") or not text.get("norm_topk_prob")
                or text.get("num_kv_heads_for_linear_attn", 0) != 0 or text.get("group_norm_size", 1) != 1
                or text.get("use_nGPT") or text.get("value_norm") or text.get("up_proj_norm")
                or text.get("scale_router_input") or text.get("use_mla_nope")
                or text["num_experts"] % text["n_group"] or text["topk_group"] > text["n_group"]
                or text["num_experts"] // text["n_group"] < GROUP_TOP
                or len(mrope) != 3 or mrope[1] != mrope[2] or 2 * sum(mrope) != text["qk_rope_head_dim"]
                or len(text.get("expert_swiglu_limit_list", [])) != layers
                or len(text.get("share_expert_swiglu_limit_list", [])) != layers
                or text["num_key_value_heads"] != text["num_attention_heads"]
                or not 0 < text["first_k_dense_replace"] < layers or text["layer_group_size"] < 1
                or not -5.0 <= float(text["kda_lower_bound"]) < 0.0)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"unreviewed Ling-3.2-flash config: {error!r}") from error
        if not supported:
            raise ValueError("unreviewed Ling-3.2-flash config")
        quant = document.get("quantization_config") or {}
        if (quant.get("quant_method") != "fp8" or quant.get("fmt") != "e4m3"
                or quant.get("weight_block_size") != [FP8_BLOCK, FP8_BLOCK]
                or quant.get("activation_scheme", "dynamic") != "dynamic"
                or not isinstance(quant.get("modules_to_not_convert"), list)):
            raise ValueError("unreviewed Ling-3.2-flash quantization config")
        if (vision.get("model_type") != "qwen3_moe_vit" or not vision.get("disable_merger_proj")
                or vision.get("deepstack_visual_indexes") or vision.get("hidden_act") != "gelu_pytorch_tanh"):
            raise ValueError("unreviewed Ling-3.2-flash vision config")
        self.text, self.vision, self.native_bf16 = text, vision, tuple(quant["modules_to_not_convert"])

    def __getattr__(self, name):
        try:
            return self.__dict__["text"][name]
        except KeyError as error:
            raise AttributeError(name) from error

    @property
    def qk_head_dim(self):
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def is_mla(self, index):
        """The decoder's layer rule; the MTP layer (``index == num_hidden_layers``) is gated MLA too."""
        group = self.layer_group_size
        return (index >= self.num_hidden_layers or (index + 1) % group == 0
                or index >= self.num_hidden_layers // group * group)

    def is_moe(self, index):
        return index >= self.first_k_dense_replace

    def swiglu_limits(self, index, mode):
        """(routed, shared) limits of one layer; 0, None or a layer outside the lists is no clamp."""
        if mode == "none":
            return None, None

        def pick(values):
            value = values[index] if 0 <= index < len(values) else None
            return float(value) if value else None
        return pick(self.expert_swiglu_limit_list), pick(self.share_expert_swiglu_limit_list)

    def fp8_module(self, module):
        """Every Linear is FP8 except ``modules_to_not_convert``; the release also keeps the MTP
        router and the MTP ``eh_proj`` in BF16, which the list does not name."""
        if module.endswith((".eh_proj", ".mlp.gate")):
            return False
        return not any(module == entry or module.startswith(entry + ".") for entry in self.native_bf16)


def linear(x, weight):
    return x @ weight.T


def lower_bound_decay(raw, dt_bias, a_log, lower_bound):
    """The log decay per key channel of the lower-bound KDA gate, in ``[lower_bound, 0)``:
    ``lower_bound * sigmoid(exp(A_log[h]) * (raw + dt_bias))``. ``raw`` is the full-rank gate
    projection ``[..., heads, dim]`` (no decay LoRA), ``dt_bias`` ``[heads, dim]``, ``a_log`` ``[heads]``."""
    return float(lower_bound) * torch.sigmoid(a_log.float().exp()[:, None] * (raw.float() + dt_bias.float()))


def softplus_decay(raw, dt_bias, a_log):
    """FLA's unbounded gate, ``-exp(A_log[h]) * softplus(raw + dt_bias)``, in the same layout."""
    return -a_log.float().exp()[:, None] * F.softplus(raw.float() + dt_bias.float())


def l2_normalize(x, eps=1e-6):
    """FLA's in-kernel query/key norm: ``x * rsqrt(sum(x^2) + eps)`` over the last axis."""
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + float(eps))


def short_conv(x, weight):
    """SiLU of a causal depthwise convolution over ``x [T, C]`` from a zero history; ``weight`` is
    ``[C, 1, K]`` and its last tap multiplies the current token. Taps are added oldest first."""
    channels, _, taps = weight.shape
    padded = torch.cat((x.new_zeros(taps - 1, channels), x))
    kernel = weight.reshape(channels, taps).to(x.dtype)
    y = padded[:len(x)] * kernel[:, 0]
    for tap in range(1, taps):
        y = y + padded[tap:tap + len(x)] * kernel[:, tap]
    return F.silu(y)


def rms_norm(x, weight, eps):
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * weight


def _round(x, choice):
    """One explicit rounding point: the value as a BF16 model would hold it."""
    return x.to(torch.bfloat16).float() if choice == "bf16" else x


def swiglu(gate, up, limit):
    if limit is None:
        return F.silu(gate) * up
    return F.silu(gate).clamp(max=limit) * up.clamp(-limit, limit)


def mlp(x, w, prefix, limit=None):
    hidden = swiglu(linear(x, w[prefix + "gate_proj.weight"]), linear(x, w[prefix + "up_proj.weight"]), limit)
    return linear(hidden, w[prefix + "down_proj.weight"])


def kda_attention(x, w, c, numerics):
    """One KDA block from a zero state: projections, short convolutions, the gated delta rule in
    64-token chunks (the shared ``kda.chunk_kda``, unchanged), the gated output RMSNorm and ``o_proj``."""
    p, tokens, heads, dim = "attention.", len(x), c.num_attention_heads, c.head_dim
    q, k, v = (_round(short_conv(linear(x, w[f"{p}{name}_proj.weight"]), w[f"{p}{name}_conv1d.weight"]),
                      numerics.kda_conv_round).reshape(tokens, heads, dim) for name in "qkv")
    raw = linear(x, w[p + "f_proj.weight"]).reshape(tokens, heads, dim)
    dt_bias = w[p + "dt_bias"].reshape(heads, dim)
    g = (lower_bound_decay(raw, dt_bias, w[p + "A_log"], c.kda_lower_bound)
         if numerics.kda_gate == "lower_bound" else softplus_decay(raw, dt_bias, w[p + "A_log"]))
    beta = _round(linear(x, w[p + "b_proj.weight"]).sigmoid(), numerics.kda_beta)
    q, k = (_round(l2_normalize(t, numerics.kda_l2_eps), numerics.kda_qk_round) for t in (q, k))
    # The chunk kernel scales the query by head_dim^-0.5 itself; the norm above replaces its own.
    o, _ = kda.chunk_kda(q[None], k[None], v[None], g[None], beta[None], use_qk_l2norm_in_kernel=False)
    eps = c.rms_norm_eps if numerics.kda_onorm_eps == "config" else numerics.kda_onorm_eps
    gate = linear(x, w[p + "g_proj.weight"]).reshape(tokens, heads, dim)
    gate = gate.sigmoid() if numerics.kda_onorm_gate == "sigmoid" else F.silu(gate)
    o = rms_norm(o[0], w[p + "o_norm.weight"], eps) * gate
    return linear(o.reshape(tokens, heads * dim), w[p + "o_proj.weight"])


def rope_phase(tokens, c, numerics, device):
    """cos/sin ``[T, 1, rope]`` of text positions 0..T-1 (every M-RoPE axis carries the position)."""
    dim = c.qk_rope_head_dim
    inverse = 1.0 / (float(c.rope_theta) ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    freq = torch.arange(tokens, device=device).float()[:, None] * inverse.to(device)
    if numerics.rope_pairing == "half":
        return tuple(_round(f(freq), numerics.rope_phase_round).repeat(1, 2).unsqueeze(1)
                     for f in (torch.cos, torch.sin))
    return tuple(_round(f(freq), numerics.rope_phase_round).repeat_interleave(2, dim=-1).unsqueeze(1)
                 for f in (torch.cos, torch.sin))


def rotate(x, cos, sin, pairing):
    if pairing == "half":
        half = x.shape[-1] // 2
        turned = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    else:
        turned = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
    return x * cos + turned * sin


def _latent_norm(x, weight, eps, numerics):
    if numerics.mla_norm_round == "bf16":
        return weight * _round(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps), "bf16")
    return rms_norm(x, weight, eps)


def causal_attention(q, k, v, scale):
    """Causal softmax attention ``[T, H, D] -> [T, H, V]``, ``ATTENTION_ROWS`` query rows at a time."""
    tokens, out = len(q), []
    keys, values = k.transpose(0, 1), v.transpose(0, 1)                       # [H, T, D]
    columns = torch.arange(tokens, device=q.device)
    for start in range(0, tokens, ATTENTION_ROWS):
        rows = q[start:start + ATTENTION_ROWS].transpose(0, 1)                 # [H, R, D]
        scores = (rows @ keys.transpose(1, 2)) * scale
        future = columns[None, :] > torch.arange(start, start + rows.shape[1], device=q.device)[:, None]
        out.append((scores.masked_fill(future, float("-inf")).softmax(-1) @ values).transpose(0, 1))
    return torch.cat(out)


def mla_attention(x, w, c, numerics, residual):
    """One gated MLA block: low-rank q and kv, rotary on the rope dims, causal softmax, the
    head-wise sigmoid gate, then ``dense``."""
    p, tokens, heads, eps = "attention.", len(x), c.num_attention_heads, c.rms_norm_eps
    cos, sin = rope_phase(tokens, c, numerics, x.device)
    pairing = numerics.rope_pairing
    q = linear(_latent_norm(linear(x, w[p + "q_a_proj.weight"]), w[p + "q_a_layernorm.weight"], eps, numerics),
               w[p + "q_b_proj.weight"]).reshape(tokens, heads, c.qk_head_dim)
    q_nope, q_rope = q.split([c.qk_nope_head_dim, c.qk_rope_head_dim], dim=-1)
    q = torch.cat((q_nope, rotate(q_rope, cos, sin, pairing)), dim=-1)
    latent, k_rope = linear(x, w[p + "kv_a_proj_with_mqa.weight"]).split([c.kv_lora_rank, c.qk_rope_head_dim], -1)
    kv = linear(_latent_norm(latent, w[p + "kv_a_layernorm.weight"], eps, numerics), w[p + "kv_b_proj.weight"])
    k_nope, v = kv.reshape(tokens, heads, c.qk_nope_head_dim + c.v_head_dim).split(
        [c.qk_nope_head_dim, c.v_head_dim], dim=-1)
    k = torch.cat((k_nope, rotate(k_rope[:, None], cos, sin, pairing).expand(-1, heads, -1)), dim=-1)
    gate_input = residual if numerics.mla_gate_input == "residual" else x
    gate = _round(linear(gate_input, w[p + "g_proj.weight"]).sigmoid(), numerics.mla_gate_round)
    scale = c.qk_head_dim ** -0.5 if numerics.mla_softmax_scale == "qk_head_dim" else float(
        numerics.mla_softmax_scale)
    out = causal_attention(q, k, v, scale) * gate[:, :, None]
    return linear(out.reshape(tokens, heads * c.v_head_dim), w[p + "dense.weight"])


def attend(hidden, w, c, index, numerics):
    """The residual stream after the attention half of layer ``index``."""
    x = rms_norm(hidden, w["input_layernorm.weight"], c.rms_norm_eps)
    if c.is_mla(index):
        return hidden + mla_attention(x, w, c, numerics, hidden)
    return hidden + kda_attention(x, w, c, numerics)


def mlp_input(residual, w, c):
    return rms_norm(residual, w["post_attention_layernorm.weight"], c.rms_norm_eps)


def route(x, w, c):
    """Group-limited sigmoid routing: (scores, ranking scores, ids ``[T, k]``, coefficients ``[T, k]``).

    Selection ranks ``scores + expert_bias`` inside the token's eligible groups; the coefficients
    are the uncorrected scores over their sum, times ``routed_scaling_factor``."""
    scores = linear(x, w["mlp.gate.weight"]).sigmoid()
    choice = scores + w["mlp.gate.expert_bias"]
    eligible = group_eligibility(choice, groups=c.n_group, topk_group=c.topk_group, group_top=GROUP_TOP)
    ids = choice.masked_fill(~eligible, -torch.inf).topk(c.num_experts_per_tok, dim=-1, sorted=False).indices
    picked = scores.gather(1, ids)
    return scores, choice, ids, picked / (picked.sum(dim=-1, keepdim=True) + 1e-20) * c.routed_scaling_factor


def routed_experts(x, ids, gamma, experts, c, limit):
    """The routed sum as the reference forms it: experts ascending, a token's rows in order."""
    routed = torch.zeros_like(x)
    flat = ids.flatten()
    order = torch.argsort(flat, stable=True)
    start = 0
    for expert, count in enumerate(torch.bincount(flat, minlength=c.num_experts).tolist()):
        if not count:
            continue
        slots = order[start:start + count]
        tokens = slots // ids.shape[1]
        gate, up, down = experts(expert)
        rows = x[tokens]
        output = linear(swiglu(linear(rows, gate), linear(rows, up), limit), down)
        routed[tokens] = routed[tokens] + output * gamma.flatten()[slots, None]
        start += count
    return routed


def block_forward(hidden, w, c, index, numerics, experts=None):
    """One whole pre-norm decoder layer ``[T, hidden] -> [T, hidden]``: the layer probe's reference.
    ``experts(e)`` gives a routed expert's FP32 (gate, up, down)."""
    residual = attend(hidden, w, c, index, numerics)
    x = mlp_input(residual, w, c)
    if not c.is_moe(index):
        return residual + mlp(x, w, "mlp.")
    routed_limit, shared_limit = c.swiglu_limits(index, numerics.swiglu_limit)
    _, _, ids, gamma = route(x, w, c)
    return residual + (routed_experts(x, ids, gamma, experts, c, routed_limit)
                       + mlp(x, w, "mlp.shared_experts.", shared_limit))
