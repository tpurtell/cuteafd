"""Pinned Ling-3.2-flash sources, the arithmetic the reference follows, and its open switches.

The upstream files below were read as text only; none of them is imported or run.
"""
from __future__ import annotations

from dataclasses import dataclass

CHECKPOINT = "inclusionAI/Ling-3.2-flash"
REVISION = "e3042e5f03c61d012b1574a0956bb03b16f464fc"
CONFIG_SHA256 = "89928926dad988661c68cb24cf4b5e4e5090fc00ca11449d76afa6892e4d62cf"
INDEX_SHA256 = "46a6a6a82accec4ee1e84ee0297d5af8aa3ba042056c5d9528672d6f184d71d1"
MODELING_SHA256 = "7f6599cc435175ec768569d638fe9b75c0fe1cf6641e6f58eda6bcd3c1fab69d"
CONFIGURATION_SHA256 = "7a0d4c326a7ee01ba18636f4c307c7427c5a4c208bcb179ba9764703e8b92373"
TENSORS = 214_358
TOTAL_BYTES = 574_656_388_192

VLLM_REPO = "https://github.com/vllm-project/vllm"
VLLM_REVISION = "3e8d2867b46a52e75c5191c151ace1bb01d3ecfd"
VLLM_FILES = {
    "vllm/model_executor/models/bailing_moe_v3.py": "11ea2e14af3e4c82653e82e933c0364cf90ec9e2eb6e218f218cab8b75d7bc9f",
    "vllm/model_executor/models/bailing_moe_v3_vl.py": "973c862e4833fb145def7f0bd40bf3e5c7d8fafd10106b452b74b7108075b270",
    "vllm/model_executor/models/bailing_moe_v3_mtp.py": "8bf94e7632729208830f16602bc04954e3c1ad5907ee99742aeed008c86f04d7",
    "vllm/model_executor/layers/rotary_embedding/bailing_mrope.py": "074e1b9e8add2f6a36a3fa6b9b5d1536316475723af67993e856aab47123526e",
    "vllm/model_executor/layers/activation.py": "ad0c12977ac901c38bffd94b0068236a639647e5f65e9c1b78d97e30d27d590a",
}
# L1b (#514) runs the upstream backend from this digest-pinned release image (vLLM v0.35.0, aarch64).
# Four of the five pinned files are byte-identical to VLLM_REVISION; bailing_moe_v3.py differs only by
# VLLM_REVISION's later 6-line ``get_kv_cache_spec`` method and its two imports (KV cache layout for
# tensor-parallel slicing, no arithmetic), so the image file has its own digest here.
VLLM_IMAGE = "vllm/vllm-openai@sha256:d23cd898706aaf511fe2bf57cd248c3685dbd8436c4a99b647e7ae287efe2152"
VLLM_IMAGE_TAG = "v0.35.0-aarch64"
VLLM_IMAGE_FILES = {
    **VLLM_FILES,
    "vllm/model_executor/models/bailing_moe_v3.py": "a2410483d4f795361ad1873330c105cabc9c178eef2dd9246013e8701b0fcdda",
}
SGLANG_REPO = "https://github.com/sgl-project/sglang"
SGLANG_REVISION = "aa754655a936ff17a0efe2b256303fa7f1604ae5"
SGLANG_FILES = {
    "python/sglang/srt/models/bailing_moe_v3.py": "4658f12c696ad1e106d8df2f597c49d629fe86aaff313dfcc16d0cc9e9233808",
}

# Numerical switches (D2 + the attention audit ling503-attn-design REPORT.md section 4.1, L1b-1..L1b-10),
# cited against the upstream modeling code (modeling_bailing_moe_v3_vl.py @ REVISION, "HF L<n>"). The
# reference computes in F32; a "bf16" choice rounds that one value to BF16 where the upstream BF16 model
# holds it in BF16.
#
# FROZEN by L1b (#514, 2026-12-09): every default below is the value that matched the pinned vLLM backend
# (VLLM_IMAGE) on the real FP8 snapshot in an authentic tensor comparison, all decisive (PLAN.md R3 section
# 0.1; evidence on #514, comments #5572 and #5655). Four moved from the L1 default "f32" to "bf16":
# kda_conv_round, kda_qk_round, mla_gate_round, rope_phase_round. Changing a default needs a new comparison.
NUMERICS_FROZEN = "L1b #514 2026-12-09"
NUMERICS_DOC = {
    "swiglu_limit": ("vllm", ("vllm", "none"),
                     "D2: vLLM SwigluStepAndMul (activation.py:528-534) / SGLang bailing_moe_v3.py:714-726 clamp "
                     "layers 64-71; HF ignores expert_swiglu_limit_list ('none')"),
    "kda_gate": ("lower_bound", ("lower_bound", "softplus"),
                 "L1b-2: HF L1240-1242 chunk_kda(use_gate_in_kernel=True, lower_bound=kda_lower_bound): "
                 "lb * sigmoid(exp(A_log) * (f + dt_bias)); 'softplus' = fla's unbounded "
                 "-exp(A_log) * softplus(f + dt_bias)"),
    "kda_beta": ("f32", ("f32", "bf16"),
                 "L1b-1: HF L1222 beta = b_proj(x).float().sigmoid(), kept FP32; 'bf16' rounds beta (GLM Flash)"),
    "kda_conv_round": ("bf16", ("f32", "bf16"),
                       "L1b-3: HF L1114-1128 ShortConvolution(activation='silu') output feeds the in-kernel L2 "
                       "norm; the BF16 model holds it in BF16 ('bf16')"),
    "kda_l2_eps": (1e-6, None, "L1b-3: HF L1239 use_qk_l2norm_in_kernel=True, fla l2norm eps 1e-6"),
    "kda_qk_round": ("bf16", ("f32", "bf16"),
                     "L1b-3: fla l2norm_fwd (l2norm.py:139-148) writes the normalized q and k in the input dtype, so "
                     "the BF16 model feeds BF16 q/k to the recurrence ('bf16')"),
    "kda_onorm_eps": ("config", None, "L1b-4: HF L1149 FusedRMSNormGated(eps=config.rms_norm_eps); 'config' = 1e-6"),
    "kda_onorm_gate": ("sigmoid", ("sigmoid", "silu"),
                       "L1b-4: HF L1149 FusedRMSNormGated(..., activation='sigmoid'): rmsnorm(o) * w * sigmoid(g)"),
    "mla_norm_round": ("f32", ("f32", "bf16"),
                       "L1b-6: HF L170-175 RMSNorm returns weight * normalized.to(input_dtype); 'bf16' rounds the "
                       "normalized q_a/kv_a latents before the weight"),
    "rope_pairing": ("interleaved", ("interleaved", "half"),
                     "L1b-7d: HF L1042-1043 rope_interleave (configuration default True): GPT-J pairs (2k, 2k+1); "
                     "'half' = rotate_half pairs (k, k+32)"),
    "rope_phase_round": ("bf16", ("f32", "bf16"),
                         "L1b-7e: HF L286-288 casts cos/sin to the hidden dtype; vLLM bailing_mrope.py "
                         "_match_cos_sin_cache_dtype keeps a BF16 cos/sin table ('bf16')"),
    "mrope_layout": ("video_rope", ("video_rope", "sections"),
                     "L1b-7a-c: HF L253 apply_video_rope (L257-288): slots 0-23 H/W alternating, 24-31 T; "
                     "'sections' = contiguous [T 8 | H 12 | W 12] (Qwen2-VL)"),
    "mla_softmax_scale": ("qk_head_dim", None,
                          "L1b-8: HF L1003-1009 qk_head_dim^-0.5 = 192^-0.5, no mscale (rope_scaling null); or a float"),
    "mla_gate_input": ("normed", ("normed", "residual"),
                       "L1b-9: HF L1076 g_proj(hidden_states) on the attention input, i.e. after "
                       "input_layernorm (L1426)"),
    "mla_gate_round": ("bf16", ("f32", "bf16"),
                       "L1b-9: HF L1077 sigmoid(gate.float()).type_as(hidden_states) rounds the gate to BF16"),
    "mtp_main_hidden": ("final_norm", ("final_norm", "pre_norm"),
                        "L1b-10: HF L1793-1794 + L1800-1823 feed model.norm output to the MTP layer "
                        "(vLLM returns normed hidden, bailing_moe_v3.py:1463)"),
    "mtp_concat": ("embed_first", ("embed_first", "hidden_first"),
                   "L1b-10: HF L1323 eh_proj(cat([enorm(embed), hnorm(hidden)]))"),
}


@dataclass(frozen=True)
class Numerics:
    """One explicit choice per open numerical question; ``Numerics()`` is the documented default."""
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
    mrope_layout: str = NUMERICS_DOC["mrope_layout"][0]
    mla_softmax_scale: str | float = NUMERICS_DOC["mla_softmax_scale"][0]
    mla_gate_input: str = NUMERICS_DOC["mla_gate_input"][0]
    mla_gate_round: str = NUMERICS_DOC["mla_gate_round"][0]
    mtp_main_hidden: str = NUMERICS_DOC["mtp_main_hidden"][0]
    mtp_concat: str = NUMERICS_DOC["mtp_concat"][0]

    def __post_init__(self):
        for name, (default, choices, _) in NUMERICS_DOC.items():
            value = getattr(self, name)
            if choices is not None:
                if value not in choices:
                    raise ValueError(f"numerics {name}={value!r}; expected one of {choices}")
            elif value != default and (isinstance(value, bool) or not isinstance(value, (int, float))
                                       or not value > 0):
                raise ValueError(f"numerics {name}={value!r}; expected {default!r} or a positive float")

    @classmethod
    def parse(cls, items=()) -> "Numerics":
        """``["kda_beta=bf16", "kda_l2_eps=1e-5", ...]`` -> Numerics; unknown keys are refused."""
        values = {}
        for item in items:
            name, sep, text = item.partition("=")
            if not sep or name not in NUMERICS_DOC:
                raise ValueError(f"unknown numerics switch {item!r}; known: {sorted(NUMERICS_DOC)}")
            if NUMERICS_DOC[name][1] is None and text != NUMERICS_DOC[name][0]:
                values[name] = float(text)
            else:
                values[name] = text
        return cls(**values)

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in NUMERICS_DOC}


# D3 (PLAN.md): image/video M-RoPE positions differ between the HF remote code (get_rope_index,
# modeling L1914-1977) and vLLM (_get_bailing_mrope_positions, bailing_moe_v3_vl.py:85-150).
# Text-only windows are identical under both. Media positions take an explicit mode until L1b
# (#514) freezes one; there is deliberately no default.
POSITION_MODES = ("hf", "vllm")
# D3, frozen by L1b (#514): the backend's positions (2x temporal step, centred H/W) match on text, one-image,
# multi-image and after-image rows (exact 1.0; "hf" 0.18).
POSITION_MODE = "vllm"

SEMANTICS = {
    "layer_map": (
        "72 decoder layers, hidden 4096: layer i is gated MLA when (i + 1) % layer_group_size == 0 "
        "(layer_group_size 8 from config.json; layers 7, 15, ..., 71), otherwise KDA (63 layers). "
        "Layers 0-3 dense SwiGLU 10240; layers 4-71 MoE. Layer 72 is the NextN MTP layer."
    ),
    "kda": (
        "Per layer: q/k/v = SiLU(causal depthwise conv k=4 (q/k/v_conv1d, no bias)(q/k/v_proj(x))), 64 heads x 128; "
        "decay g = kda_lower_bound * sigmoid(exp(A_log[h]) * (f_proj(x) + dt_bias)) (fla gate.py, safe gate, "
        "lower bound -5, no LoRA); beta = sigmoid(b_proj(x)) in F32; q, k L2-normalized (eps 1e-6), q scaled by "
        "128^-0.5; delta rule with per-key-channel decay; output RMSNorm(o, o_norm) * sigmoid(g_proj(x)) per head "
        "(FusedRMSNormGated, sigmoid), then o_proj. HF modeling L1088-1290, vLLM bailing_moe_v3.py:705-875."
    ),
    "mla": (
        "DeepSeek-V3 MLA: q = q_b_proj(RMSNorm(q_a_proj(x))) [64, 128 nope + 64 rope]; kv_a_proj_with_mqa -> "
        "512 latent (kv_a_layernorm) + 64 shared rope; kv_b_proj -> [64, 128 nope + 128 v]; GPT-J interleaved "
        "RoPE theta 6e6 over 64 dims; softmax scale 192^-0.5; head-wise output gate sigmoid(g_proj(x))[h] "
        "before dense. HF modeling L952-1085 (rope_interleave default True), vLLM bailing_moe_v3.py:496-640."
    ),
    "mrope": (
        "mrope_section [8, 12, 12] in the video_rope layout: of the 32 frequency slots, slots 0-23 alternate "
        "H (even) / W (odd) and slots 24-31 take T (HF apply_video_rope L257-288; vLLM bailing_mrope.py "
        "select_cos_sin). Text tokens carry T = H = W, which is plain 1-D RoPE. vLLM centres H/W and may "
        "produce negative positions (cos even, sin odd)."
    ),
    "router": (
        "logits = x @ gate.weight^T in F32; scores = sigmoid(logits); selection on scores + expert_bias with "
        "group-limited top-k (8 groups of 64, group score = sum of the top-2, keep 4 groups, then top-8); "
        "weights = gathered unbiased scores / (sum + 1e-20) * 2.5. Shared expert (1280) added unscaled. "
        "HF modeling L351-412, vLLM noaux_tc via FusedMoE (scoring_func sigmoid)."
    ),
    "swiglu_limit": (
        "Layers 64-71 carry limit 10 for routed and shared experts. vLLM/SGLang: silu(gate).clamp(max=10) * "
        "up.clamp(-10, 10). HF remote code ignores the lists. Switch: Numerics.swiglu_limit, default 'vllm' "
        "pending L1b (#514)."
    ),
    "mtp": (
        "Layer 72 (NextN): h = eh_proj(cat(enorm(embed(next_token)), hnorm(main))) where main is the target "
        "model's output after model.norm (HF training loop L1786-1823 and vLLM's returned hidden states agree); "
        "then gated MLA + 512-expert MoE as a decoder layer, final_layernorm, shared lm_head "
        "(vLLM bailing_moe_v3_mtp.py:114-140)."
    ),
    "vision": (
        "Qwen3-VL ViT without DeepStack: conv3d patch embed (3x2x16x16), bilinear-interpolated learned pos_embed "
        "(fast_pos_embed_interpolate), 2-D split-half rotary (head_dim 72), 27 LayerNorm blocks, per-frame "
        "full attention; merger = LayerNorm(1152) only (disable_merger_proj) then 2x2 merge to 4608; "
        "top-level linear_proj = Linear(4608, 4096) + exact GELU + Linear(4096, 4096). HF modeling L496-850, L2122-2140."
    ),
}

ROOT_ARITHMETIC = {
    "source": (
        "inclusionAI/Ling-3.2-flash e3042e5f remote code read as text, cross-checked against vLLM 3e8d2867 "
        "and SGLang aa754655 (not imported or run); independent port"
    ),
    "arithmetic": (
        "Official FP8 E4M3 checkpoint with 128x128 FP32 block scales dequantized to F32 (BF16 tensors as "
        "stored), IEEE F32 forward; 63 KDA layers (chunked WY delta rule, 64-token chunks: mathematically "
        "equivalent to the token recurrence and tolerance-qualified against it, not bitwise) + 9 gated MLA layers (interleaved M-RoPE, 128-row causal tiles); 4 dense + 68 "
        "MoE layers with group-limited sigmoid routing; every open choice per sources.Numerics; untied F32 "
        "lm_head; fixed-M128 projections."
    ),
}
