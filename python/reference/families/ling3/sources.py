"""Pinned Ling-3.2-flash sources, the arithmetic the reference follows, and its open switches.

The upstream files below were read as text only; none of them is imported or run.
"""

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
SGLANG_REPO = "https://github.com/sgl-project/sglang"
SGLANG_REVISION = "aa754655a936ff17a0efe2b256303fa7f1604ae5"
SGLANG_FILES = {
    "python/sglang/srt/models/bailing_moe_v3.py": "4658f12c696ad1e106d8df2f597c49d629fe86aaff313dfcc16d0cc9e9233808",
}

# D2 (PLAN.md): the HF remote code ignores expert_swiglu_limit_list / share_expert_swiglu_limit_list;
# vLLM (SwigluStepAndMul, activation.py:528-534) and SGLang (bailing_moe_v3.py:714-726) apply
# silu(gate).clamp(max=L) * up.clamp(-L, L) to routed and shared experts on every layer with L != 0.
# "vllm" is the working assumption; L1b (#514) freezes it against the pinned backend.
SWIGLU_LIMIT_MODES = ("vllm", "none")
DEFAULT_SWIGLU_LIMIT_MODE = "vllm"

# D3 (PLAN.md): image/video M-RoPE positions differ between the HF remote code (get_rope_index,
# modeling L1914-1977) and vLLM (_get_bailing_mrope_positions, bailing_moe_v3_vl.py:85-150).
# Text-only windows are identical under both. Media positions take an explicit mode until L1b
# (#514) freezes one; there is deliberately no default.
POSITION_MODES = ("hf", "vllm")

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
        "up.clamp(-10, 10). HF remote code ignores the lists. Switch: SWIGLU_LIMIT_MODES, default 'vllm' "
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
        "stored), IEEE F32 forward; 63 KDA layers (chunked delta rule, 64-token chunks, exact against the "
        "token recurrence) + 9 gated MLA layers (interleaved M-RoPE, 128-row causal tiles); 4 dense + 68 "
        "MoE layers with group-limited sigmoid routing; SwiGLU limit per SWIGLU_LIMIT_MODES; untied F32 "
        "lm_head; fixed-M128 projections."
    ),
}
