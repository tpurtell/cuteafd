"""Op-level exact PyTorch reference primitives for Mistral 5 NemoChonk.

Zero engine imports. Every formula matches Mistral's vLLM reference implementation
(`vllm/models/mistral/mistral_large5/nvidia/`):
- MXFP4 E2M1 + UE8M0 block-32 pack/unpack (`mxfp4_utils.py`)
- MXFP8 E4M3 + UE8M0 block-32 weight conversion & dynamic act quant (`model.py`, `wide_residual.py`)
- 3-stream Wide Residual read/write + RMSNorm (`wide_residual.py`)
- Clamped squared ReLU (`moe.py`, `mlp.py`)
- GDP causal conv1d + SiLU, log-decay with optional lower bound, rank-H Householder
  recurrence AND exact WY chunked prefill (`gdp.py`, `gdp_log_decay.py`, `fused_recurrent.py`, `chunk.py`)
- DSA FP8 indexer + 528-byte FP8 Sparse MQA KV cache + Sparse MQA attention (`indexer.py`, `sparse_mqa*.py`)
- Sigmoid load-balancing router in `"score"` and `"logit"` spaces (`moe.py`)
- Pixtral 2D RoPE + 2x2 channel-major patch merge (`pixtral.py`)
"""
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

from .config import CoreNumerics, validate_core_numerics

try:
    from shape_invariant import linear as _linear
except ImportError:
    _linear = F.linear

# Exact OCP MXFP4 E2M1 lookup table (4-bit code -> float32; sign in bit 3).
# Matches `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py:247-250`.
E2M1_VALUES: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
MXFP_BLOCK_SIZE = 32
FP8_E4M3_MAX = 448.0
FP8_KV_HEAD_DIM = 256
FP8_KV_GROUP_SIZE = 128
FP8_KV_ROW_BYTES = 528  # 256 (K e4m3) + 256 (V e4m3) + 4 * 4 (FP32 pow2 scales)


# ---------------------------------------------------------------------------
# MXFP4 E2M1 + UE8M0 block-32
# ---------------------------------------------------------------------------

def e8m0_to_float32(exponents_u8: torch.Tensor) -> torch.Tensor:
    """Decode uint8 UE8M0 biased exponents (bias=127) into IEEE-754 float32 powers of two.

    `exp == 0` decodes to `0.0` (matches `(exp.int32 << 23).view(float32)` for 0..254;
    note IEEE-754 exp=0 mantissa=0 is +0.0, exp=1..254 is 2^(exp-127)).
    """
    if exponents_u8.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 E8M0 exponents, got {exponents_u8.dtype}")
    if hasattr(torch, "float8_e8m0fnu"):
        # Note: float8_e8m0fnu decodes 0 -> 2^-127 whereas `(u8 << 23)` decodes 0 -> 0.0;
        # real E8M0 scales in checkpoints are in [1, 254], where both match exactly.
        # Match `mxfp4_utils.py:267` (`scale.view(torch.float8_e8m0fnu).float()`) when available.
        return exponents_u8.view(torch.float8_e8m0fnu).float()
    bits = exponents_u8.to(torch.int32) << 23
    # For exp == 0, E8M0 represents 2^-127; for 1..254, IEEE-754 normal 2^(exp-127); 255 is NaN.
    out = bits.view(torch.float32)
    out = torch.where(exponents_u8 == 0, torch.full_like(out, 2.0 ** -127), out)
    out = torch.where(exponents_u8 == 255, torch.full_like(out, float("nan")), out)
    return out


def dequantize_mxfp4_e8m0(
    weight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack MXFP4 `[..., K // 2]` uint8 weights + `[..., K // 32]` uint8 E8M0 scales -> `[..., K]`.

    Even elements live in the low nibble (`raw & 0xF`), odd elements in the high nibble (`raw >> 4`).
    Matches `mxfp4_utils.py:dequantize_mxfp4_e8m0` bit-for-bit.
    """
    raw = weight.view(torch.uint8)
    if scale.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 E8M0 scales, got {scale.dtype}")
    if raw.shape[:-1] != scale.shape[:-1] or raw.shape[-1] * 2 != scale.shape[-1] * MXFP_BLOCK_SIZE:
        raise ValueError(
            f"Incompatible MXFP4 weight shape {tuple(raw.shape)} and scale shape {tuple(scale.shape)}"
        )
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=raw.device)
    lo = lut[(raw & 0xF).to(torch.int64)]
    hi = lut[(raw >> 4).to(torch.int64)]
    values = torch.stack((lo, hi), dim=-1).reshape(*scale.shape, MXFP_BLOCK_SIZE)
    values = values * e8m0_to_float32(scale).unsqueeze(-1)
    return values.reshape(*raw.shape[:-1], -1).to(out_dtype)


def quantize_mxfp4_e8m0(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., K]` (`K % 32 == 0`) to packed uint8 MXFP4 + uint8 E8M0 scales.

    Exact pure-PyTorch reproduction of `_compute_quant_and_scale` in `mxfp4_utils.py:310-400`
    (OCP MX round-to-nearest-even block scale + RTNE E2M1 quantization, even in low nibble).
    """
    if weight.shape[-1] % MXFP_BLOCK_SIZE != 0:
        raise ValueError(f"Last dim {weight.shape[-1]} must be divisible by {MXFP_BLOCK_SIZE}")
    orig_prefix = weight.shape[:-1]
    k = weight.shape[-1]
    n_blocks = k // MXFP_BLOCK_SIZE

    f32 = weight.float().reshape(-1, n_blocks, MXFP_BLOCK_SIZE)
    max_val = f32.abs().amax(dim=-1, keepdim=True)  # [N, B, 1]
    # OCP MX RTNE power-of-two scale: round max_val mantissa, then 2^(floor(log2(max_val)) - 2)
    max_bits = max_val.view(torch.int32)
    max_bits_rounded = (max_bits + 0x200000) & 0x7F800000
    max_rounded = max_bits_rounded.view(torch.float32)
    eps = torch.where(max_rounded == 0.0, torch.full_like(max_rounded, 2.0 ** -126), torch.zeros_like(max_rounded))
    unbiased = torch.floor(torch.log2(max_rounded + eps)) - 2.0
    unbiased = unbiased.clamp(-127.0, 127.0)
    scale_f32 = torch.exp2(unbiased)
    scale_u8 = ((scale_f32.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).squeeze(-1)

    inv_scale = torch.where(scale_f32 == 0.0, torch.zeros_like(scale_f32), 1.0 / scale_f32)
    scaled = (f32 * inv_scale).reshape(-1, k)

    # Exact IEEE-754 FP32 -> E2M1 RTNE conversion (mxfp4_utils.py:359-392)
    bits = scaled.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    signs = bits & 0x80000000
    exponents = (bits >> 23) & 0xFF
    mantissas = bits & 0x7FFFFF

    e8_bias = 127
    e2_bias = 1
    adj_exp = (e8_bias - (exponents + 1)).clamp(min=0, max=31)
    folded = 0x400000 | (mantissas >> 1)
    denorm_m = folded >> adj_exp
    sticky = ((denorm_m << adj_exp) != folded).to(torch.int64)
    denorm_m = denorm_m | sticky
    # Huge shift (> 30) clears all bits except sticky if folded != 0
    huge_shift = (e8_bias - (exponents + 1)) >= 31
    denorm_m = torch.where(huge_shift, (folded != 0).to(torch.int64), denorm_m)
    mantissas = torch.where(exponents < e8_bias, denorm_m, mantissas)

    exponents = torch.clamp(exponents, min=e8_bias - e2_bias) - (e8_bias - e2_bias)
    rounding_bias = ((mantissas >> 22) & 1) + 0x1FFFFF
    rounded_m = (mantissas + rounding_bias) >> 22
    e2m1_mag = torch.clamp((exponents << 1) + rounded_m, max=0x7)
    e2m1 = ((signs >> 28) | e2m1_mag).to(torch.uint8)

    pairs = e2m1.reshape(-1, k // 2, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    return packed.reshape(*orig_prefix, k // 2), scale_u8.reshape(*orig_prefix, n_blocks)


# ---------------------------------------------------------------------------
# MXFP8 E4M3 + UE8M0 block-32 (Nano core + dynamic activations)
# ---------------------------------------------------------------------------

def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert positive normal power-of-two FP32 scales to uint8 UE8M0 exponents.

    Matches `model.py:mxfp8_scale_exponents`.
    """
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if not torch.all((bits & 0x807FFFFF) == 0).item():
        raise ValueError("MXFP8 weight scales must be positive powers of 2")
    exp = (bits >> 23) & 0xFF
    if not torch.all((exp >= 1) & (exp <= 254)).item():
        raise ValueError("MXFP8 scale exponent out of E8M0 normal range [1, 254]")
    return exp.to(torch.uint8)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight `[M, K]` using its FP32 or uint8 E8M0 block scale `[m, n]`.

    Matches `model.py:quantize_weight_to_mxfp8`.
    """
    m, n = scale.shape
    if weight.shape[0] % m != 0 or weight.shape[1] % n != 0:
        raise ValueError(f"Weight shape {tuple(weight.shape)} not divisible by scale shape {tuple(scale.shape)}")
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale.float()
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    # Match `model.py:178`: divide in weight/scale promoted dtype (F32), clamp to E4M3 finite range, cast.
    scaled = (weight.float().view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(torch.float8_e4m3fn)
    qweight = scaled.clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    return qweight, e8m0


def dequantize_mxfp8_weight(
    qweight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize FP8 E4M3 weight + FP32 or E8M0 uint8 block scale to `out_dtype`.

    Matches `model.py:dequantize_fp8_weight_to_bf16`.
    """
    if scale.dtype == torch.uint8:
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (qweight.float() * scale_f32).to(out_dtype)
    m, n = scale_f32.shape
    bm, bn = qweight.shape[0] // m, qweight.shape[1] // n
    deq = qweight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(qweight).to(out_dtype)


def quantize_activations_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic block-32 MXFP8 activation quantization matching `wide_residual.py:85-99`.

    Returns `(q_e4m3 [..., K], scale_e8m0_u8 [..., K // 32])`.
    """
    if x.shape[-1] % MXFP_BLOCK_SIZE != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by {MXFP_BLOCK_SIZE}")
    prefix = x.shape[:-1]
    k = x.shape[-1]
    y = x.float().reshape(-1, k // MXFP_BLOCK_SIZE, MXFP_BLOCK_SIZE)
    amax_div = y.abs().amax(dim=-1) * (1.0 / FP8_E4M3_MAX)
    bits = amax_div.view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254)
    inv_scale = torch.where(
        e8m0 == 0,
        torch.zeros_like(amax_div),
        ((254 - e8m0) << 23).view(torch.float32),
    )
    q = (y * inv_scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.reshape(*prefix, k), e8m0.to(torch.uint8).reshape(*prefix, k // MXFP_BLOCK_SIZE)


def dequantize_mxfp8_activations(x: torch.Tensor) -> torch.Tensor:
    """Dynamically quantize `x` to block-32 MXFP8 E4M3 + UE8M0 and dequantize back to FP32."""
    qx, sx = quantize_activations_mxfp8(x)
    sx_f32 = torch.where(
        sx == 0,
        torch.zeros_like(sx, dtype=torch.float32),
        (sx.to(torch.int32) << 23).view(torch.float32),
    )
    return (
        qx.float().reshape(*x.shape[:-1], x.shape[-1] // MXFP_BLOCK_SIZE, MXFP_BLOCK_SIZE)
        * sx_f32.unsqueeze(-1)
    ).reshape_as(x)


def mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    qscale_weight: torch.Tensor | None,
    *,
    core_numerics: CoreNumerics = "bf16",
    quantize_act: bool | None = None,
) -> torch.Tensor:
    """Linear `x @ weight.T` with explicit `core_numerics` (`'bf16'` or `'mxfp8_w8a8'`).

    - In `'bf16'` mode (default, Ask #301 Option B): completely ignores `qscale_weight`
      (zero load-time or runtime weight rounding) and suppresses MXFP8 activation
      quantization, matching Mistral vLLM's `mistral_bf16_mxfp4_mxfp8_routed_experts`.
    - In `'mxfp8_w8a8'` mode (opt-in, Ask #301 FP8 mode): on layers with `qscale_weight`,
      quantizes BF16 `weight` to MXFP8 E4M3 + UE8M0 using `qscale_weight`, dequantizes to
      FP32 for exact matmul, and applies dynamic block-32 MXFP8 activation quantization
      (`quantize_act=True` by default), matching `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts`.
    """
    mode = validate_core_numerics(core_numerics)
    out_dtype = x.dtype
    if mode == "bf16" or qscale_weight is None:
        return _linear(x.float(), weight.float()).to(out_dtype)
    use_act_quant = True if quantize_act is None else bool(quantize_act)
    qw, e8m0 = quantize_weight_to_mxfp8(weight, qscale_weight)
    w_eff = dequantize_mxfp8_weight(qw, e8m0, out_dtype=torch.float32)
    x_eff = dequantize_mxfp8_activations(x) if use_act_quant else x.float()
    return _linear(x_eff, w_eff).to(out_dtype)


# ---------------------------------------------------------------------------
# Norms and ClampedReLU2
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in FP32, cast to `weight.dtype` (matches `wide_residual.py:76-81`)."""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(var + eps) * weight.float()
    return out.to(weight.dtype)


def rms_norm_gated(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    *,
    norm_before_gate: bool = False,
    activation: Literal["silu", "sigmoid"] = "silu",
) -> torch.Tensor:
    """Grouped RMSNorm with Mamba2 gating (`norm_before_gate=False`, `activation="silu"`).

    Matches `vllm/model_executor/layers/layernorm.py:RMSNormGated.forward_static`
    and `gdp.py:792-798`.
    """
    orig_dtype = x.dtype
    xf = x.float()
    zf = z.float()
    act = F.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
    if not norm_before_gate:
        xf = xf * act
    xg = xf.reshape(*xf.shape[:-1], -1, group_size)
    var = xg.pow(2).mean(dim=-1, keepdim=True)
    x_normed = (xg * torch.rsqrt(var + eps)).reshape_as(xf)
    out = x_normed * weight.float()
    if norm_before_gate:
        out = out * act
    return out.to(orig_dtype)


def layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    """Standard LayerNorm in FP32, cast to `x.dtype` (matches `indexer.py:340-345`)."""
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    out = (xf - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()
    return out.to(x.dtype)


def clamped_relu2(
    x: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    round_before_relu: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """ML5 tanh-clamped squared ReLU.

    - Dense FFN & MoE shared experts (`mlp.py:33-35`): `round_before_relu=False` ->
      `(relu(clamp_scale * tanh(x.float() / clamp_scale)))^2` cast to `out_dtype`.
    - MoE routed experts (`humming/activation.py:101-105`, `moe.py:197-199`):
      `round_before_relu=True` rounds `clamped` to `x.dtype` before ReLU, then
      squares in FP32 and casts to `out_dtype` (default `x.dtype`; pass
      `torch.float32` before MXFP8 activation quantization to avoid double BF16 rounding).
    """
    target_dtype = x.dtype if out_dtype is None else out_dtype
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_before_relu:
        clamped = clamped.to(x.dtype).float()
        return torch.relu(clamped).square().to(target_dtype)
    return torch.relu(clamped).square().to(target_dtype)


# ---------------------------------------------------------------------------
# 3-Stream Wide Residual
# ---------------------------------------------------------------------------

def wide_residual_read(
    streams: torch.Tensor, read_logit: torch.Tensor, num_streams: int
) -> torch.Tensor:
    """Mix `[..., S * D]` wide residual streams -> `[..., D]` via `sigmoid(read_logit)`.

    Matches `wide_residual.py:WideResidualReadout.read`: factors cast to `streams.dtype`
    before contraction.
    """
    residuals = streams.unflatten(-1, (num_streams, -1))  # [..., S, D]
    factors = torch.sigmoid(read_logit.float()).to(residuals.dtype)  # [S]
    return torch.einsum("s,...sd->...d", factors.float(), residuals.float()).to(residuals.dtype)


def wide_residual_read_normed(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    num_streams: int,
) -> torch.Tensor:
    """Read wide residual streams, round mix to `norm_weight.dtype`, then apply RMSNorm.

    Matches `wide_residual.py:WideResidualReadout.read_normed` & `_rms_norm_store:77`.
    """
    mixed = wide_residual_read(streams, read_logit, num_streams).to(norm_weight.dtype)
    return rms_norm(mixed, norm_weight, eps)


def wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    num_streams: int,
) -> torch.Tensor:
    """Update wide residual streams: `x_s' = retention_s * x_s + write_s * update`.

    Where `write_s = 2 * sigmoid(write_logit_s)` and
    `retention_s = 1 - max_forget * sigmoid(-retention_logit_s)`.
    Keeps `write`, `retention`, and the FMA in FP32 before casting to `streams.dtype`,
    matching Mistral vLLM's CUDA kernel (`wide_residual.py:179-183`).
    """
    residuals = streams.unflatten(-1, (num_streams, -1))
    shape = (1,) * (residuals.ndim - 2) + (num_streams, 1)
    write = (2.0 * torch.sigmoid(write_logit.float())).view(shape)
    retention = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(shape)
    updated = (
        residuals.float() * retention + update.float().unsqueeze(-2) * write
    ).to(residuals.dtype)
    return updated.flatten(-2)


# ---------------------------------------------------------------------------
# GDP (Rank-H Householder Gated Delta Product)
# ---------------------------------------------------------------------------

def causal_conv1d_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv1d (no bias) + SiLU activation in FP32, with exact state update.

    Args:
        x: `[T, C]` raw pre-conv inputs.
        weight: `[C, K_c]` depthwise filter (newest tap at `K_c - 1`).
        conv_state: optional `[C, K_c - 1]` prior raw inputs `[x_{t-(K_c-1)}, ..., x_{t-1}]`.

    Returns:
        `(out [T, C] in x.dtype, new_conv_state [C, K_c - 1] in x.dtype)`.
    """
    t_len, channels = x.shape
    k_c = weight.shape[1]
    if k_c < 1:
        raise ValueError(f"conv_kernel_size must be >= 1, got {k_c}")
    state_len = k_c - 1
    if conv_state is None:
        prior = x.new_zeros((channels, state_len))
    else:
        if conv_state.shape != (channels, state_len):
            raise ValueError(f"Expected conv_state shape {(channels, state_len)}, got {tuple(conv_state.shape)}")
        prior = conv_state.to(device=x.device, dtype=x.dtype)

    if t_len == 0:
        return x.new_empty((0, channels)), prior.clone()

    # Concatenate [prior (state_len), x.T (T)] -> [C, state_len + T]
    seq = torch.cat([prior, x.transpose(0, 1)], dim=1)  # [C, state_len + T]
    new_state = seq[:, seq.shape[1] - state_len :].contiguous()

    # Exact FP32 tap accumulation matching `gdp_decode_prep.py:102-107`
    seq_f32 = seq.float()
    w_f32 = weight.float()
    acc = torch.zeros((channels, t_len), dtype=torch.float32, device=x.device)
    for j in range(k_c):
        acc = acc + seq_f32[:, j : j + t_len] * w_f32[:, j : j + 1]
    out = F.silu(acc).transpose(0, 1).to(x.dtype)
    return out, new_state


def compute_gdp_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """Compute FP32 GDP log-decay: `-exp(A_log) * softplus(decay + dt_bias)`, optional `clamp_min`.

    Matches `gdp.py:compute_log_decay` and `gdp_log_decay.py:bounded_log_decay`.
    """
    log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


def _l2_normalize_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2 normalize along last dim in FP32 (`x / sqrt(sum(x^2) + eps)`), matching FLA kernels."""
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def gdp_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    l2_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step Rank-H Householder Gated Delta Product recurrence.

    Args:
        q: `[T, H_k, D_k]`
        k: `[T, H_k, R, D_k]` (`R = num_householder`, e.g. 3)
        v: `[T, H_v, R, D_v]`
        g: `[T, H_v]` FP32 log-decay (applied once per token before the R Householder updates)
        beta: `[T, H_v, R]` FP32 update strengths (`sigmoid(beta_logits)`)
        initial_state: optional `[H_v, D_v, D_k]` FP32 recurrent state

    Returns:
        `(out [T, H_v, D_v] in q.dtype, final_state [H_v, D_v, D_k] in float32)`.
    """
    t_len, h_k, r_steps, d_k = k.shape
    h_v, d_v = v.shape[1], v.shape[3]
    if h_k != h_v:
        raise ValueError(f"NemoChonk GDP requires n_qk_heads == n_v_heads, got {h_k} vs {h_v}")

    if initial_state is None:
        state = torch.zeros((h_v, d_v, d_k), dtype=torch.float32, device=q.device)
    else:
        state = initial_state.float().clone()

    if t_len == 0:
        return q.new_empty((0, h_v, d_v)), state

    scale = d_k ** -0.5
    v_f32 = v.float()                                  # [T, H, R, D_v]
    g_f32 = g.float()                                  # [T, H]
    beta_f32 = beta.float()                            # [T, H, R]

    outputs = torch.empty((t_len, h_v, d_v), dtype=torch.float32, device=q.device)
    for t in range(t_len):
        # Match `fused_recurrent_gated_delta_rule_fwd_kernel`: per-token L2 norm & step update.
        q_hat_t = _l2_normalize_last(q[t], eps=l2_eps) * scale  # [H, D_k]
        k_hat_t = _l2_normalize_last(k[t], eps=l2_eps)          # [H, R, D_k]
        # Step 0 applies the token's decay; steps 1..R-1 have log-decay 0 (factor 1.0).
        state = state * torch.exp(g_f32[t])[:, None, None]
        for r in range(r_steps):
            kr = k_hat_t[:, r, :]             # [H, D_k]
            vr = v_f32[t, :, r, :]            # [H, D_v]
            br = beta_f32[t, :, r]            # [H]
            v_pred = torch.einsum("hvk,hk->hv", state, kr)
            delta = (vr - v_pred) * br[:, None]
            state = state + delta[:, :, None] * kr[:, None, :]
        outputs[t] = torch.einsum("hvk,hk->hv", state, q_hat_t)

    return outputs.to(q.dtype), state


def gdp_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    chunk_size: int = 64,
    l2_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch WY-representation chunked prefill for Rank-H GDP.

    Expands each token's `R` Householder updates into consecutive gated-delta-rule
    steps (`expanded_g[:, 0] = g`, `expanded_q[:, -1] = q`) exactly like
    `gdp.py:_expand_householder_updates` + `chunk_gated_delta_rule`, and solves
    each chunk via the exact WY triangular inverse. Produces mathematically identical
    outputs and final state to `gdp_recurrent`.
    """
    t_len, h_k, r_steps, d_k = k.shape
    h_v, d_v = v.shape[1], v.shape[3]
    if h_k != h_v:
        raise ValueError(f"NemoChonk GDP requires n_qk_heads == n_v_heads, got {h_k} vs {h_v}")

    if initial_state is None:
        state = torch.zeros((h_v, d_v, d_k), dtype=torch.float32, device=q.device)
    else:
        state = initial_state.float().clone()

    if t_len == 0:
        return q.new_empty((0, h_v, d_v)), state

    scale = d_k ** -0.5
    q_hat = _l2_normalize_last(q, eps=l2_eps) * scale  # [T, H, D_k]
    k_hat = _l2_normalize_last(k, eps=l2_eps)          # [T, H, R, D_k]

    # Expand to [S, H, ...] where S = T * R
    total_steps = t_len * r_steps
    q_exp = torch.zeros((t_len, r_steps, h_v, d_k), dtype=torch.float32, device=q.device)
    q_exp[:, -1] = q_hat
    q_exp = q_exp.reshape(total_steps, h_v, d_k)

    k_exp = k_hat.transpose(1, 2).reshape(total_steps, h_v, d_k)
    v_exp = v.float().transpose(1, 2).reshape(total_steps, h_v, d_v)

    g_exp = torch.zeros((t_len, r_steps, h_v), dtype=torch.float32, device=q.device)
    g_exp[:, 0] = g.float()
    g_exp = g_exp.reshape(total_steps, h_v)

    beta_exp = beta.float().transpose(1, 2).reshape(total_steps, h_v)

    out_exp = torch.empty((total_steps, h_v, d_v), dtype=torch.float32, device=q.device)

    for start in range(0, total_steps, chunk_size):
        end = min(start + chunk_size, total_steps)
        c_len = end - start

        # [H, C, ...]
        qc = q_exp[start:end].transpose(0, 1)      # [H, C, D_k]
        kc = k_exp[start:end].transpose(0, 1)      # [H, C, D_k]
        vc = v_exp[start:end].transpose(0, 1)      # [H, C, D_v]
        gc = g_exp[start:end].transpose(0, 1)      # [H, C]
        bc = beta_exp[start:end].transpose(0, 1)   # [H, C]

        # Accumulate log-decay in FP64 inside each chunk to prevent catastrophic
        # cancellation when heads have large A_log (e.g. exp(7.84) ~ 2550 -> -40k/tok).
        g_cum_f64 = torch.cumsum(gc.double(), dim=-1)                       # [H, C] FP64
        g_cum = g_cum_f64.float()
        # Build strictly lower-triangular M[i, j] = beta_i * exp(g_cum[i] - g_cum[j]) * (k_i . k_j) for j < i
        kkt = torch.matmul(kc, kc.transpose(-1, -2))  # [H, C, C]
        g_diff = (g_cum_f64[:, :, None] - g_cum_f64[:, None, :]).float()
        tril_strict = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=q.device), diagonal=-1)
        g_diff_masked = torch.where(tril_strict, g_diff, torch.zeros_like(g_diff))
        m_mat = torch.where(tril_strict, bc[:, :, None] * torch.exp(g_diff_masked) * kkt, torch.zeros_like(kkt))

        # Exact WY inverse: T_mat = (I + M)^{-1} via lower-triangular forward solve
        eye = torch.eye(c_len, dtype=torch.float32, device=q.device).unsqueeze(0).expand(h_v, c_len, c_len)
        l_mat = eye + m_mat
        # Solve L @ W = rhs_w and L @ U = rhs_u directly in FP32
        rhs_u = bc[:, :, None] * vc                                         # [H, C, D_v]
        rhs_w = (bc * torch.exp(g_cum))[:, :, None] * kc                    # [H, C, D_k]
        u_mat = torch.linalg.solve_triangular(l_mat, rhs_u, upper=False, unitriangular=True)  # [H, C, D_v]
        w_mat = torch.linalg.solve_triangular(l_mat, rhs_w, upper=False, unitriangular=True)  # [H, C, D_k]

        # v_new = u - w @ S^T  (state has shape [H, D_v, D_k], so state.transpose(-1,-2) is [H, D_k, D_v])
        v_new = u_mat - torch.matmul(w_mat, state.transpose(-1, -2))        # [H, C, D_v]

        # Chunk output: o = (q * exp(g_cum)) @ S^T + causal_tril((q @ k^T) * exp(g_cum[i] - g_cum[j])) @ v_new
        q_scaled = qc * torch.exp(g_cum)[:, :, None]
        inter_out = torch.matmul(q_scaled, state.transpose(-1, -2))         # [H, C, D_v]

        tril_incl = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=q.device), diagonal=0)
        g_diff_incl = torch.where(tril_incl, g_diff, torch.zeros_like(g_diff))
        attn_weights = torch.where(
            tril_incl,
            torch.matmul(qc, kc.transpose(-1, -2)) * torch.exp(g_diff_incl),
            torch.zeros((h_v, c_len, c_len), dtype=torch.float32, device=q.device),
        )
        intra_out = torch.matmul(attn_weights, v_new)
        out_exp[start:end] = (inter_out + intra_out).transpose(0, 1)

        # Advance inter-chunk state: S_next = S * exp(g_last) + v_new^T @ (k * exp(g_last - g_cum))
        g_last_f64 = g_cum_f64[:, -1:]                                      # [H, 1] FP64
        k_decay = kc * torch.exp((g_last_f64 - g_cum_f64).float())[:, :, None]  # [H, C, D_k]
        state = state * torch.exp(g_last_f64.float())[:, :, None] + torch.matmul(v_new.transpose(-1, -2), k_decay)

    out_tokens = out_exp.reshape(t_len, r_steps, h_v, d_v)[:, -1]
    return out_tokens.to(q.dtype), state


# ---------------------------------------------------------------------------
# DSA Sparse MQA + FP8 Indexer + 528-byte FP8 KV Cache
# ---------------------------------------------------------------------------

def ue8m0_pow2_scale_up(
    amax: torch.Tensor,
    amax_floor: float = 0.0,
    fp8_max: float = FP8_E4M3_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upward power-of-two FP32 scale and zero-safe reciprocal.

    Exact reproduction of `_ue8m0_scale_from_amax` (`indexer.py:93-105`) and
    `_write_fp8_rows_kernel` (`sparse_mqa_fp8_cache.py:54-60`):
        scale = ceil_pow2(max(amax, amax_floor) / fp8_max)
    """
    amax_clamped = torch.clamp(amax.float(), min=float(amax_floor))
    scale = amax_clamped / float(fp8_max)
    # Match uint32 bitcast `((bits + 0x7FFFFF) & 0x7F800000)` cleanly in int64.
    bits = scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded = ((bits + 0x7FFFFF) & 0x7F800000).to(torch.int32)
    scale_pow2 = rounded.view(torch.float32)
    inv_scale = torch.where(scale_pow2 == 0.0, torch.zeros_like(scale_pow2), 1.0 / scale_pow2)
    return scale_pow2, inv_scale


def quantize_fp8_kv_rows(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> torch.Tensor:
    """Pack `[T, 256]` K and V into `[T, 528]` uint8 rows (`fp8_ds_mla` layout).

    Layout per row: `[K e4m3 (256 B) | V e4m3 (256 B) | sk0, sk1, sv0, sv1 (4 x FP32 = 16 B)]`
    with one upward power-of-two FP32 scale per 128 elements.
    Matches `sparse_mqa_fp8_cache.py:write_fp8_rows`.
    """
    k2 = k.reshape(-1, FP8_KV_HEAD_DIM)
    v2 = v.reshape(-1, FP8_KV_HEAD_DIM)
    t_len = k2.shape[0]
    if v2.shape != k2.shape:
        raise ValueError(f"Expected matching K/V shapes [T, 256], got {tuple(k2.shape)} vs {tuple(v2.shape)}")
    packed = torch.empty((t_len, FP8_KV_ROW_BYTES), dtype=torch.uint8, device=k.device)
    if t_len == 0:
        return packed

    amax_floor = FP8_E4M3_MAX * float(scale_floor)
    groups = torch.stack(
        [
            k2[:, :FP8_KV_GROUP_SIZE],
            k2[:, FP8_KV_GROUP_SIZE:],
            v2[:, :FP8_KV_GROUP_SIZE],
            v2[:, FP8_KV_GROUP_SIZE:],
        ],
        dim=1,
    ).float()  # [T, 4, 128]
    scales, inv_scales = ue8m0_pow2_scale_up(groups.abs().amax(dim=-1), amax_floor, FP8_E4M3_MAX)
    q = (groups * inv_scales.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    packed[:, : 4 * FP8_KV_GROUP_SIZE] = q.view(torch.uint8).reshape(t_len, 512)
    packed[:, 4 * FP8_KV_GROUP_SIZE :] = scales.contiguous().view(torch.uint8).reshape(t_len, 16)
    return packed


def dequantize_fp8_kv_rows(
    packed: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack `[T, 528]` uint8 FP8 Sparse MQA KV rows -> `(k [T, 256], v [T, 256])`."""
    if packed.dtype != torch.uint8 or packed.shape[-1] != FP8_KV_ROW_BYTES:
        raise ValueError(f"Expected uint8 [..., {FP8_KV_ROW_BYTES}], got {packed.dtype} {tuple(packed.shape)}")
    t_len = packed.shape[0]
    if t_len == 0:
        empty = torch.empty((0, FP8_KV_HEAD_DIM), dtype=out_dtype, device=packed.device)
        return empty, empty.clone()
    q = packed[:, :512].contiguous().view(torch.float8_e4m3fn).float().reshape(t_len, 4, FP8_KV_GROUP_SIZE)
    scales = packed[:, 512:].contiguous().view(torch.float32).reshape(t_len, 4, 1)
    deq = (q * scales).to(out_dtype)
    k = deq[:, :2].reshape(t_len, FP8_KV_HEAD_DIM)
    v = deq[:, 2:].reshape(t_len, FP8_KV_HEAD_DIM)
    return k, v


def dsa_indexer_scores(
    normed: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_norm_b: torch.Tensor,
    wq_b: torch.Tensor,
    wk: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    weights_proj: torch.Tensor,
    *,
    n_heads: int,
    head_dim: int = 128,
    eps: float = 1e-6,
    fp8_indexer: bool = True,
    q_amax_floor: float = 0.0,
    k_amax_floor: float = 0.0,
    wq_b_qscale: torch.Tensor | None = None,
    core_numerics: CoreNumerics = "bf16",
    quantize_act: bool | None = None,
    past_k_fp8: torch.Tensor | None = None,
    past_k_scale: torch.Tensor | None = None,
    past_k_bf16: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute causal FP32 `[T_q, T_total]` DSA lightning indexer scores + updated key cache.

    Matches `indexer.py:MistralLarge5Indexer.forward`:
    - NoPE (`rope_head_dim=0`), no SSMax
    - `q = wq_b(LayerNorm(normed))`, `k = LayerNorm(wk(normed))`, `w = weights_proj(normed)`
    - `weights_scale = head_dim**-0.5 * n_heads**-0.5`
    - When `fp8_indexer=True`: quantize `q` per-(token, head) and `k` per-token to E4M3 with
      upward power-of-two UE8M0 scales; `score[q, k] = k_scale[k] * sum_h (w[q,h]*q_scale[q,h]*ws) * relu(q_fp8 . k_fp8)`.
    """
    t_q = normed.shape[0]
    q_in = layer_norm(normed, q_norm_w, q_norm_b, eps)
    q = mxfp8_linear(
        q_in,
        wq_b,
        wq_b_qscale,
        core_numerics=core_numerics,
        quantize_act=quantize_act,
    ).reshape(t_q, n_heads, head_dim)
    k_new = layer_norm(_linear(normed.float(), wk.float()).to(normed.dtype), k_norm_w, k_norm_b, eps)
    w_raw = _linear(normed.float(), weights_proj.float()).to(normed.dtype).float()  # [T_q, n_heads]
    weights_scale = (head_dim ** -0.5) * (n_heads ** -0.5)

    if fp8_indexer:
        q_scale, q_inv = ue8m0_pow2_scale_up(q.float().abs().amax(dim=-1), q_amax_floor, FP8_E4M3_MAX)
        q_fp8 = (q.float() * q_inv.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

        k_scale_new, k_inv_new = ue8m0_pow2_scale_up(k_new.float().abs().amax(dim=-1), k_amax_floor, FP8_E4M3_MAX)
        k_fp8_new = (k_new.float() * k_inv_new.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

        if past_k_fp8 is not None and past_k_fp8.shape[0] > 0:
            assert past_k_scale is not None
            k_fp8_all = torch.cat([past_k_fp8, k_fp8_new], dim=0)
            k_scale_all = torch.cat([past_k_scale, k_scale_new], dim=0)
        else:
            k_fp8_all = k_fp8_new
            k_scale_all = k_scale_new

        eff_w = w_raw * q_scale * weights_scale  # [T_q, H]
        # One GEMM over (query, head) rows in the fixed row geometry of `shape_invariant`: the number of
        # queries in a prefill block does not change the GEMM a row runs in.
        dots = _linear(q_fp8.float().reshape(t_q * n_heads, head_dim), k_fp8_all.float()).reshape(t_q, n_heads, -1)
        scores = torch.einsum("qh,qhk->qk", eff_w, torch.relu(dots)) * k_scale_all[None, :]
        out_k_fp8, out_k_scale, out_k_bf16 = k_fp8_all, k_scale_all, None
    else:
        if past_k_bf16 is not None and past_k_bf16.shape[0] > 0:
            k_all = torch.cat([past_k_bf16, k_new], dim=0)
        else:
            k_all = k_new
        eff_w = w_raw * weights_scale
        dots = _linear(q.float().reshape(t_q * n_heads, head_dim), k_all.float()).reshape(t_q, n_heads, -1)
        scores = torch.einsum("qh,qhk->qk", eff_w, torch.relu(dots))
        out_k_fp8, out_k_scale, out_k_bf16 = None, None, k_all

    t_total = scores.shape[1]
    past_len = t_total - t_q
    q_pos = torch.arange(past_len, past_len + t_q, device=normed.device)[:, None]
    k_pos = torch.arange(t_total, device=normed.device)[None, :]
    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
    return scores, out_k_fp8, out_k_scale, out_k_bf16


def stable_topk_indices(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Select up to `topk` valid key indices per query row, breaking ties to lower key index.

    Invalid positions (`score == -inf`, i.e. future causal positions) are padded with `-1`.
    Returns int32 `[T_q, topk]`.
    """
    t_q, t_k = scores.shape
    out = torch.full((t_q, topk), -1, dtype=torch.int32, device=scores.device)
    if t_q == 0 or t_k == 0:
        return out
    k_take = min(topk, t_k)
    # Encode (float32 score order, inverted key index) into int64 for exact tie-break toward lower key id.
    # NaN / +-inf guard is handled via finite mask; canonicalize -0.0 -> +0.0 before bitcast.
    scores_f32 = scores.float()
    finite = torch.isfinite(scores_f32)
    safe_scores = torch.where(finite, scores_f32 + 0.0, torch.zeros_like(scores_f32))
    bits = safe_scores.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    key_ids = torch.arange(t_k, dtype=torch.int64, device=scores.device)[None, :]
    packed = (ordered << 32) | (t_k - 1 - key_ids)
    # Non-finite (-inf/NaN) entries get INT64_MIN (strictly below every finite float32, including -FLT_MAX).
    int64_min = torch.iinfo(torch.int64).min
    packed = torch.where(finite, packed, torch.full_like(packed, int64_min))
    top_packed = torch.topk(packed, k=k_take, dim=-1).values
    top_ids = (t_k - 1 - (top_packed & 0xFFFFFFFF)).to(torch.int32)
    top_valid = top_packed != int64_min
    out[:, :k_take] = torch.where(top_valid, top_ids, torch.full_like(top_ids, -1))
    return out


def dense_mqa_attention(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    *,
    sm_scale: float | None = None,
    q_block: int = 64,
    k_block: int = 1024,
) -> torch.Tensor:
    """Causal dense MQA attention over all causal KV positions (`0 .. past_len + i`).

    Uses bounded-memory tiled online softmax over `(q_block, k_block)` tiles so
    long-context prefills never materialize a full `[T_q, H_q, T_k]` score matrix.

    Args:
        q: `[T_q, H_q, D]` (D = 256)
        k_all: `[T_k, D]` (single KV head, `T_k >= T_q`, `past_len = T_k - T_q`)
        v_all: `[T_k, D]`

    Returns:
        `[T_q, H_q, D]` in `q.dtype`.
    """
    t_q, h_q, head_dim = q.shape
    scale = (head_dim ** -0.5) if sm_scale is None else float(sm_scale)
    if t_q == 0:
        return q.new_empty((0, h_q, head_dim))

    t_k = k_all.shape[0]
    if t_k < t_q:
        raise ValueError(f"dense_mqa_attention requires t_k ({t_k}) >= t_q ({t_q})")
    if q_block <= 0 or k_block <= 0:
        raise ValueError(f"dense_mqa_attention requires positive block sizes, got ({q_block}, {k_block})")

    past_len = t_k - t_q
    out = q.new_empty((t_q, h_q, head_dim))
    q_f32 = q.float()
    k_f32 = k_all.float()
    v_f32 = v_all.float()

    for q_start in range(0, t_q, q_block):
        q_end = min(t_q, q_start + q_block)
        q_blk = q_f32[q_start:q_end]
        b_q = q_end - q_start
        q_pos = torch.arange(past_len + q_start, past_len + q_end, device=q.device)[:, None]
        max_k = min(t_k, past_len + q_end)

        m_max = torch.full((b_q, h_q), float("-inf"), dtype=torch.float32, device=q.device)
        l_sum = torch.zeros((b_q, h_q), dtype=torch.float32, device=q.device)
        acc = torch.zeros((b_q, h_q, head_dim), dtype=torch.float32, device=q.device)

        for k_start in range(0, max_k, k_block):
            k_end = min(max_k, k_start + k_block)
            qk = torch.einsum("qhd,kd->qhk", q_blk, k_f32[k_start:k_end]) * scale
            if k_end > past_len + q_start:
                k_pos = torch.arange(k_start, k_end, device=q.device)[None, :]
                qk = qk.masked_fill((k_pos > q_pos)[:, None, :], float("-inf"))
            tile_max = qk.max(dim=-1).values
            new_max = torch.maximum(m_max, tile_max)
            safe_max = torch.where(torch.isinf(new_max), torch.zeros_like(new_max), new_max)
            alpha = torch.where(
                torch.isinf(m_max),
                torch.zeros_like(m_max),
                torch.exp(m_max - safe_max),
            )
            p_tile = torch.exp(qk - safe_max[:, :, None])
            acc = acc * alpha[:, :, None] + torch.einsum("qhk,kd->qhd", p_tile, v_f32[k_start:k_end])
            l_sum = l_sum * alpha + p_tile.sum(dim=-1)
            m_max = new_max

        out[q_start:q_end] = (acc / l_sum[:, :, None]).to(q.dtype)

    return out


def sparse_mqa_attention(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    q_block: int = 256,
) -> torch.Tensor:
    """Sparse MQA attention over selected `topk_indices` (`-1` padded).

    Processes queries in bounded `q_block` row chunks (bitwise identical across chunk
    sizes since query rows are independent) so long-context prefills with `topk=2048`
    do not materialize a multi-gigabyte `[T_q, topk, D]` gather tensor all at once.

    Args:
        q: `[T_q, H_q, D]` (D = 256)
        k_all: `[T_k, D]` (single KV head, BF16 or dequantized from FP8 528B rows)
        v_all: `[T_k, D]`
        topk_indices: `[T_q, K]` int32 (`>= 0` valid, `-1` invalid)

    Returns:
        `[T_q, H_q, D]` in `q.dtype`.
    """
    t_q, h_q, head_dim = q.shape
    scale = (head_dim ** -0.5) if sm_scale is None else float(sm_scale)
    if t_q == 0:
        return q.new_empty((0, h_q, head_dim))
    if q_block <= 0:
        raise ValueError(f"sparse_mqa_attention requires positive q_block, got {q_block}")

    t_k = k_all.shape[0]
    if t_k == 0:
        return torch.zeros((t_q, h_q, head_dim), dtype=q.dtype, device=q.device)
    k_clamp_max = t_k - 1
    out = q.new_empty((t_q, h_q, head_dim))

    for start in range(0, t_q, q_block):
        end = min(t_q, start + q_block)
        idx_blk = topk_indices[start:end]
        valid = (idx_blk >= 0) & (idx_blk < t_k)  # [B_q, K]
        safe_idx = idx_blk.clamp(min=0, max=k_clamp_max).long()

        k_sel = k_all[safe_idx].float()  # [B_q, K, D]
        v_sel = v_all[safe_idx].float()  # [B_q, K, D]
        qk = torch.einsum("qhd,qkd->qhk", q[start:end].float(), k_sel) * scale
        qk = qk.masked_fill(~valid[:, None, :], float("-inf"))

        has_any = valid.any(dim=-1, keepdim=True)  # [B_q, 1]
        max_l = qk.amax(dim=-1, keepdim=True)
        safe_max = torch.where(torch.isfinite(max_l), max_l, torch.zeros_like(max_l))
        exp_scores = torch.where(valid[:, None, :], torch.exp(qk - safe_max), torch.zeros_like(qk))
        denom = exp_scores.sum(dim=-1, keepdim=True).clamp_min(1e-38)
        probs = torch.where(has_any[:, :, None], exp_scores / denom, torch.zeros_like(exp_scores))
        # Match `sparse_mqa_triton.py:118`: reference stays exact FP32 -> q.dtype.
        out[start:end] = torch.einsum("qhk,qkd->qhd", probs, v_sel).to(q.dtype)

    return out


# ---------------------------------------------------------------------------
# Sigmoid Load-Balancing Router
# ---------------------------------------------------------------------------

def sigmoid_bias_keys(
    router_logits: torch.Tensor,
    router_biases: torch.Tensor | None,
    bias_space: Literal["score", "logit"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(scores, keys)`: FP32 sigmoid scores and the ranking keys `sigmoid_bias_routing` selects by,
    with the load-balancing bias in `"logit"` (Flash) or `"score"` (Nano) space."""
    logits = router_logits.float()
    scores = torch.sigmoid(logits)
    if router_biases is None:
        return scores, scores
    bias = router_biases.float()
    if bias_space == "logit":
        return scores, logits + bias
    if bias_space == "score":
        return scores, scores + bias
    raise ValueError(f"Unsupported bias_space={bias_space!r}")


def sigmoid_bias_routing(
    router_logits: torch.Tensor,
    router_biases: torch.Tensor | None,
    topk: int,
    routed_scale: float,
    bias_space: Literal["score", "logit"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ML5 `NORMALIZED_SIGMOID` routing in `"score"` (Nano) or `"logit"` (Flash) bias space.

    Matches `moe.py:sigmoid_bias_topk` & `sigmoid_bias_routing` including deterministic
    lower-expert-id tie-breaking.
    """
    logits = router_logits.float()
    scores, keys = sigmoid_bias_keys(logits, router_biases, bias_space)

    num_experts = logits.shape[-1]
    # Exact tie-break to lower expert ID matching `_sigmoid_bias_topk_kernel` (`moe.py:76-78`).
    keys_clean = torch.where(torch.isnan(keys), torch.full_like(keys, float("inf")), keys)
    bits = keys_clean.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    cols = torch.arange(num_experts, dtype=torch.int64, device=logits.device)[None, :]
    packed = (ordered << 32) | (num_experts - 1 - cols)
    top_packed = torch.topk(packed, k=topk, dim=-1).values
    topk_ids = (num_experts - 1 - (top_packed & 0xFFFFFFFF)).to(torch.int32)

    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)) * float(routed_scale)
    return topk_weights, topk_ids


# ---------------------------------------------------------------------------
# Pixtral 30L Vision Helpers (2D RoPE + 2x2 Spatial Patch Merge)
# ---------------------------------------------------------------------------

def pixtral_freqs_cis_2d(
    head_dim: int,
    height: int,
    width: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Precompute Pixtral 2D complex RoPE frequencies of shape `[height, width, head_dim // 2, 2]` (cos, sin).

    Matches `vllm/model_executor/models/pixtral.py:precompute_freqs_cis_2d`.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    h = torch.arange(height, dtype=torch.float32, device=device)
    w = torch.arange(width, dtype=torch.float32, device=device)
    freqs_h = torch.outer(h, freqs[::2])
    freqs_w = torch.outer(w, freqs[1::2])
    angles = torch.cat(
        [
            freqs_h[:, None, :].expand(height, width, -1),
            freqs_w[None, :, :].expand(height, width, -1),
        ],
        dim=-1,
    )
    return torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)


def apply_pixtral_rotary_2d(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D rotary embeddings to `[B, N, H, D]` using `[N, D // 2, 2]` `(cos, sin)`."""
    cos = freqs_cis[None, :, None, :, 0]
    sin = freqs_cis[None, :, None, :, 1]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xr = x.float().reshape(*x.shape[:-1], -1, 2)
        re, im = xr[..., 0], xr[..., 1]
        out = torch.stack((re * cos - im * sin, re * sin + im * cos), dim=-1)
        return out.flatten(-2).to(x.dtype)

    return _rot(xq), _rot(xk)


def pixtral_patch_merge(
    x: torch.Tensor,
    image_sizes: list[tuple[int, int]],
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Channel-major 2D spatial unfold matching `pixtral.py:PatchMerger.permute`.

    Args:
        x: `[N_patches, D]`
        image_sizes: list of `(h_patches, w_patches)` per image

    Returns:
        `[N_patches / m^2, D * m^2]`.
    """
    m = spatial_merge_size
    d = x.shape[-1]
    chunks = x.split([h * w for h, w in image_sizes], dim=0)
    merged: list[torch.Tensor] = []
    for tokens, (h, w) in zip(chunks, image_sizes, strict=True):
        if h % m != 0 or w % m != 0:
            raise ValueError(f"Patch grid {(h, w)} not divisible by spatial_merge_size={m}")
        grid = tokens.reshape(h, w, d).permute(2, 0, 1).unsqueeze(0)  # [1, D, h, w]
        unfolded = F.unfold(grid, kernel_size=m, stride=m)            # [1, D*m*m, (h/m)*(w/m)]
        merged.append(unfolded[0].transpose(0, 1).contiguous())
    return torch.cat(merged, dim=0)
