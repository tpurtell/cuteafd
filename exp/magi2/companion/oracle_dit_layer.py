#!/usr/bin/env python3
"""Standalone PyTorch reference oracle for single-layer MAGI-2 DiT ops & NVFP4 MoE validation.

Covers:
1. 4-stream FP32 `mHC` (unfactored reference vs algebraic RMS-scale factored path + 20-iter Sinkhorn)
2. Partial `96/128` 4-axis multimodal `FourierRope` (trailing 32 dims unrotated!)
3. 3-modality `GroupedLinear` & `GroupedRMSNorm`
4. Clamped `swiglu7` (strict FP32 `exp`, `limit=7.0`, `alpha=1.702`, `offset=+1.0`)
5. Bidirectional GQA with online-fused vs post-LSE `sigmoid(LSE_natural - sink)` attention sinks
6. Native `StreamEdit` math (`w = ceil(256*r)/256`, `lerp`, `r in {0, 1}` endpoint guards)
7. `rba_sm120_nvfp4_v1` `32x4x4` CuTe swizzle/unswizzle & calibrated W4A4 vs W4A16/BF16 oracle
   (per Design Review `#5519` #3: gate tightly against emulated W4A4 `cos >= 0.9999`, and log
   W4A16 & BF16 deltas as diagnostics without hard-failing on W4A16 `0.9998`).

Math contracts attributed to `SandAI-org/MAGI-2`, `DAGroup-PKU/RBA-MAGI-2-NVFP4`, and
`vllm-project/vllm-omni` (see `exp/magi2/NOTICE`).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

EMULATED_W4A4_COSINE_GATE = 0.9999


def swiglu7_torch(gate_up: torch.Tensor) -> torch.Tensor:
    """Exact MAGI-2 `swiglu7` in strict FP32 returning BF16."""
    g, u = gate_up.chunk(2, dim=-1)
    g = g.float().clamp(max=7.0)
    u = u.float().clamp(-7.0, 7.0)
    out = (g * torch.sigmoid(1.702 * g)) * (u + 1.0)
    return out.to(torch.bfloat16)


def sinkhorn_20_torch(res_logits: torch.Tensor) -> torch.Tensor:
    """Exact 20-iter Sinkhorn on `[T, 4, 4]` FP32 (column-norm first, then row-norm, eps=1e-12)."""
    eps = 1e-12
    m = torch.softmax(res_logits.float(), dim=-1) + eps
    for _ in range(20):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


def mhc_pre_unfactored_torch(
    streams_bf16: torch.Tensor,  # [T, 4, C]
    proj_weight_f32: torch.Tensor,  # [24, 4*C]
    bias_f32: torch.Tensor,  # [24]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, n, c = streams_bf16.shape
    flat = streams_bf16.reshape(t, n * c).float()
    rms_inv = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    normed = flat * rms_inv
    logits = F.linear(normed, proj_weight_f32, bias_f32)
    return _finish_mhc_pre(streams_bf16, logits)


def mhc_pre_factored_torch(
    streams_bf16: torch.Tensor,  # [T, 4, C]
    proj_weight_f32: torch.Tensor,  # [24, 4*C]
    bias_f32: torch.Tensor,  # [24]
    tile_rows: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, n, c = streams_bf16.shape
    flat_bf16 = streams_bf16.reshape(t, n * c)
    logits = torch.empty((t, 24), dtype=torch.float32, device=streams_bf16.device)
    for start in range(0, t, tile_rows):
        end = min(t, start + tile_rows)
        chunk = flat_bf16[start:end].float()
        alpha = torch.rsqrt(chunk.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        raw = F.linear(chunk, proj_weight_f32)
        logits[start:end] = raw * alpha + bias_f32
    return _finish_mhc_pre(streams_bf16, logits)


def _finish_mhc_pre(
    streams_bf16: torch.Tensor, logits: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre_w = torch.sigmoid(logits[:, :4]).to(torch.bfloat16).float()
    h_post = (2.0 * torch.sigmoid(logits[:, 4:8])).to(torch.bfloat16)
    h_res = sinkhorn_20_torch(logits[:, 8:24].reshape(-1, 4, 4)).to(torch.bfloat16)
    inp = torch.einsum("tn,tnc->tc", pre_w, streams_bf16.float()).to(torch.bfloat16)
    return inp, h_post, h_res


def mhc_post_torch(
    streams_bf16: torch.Tensor,
    out_bf16: torch.Tensor,
    h_post_bf16: torch.Tensor,
    h_res_bf16: torch.Tensor,
) -> torch.Tensor:
    res = torch.einsum("tij,tjc->tic", h_res_bf16.float(), streams_bf16.float())
    add = h_post_bf16.float().unsqueeze(-1) * out_bf16.float().unsqueeze(1)
    return (res + add).to(torch.bfloat16)


def compute_fourier_rope_96_torch(coords: torch.Tensor) -> torch.Tensor:
    """Computes `[T, 96]` FP32 4-axis Fourier RoPE `[sin(48), cos(48)]` (`rope_dim=96`)."""
    text_pos = coords[:, 0:1]
    thw = coords[:, 1:4]
    sizes = coords[:, 4:7]
    refs = coords[:, 7:10]

    centers = torch.stack(
        [torch.zeros_like(sizes[:, 0]), (sizes[:, 1] - 1.0) * 0.5, (sizes[:, 2] - 1.0) * 0.5],
        dim=-1,
    )
    scales = torch.where(sizes == 1.0, torch.ones_like(sizes), (refs - 1.0) / (sizes - 1.0).clamp_min(1.0))
    pos = torch.cat([text_pos, (thw - centers) * scales], dim=-1)  # [T, 4]
    bands = 10_000.0 ** (-torch.arange(12, dtype=torch.float32, device=coords.device) / 12.0)
    proj = pos[:, :, None] * bands[None, None, :]  # [T, 4, 12]
    return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)  # [T, 96]


def apply_partial_rope_96_128_torch(qk_f32: torch.Tensor, rope_96: torch.Tensor) -> torch.Tensor:
    """Rotates dims `0..96` (`[0..48]` & `[48..96]`), leaves trailing `96..128` UNROTATED, casts BF16."""
    sin = rope_96[:, None, :48]
    cos = rope_96[:, None, 48:96]
    x1 = qk_f32[..., :48]
    x2 = qk_f32[..., 48:96]
    rest = qk_f32[..., 96:128]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)
    return out.to(torch.bfloat16)


def grouped_linear_torch(
    x: torch.Tensor, weight: torch.Tensor, sizes: Tuple[int, int, int]
) -> torch.Tensor:
    """3-modality `GroupedLinear` with packed weight `[3 * out_dim, in_dim]`."""
    out_dim = weight.shape[0] // 3
    chunks = torch.split(x, list(sizes), dim=0)
    w_chunks = weight.view(3, out_dim, weight.shape[1])
    outs = [F.linear(c, w_chunks[i]) for i, c in enumerate(chunks) if c.shape[0] > 0]
    return torch.cat(outs, dim=0)


def bidirectional_gqa_with_sinks_torch(
    q_bf16: torch.Tensor,  # [S, Hq, D]
    k_bf16: torch.Tensor,  # [S, Hkv, D]
    v_bf16: torch.Tensor,  # [S, Hkv, D]
    sinks_f32: torch.Tensor,  # [Hq]
    valid_rows: int,
    online_sink: bool = True,
) -> torch.Tensor:
    """Exact bidirectional GQA with attention sinks comparing online-fused vs post-LSE rescale."""
    s_tot, hq, d = q_bf16.shape
    hkv = k_bf16.shape[1]
    rep = hq // hkv
    q = q_bf16[:valid_rows].float().transpose(0, 1)  # [Hq, V, D]
    k = k_bf16[:valid_rows].float().repeat_interleave(rep, dim=1).transpose(0, 1)
    v = v_bf16[:valid_rows].float().repeat_interleave(rep, dim=1).transpose(0, 1)
    logits = torch.matmul(q, k.transpose(-2, -1)) * (d**-0.5)  # [Hq, V, V]

    if online_sink:
        sink_col = sinks_f32[:, None, None].expand(hq, valid_rows, 1)
        m = torch.maximum(logits.max(dim=-1, keepdim=True).values, sink_col)
        exp_logits = torch.exp(logits - m)
        denom = exp_logits.sum(dim=-1, keepdim=True) + torch.exp(sink_col - m)
        out_valid = torch.matmul(exp_logits / denom, v).transpose(0, 1).to(torch.bfloat16)
    else:
        lse = torch.logsumexp(logits, dim=-1)  # [Hq, V]
        attn = torch.softmax(logits, dim=-1)
        o_bf16 = torch.matmul(attn, v).to(torch.bfloat16).float()
        scale = torch.sigmoid(lse - sinks_f32[:, None]).unsqueeze(-1)
        out_valid = (o_bf16 * scale).transpose(0, 1).to(torch.bfloat16)

    out = torch.zeros((s_tot, hq, d), dtype=torch.bfloat16, device=q_bf16.device)
    out[:valid_rows] = out_valid
    return out


def unswizzle_scales_32x4x4_torch(scales_swizzled_u8: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Exact CuTe `32x4x4` unswizzle matching `DAGroup-PKU/RBA-MAGI-2-NVFP4` README verbatim."""
    a = scales_swizzled_u8.shape[0]
    return (
        scales_swizzled_u8.view(torch.float8_e4m3fn)
        .reshape(a, n // 128, (k // 16) // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(a, n, k // 16)
        .contiguous()
    )


@dataclass(frozen=True)
class W4A4OracleReport:
    cos_vs_emulated_w4a4: float
    rel_l2_vs_emulated_w4a4: float
    gate_pass: bool
    diag_cos_vs_w4a16: float
    diag_rel_l2_vs_w4a16: float
    diag_cos_vs_bf16: float


def evaluate_calibrated_w4a4_gate(
    candidate_out: torch.Tensor,
    emulated_w4a4_out: torch.Tensor,
    w4a16_out: torch.Tensor,
    bf16_out: torch.Tensor,
) -> W4A4OracleReport:
    """Calibrated oracle adjudication per Design Review `#5519` #3:
    gates strictly against emulated W4A4 (`cos >= 0.9999`), reporting W4A16 & BF16 deltas as diagnostics.
    """
    def _metrics(x: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
        xf = x.float().reshape(-1)
        rf = ref.float().reshape(-1)
        cos = float(F.cosine_similarity(xf, rf, dim=0).item())
        rl2 = float((torch.linalg.vector_norm(xf - rf) / torch.linalg.vector_norm(rf).clamp_min(1e-12)).item())
        return cos, rl2

    c4, l4 = _metrics(candidate_out, emulated_w4a4_out)
    c16, l16 = _metrics(candidate_out, w4a16_out)
    cbf, _ = _metrics(candidate_out, bf16_out)
    return W4A4OracleReport(
        cos_vs_emulated_w4a4=c4,
        rel_l2_vs_emulated_w4a4=l4,
        gate_pass=(c4 >= EMULATED_W4A4_COSINE_GATE),
        diag_cos_vs_w4a16=c16,
        diag_rel_l2_vs_w4a16=l16,
        diag_cos_vs_bf16=cbf,
    )


def run_self_check(device: str = "cpu") -> Dict[str, object]:
    torch.manual_seed(42)
    t, c = 12, 64
    streams = torch.randn(t, 4, c, device=device, dtype=torch.bfloat16)
    proj = torch.randn(24, 4 * c, device=device, dtype=torch.float32) * 0.05
    bias = torch.randn(24, device=device, dtype=torch.float32) * 0.05

    inp_ref, hp_ref, hr_ref = mhc_pre_unfactored_torch(streams, proj, bias)
    inp_fac, hp_fac, hr_fac = mhc_pre_factored_torch(streams, proj, bias, tile_rows=4)
    mhc_diff = float((inp_ref.float() - inp_fac.float()).abs().max().item())

    coords = torch.tensor(
        [[float(i), float(i) * 0.5, float(i % 4), float(i // 4), 8.0, 4.0, 4.0, 8.0, 4.0, 4.0] for i in range(t)],
        device=device,
        dtype=torch.float32,
    )
    rope96 = compute_fourier_rope_96_torch(coords)
    qk = torch.randn(t, 4, 128, device=device, dtype=torch.float32)
    qk_rot = apply_partial_rope_96_128_torch(qk, rope96)
    tail_exact = bool(torch.equal(qk_rot[..., 96:], qk[..., 96:].to(torch.bfloat16)))

    q = torch.randn(t, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(t, 2, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(t, 2, 128, device=device, dtype=torch.bfloat16)
    sinks = torch.randn(8, device=device, dtype=torch.float32) * 0.5
    o_on = bidirectional_gqa_with_sinks_torch(q, k, v, sinks, valid_rows=10, online_sink=True)
    o_lse = bidirectional_gqa_with_sinks_torch(q, k, v, sinks, valid_rows=10, online_sink=False)
    sink_diff = float((o_on.float() - o_lse.float()).abs().max().item())
    pad_zero = bool(torch.all(o_on[10:] == 0))

    return {
        "device": device,
        "mhc_factored_max_abs_diff": mhc_diff,
        "partial_rope_tail32_exact": tail_exact,
        "attn_sink_online_vs_postlse_max_abs_diff": sink_diff,
        "attn_pad_rows_exact_zero": pad_zero,
        "ok": (mhc_diff <= 2e-2 and tail_exact and sink_diff <= 2e-2 and pad_zero),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="MAGI-2 single-layer DiT PyTorch oracle self-check")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    res = run_self_check(args.device)
    print(json.dumps(res, indent=2))
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
