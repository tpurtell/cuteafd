"""CPU-verifiable (and GPU-ready) PyTorch Numerical Accuracy Oracle for Blackwell FP8 /
SageAttention2++ Smooth-K & NVFP4 Q/K/V Transport + Bidirectional GQA Attention,
plus CPU unit verification for `oracle_moe.py`'s SM120-verified `a4()` device-divisor patch.

Runs strictly on CPU by default (zero GPU calls!). Set `MAGI2_RUN_GPU_ORACLE=1` on a healthy
SM120/SM121 host to additionally compile and verify `magi2_quant_attn.cu` live on CUDA.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import pytest
import torch
import torch.nn.functional as F

F8_E4M3 = torch.float8_e4m3fn
BF16 = torch.bfloat16
E2M1_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def smooth_k_mean_ref(k_bf16: torch.Tensor, valid_rows: int) -> torch.Tensor:
    """Computes FP32 per-head channel mean over valid rows: `[num_heads, head_dim]`."""
    if valid_rows <= 0:
        return torch.zeros(k_bf16.shape[1:], dtype=torch.float32, device=k_bf16.device)
    return k_bf16[:valid_rows].float().mean(dim=0)


def quant_qkv_fp8_e4m3_ref(
    src_bf16: torch.Tensor,
    valid_rows: int,
    block_size: int = 128,
    channel_mean_f32: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference FP8 E4M3FN per-block pack matching `magi2_quant_qkv_fp8_e4m3_bf16`."""
    rows, num_heads, head_dim = src_bf16.shape
    assert head_dim % block_size == 0
    blocks_per_head = head_dim // block_size
    x = src_bf16.float()
    if channel_mean_f32 is not None:
        x = x - channel_mean_f32[None, :, :]
    x_blk = x.reshape(rows, num_heads, blocks_per_head, block_size)
    max_abs = x_blk.abs().amax(dim=-1)
    scales = max_abs / x_blk.new_full((1,), 448.0)
    scales[valid_rows:] = 0.0
    safe_scales = torch.where(scales > 0.0, scales, torch.ones_like(scales))
    q_f32 = torch.where(scales.unsqueeze(-1) > 0.0, x_blk / safe_scales.unsqueeze(-1), 0.0)
    q_fp8 = q_f32.clamp(-448.0, 448.0).to(F8_E4M3).reshape(rows, num_heads, head_dim)
    if valid_rows < rows:
        q_fp8 = q_fp8.clone()
        q_fp8.view(torch.uint8)[valid_rows:] = 0
    return q_fp8, scales


def dequant_qkv_fp8_e4m3_ref(
    src_fp8: torch.Tensor,
    scales_f32: torch.Tensor,
    valid_rows: int,
    block_size: int = 128,
    channel_mean_f32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference FP8 E4M3FN per-block unpack matching `magi2_dequant_qkv_fp8_e4m3_bf16`."""
    rows, num_heads, head_dim = src_fp8.shape
    blocks_per_head = head_dim // block_size
    x = src_fp8.float().reshape(rows, num_heads, blocks_per_head, block_size)
    deq = (x * scales_f32.unsqueeze(-1)).reshape(rows, num_heads, head_dim)
    if channel_mean_f32 is not None:
        deq = deq + channel_mean_f32[None, :, :]
    out = deq.to(BF16)
    if valid_rows < rows:
        out = out.clone()
        out[valid_rows:] = 0
    return out


def quant_qkv_nvfp4_ref(
    src_bf16: torch.Tensor,
    valid_rows: int,
    channel_mean_f32: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference Blackwell NVFP4 (`E2M1` + `UE4M3` block-16 + per-head FP32 outer `d`)
    matching `magi2_quant_qkv_nvfp4_bf16` and `oracle_moe.py`'s exact device-divisor RNE rules."""
    rows, num_heads, head_dim = src_bf16.shape
    assert head_dim % 16 == 0
    num_groups = head_dim // 16
    x = src_bf16.float()
    if channel_mean_f32 is not None:
        x = x - channel_mean_f32[None, :, :]
    x_grp = x.reshape(rows, num_heads, num_groups, 16)
    bmax = x_grp.abs().amax(dim=-1)  # [rows, heads, groups]
    row_max = bmax.amax(dim=-1)  # [rows, heads]
    outer_d = (row_max / x.new_full((1,), 2688.0)).clamp_min(2.0**-126)

    s_raw = ((bmax / outer_d.unsqueeze(-1)) / x.new_full((1,), 6.0)).clamp(0.0, 448.0)
    s_fp8 = s_raw.to(F8_E4M3)
    s_bytes = s_fp8.view(torch.uint8) & 0x7F
    s_val = s_bytes.view(F8_E4M3).float()

    z = torch.where(
        s_val.unsqueeze(-1) > 0.0,
        (x_grp / outer_d.unsqueeze(-1).unsqueeze(-1)) / s_val.unsqueeze(-1).clamp_min(1e-38),
        0.0,
    )
    table = E2M1_TABLE.to(device=x.device)
    midpoint = (table[1:] + table[:-1]) * 0.5
    az = z.abs().clamp_max(6.0)
    code = torch.bucketize(az, midpoint)
    ties = (code < 7) & (midpoint[code.clamp_max(6)] == az)
    code = code + (ties & ((code % 2) == 1)).long()
    sign = torch.where((code > 0) & torch.signbit(z), 8, 0)
    nibbles = (sign | code).to(torch.uint8).reshape(rows, num_heads, head_dim // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)

    if valid_rows < rows:
        packed = packed.clone()
        s_bytes = s_bytes.clone()
        outer_d = outer_d.clone()
        packed[valid_rows:] = 0
        s_bytes[valid_rows:] = 0
        outer_d[valid_rows:] = 0.0
    return packed, s_bytes, outer_d


def dequant_qkv_nvfp4_ref(
    src_nvfp4: torch.Tensor,
    block_scales_ue4m3: torch.Tensor,
    outer_scales_f32: torch.Tensor,
    valid_rows: int,
    channel_mean_f32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference Blackwell NVFP4 unpack matching `magi2_dequant_qkv_nvfp4_bf16`."""
    rows, num_heads, half_dim = src_nvfp4.shape
    head_dim = half_dim * 2
    num_groups = head_dim // 16
    lut = torch.cat([E2M1_TABLE, -E2M1_TABLE]).to(device=src_nvfp4.device)
    lo = (src_nvfp4 & 0x0F).long()
    hi = (src_nvfp4 >> 4).long()
    codes = torch.stack([lo, hi], dim=-1).reshape(rows, num_heads, num_groups, 16)
    scales = block_scales_ue4m3.view(F8_E4M3).float() * outer_scales_f32.unsqueeze(-1)
    deq = (lut[codes] * scales.unsqueeze(-1)).reshape(rows, num_heads, head_dim)
    if channel_mean_f32 is not None:
        deq = deq + channel_mean_f32[None, :, :]
    out = deq.to(BF16)
    if valid_rows < rows:
        out = out.clone()
        out[valid_rows:] = 0
    return out


def sink_shift_ref(
    q_bf16: torch.Tensor,
    k_mean_f32: torch.Tensor,
    sinks_f32: torch.Tensor,
    valid_rows: int,
) -> torch.Tensor:
    """Exact Smooth-K sink shift: `sinks_eff[t, h_q] = sinks[h_q] - (Q[t, h_q] . k_mean[h_kv]) / sqrt(d)`."""
    rows, hq, hd = q_bf16.shape
    hkv = k_mean_f32.shape[0]
    group = hq // hkv
    km_exp = k_mean_f32.repeat_interleave(group, dim=0)  # [hq, hd]
    dot = (q_bf16.float() * km_exp[None, :, :]).sum(dim=-1)
    eff = sinks_f32[None, :] - dot / math.sqrt(float(hd))
    if valid_rows < rows:
        eff = eff.clone()
        eff[valid_rows:] = 0.0
    return eff


def bidirectional_gqa_with_sinks_ref(
    q_bf16: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    sinks_f32: torch.Tensor,
    valid_rows: int,
) -> torch.Tensor:
    """Exact bidirectional GQA (`[rows, hq, d]` x `[rows, hkv, d]`) with per-head OR per-(row, head) sinks."""
    rows, hq, hd = q_bf16.shape
    hkv = k_bf16.shape[1]
    group = hq // hkv
    qf = q_bf16[:valid_rows].float().transpose(0, 1)  # [hq, V, d]
    kf = k_bf16[:valid_rows].float().repeat_interleave(group, dim=1).transpose(0, 1)  # [hq, V, d]
    vf = v_bf16[:valid_rows].float().repeat_interleave(group, dim=1).transpose(0, 1)  # [hq, V, d]
    logits = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(float(hd))  # [hq, V, V]
    if sinks_f32.ndim == 1:
        sink_col = sinks_f32[:, None, None].expand(hq, valid_rows, 1)
    else:
        sink_col = sinks_f32[:valid_rows].transpose(0, 1).unsqueeze(-1)  # [hq, V, 1]
    logits_aug = torch.cat([logits, sink_col], dim=-1)
    probs = torch.softmax(logits_aug, dim=-1)[..., :-1]
    out_valid = torch.matmul(probs, vf).transpose(0, 1).to(BF16)
    out = torch.zeros_like(q_bf16)
    out[:valid_rows] = out_valid
    return out


# =============================================================================
# CPU Pytest Oracle Suite (Zero GPU Calls!)
# =============================================================================


def test_fp8_e4m3_roundtrip_smooth_k_and_wire_compression():
    torch.manual_seed(1605)
    rows, valid, hq, hkv, hd = 72, 68, 64, 8, 128
    q = (torch.randn(rows, hq, hd, dtype=BF16) * 0.9).contiguous()
    # Inject strong SageAttention2++ channel outliers into K!
    outlier_bias = torch.randn(hkv, hd, dtype=torch.float32) * 8.0
    k = (torch.randn(rows, hkv, hd, dtype=torch.float32) * 0.6 + outlier_bias[None, :, :]).to(BF16)
    v = (torch.randn(rows, hkv, hd, dtype=BF16) * 0.8).contiguous()

    # Verify K128 & K64 block sizes for Q, V, and Smooth-K
    for block_size in (128, 64, 32):
        q_fp8, q_s = quant_qkv_fp8_e4m3_ref(q, valid, block_size=block_size)
        q_deq = dequant_qkv_fp8_e4m3_ref(q_fp8, q_s, valid, block_size=block_size)
        assert torch.all(q_deq[valid:] == 0)
        assert cosine_sim(q_deq[:valid], q[:valid]) >= 0.999

        k_mean = smooth_k_mean_ref(k, valid)
        k_fp8, k_s = quant_qkv_fp8_e4m3_ref(k, valid, block_size=block_size, channel_mean_f32=k_mean)
        k_deq = dequant_qkv_fp8_e4m3_ref(k_fp8, k_s, valid, block_size=block_size, channel_mean_f32=k_mean)
        assert torch.all(k_deq[valid:] == 0)
        cos_smooth = cosine_sim(k_deq[:valid], k[:valid])
        assert cos_smooth >= 0.9995, f"Smooth-K FP8 cos={cos_smooth}"

        # Compare Smooth-K vs unsmoothed K when heavy channel outliers are present
        k_fp8_raw, k_s_raw = quant_qkv_fp8_e4m3_ref(k, valid, block_size=block_size)
        k_deq_raw = dequant_qkv_fp8_e4m3_ref(k_fp8_raw, k_s_raw, valid, block_size=block_size)
        err_smooth = (k_deq[:valid].float() - k[:valid].float()).pow(2).mean().item()
        err_raw = (k_deq_raw[:valid].float() - k[:valid].float()).pow(2).mean().item()
        assert err_smooth < err_raw, "Smooth-K must strictly reduce MSE under channel outliers"

        v_fp8, v_s = quant_qkv_fp8_e4m3_ref(v, valid, block_size=block_size)
        v_deq = dequant_qkv_fp8_e4m3_ref(v_fp8, v_s, valid, block_size=block_size)
        assert cosine_sim(v_deq[:valid], v[:valid]) >= 0.999

    # Wire volume audit (K128): BF16 = 2.0 B/elem vs FP8 + 1 FP32 scale/128 = 1.03125 B/elem (~1.94x)
    bf16_bytes = q.numel() * 2
    q_fp8_128, q_s_128 = quant_qkv_fp8_e4m3_ref(q, valid, block_size=128)
    fp8_wire_bytes = q_fp8_128.numel() * 1 + q_s_128.numel() * 4
    ratio = bf16_bytes / fp8_wire_bytes
    assert ratio > 1.93, f"expected ~2x FP8 compression, got {ratio:.3f}x"


def test_nvfp4_roundtrip_bit_packing_and_wire_compression():
    torch.manual_seed(2026)
    rows, valid, hq, hd = 64, 60, 16, 128
    q = (torch.randn(rows, hq, hd, dtype=BF16) * 1.1).contiguous()
    # Include an all-zero valid row to check exact zero-row preservation
    q[0] = 0.0

    packed, scales, outer = quant_qkv_nvfp4_ref(q, valid)
    assert packed.shape == (rows, hq, hd // 2)
    assert scales.shape == (rows, hq, hd // 16)
    assert outer.shape == (rows, hq)
    # UE4M3FN invariant: sign bit clear and != 0x7F everywhere
    assert int(scales.amax().item()) < 127
    # Padding rows exact zero
    assert torch.all(packed[valid:] == 0)
    assert torch.all(scales[valid:] == 0)
    assert torch.all(outer[valid:] == 0.0)

    deq = dequant_qkv_nvfp4_ref(packed, scales, outer, valid)
    assert torch.all(deq[0] == 0)
    assert torch.all(deq[valid:] == 0)
    cos = cosine_sim(deq[1:valid], q[1:valid])
    assert cos >= 0.985, f"NVFP4 round-trip cosine too low: {cos:.5f}"

    # Wire volume audit: BF16 = 2.0 B/elem vs NVFP4 (0.5 + 1/16 + 4/128 = 0.59375 B/elem -> 3.37x!)
    bf16_bytes = q.numel() * 2
    nvfp4_bytes = packed.numel() + scales.numel() + outer.numel() * 4
    assert bf16_bytes / nvfp4_bytes > 3.35


def test_quantized_bidirectional_gqa_with_sinks_fp8_and_nvfp4_fidelity():
    torch.manual_seed(42)
    rows, valid, hq, hkv, hd = 64, 59, 64, 8, 128
    q = (torch.randn(rows, hq, hd, dtype=BF16) * 0.7).contiguous()
    # Realistic K with per-channel DC offset (SageAttention2++ Smooth-K scenario)
    k_dc = torch.randn(hkv, hd, dtype=torch.float32) * 3.5
    k = (torch.randn(rows, hkv, hd, dtype=torch.float32) * 0.7 + k_dc[None, :, :]).to(BF16)
    v = (torch.randn(rows, hkv, hd, dtype=BF16) * 0.7).contiguous()
    sinks = (torch.randn(hq, dtype=torch.float32) * 1.2 - 0.5).contiguous()

    # 1. Exact BF16 oracle
    ref_out = bidirectional_gqa_with_sinks_ref(q, k, v, sinks, valid)
    assert torch.all(ref_out[valid:] == 0)

    # 2. Prove Smooth-K + exact sink shift identity (unquantized K - k_mean with shifted sink == exact!)
    k_mean = smooth_k_mean_ref(k, valid)
    k_smooth_bf16 = (k.float() - k_mean[None, :, :]).to(BF16)
    sinks_eff = sink_shift_ref(q, k_mean, sinks, valid)
    smooth_exact = bidirectional_gqa_with_sinks_ref(q, k_smooth_bf16, v, sinks_eff, valid)
    cos_identity = cosine_sim(smooth_exact[:valid], ref_out[:valid])
    assert cos_identity >= 0.9999, f"Smooth-K sink-shift identity drift: {cos_identity}"

    # 3. SageAttention2++ FP8 E4M3 (K128) Q/K/V attention fidelity: MUST exceed cos >= 0.999!
    q_fp8, q_s = quant_qkv_fp8_e4m3_ref(q, valid, block_size=128)
    k_fp8, k_s = quant_qkv_fp8_e4m3_ref(k, valid, block_size=128, channel_mean_f32=k_mean)
    v_fp8, v_s = quant_qkv_fp8_e4m3_ref(v, valid, block_size=128)

    q_fp8_deq = dequant_qkv_fp8_e4m3_ref(q_fp8, q_s, valid, block_size=128)
    # Run in Smooth-K domain directly using shifted sinks (exact SageAttention2++ contract!)
    k_fp8_smooth = dequant_qkv_fp8_e4m3_ref(k_fp8, k_s, valid, block_size=128, channel_mean_f32=None)
    v_fp8_deq = dequant_qkv_fp8_e4m3_ref(v_fp8, v_s, valid, block_size=128)
    sinks_eff_fp8 = sink_shift_ref(q_fp8_deq, k_mean, sinks, valid)
    fp8_out = bidirectional_gqa_with_sinks_ref(q_fp8_deq, k_fp8_smooth, v_fp8_deq, sinks_eff_fp8, valid)
    assert torch.all(fp8_out[valid:] == 0)
    fp8_cos = cosine_sim(fp8_out[:valid], ref_out[:valid])
    assert fp8_cos >= 0.999, f"FP8 attention cosine {fp8_cos:.6f} < 0.999"

    # 4. Blackwell NVFP4 Q/K/V attention fidelity: clean bounded accuracy (cos >= 0.985)
    q_p4, q_s4, q_d4 = quant_qkv_nvfp4_ref(q, valid)
    k_p4, k_s4, k_d4 = quant_qkv_nvfp4_ref(k, valid, channel_mean_f32=k_mean)
    v_p4, v_s4, v_d4 = quant_qkv_nvfp4_ref(v, valid)

    q_4_deq = dequant_qkv_nvfp4_ref(q_p4, q_s4, q_d4, valid)
    k_4_smooth = dequant_qkv_nvfp4_ref(k_p4, k_s4, k_d4, valid, channel_mean_f32=None)
    v_4_deq = dequant_qkv_nvfp4_ref(v_p4, v_s4, v_d4, valid)
    sinks_eff_4 = sink_shift_ref(q_4_deq, k_mean, sinks, valid)
    nvfp4_out = bidirectional_gqa_with_sinks_ref(q_4_deq, k_4_smooth, v_4_deq, sinks_eff_4, valid)
    assert torch.all(nvfp4_out[valid:] == 0)
    assert torch.isfinite(nvfp4_out).all()
    nvfp4_cos = cosine_sim(nvfp4_out[:valid], ref_out[:valid])
    assert nvfp4_cos >= 0.985, f"NVFP4 attention cosine {nvfp4_cos:.6f} < 0.985"


def test_oracle_moe_a4_device_divisor_patch_cpu():
    """Verifies Codex's SM120-verified `oracle-div.patch` in `exp/magi2/tools/oracle_moe.py` on CPU:
    device-tensor divisors (`peak.new_full((1,), 2688.)` and `6.`) preserve exact FP32 division
    at E4M3/E2M1 midpoints without scalar reciprocal rounding drift."""
    oracle_path = Path(__file__).resolve().parents[2] / "tools" / "oracle_moe.py"
    spec = importlib.util.spec_from_file_location("magi2_oracle_moe", oracle_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(7)
    x = torch.randn(17, 512, dtype=BF16) * 1.5
    # Verify exact dynamic-d and fixed-d2=1/32 paths on CPU
    q_dyn, d_dyn = mod.a4(x, fixed=False)
    assert q_dyn.shape == (17, 512) and d_dyn.shape == (17, 1)
    assert torch.isfinite(q_dyn).all() and torch.isfinite(d_dyn).all()
    recon_dyn = q_dyn * d_dyn
    assert cosine_sim(recon_dyn, x.float()) >= 0.985

    q_fix, d_fix = mod.a4(x, fixed=True)
    assert torch.allclose(d_fix, torch.full((17, 1), 1.0 / 32.0))
    assert cosine_sim(q_fix * d_fix, x.float()) >= 0.985

    # Explicit exact midpoint test: x = 6 * 448 * d where scalar 1/6 reciprocal can differ from /6.0!
    exact_row = torch.zeros(1, 512, dtype=torch.float32)
    exact_row[0, :16] = torch.tensor(
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, -6.0]
    ) * (1.0 / 32.0)
    q_mid, d_mid = mod.a4(exact_row, fixed=True)
    recon_mid = (q_mid * d_mid)[0, :16] * 32.0
    # E2M1 tie-to-even expected values: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5.0->4
    expected_e2m1 = torch.tensor(
        [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 6.0, -6.0]
    )
    torch.testing.assert_close(recon_mid, expected_e2m1, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    os.environ.get("MAGI2_RUN_GPU_ORACLE", "0") != "1",
    reason="GPU oracle explicitly gated by MAGI2_RUN_GPU_ORACLE=1 (CPU-only verification mode)",
)
def test_cuda_quant_attn_kernels_live_gpu():
    """Live SM120/SM121 CUDA kernel verification (runs only when MAGI2_RUN_GPU_ORACLE=1)."""
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)
    sm = major * 10 + minor
    cu_path = Path(__file__).resolve().parent / "magi2_quant_attn.cu"
    with tempfile.TemporaryDirectory(prefix="magi2_quant_attn_gpu_") as td:
        so_path = Path(td) / "libmagi2_quant_attn.so"
        proc = subprocess.run(
            [
                "nvcc",
                "-O3",
                "--std=c++17",
                "-shared",
                "-Xcompiler",
                "-fPIC,-Wall,-Wextra",
                f"-gencode=arch=compute_{sm},code=sm_{sm}",
                "-o",
                str(so_path),
                str(cu_path),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        lib = ctypes.CDLL(str(so_path))
        vp, i32, i64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
        lib.magi2_smooth_k_mean_bf16.argtypes = [vp, vp, i64, i64, i32, i32, vp]
        lib.magi2_quant_qkv_fp8_e4m3_bf16.argtypes = [vp, vp, vp, vp, i64, i64, i32, i32, i32, vp]
        lib.magi2_dequant_qkv_fp8_e4m3_bf16.argtypes = [vp, vp, vp, vp, i64, i64, i32, i32, i32, vp]
        lib.magi2_quant_qkv_nvfp4_bf16.argtypes = [vp, vp, vp, vp, vp, i64, i64, i32, i32, vp]
        lib.magi2_dequant_qkv_nvfp4_bf16.argtypes = [vp, vp, vp, vp, vp, i64, i64, i32, i32, vp]
        lib.magi2_quant_attn_sink_shift_f32.argtypes = [vp, vp, vp, vp, i64, i64, i32, i32, i32, vp]

        stream = vp(torch.cuda.current_stream(dev).cuda_stream)
        rows, valid, hq, hkv, hd = 128, 121, 64, 8, 128
        q = torch.randn(rows, hq, hd, device=dev, dtype=BF16).contiguous()
        k = (torch.randn(rows, hkv, hd, device=dev, dtype=torch.float32) + 4.0).to(BF16).contiguous()
        sinks = torch.randn(hq, device=dev, dtype=torch.float32).contiguous()

        k_mean = torch.empty(hkv, hd, device=dev, dtype=torch.float32)
        assert lib.magi2_smooth_k_mean_bf16(k.data_ptr(), k_mean.data_ptr(), rows, valid, hkv, hd, stream) == 0
        k_fp8 = torch.empty(rows, hkv, hd, device=dev, dtype=torch.uint8)
        k_sc = torch.empty(rows, hkv, 1, device=dev, dtype=torch.float32)
        assert lib.magi2_quant_qkv_fp8_e4m3_bf16(
            k.data_ptr(), k_mean.data_ptr(), k_fp8.data_ptr(), k_sc.data_ptr(), rows, valid, hkv, hd, 128, stream
        ) == 0
        k_deq = torch.empty_like(k)
        assert lib.magi2_dequant_qkv_fp8_e4m3_bf16(
            k_fp8.data_ptr(), k_sc.data_ptr(), k_mean.data_ptr(), k_deq.data_ptr(), rows, valid, hkv, hd, 128, stream
        ) == 0
        q_p4 = torch.empty(rows, hq, hd // 2, device=dev, dtype=torch.uint8)
        q_s4 = torch.empty(rows, hq, hd // 16, device=dev, dtype=torch.uint8)
        q_d4 = torch.empty(rows, hq, device=dev, dtype=torch.float32)
        assert lib.magi2_quant_qkv_nvfp4_bf16(
            q.data_ptr(), 0, q_p4.data_ptr(), q_s4.data_ptr(), q_d4.data_ptr(), rows, valid, hq, hd, stream
        ) == 0
        q_deq = torch.empty_like(q)
        assert lib.magi2_dequant_qkv_nvfp4_bf16(
            q_p4.data_ptr(), q_s4.data_ptr(), q_d4.data_ptr(), 0, q_deq.data_ptr(), rows, valid, hq, hd, stream
        ) == 0
        sinks_eff = torch.empty(rows, hq, device=dev, dtype=torch.float32)
        assert lib.magi2_quant_attn_sink_shift_f32(
            q.data_ptr(), k_mean.data_ptr(), sinks.data_ptr(), sinks_eff.data_ptr(), rows, valid, hq, hkv, hd, stream
        ) == 0
        torch.cuda.synchronize(dev)

        assert cosine_sim(k_deq[:valid], k[:valid]) >= 0.999
        assert cosine_sim(q_deq[:valid], q[:valid]) >= 0.985
        torch.testing.assert_close(sinks_eff[:valid], sink_shift_ref(q, k_mean, sinks, valid)[:valid], atol=1e-4, rtol=1e-4)
