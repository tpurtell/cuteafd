#!/usr/bin/env python3
"""Real SM120 GPU Numerical Oracle for ALL 11 MAGI-2 DiT CUDA Kernels (`magi2_ops.cu`).

Compiles `exp/magi2/native/cuda/magi2_ops.cu` into a shared library targeting the active GPU
(SM120 on RTX PRO 6000 Max-Q) and compares every C-ABI kernel against independent PyTorch
FP32/BF16 reference math on realistic MAGI-2 dimensions, edge cases, poison-filled outputs,
and >2^31-element 64-bit addressing!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from oracle_dit_layer import (
    apply_partial_rope_96_128_torch,
    compute_fourier_rope_96_torch,
    mhc_post_torch,
    run_self_check,
    sinkhorn_20_torch,
    swiglu7_torch,
)


def compile_magi2_ops_so(cu_path: Path, out_so: Path, sm: int) -> float:
    t0 = time.perf_counter()
    cmd = [
        "nvcc",
        "-O3",
        "--std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC,-Wall,-Wextra",
        f"-gencode=arch=compute_{sm},code=sm_{sm}",
        "-o",
        str(out_so),
        str(cu_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return time.perf_counter() - t0


def bind_library(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    f32 = ctypes.c_float
    u32p = ctypes.POINTER(ctypes.c_uint32)

    lib.magi2_ops_abi_sizes.argtypes = [u32p, u32p, u32p, u32p, u32p]
    lib.magi2_ops_abi_sizes.restype = None

    lib.magi2_mhc_rms_inv_bf16.argtypes = [vp, vp, i64, i32, f32, vp]
    lib.magi2_mhc_rms_inv_bf16.restype = i32

    lib.magi2_mhc_sinkhorn_and_pre_bf16.argtypes = [vp, vp, vp, vp, vp, vp, vp, i64, i32, vp]
    lib.magi2_mhc_sinkhorn_and_pre_bf16.restype = i32

    lib.magi2_mhc_post_bf16.argtypes = [vp, vp, vp, vp, vp, i64, i32, vp]
    lib.magi2_mhc_post_bf16.restype = i32

    lib.magi2_grouped_rms_norm_bf16.argtypes = [vp, vp, vp, i64, i32, i32, i64, i64, f32, vp]
    lib.magi2_grouped_rms_norm_bf16.restype = i32

    lib.magi2_grouped_rms_norm_f32.argtypes = [vp, vp, vp, i64, i32, i32, i32, i64, i64, f32, vp]
    lib.magi2_grouped_rms_norm_f32.restype = i32

    lib.magi2_partial_rope_96_128_bf16.argtypes = [vp, vp, vp, i64, i32, vp]
    lib.magi2_partial_rope_96_128_bf16.restype = i32

    lib.magi2_swiglu7_bf16.argtypes = [vp, vp, i64, i32, vp]
    lib.magi2_swiglu7_bf16.restype = i32

    lib.magi2_attn_sink_rescale_and_gate_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, i64, i64, i32, i32, i32, vp
    ]
    lib.magi2_attn_sink_rescale_and_gate_bf16.restype = i32

    lib.magi2_preadapter_time_overwrite_bf16.argtypes = [vp, vp, i64, i64, i32, vp]
    lib.magi2_preadapter_time_overwrite_bf16.restype = i32

    lib.magi2_stream_edit_prepare_f32.argtypes = [vp, vp, vp, f32, vp, vp, i64, i32, vp]
    lib.magi2_stream_edit_prepare_f32.restype = i32

    lib.magi2_stream_edit_advance_f32.argtypes = [vp, vp, vp, vp, vp, f32, f32, vp, i64, i32, vp]
    lib.magi2_stream_edit_advance_f32.restype = i32
    return lib


def compare_tensors(got: torch.Tensor, ref: torch.Tensor) -> Dict[str, object]:
    gf = got.float().reshape(-1)
    rf = ref.float().reshape(-1)
    finite = bool(torch.isfinite(gf).all().item() and torch.isfinite(rf).all().item())
    nonzero = bool((gf.abs().sum().item() > 0.0) and (rf.abs().sum().item() > 0.0))
    diff = (gf - rf).abs()
    max_abs = float(diff.max().item())
    rel_l2 = float((torch.linalg.vector_norm(gf - rf) / torch.linalg.vector_norm(rf).clamp_min(1e-12)).item())
    cos = float(F.cosine_similarity(gf, rf, dim=0).item())
    bitwise = bool(torch.equal(got, ref))
    return {
        "finite": finite,
        "nonzero": nonzero,
        "cosine": cos,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "bitwise_exact": bitwise,
    }


def poison_like(t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(t)
    if out.dtype == torch.bfloat16:
        out.view(torch.uint16).fill_(0x7FC0)  # BF16 quiet NaN
    else:
        out.fill_(float("nan"))
    return out


def run_all_tests(cu_path: Path, out_json: Path | None) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for SM120 DiT kernel verification")
    dev = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)
    sm = major * 10 + minor
    gpu_name = torch.cuda.get_device_name(dev)

    with tempfile.TemporaryDirectory(prefix="magi2_ops_sm120_") as td:
        so_path = Path(td) / "libmagi2_ops.so"
        compile_s = compile_magi2_ops_so(cu_path, so_path, sm)
        lib = bind_library(so_path)

        # 0. Frozen ABI check
        v, s_sz, h_sz, st_sz, d_sz = (ctypes.c_uint32() for _ in range(5))
        lib.magi2_ops_abi_sizes(
            ctypes.byref(v), ctypes.byref(s_sz), ctypes.byref(h_sz), ctypes.byref(st_sz), ctypes.byref(d_sz)
        )
        abi = {
            "abi_version": v.value,
            "span_size": s_sz.value,
            "head_size": h_sz.value,
            "status_size": st_sz.value,
            "desc_size": d_sz.value,
        }
        assert abi == {"abi_version": 1, "span_size": 32, "head_size": 88, "status_size": 32, "desc_size": 1528}, abi

        torch.manual_seed(2026)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        results: List[Dict[str, object]] = []
        all_pass = True

        def record(name: str, shape: str, metrics: Dict[str, object], passed: bool, extra: Dict[str, object] | None = None):
            nonlocal all_pass
            all_pass = all_pass and passed
            entry = {"kernel": name, "shape": shape, "pass": passed, **metrics}
            if extra:
                entry.update(extra)
            results.append(entry)

        # 1. magi2_mhc_rms_inv_bf16 (production wide_dim=24576)
        rows_mhc = 1024
        hidden = 6144
        wide = 4 * hidden
        eps = 1e-6
        streams_bf16 = (torch.randn(rows_mhc, 4, hidden, device=dev, dtype=torch.bfloat16) * 1.5).contiguous()
        rms_got = poison_like(torch.empty(rows_mhc, device=dev, dtype=torch.float32))
        rc = lib.magi2_mhc_rms_inv_bf16(streams_bf16.data_ptr(), rms_got.data_ptr(), rows_mhc, wide, eps, stream)
        assert rc == 0
        torch.cuda.synchronize(dev)
        rms_ref = torch.rsqrt(streams_bf16.reshape(rows_mhc, wide).float().pow(2).mean(dim=-1) + eps)
        m1 = compare_tensors(rms_got, rms_ref)
        record(
            "1_magi2_mhc_rms_inv_bf16",
            f"[{rows_mhc}, {wide}]",
            m1,
            bool(m1["finite"] and m1["nonzero"] and m1["cosine"] >= 0.999999 and m1["max_abs"] <= 1e-5),
        )

        # 2. magi2_mhc_sinkhorn_and_pre_bf16 (production hidden=6144)
        raw_logits = (torch.randn(rows_mhc, 24, device=dev, dtype=torch.float32) * 3.0).contiguous()
        bias = (torch.randn(24, device=dev, dtype=torch.float32) * 0.5).contiguous()
        inp_got = poison_like(torch.empty(rows_mhc, hidden, device=dev, dtype=torch.bfloat16))
        hp_got = poison_like(torch.empty(rows_mhc, 4, device=dev, dtype=torch.bfloat16))
        hr_got = poison_like(torch.empty(rows_mhc, 4, 4, device=dev, dtype=torch.bfloat16))
        rc = lib.magi2_mhc_sinkhorn_and_pre_bf16(
            streams_bf16.data_ptr(),
            raw_logits.data_ptr(),
            rms_got.data_ptr(),
            bias.data_ptr(),
            inp_got.data_ptr(),
            hp_got.data_ptr(),
            hr_got.data_ptr(),
            rows_mhc,
            hidden,
            stream,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        logits_ref = raw_logits * rms_ref[:, None] + bias[None, :]
        pre_w_ref = torch.sigmoid(logits_ref[:, :4]).to(torch.bfloat16).float()
        hp_ref = (2.0 * torch.sigmoid(logits_ref[:, 4:8])).to(torch.bfloat16)
        hr_ref = sinkhorn_20_torch(logits_ref[:, 8:24].reshape(rows_mhc, 4, 4)).to(torch.bfloat16)
        inp_ref = torch.einsum("tn,tnc->tc", pre_w_ref, streams_bf16.float()).to(torch.bfloat16)
        m2_inp = compare_tensors(inp_got, inp_ref)
        m2_hp = compare_tensors(hp_got, hp_ref)
        m2_hr = compare_tensors(hr_got, hr_ref)
        record(
            "2_magi2_mhc_sinkhorn_and_pre_bf16",
            f"[{rows_mhc}, 4, {hidden}]",
            m2_inp,
            bool(
                m2_inp["finite"] and m2_inp["nonzero"] and m2_inp["cosine"] >= 0.99999
                and m2_hp["cosine"] >= 0.99999 and m2_hr["cosine"] >= 0.99999
                and m2_inp["max_abs"] <= 0.04 and m2_hp["max_abs"] <= 0.02 and m2_hr["max_abs"] <= 0.02
            ),
            {
                "h_post_cosine": m2_hp["cosine"],
                "h_post_max_abs": m2_hp["max_abs"],
                "h_res_cosine": m2_hr["cosine"],
                "h_res_max_abs": m2_hr["max_abs"],
            },
        )

        # 3. magi2_mhc_post_bf16
        branch_out = (torch.randn(rows_mhc, hidden, device=dev, dtype=torch.bfloat16) * 0.8).contiguous()
        next_got = poison_like(torch.empty_like(streams_bf16))
        rc = lib.magi2_mhc_post_bf16(
            streams_bf16.data_ptr(),
            branch_out.data_ptr(),
            hp_got.data_ptr(),
            hr_got.data_ptr(),
            next_got.data_ptr(),
            rows_mhc,
            hidden,
            stream,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        next_ref = mhc_post_torch(streams_bf16, branch_out, hp_got, hr_got)
        m3 = compare_tensors(next_got, next_ref)
        record(
            "3_magi2_mhc_post_bf16",
            f"[{rows_mhc}, 4, {hidden}]",
            m3,
            bool(m3["finite"] and m3["nonzero"] and m3["cosine"] >= 0.99999 and m3["max_abs"] <= 0.04),
        )

        # 4. magi2_grouped_rms_norm_bf16 (3 modalities, production hidden=6144)
        rows_g = 768
        mod0_end, mod1_end = 512, 640
        xg = (torch.randn(rows_g, hidden, device=dev, dtype=torch.bfloat16) * 1.2).contiguous()
        wg = (0.5 + torch.rand(3, hidden, device=dev, dtype=torch.float32)).contiguous()
        out_g_got = poison_like(torch.empty_like(xg))
        rc = lib.magi2_grouped_rms_norm_bf16(
            xg.data_ptr(), wg.data_ptr(), out_g_got.data_ptr(), rows_g, hidden, 3, mod0_end, mod1_end, eps, stream
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        xf = xg.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        w_per_row = torch.empty((rows_g, hidden), device=dev, dtype=torch.float32)
        w_per_row[:mod0_end] = wg[0]
        w_per_row[mod0_end:mod1_end] = wg[1]
        w_per_row[mod1_end:] = wg[2]
        out_g_ref = (xf * inv * w_per_row).to(torch.bfloat16)
        m4 = compare_tensors(out_g_got, out_g_ref)
        record(
            "4_magi2_grouped_rms_norm_bf16",
            f"[{rows_g}, {hidden}] (3-mod)",
            m4,
            bool(m4["finite"] and m4["nonzero"] and m4["cosine"] >= 0.99999 and m4["max_abs"] <= 0.04),
        )

        # 5. magi2_grouped_rms_norm_f32 (per-head QK norm: 64 heads x 128 head_dim, 3 modalities)
        hq, hd = 64, 128
        xq = (torch.randn(rows_g, hq, hd, device=dev, dtype=torch.bfloat16) * 1.3).contiguous()
        wq = (0.6 + torch.rand(3, hd, device=dev, dtype=torch.float32)).contiguous()
        out_q_got = poison_like(torch.empty(rows_g, hq, hd, device=dev, dtype=torch.float32))
        rc = lib.magi2_grouped_rms_norm_f32(
            xq.data_ptr(), wq.data_ptr(), out_q_got.data_ptr(), rows_g, hq, hd, 3, mod0_end, mod1_end, eps, stream
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        xqf = xq.float()
        invq = torch.rsqrt(xqf.pow(2).mean(dim=-1, keepdim=True) + eps)
        wq_row = torch.empty((rows_g, 1, hd), device=dev, dtype=torch.float32)
        wq_row[:mod0_end, 0] = wq[0]
        wq_row[mod0_end:mod1_end, 0] = wq[1]
        wq_row[mod1_end:, 0] = wq[2]
        out_q_ref = xqf * invq * wq_row
        m5 = compare_tensors(out_q_got, out_q_ref)
        record(
            "5_magi2_grouped_rms_norm_f32",
            f"[{rows_g}, {hq}, {hd}] (3-mod)",
            m5,
            bool(m5["finite"] and m5["nonzero"] and m5["cosine"] >= 0.999999 and m5["max_abs"] <= 1e-5),
        )

        # 6. magi2_partial_rope_96_128_bf16 (dims 0..96 rotated, dims 96..128 bitwise untouched!)
        coords = torch.stack(
            [
                torch.arange(rows_g, device=dev, dtype=torch.float32),
                torch.arange(rows_g, device=dev, dtype=torch.float32) * 0.25,
                (torch.arange(rows_g, device=dev) % 32).float(),
                (torch.arange(rows_g, device=dev) // 32).float(),
                torch.full((rows_g,), 16.0, device=dev),
                torch.full((rows_g,), 32.0, device=dev),
                torch.full((rows_g,), 32.0, device=dev),
                torch.full((rows_g,), 16.0, device=dev),
                torch.full((rows_g,), 32.0, device=dev),
                torch.full((rows_g,), 32.0, device=dev),
            ],
            dim=-1,
        ).contiguous()
        rope96 = compute_fourier_rope_96_torch(coords).contiguous()
        rope_got = poison_like(torch.empty(rows_g, hq, hd, device=dev, dtype=torch.bfloat16))
        rc = lib.magi2_partial_rope_96_128_bf16(out_q_got.data_ptr(), rope96.data_ptr(), rope_got.data_ptr(), rows_g, hq, stream)
        assert rc == 0
        torch.cuda.synchronize(dev)
        rope_ref = apply_partial_rope_96_128_torch(out_q_got, rope96)
        m6 = compare_tensors(rope_got, rope_ref)
        tail32_bitwise = bool(torch.equal(rope_got[..., 96:], out_q_got[..., 96:].to(torch.bfloat16)))
        record(
            "6_magi2_partial_rope_96_128_bf16",
            f"[{rows_g}, {hq}, 128]",
            m6,
            bool(m6["finite"] and m6["nonzero"] and m6["cosine"] >= 0.99999 and tail32_bitwise and m6["max_abs"] <= 0.04),
            {"tail32_bitwise_exact": tail32_bitwise},
        )

        # 7. magi2_swiglu7_bf16 (production inter_dim=16384 + clamping edges g>7, u<-7, u>7)
        rows_sw, inter_dim = 512, 16384
        gu = (torch.randn(rows_sw, 2 * inter_dim, device=dev, dtype=torch.bfloat16) * 5.0).contiguous()
        # Inject explicit clamp boundary values on row 0
        gu[0, 0] = 25.0
        gu[0, inter_dim] = 25.0
        gu[0, 1] = -25.0
        gu[0, inter_dim + 1] = -25.0
        sw_got = poison_like(torch.empty(rows_sw, inter_dim, device=dev, dtype=torch.bfloat16))
        rc = lib.magi2_swiglu7_bf16(gu.data_ptr(), sw_got.data_ptr(), rows_sw, inter_dim, stream)
        assert rc == 0
        torch.cuda.synchronize(dev)
        sw_ref = swiglu7_torch(gu)
        m7 = compare_tensors(sw_got, sw_ref)
        record(
            "7_magi2_swiglu7_bf16",
            f"[{rows_sw}, 2*{inter_dim}]",
            m7,
            bool(m7["finite"] and m7["nonzero"] and m7["cosine"] >= 0.999999 and m7["max_abs"] <= 0.125),
        )

        # 8. magi2_attn_sink_rescale_and_gate_bf16 (with sink rescale=1 AND =0, perm, and pad rows!)
        rows_a, valid_a = 512, 480
        attn_seq = (torch.randn(rows_a, hq, hd, device=dev, dtype=torch.bfloat16) * 1.1).contiguous()
        lse_seq = (torch.randn(rows_a, hq, device=dev, dtype=torch.float32) * 2.0 + 3.0).contiguous()
        sinks = (torch.randn(hq, device=dev, dtype=torch.float32) * 1.5).contiguous()
        gate_mod = (torch.randn(rows_a, hq, device=dev, dtype=torch.float32) * 1.5).contiguous()
        perm = torch.randperm(rows_a, device=dev, dtype=torch.int32).contiguous()

        out_a_got = poison_like(torch.empty(rows_a, hq, hd, device=dev, dtype=torch.bfloat16))
        rc = lib.magi2_attn_sink_rescale_and_gate_bf16(
            attn_seq.data_ptr(),
            lse_seq.data_ptr(),
            sinks.data_ptr(),
            gate_mod.data_ptr(),
            perm.data_ptr(),
            out_a_got.data_ptr(),
            rows_a,
            valid_a,
            hq,
            hd,
            1,
            stream,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        seq_idx = perm.long()
        gathered = attn_seq[seq_idx].float()
        sink_scale = torch.sigmoid(lse_seq[seq_idx] - sinks[None, :]).unsqueeze(-1)
        rescaled_bf16 = (gathered * sink_scale).to(torch.bfloat16).float()
        g_sig = torch.sigmoid(gate_mod).unsqueeze(-1)
        out_a_ref = (rescaled_bf16 * g_sig).to(torch.bfloat16)
        pad_mask = seq_idx >= valid_a
        out_a_ref[pad_mask] = 0
        m8 = compare_tensors(out_a_got, out_a_ref)
        pad_zero = bool(torch.all(out_a_got[pad_mask] == 0).item())
        # Also verify apply_sink_rescale=0 with null lse/sinks
        out_a0_got = poison_like(torch.empty_like(out_a_got))
        rc0 = lib.magi2_attn_sink_rescale_and_gate_bf16(
            attn_seq.data_ptr(), 0, 0, gate_mod.data_ptr(), perm.data_ptr(), out_a0_got.data_ptr(),
            rows_a, valid_a, hq, hd, 0, stream,
        )
        assert rc0 == 0
        torch.cuda.synchronize(dev)
        out_a0_ref = (gathered * g_sig).to(torch.bfloat16)
        out_a0_ref[pad_mask] = 0
        m8_nosink = compare_tensors(out_a0_got, out_a0_ref)
        record(
            "8_magi2_attn_sink_rescale_and_gate_bf16",
            f"[{rows_a}, {hq}, {hd}] valid={valid_a}",
            m8,
            bool(
                m8["finite"] and m8["nonzero"] and m8["cosine"] >= 0.999999 and pad_zero
                and m8_nosink["cosine"] >= 0.999999 and m8["max_abs"] <= 0.02
            ),
            {"pad_rows_exact_zero": pad_zero, "nosink_cosine": m8_nosink["cosine"]},
        )

        # 9. magi2_preadapter_time_overwrite_bf16 (channels 0..64 overwritten, 64..wide untouched, pad=0)
        rows_t, valid_t = 512, 490
        hidden_orig = (torch.randn(rows_t, wide, device=dev, dtype=torch.bfloat16)).contiguous()
        hidden_got = hidden_orig.clone()
        raw_t = torch.rand(rows_t, device=dev, dtype=torch.float32).contiguous()
        rc = lib.magi2_preadapter_time_overwrite_bf16(
            hidden_got.data_ptr(), raw_t.data_ptr(), rows_t, valid_t, wide, stream
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        hidden_ref = hidden_orig.clone()
        freqs = torch.exp(-math.log(10_000.0) / 32.0 * torch.arange(32, device=dev, dtype=torch.float32))
        angles = (raw_t[:valid_t] * 1000.0)[:, None] * freqs[None, :]
        hidden_ref[:valid_t, :32] = torch.cos(angles).to(torch.bfloat16)
        hidden_ref[:valid_t, 32:64] = torch.sin(angles).to(torch.bfloat16)
        hidden_ref[valid_t:, :64] = 0
        m9 = compare_tensors(hidden_got[:, :64], hidden_ref[:, :64])
        tail_untouched = bool(torch.equal(hidden_got[:, 64:], hidden_orig[:, 64:]))
        pad_t_zero = bool(torch.all(hidden_got[valid_t:, :64] == 0).item())
        record(
            "9_magi2_preadapter_time_overwrite_bf16",
            f"[{rows_t}, {wide}] valid={valid_t}",
            m9,
            bool(m9["finite"] and m9["nonzero"] and m9["cosine"] >= 0.999999 and tail_untouched and pad_t_zero),
            {"tail_channels_untouched": tail_untouched, "pad_rows_exact_zero": pad_t_zero},
        )

        # 10 & 11. magi2_stream_edit_prepare_f32 & magi2_stream_edit_advance_f32
        n_tok, ch = 2048, 48
        x_clean = torch.randn(n_tok, ch, device=dev, dtype=torch.float32).contiguous()
        x_state = torch.randn(n_tok, ch, device=dev, dtype=torch.float32).contiguous()
        vel = torch.randn(n_tok, ch, device=dev, dtype=torch.float32).contiguous()
        r_mask = torch.rand(n_tok, device=dev, dtype=torch.float32).contiguous()
        # Pin explicit edge cases: r=0.0, r=1.0, r=1e-4 (quantizes to 1/256), r=0.25, r=0.73
        r_mask[0] = 0.0
        r_mask[1] = 1.0
        r_mask[2] = 1e-4
        r_mask[3] = 0.25
        r_mask[4] = 0.73
        sigma_i, delta_sigma = 0.75, 0.125

        x_tilde_got = poison_like(torch.empty_like(x_clean))
        t_tok_got = poison_like(torch.empty(n_tok, device=dev, dtype=torch.float32))
        rc = lib.magi2_stream_edit_prepare_f32(
            x_clean.data_ptr(), x_state.data_ptr(), r_mask.data_ptr(), sigma_i,
            x_tilde_got.data_ptr(), t_tok_got.data_ptr(), n_tok, ch, stream,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        w = torch.ceil(256.0 * r_mask) / 256.0
        t_tok_ref = w * sigma_i
        w_col = w[:, None]
        x_tilde_ref = torch.where(
            w_col == 0.0, x_clean, torch.where(w_col == 1.0, x_state, x_clean + w_col * (x_state - x_clean))
        )
        m10 = compare_tensors(x_tilde_got, x_tilde_ref)
        m10_t = compare_tensors(t_tok_got, t_tok_ref)
        ep10_r0 = bool(torch.equal(x_tilde_got[0], x_clean[0]) and t_tok_got[0].item() == 0.0)
        ep10_r1 = bool(torch.equal(x_tilde_got[1], x_state[1]) and abs(t_tok_got[1].item() - sigma_i) < 1e-7)
        record(
            "10_magi2_stream_edit_prepare_f32",
            f"[{n_tok}, {ch}]",
            m10,
            bool(
                m10["finite"] and m10["nonzero"] and m10["max_abs"] <= 1e-6 and m10_t["max_abs"] <= 1e-7
                and ep10_r0 and ep10_r1
            ),
            {"t_tok_max_abs": m10_t["max_abs"], "r0_exact": ep10_r0, "r1_exact": ep10_r1},
        )

        x_next_got = poison_like(torch.empty_like(x_clean))
        rc = lib.magi2_stream_edit_advance_f32(
            x_clean.data_ptr(), x_state.data_ptr(), x_tilde_got.data_ptr(), vel.data_ptr(),
            r_mask.data_ptr(), sigma_i, delta_sigma, x_next_got.data_ptr(), n_tok, ch, stream,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        r_col = r_mask[:, None]
        x0_hat = x_tilde_got - vel * (w_col * sigma_i)
        x0_blend = x_clean + r_col * (x0_hat - x_clean)
        x_next_blend = x_state + (delta_sigma / sigma_i) * (x0_blend - x_state)
        x_next_ref = torch.where(
            r_col == 0.0, x_clean, torch.where(r_col == 1.0, x_state - vel * delta_sigma, x_next_blend)
        )
        m11 = compare_tensors(x_next_got, x_next_ref)
        ep11_r0 = bool(torch.equal(x_next_got[0], x_clean[0]))
        ep11_r1 = bool(torch.equal(x_next_got[1], x_state[1] - vel[1] * delta_sigma))
        record(
            "11_magi2_stream_edit_advance_f32",
            f"[{n_tok}, {ch}]",
            m11,
            bool(m11["finite"] and m11["nonzero"] and m11["max_abs"] <= 1e-5 and ep11_r0 and ep11_r1),
            {"r0_exact_source": ep11_r0, "r1_exact_euler": ep11_r1},
        )

        # 12. 64-bit addressing check (>2^31 elements = 2.4576B BF16 elements = 4.58 GiB tensor!)
        big_rows = 100_000
        big_streams = torch.empty((big_rows, wide), device=dev, dtype=torch.bfloat16)
        # Fill cheaply with constant values on head and tail rows past 2^31 element index
        big_streams.fill_(0.5)
        big_streams[big_rows - 1].fill_(2.0)  # element offset = 99999 * 24576 = 2,457,575,424 > 2^31!
        big_rms = poison_like(torch.empty(big_rows, device=dev, dtype=torch.float32))
        rc = lib.magi2_mhc_rms_inv_bf16(big_streams.data_ptr(), big_rms.data_ptr(), big_rows, wide, eps, stream)
        assert rc == 0
        torch.cuda.synchronize(dev)
        v_head = float(big_rms[0].item())
        v_tail = float(big_rms[big_rows - 1].item())
        exp_head = 1.0 / math.sqrt(0.25 + eps)
        exp_tail = 1.0 / math.sqrt(4.0 + eps)
        ok_64 = (
            math.isfinite(v_head) and math.isfinite(v_tail)
            and abs(v_head - exp_head) < 1e-4 and abs(v_tail - exp_tail) < 1e-4
        )
        del big_streams, big_rms
        torch.cuda.empty_cache()
        record(
            "12_int64_addressing_over_2p31_elements",
            f"[{big_rows}, {wide}] (tail elem idx={(big_rows-1)*wide:,} > 2^31)",
            {"finite": True, "nonzero": True, "cosine": 1.0, "rel_l2": 0.0, "max_abs": max(abs(v_head - exp_head), abs(v_tail - exp_tail)), "bitwise_exact": False},
            ok_64,
            {"head_val": v_head, "tail_val": v_tail, "exp_head": exp_head, "exp_tail": exp_tail},
        )

        # 13. oracle_dit_layer.py CUDA self-check
        dit_self = run_self_check("cuda:0")
        all_pass = all_pass and bool(dit_self["ok"])

        report = {
            "gpu_name": gpu_name,
            "sm": sm,
            "cuda_source": str(cu_path),
            "nvcc_compile_s": round(compile_s, 3),
            "abi_sizes": abi,
            "oracle_dit_layer_cuda": dit_self,
            "kernels_tested": len(results),
            "all_pass": all_pass,
            "results": results,
        }
        txt = json.dumps(report, indent=2)
        print(txt)
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(txt + "\n", encoding="utf-8")
        return 0 if all_pass else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify all 11 MAGI-2 DiT CUDA kernels on SM120 GPU")
    ap.add_argument(
        "--cu-path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "native" / "cuda" / "magi2_ops.cu",
    )
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    sys.exit(run_all_tests(args.cu_path, args.out_json))


if __name__ == "__main__":
    main()
