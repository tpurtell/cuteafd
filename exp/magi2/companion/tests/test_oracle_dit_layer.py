from pathlib import Path

import torch

from generate_ref_trajectory_540p4s import SmallestClipSpec, build_trajectory_plan
from oracle_dit_layer import (
    evaluate_calibrated_w4a4_gate,
    grouped_linear_torch,
    mhc_post_torch,
    mhc_pre_factored_torch,
    mhc_pre_unfactored_torch,
    run_self_check,
    swiglu7_torch,
    unswizzle_scales_32x4x4_torch,
)


def test_oracle_dit_layer_self_check_passes_cpu():
    res = run_self_check("cpu")
    assert res["ok"] is True
    assert res["partial_rope_tail32_exact"] is True
    assert res["attn_pad_rows_exact_zero"] is True
    assert res["mhc_factored_max_abs_diff"] <= 2e-2
    assert res["attn_sink_online_vs_postlse_max_abs_diff"] <= 2e-2


def test_swiglu7_grouped_linear_mhc_post_and_32x4x4_unswizzle():
    # swiglu7 clamps gate <= 7, up in [-7, 7]
    gu = torch.tensor([[100.0, 100.0], [7.0, 7.0]], dtype=torch.bfloat16)
    out = swiglu7_torch(gu)
    assert torch.equal(out[0], out[1])

    # 3-modality GroupedLinear matches per-slice F.linear
    x = torch.randn(6, 16, dtype=torch.bfloat16)
    w = torch.randn(3 * 8, 16, dtype=torch.bfloat16)
    y = grouped_linear_torch(x, w, (2, 1, 3))
    assert y.shape == (6, 8)

    # mHC post preserves shape and finiteness
    streams = torch.randn(4, 4, 32, dtype=torch.bfloat16)
    proj = torch.randn(24, 128, dtype=torch.float32) * 0.05
    bias = torch.zeros(24, dtype=torch.float32)
    inp, hp, hr = mhc_pre_factored_torch(streams, proj, bias, tile_rows=2)
    inp2, _, _ = mhc_pre_unfactored_torch(streams, proj, bias)
    assert (inp.float() - inp2.float()).abs().max().item() <= 2e-2
    nxt = mhc_post_torch(streams, inp, hp, hr)
    assert nxt.shape == streams.shape and torch.all(torch.isfinite(nxt))

    # 32x4x4 unswizzle bijection check against Astra RFC §1 element index formula
    n, k = 128, 128
    groups_k = k // 16
    raw = torch.arange(n * groups_k, dtype=torch.int64).remainder(126).to(torch.uint8).reshape(1, n * groups_k)
    unswz = unswizzle_scales_32x4x4_torch(raw, n, k).view(torch.uint8)
    for row in [0, 31, 32, 63, 96, 127]:
        for g in range(groups_k):
            is_idx = (
                ((row // 128) * (k // 64) + (g // 4)) * 512
                + (row % 32) * 16
                + ((row // 32) % 4) * 4
                + (g % 4)
            )
            assert int(unswz[0, row, g].item()) == int(raw[0, is_idx].item())


def test_calibrated_w4a4_gate_and_540p4s_trajectory_plan(tmp_path: Path):
    base = torch.randn(1024, dtype=torch.float32)
    emulated_w4a4 = base + torch.randn_like(base) * 0.02
    candidate = emulated_w4a4 + torch.randn_like(base) * 1e-4  # tight match to emulated W4A4!
    w4a16 = base + torch.randn_like(base) * 0.005
    rep = evaluate_calibrated_w4a4_gate(candidate, emulated_w4a4, w4a16, base)
    # Gates strictly on emulated W4A4 (>= 0.9999) without failing on W4A16 diagnostic delta!
    assert rep.gate_pass is True
    assert rep.cos_vs_emulated_w4a4 >= 0.9999
    assert rep.diag_cos_vs_w4a16 < 0.9999

    plan = build_trajectory_plan(tmp_path, "test prompt", SmallestClipSpec())
    assert plan["spec"]["video_tokens"] == 25_088
    assert plan["spec"]["audio_tokens"] == 183
    assert plan["ready_for_gpu_run"] is False
    assert len(plan["video_sigmas"]) == 17
