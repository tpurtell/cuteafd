"""Unit tests for Step 0A (#574 RFC Rev 3 §4.1A) Ergo 5-Tap Headroom Audit."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/bench"))
import ergo_step0a_tap_audit as mod  # noqa: E402


def _hist_bin(abs_val: float) -> int:
    if abs_val == 0.0:
        return 0
    bits = struct.unpack("<I", struct.pack("<f", float(abs_val)))[0]
    exp = ((bits >> 23) & 0xFF) - 127
    if exp < mod.HIST_MIN_EXP:
        return 1
    rel_exp = exp - mod.HIST_MIN_EXP
    if rel_exp >= mod.HIST_OCTAVES:
        return mod.HIST_BINS - 1
    mant_sub = (bits >> 18) & 0x1F
    return 2 + rel_exp * mod.HIST_SUBBINS + mant_sub


def _make_tap(
    fmt: str,
    *,
    total: int = 1000,
    nf_pre: int = 0,
    nf_st: int = 0,
    ovf: int = 0,
    genuine_zero: int = 0,
    nz: int | None = None,
    uf_cnt: int = 0,
    gt_2p14: int = 0,
    gt_fp16: int = 0,
    max_pre: float = 10.0,
    max_st: float | None = None,
    sum_pre_sq: float = 100_000.0,
    sum_diff_sq: float = 0.01,  # rel_l2 = sqrt(0.01 / 100000) = 3.16e-4 <= 1e-3
    hist_sparse: list[list[int]] | None = None,
) -> dict:
    if nz is None:
        nz = total - nf_pre - genuine_zero
    if max_st is None:
        max_st = max_pre
    if hist_sparse is None:
        hist_sparse = []
        if genuine_zero > 0:
            hist_sparse.append([0, genuine_zero])
        if nz > 0:
            hist_sparse.append([_hist_bin(max_pre), nz])
    return {
        "format": fmt,
        "total_elements": total,
        "nonfinite_prenarrow": nf_pre,
        "nonfinite_stored": nf_st,
        "overflow_count": ovf,
        "genuine_zero_count": genuine_zero,
        "nonzero_prenarrow_count": nz,
        "underflow_nonzero_to_zero_count": uf_cnt,
        "count_gt_2p14": gt_2p14,
        "count_gt_fp16_max": gt_fp16,
        "max_abs_prenarrow": max_pre,
        "max_abs_stored": max_st,
        "sum_prenarrow_sq": sum_pre_sq,
        "sum_diff_sq": sum_diff_sq,
        "hist_sparse": hist_sparse,
    }


def _make_wire(rows: int = 4) -> dict:
    return {
        "rows_audited": rows,
        "scale_nonfinite_count": 0,
        "scale_overflow_count": 0,
        "max_abs_scale_ref": 0.25,
        "max_abs_scale_cand": 0.25,
        "sum_scale_ref_sq": 10.0,
        "sum_scale_diff_sq": 1e-7,
        "sum_dequant_ref_sq": 1000.0,
        "sum_dequant_diff_sq": 1e-4,
        "sum_restored_f32_sq": 1000.0,
        "sum_cand_vs_f32_sq": 2e-4,
    }


def _make_healthy_bundle(routed_rows: int = 8, **overrides) -> dict:
    b = {
        "routed_rows": routed_rows,
        "crosscheck_tap3_gpu_vs_cpu_max_abs": 0.0,
        "crosscheck_tap4_gpu_vs_cpu_max_abs": 0.0,
    }
    for name, fmt in mod.PAIRED_TAPS:
        b[name] = _make_tap(fmt)
    for name in mod.WIRE_CODECS:
        b[name] = _make_wire(rows=routed_rows)
    b.update(overrides)
    return b


def _make_rank_report(
    rank: int,
    *,
    layers: range = range(1, 64),
    owner: str = "prefill",
    global_bundle: dict | None = None,
    layer_overrides: dict[int, dict] | None = None,
    bucket_overrides: dict[str, dict] | None = None,
) -> dict:
    gb = global_bundle or _make_healthy_bundle(routed_rows=64)
    buckets = {k: _make_healthy_bundle(routed_rows=16) for k in mod.WORKLOAD_BUCKETS}
    buckets["all"] = gb
    if bucket_overrides:
        buckets.update(bucket_overrides)
    per_layer = {}
    for layer in layers:
        per_layer[str(layer)] = (layer_overrides or {}).get(layer, _make_healthy_bundle(routed_rows=8))
    return {
        "schema_version": 1,
        "host": f"spark-{rank}",
        "rank": rank,
        "world": 6,
        "owner": owner,
        "updated_unix_ns": 1_700_000_000_000_000_000,
        "waves_audited": len(per_layer),
        "wire_stride": 1,
        "layers_present": list(layers),
        "global": gb,
        "buckets": buckets,
        "per_layer": per_layer,
    }


def test_healthy_full_6rank_63layer_go_fp16_fc2(tmp_path: Path):
    reports = [_make_rank_report(r) for r in range(6)]
    summary = mod.aggregate_reports(reports, expected_layers=63, expected_ranks=6)
    dec = summary["decision"]
    assert dec["overall"] == "go_fp16_fc2"
    assert dec["tap1_fc1"] == "lock_fp16_fc1"
    assert dec["tap4_activated_independent"] == "pass_fp16_activated"
    assert dec["tap5_fc2"] == "lock_fp16_fc2"
    assert summary["missing_layers"] == []
    assert summary["missing_ranks"] == []
    md = mod.render_markdown(summary)
    assert "GO_FP16_FC2" in md
    assert "tap4_activated_shipping_fp16" in md
    assert "tap5_fc2_fp16" in md

    # CLI end-to-end check
    for r, rep in enumerate(reports):
        (tmp_path / f"ergo-tap-audit-spark-{r}-rank{r}-prefill.json").write_text(json.dumps(rep))
    out_json = tmp_path / "summary.json"
    out_md = tmp_path / "report.md"
    rc = mod.main([
        "aggregate",
        "--input-dir", str(tmp_path),
        "--output-json", str(out_json),
        "--output-md", str(out_md),
    ])
    assert rc == 0
    assert out_json.is_file() and out_md.is_file()


def test_synthetic_overflow_on_tap5_locks_bf16_fc2():
    # Rank 3 layer 42 overflows FP16 (> 65504) while BF16 has 0 overflows and rel-L2 <= 1e-3
    reports = [_make_rank_report(r) for r in range(6)]
    reports[3] = _make_rank_report(
        3,
        global_bundle=_make_healthy_bundle(
            tap5_fc2_fp16=_make_tap("fp16", ovf=2, nf_st=2, gt_2p14=2, gt_fp16=2, max_pre=70_144.0),
            tap5_fc2_bf16=_make_tap("bf16", ovf=0, gt_2p14=2, gt_fp16=2, max_pre=70_144.0, sum_diff_sq=0.01),
        ),
    )
    summary = mod.aggregate_reports(reports)
    dec = summary["decision"]
    assert summary["global"]["tap5_fc2_fp16"]["overflow_count"] == 2
    assert summary["global"]["tap5_fc2_fp16"]["rel_l2"] is None
    assert not dec["tap5_fp16_eval"]["pass"]
    assert any("overflow_count=2" in r for r in dec["tap5_fp16_eval"]["failed_bars"])
    assert dec["tap5_bf16_eval"]["pass"]
    assert dec["tap5_fc2"] == "lock_bf16_fc2"
    assert dec["overall"] == "go_bf16_fc2"


def test_tap5_headroom_failure_without_overflow_locks_bf16_fc2():
    # max = 45,000 > 32,768 (< 2x headroom to 65,504), zero FP16 overflow
    reports = [_make_rank_report(r) for r in range(6)]
    reports[0] = _make_rank_report(
        0,
        global_bundle=_make_healthy_bundle(
            tap5_fc2_fp16=_make_tap("fp16", ovf=0, gt_2p14=1, max_pre=45_000.0),
            tap5_fc2_bf16=_make_tap("bf16", ovf=0, gt_2p14=1, max_pre=45_000.0, sum_diff_sq=0.01),
        ),
    )
    summary = mod.aggregate_reports(reports)
    dec = summary["decision"]
    assert summary["global"]["tap5_fc2_fp16"]["margin_to_65504"] < 2.0
    assert any("headroom_exceeded" in r for r in dec["tap5_fp16_eval"]["failed_bars"])
    assert dec["tap5_fc2"] == "lock_bf16_fc2"
    assert dec["overall"] == "go_bf16_fc2"


def test_tap5_both_fp16_and_bf16_fail_forces_hold():
    reports = [_make_rank_report(r) for r in range(6)]
    reports[1] = _make_rank_report(
        1,
        global_bundle=_make_healthy_bundle(
            tap5_fc2_fp16=_make_tap("fp16", ovf=1, nf_st=1, max_pre=70_000.0),
            # BF16 rel_l2 = sqrt(1.0 / 100000) = 3.16e-3 > 1e-3
            tap5_fc2_bf16=_make_tap("bf16", ovf=0, max_pre=70_000.0, sum_pre_sq=100_000.0, sum_diff_sq=1.0),
        ),
    )
    summary = mod.aggregate_reports(reports)
    dec = summary["decision"]
    assert dec["tap5_fc2"] == "hold"
    assert dec["overall"] == "hold"
    assert any("rel_l2=" in r for r in dec["tap5_bf16_eval"]["failed_bars"])


def test_genuine_zeros_zero_false_underflow_vs_real_underflow_failure():
    # 80% genuine ReLU2 zeros + 20% healthy nonzeros -> 0.0% false underflow -> PASS!
    reports_zero = [
        _make_rank_report(
            r,
            global_bundle=_make_healthy_bundle(
                tap3_relu2_shipping_bf16=_make_tap("bf16", total=10_000, genuine_zero=8_000, nz=2_000, uf_cnt=0),
                tap4_activated_shipping_fp16=_make_tap("fp16", total=10_000, genuine_zero=8_000, nz=2_000, uf_cnt=0),
            ),
        )
        for r in range(6)
    ]
    s_ok = mod.aggregate_reports(reports_zero)
    assert s_ok["global"]["tap3_relu2_shipping_bf16"]["genuine_zero_count"] == 48_000
    assert s_ok["global"]["tap3_relu2_shipping_bf16"]["underflow_rate"] == 0.0
    assert s_ok["global"]["tap4_activated_shipping_fp16"]["underflow_rate"] == 0.0
    assert s_ok["decision"]["overall"] == "go_fp16_fc2"

    # Real nonzero -> zero underflow > 0.1% (e.g. 15 / 12,000 = 0.125% > 0.1%) -> FAIL!
    reports_uf = [
        _make_rank_report(
            r,
            global_bundle=_make_healthy_bundle(
                tap5_fc2_fp16=_make_tap("fp16", total=10_000, genuine_zero=8_000, nz=2_000, uf_cnt=3 if r < 5 else 0),
                tap5_fc2_bf16=_make_tap("bf16", total=10_000, genuine_zero=8_000, nz=2_000, uf_cnt=0),
            ),
        )
        for r in range(6)
    ]
    s_uf = mod.aggregate_reports(reports_uf)
    assert math.isclose(s_uf["global"]["tap5_fc2_fp16"]["underflow_rate"], 15.0 / 12_000.0)
    assert not s_uf["decision"]["tap5_fp16_eval"]["pass"]
    assert any("underflow_rate=" in r for r in s_uf["decision"]["tap5_fp16_eval"]["failed_bars"])
    assert s_uf["decision"]["tap5_fc2"] == "lock_bf16_fc2"


def test_tap4_evaluated_independently_of_tap1_fc1():
    # Even when Tap 1 fc1 and Tap 5 fc2 both pass FP16 cleanly, Tap 4 activated failure
    # forces HoldExplicitActivatedAbi and overall HOLD (#1829-I2).
    reports = [_make_rank_report(r) for r in range(6)]
    reports[2] = _make_rank_report(
        2,
        global_bundle=_make_healthy_bundle(
            tap4_activated_shipping_fp16=_make_tap("fp16", total=1000, nz=1000, uf_cnt=50),  # 50/6000 > 0.1%
            tap4_activated_sim_bf16=_make_tap("bf16", total=1000, nz=1000, uf_cnt=0),
        ),
    )
    summary = mod.aggregate_reports(reports)
    dec = summary["decision"]
    assert dec["tap1_fc1"] == "lock_fp16_fc1"
    assert dec["tap5_fc2"] == "lock_fp16_fc2"
    assert dec["tap4_activated_independent"] == "hold_explicit_activated_abi"
    assert dec["overall"] == "hold"
    assert dec["tap4_bf16_eval"]["pass"]


def test_rel_l2_threshold_and_p99_99_cross_rank_merge():
    # Verify cross-rank histogram merge for p99.99:
    # 5 ranks have 10,000 elements at 1.0; rank 5 has 9,995 at 1.0 and 5 outliers at 512.0.
    # Total N = 60,000; ceil(60,000 * 0.9999) = 59,994 -> 59,994th element is 1.0 (below 512.0),
    # whereas if rank 5 has 10 outliers at 512.0 -> 59,994th element lands in the 512.0 bin!
    b_one = _hist_bin(1.0)
    b_big = _hist_bin(512.0)

    reps_5 = [
        _make_rank_report(
            r,
            global_bundle=_make_healthy_bundle(
                tap5_fc2_fp16=_make_tap(
                    "fp16",
                    total=10_000,
                    max_pre=512.0 if r == 5 else 1.0,
                    hist_sparse=[[b_one, 9_995], [b_big, 5]] if r == 5 else [[b_one, 10_000]],
                )
            ),
        )
        for r in range(6)
    ]
    s5 = mod.aggregate_reports(reps_5)
    assert 1.0 <= s5["global"]["tap5_fc2_fp16"]["p99_99_prenarrow"] <= 1.05

    reps_10 = [
        _make_rank_report(
            r,
            global_bundle=_make_healthy_bundle(
                tap5_fc2_fp16=_make_tap(
                    "fp16",
                    total=10_000,
                    max_pre=512.0 if r == 5 else 1.0,
                    hist_sparse=[[b_one, 9_990], [b_big, 10]] if r == 5 else [[b_one, 10_000]],
                )
            ),
        )
        for r in range(6)
    ]
    s10 = mod.aggregate_reports(reps_10)
    assert 500.0 <= s10["global"]["tap5_fc2_fp16"]["p99_99_prenarrow"] <= 512.0


def test_fail_closed_on_missing_layers_or_ranks():
    # Missing rank 5 must fail closed unless allow_partial=True
    reports_5 = [_make_rank_report(r) for r in range(5)]
    with pytest.raises(ValueError, match="missing_ranks"):
        mod.aggregate_reports(reports_5, expected_layers=63, expected_ranks=6)
    partial = mod.aggregate_reports(reports_5, expected_layers=63, expected_ranks=6, allow_partial=True)
    assert partial["missing_ranks"] == [5]

    # Missing layer 63 must fail closed
    reports_62 = [_make_rank_report(r, layers=range(1, 63)) for r in range(6)]
    with pytest.raises(ValueError, match="missing_layers"):
        mod.aggregate_reports(reports_62, expected_layers=63, expected_ranks=6)


def test_profile_ergo_tap_audit_shell_plumbing():
    # PROFILE=ergo-tap-audit requires PROFILE_DIR and exports CUTEAFD_ERGO_TAP_AUDIT=1
    res_bad = subprocess.run(
        ["bash", "-c", "source scripts/lib/release-common.sh && release_profile_docker_args ergo-tap-audit '' ostrich ''"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode != 0
    assert "PROFILE_DIR" in res_bad.stderr

    res_ok = subprocess.run(
        [
            "bash",
            "-c",
            "source scripts/lib/release-common.sh && release_profile_docker_args ergo-tap-audit /tmp/p ostrich '' && printf '%s\\n' \"${RELEASE_PROFILE_ARGS[@]}\"",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    lines = res_ok.stdout.splitlines()
    assert "CUTEAFD_ERGO_TAP_AUDIT=1" in lines
    assert "CUTEAFD_PROFILE_DIR=/tmp/p" in lines
    assert "CUTEAFD_PROFILE_HOST=ostrich" in lines
