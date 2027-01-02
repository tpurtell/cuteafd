"""Fast mocked unit & end-to-end tests for scripts/qualify/bms_kv_qual.py (BMS B5 G8-G11 harness)."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import re
import socketserver
import subprocess
import sys
import signal
import threading
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/qualify/bms_kv_qual.py"


def load_module(*, launch_report: tuple[int, int] | None = (64, 1)):
    """Loads the harness. Stage tests mock `run.sh`, so `read_launch_report` answers with
    `launch_report` (admitted concurrency, pool tokens); None keeps the real dry-run reader."""
    spec = importlib.util.spec_from_file_location("bms_kv_qual", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if launch_report is not None:
        concurrency, pool_tokens = launch_report

        def fake_launch_report(arm, *, run_subprocess=None):
            return mod.LaunchReport(concurrency=concurrency, pool_tokens=pool_tokens, onboard_layers=0)

        mod.read_launch_report = fake_launch_report
    return mod


def write_sample_config(
    tmp_path: Path,
    *,
    model_id: str = "org/Qwen4-MoE-Test",
    port: int = 8000,
    spark_count: int = 2,
    rtx_gpus: int = 1,
    api_key_file: Path | None = None,
    instance: str | None = "qual-test",
) -> Path:
    """A launch config; G10 plans need a server API key, so one is written unless given."""
    if api_key_file is None:
        api_key_file = tmp_path / "bench-api.key"
        api_key_file.write_text("test-bench-key\n", encoding="utf-8")
    lines = [
        f"MODEL_ID={model_id}",
        "MODEL_REVISION=0123456789abcdef0123456789abcdef01234567",
        f"RTX_GPUS={rtx_gpus}",
        f"COORDINATOR_GPUS={','.join(str(i) for i in range(rtx_gpus))}",
        f"SPARK_COUNT={spark_count}",
        f"ADDR=127.0.0.1:{port}",
        "EXPERT_PORT=19441",
        "HOST_CACHE_BYTES=4GiB",
    ]
    if instance is not None:
        lines.append(f"INSTANCE={instance}")
    if api_key_file is not None:
        lines.append(f"API_KEY_FILE={api_key_file}")
    for i in range(spark_count):
        lines.append(f"SPARK_{i}_HOST=spark-{i}")
        lines.append(f"SPARK_{i}_LANE_A=192.0.2.{i + 1}")
    cfg = tmp_path / "test-bms.config"
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def make_bms_memory_payload(
    *,
    is_bms: bool = True,
    kv_bytes: int = 32 << 30,
    rtx_other_bytes: int = 0,
    first_request_other_bytes: int | None = None,
    bms_allocs: list[dict[str, Any]] | None = None,
    pinned_tracked: int = 64 << 20,
) -> dict[str, Any]:
    def build_devices(other_val: int) -> list[dict[str, Any]]:
        if bms_allocs is not None:
            allocs = list(bms_allocs)
        elif is_bms:
            allocs = [
                {"space": "device", "scope": "kv bms open pages", "bytes": 16 << 20},
                {"space": "device", "scope": "kv bms launch rows", "bytes": 8 << 20},
                {"space": "device", "scope": "kv bms seal list", "bytes": 4096},
                {"space": "device", "scope": "kv bms staging slots", "bytes": 16384},
            ]
        else:
            allocs = []
        return [
            {
                "device": "rtx0",
                "owners": {
                    "device": "rtx0",
                    "weights_bytes": 24 << 30,
                    "workspace_bytes": 2 << 30,
                    "kv_bytes": kv_bytes,
                    "other_bytes": other_val,
                },
                "provenance": {
                    "owner_ledger": {
                        "rank": 0,
                        "runtime": {"detail": {"allocations": allocs}},
                    }
                },
            }
        ]

    return {
        "memory_reconciliation": {
            "ready": {"devices": build_devices(rtx_other_bytes)},
            "first_request": {
                "devices": build_devices(
                    rtx_other_bytes if first_request_other_bytes is None else first_request_other_bytes
                )
            },
        },
        "pinned": {"tracked": pinned_tracked},
    }


def make_fidelity_verdict_payload(
    *,
    passed: bool = True,
    gen_positions: int = 2048,
    gen_top1: float = 0.988,
    gen_kl: float = 0.009,
    gen_nll: float = 0.42,
    ctx_top1: float = 0.72,
    ctx_kl: float = 0.25,
    reasons: list[str] | None = None,
    include_prefill: bool = False,
    prefill_pass: bool = True,
    kv_format: str | None = None,
    kv_setting_name: str = "gqa-kv-cache",
    model_id: str | None = None,
    model_revision: str | None = None,
    tier: str | None = None,
) -> dict[str, Any]:
    dec_verdict = {
        "pass": passed,
        "scoring_policy": "calibrated-generated",
        "informational": ["context rows"],
        "generated": {
            "positions": gen_positions,
            "top1": gen_top1,
            "kl": gen_kl,
            "nll": gen_nll,
            "ref_nll": 0.415,
            "top3_contained": 0.997,
            "confident_top1": 0.995,
        },
        "context": {
            "positions": 2048,
            "top1": ctx_top1,
            "kl": ctx_kl,
            "nll": 1.15,
            "ref_nll": 0.95,
            "top3_contained": 0.85,
        },
        "top1_min": 0.95,
        "kl_max": 0.03,
        "confident_top1_min": 0.98,
        "top3_min": 0.99,
        "reasons": list(reasons) if reasons is not None else ([] if passed else ["generated KL above tier bar"]),
        "active_tier": "4 to <6 bpw",
        "label": "standard-v2",
    }
    payload: dict[str, Any] = {
        "tier": tier if tier is not None else ("standard" if include_prefill else "quick"),
        "verdict": dec_verdict,
    }
    if model_id is not None:
        payload["checkpoint"] = model_id
    if model_revision is not None:
        payload["model_revision"] = model_revision
    if kv_format is not None:
        payload["kv_format"] = kv_format
        payload["settings"] = {
            "model": model_id or "org/Test-Model",
            "settings": [{"name": kv_setting_name, "value": kv_format}],
        }
    if include_prefill:
        pf_verdict = dict(dec_verdict)
        pf_verdict["pass"] = prefill_pass
        pf_verdict["reasons"] = [] if prefill_pass else ["prefill generated top-1 below tier bar"]
        payload["prefill_verdict"] = pf_verdict
    return payload


def make_clean_thermal_payload(*, now_s: float = 1000.0) -> dict[str, Any]:
    return {
        "available": True,
        "now_s": now_s,
        "window": {
            "seconds": 10.0,
            "governor_name": "performance",
            "gpus": [
                {
                    "index": 0,
                    "uuid": "GPU-00000000-0000-0000-0000-000000000000",
                    "pci_bus_id": "0000:01:00.0",
                    "samples": 20,
                    "interval": {
                        "covered_s": 10.0,
                        "reason_covered_s": 10.0,
                        "throttle_s": {
                            "sw_power_cap": 0.0,
                            "sw_thermal": 0.0,
                            "hw_thermal": 0.0,
                            "hw_power_brake": 0.0,
                            "any": 0.0,
                        },
                        "power_limit_mean_w": 600.0,
                    },
                    "busy": {"sm_clock_mean_mhz": 2550.0, "sm_clock_min_mhz": 2520.0},
                    "temperature_c": {"max": 64.0},
                    "tlimit_margin_c": {"min": 21.0},
                    "power_w": {"mean": 410.0},
                }
            ],
        },
    }


def verify_sha256sums(output_dir: Path) -> dict[str, str]:
    sums_path = output_dir / "SHA256SUMS"
    assert sums_path.is_file()
    entries: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        target = output_dir / name
        assert target.is_file(), f"SHA256SUMS references missing file {name}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == digest, f"SHA256 mismatch for {name}"
        entries[name] = digest
    return entries


# ---------------------------------------------------------------------------
# 1. Family registry & RFC Q9 DeepSeek exclusion tests
# ---------------------------------------------------------------------------


def _batch_query_family_keys_sh(pairs: list[tuple[str, str, str]]) -> dict[str, dict[str, Any]]:
    """Queries family_kv_caches and _family_allowed_keys for all families in a single fast bash call."""
    script_lines = ["source scripts/lib/family-keys.sh"]
    for name, canonical, ckpt in pairs:
        script_lines.append(f"printf '%s\\n' '===FAMILY {name}==='")
        script_lines.append("printf '%s\\n' '---KV---'")
        script_lines.append(f"family_kv_caches {canonical!r} {ckpt!r}")
        script_lines.append("printf '%s\\n' '---ALLOWED---'")
        script_lines.append(f"_family_allowed_keys {canonical!r} {ckpt!r}")
    proc = subprocess.run(
        ["bash", "-euc", "\n".join(script_lines)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    out: dict[str, dict[str, Any]] = {}
    cur: str | None = None
    section: str | None = None
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if line.startswith("===FAMILY ") and line.endswith("==="):
            cur = line[len("===FAMILY ") : -3]
            out[cur] = {"kv": {}, "allowed": set()}
            section = None
        elif line == "---KV---":
            section = "kv"
        elif line == "---ALLOWED---":
            section = "allowed"
        elif cur and section == "kv" and line:
            parts = line.split()
            out[cur]["kv"][parts[0]] = parts[1:]
        elif cur and section == "allowed" and line:
            out[cur]["allowed"].add(line)
    return out


def test_family_registry_matches_repo_family_keys_sh():
    """Every registered BMS B5 family must match scripts/lib/family-keys.sh KV keys and baseline defaults."""
    mod = load_module()
    expected_families = {
        "qwen4",
        "qwen4_moe",
        "qwen3_5",
        "qwen3_8",
        "lfm3",
        "muse_spark",
        "inkling2",
        "inkling2_mini",
        "mimo_v2",
        "minimax_m3",
        "ergo",
        "step5",
        "glm5",
        "glm5_flash",
        "glm54",
        "mistral_large4",
        "kimi_k3",
        "kimi_k31",
        "hy4",
        "hy4_flash",
        "ernie55_flash",
    }
    assert expected_families <= set(mod.FAMILY_REGISTRY)

    queried = _batch_query_family_keys_sh(
        [(n, s.canonical_family, s.checkpoint_family) for n, s in mod.FAMILY_REGISTRY.items()]
    )
    for name, spec in mod.FAMILY_REGISTRY.items():
        parsed_keys = queried[name]["kv"]
        assert spec.kv_key in parsed_keys, f"{name}: {spec.kv_key} missing from family-keys.sh ({parsed_keys})"
        assert spec.kv_key in ("GQA_KV_CACHE", "MLA_KV_CACHE")
        assert parsed_keys[spec.kv_key][0] == spec.default_baseline, (
            f"{name}: default baseline mismatch ({spec.default_baseline} vs {parsed_keys[spec.kv_key][0]})"
        )
        assert (spec.swa_key is not None) == ("SWA_KV_CACHE" in parsed_keys), f"{name}: SWA_KV_CACHE mismatch"
        assert (spec.draft_key is not None) == ("DRAFT_KV_CACHE" in parsed_keys), f"{name}: DRAFT_KV_CACHE mismatch"

    # Spot-check key family specifics.
    assert mod.resolve_family_spec("lfm3").default_bms == "i8:i4m"
    assert mod.resolve_family_spec("qwen3_8").canonical_family == "qwen3_5"
    assert mod.resolve_family_spec("qwen3_8").default_baseline == "i8"
    assert mod.resolve_family_spec("qwen4_moe").default_baseline == "fp8"
    assert mod.resolve_family_spec("glm5_flash").supported_bms == ("i4m",)
    glm54_spec = mod.resolve_family_spec("glm54")
    assert glm54_spec.kv_key == "MLA_KV_CACHE"
    assert glm54_spec.golden_kv_flag == "--mla-kv-cache"
    assert glm54_spec.default_baseline == "fp8"
    assert glm54_spec.default_bms == "i4m"
    assert glm54_spec.supported_bms == ("i4m", "i4m:i8")
    assert glm54_spec.draft_key == "DRAFT_KV_CACHE"
    assert glm54_spec.swa_key is None
    assert glm54_spec.default_g8_speculator == "dflash2"
    assert glm54_spec.golden_family == "glm54"
    assert glm54_spec.reuse_rule == "exact"
    assert glm54_spec.bms_max_rtx_gpus == 1
    assert glm54_spec.bms_require_decode_graphs_off is True
    assert glm54_spec.bms_max_prefill_waves == 1
    assert glm54_spec.allowed_spark_counts == (2, 4)
    assert mod.resolve_family_spec("ernie55_flash").kv_key == "MLA_KV_CACHE"
    assert mod.resolve_family_spec("ernie55_flash").default_baseline == "i8"
    assert mod.resolve_family_spec("kimi_k31").kv_key == "MLA_KV_CACHE"

    # Cross-kind and rotated BMS formats must be rejected as candidate formats.
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i4m:i8", mod.resolve_family_spec("glm5_flash"))
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i4m:i8", mod.resolve_family_spec("qwen4_moe"))
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4m", mod.resolve_family_spec("glm5"))
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4m", mod.resolve_family_spec("glm54"))
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i4mr", mod.resolve_family_spec("glm54"))
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4mr", mod.resolve_family_spec("qwen4_moe"))
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i4mr", mod.resolve_family_spec("qwen4"))

    # hy4_flash integer/BMS pairing emits SWA_KV_CACHE=i8 automatically.
    assert mod._kv_launch_pairs(mod.resolve_family_spec("hy4_flash"), "i4m") == [
        ("MLA_KV_CACHE", "i4m"),
        ("SWA_KV_CACHE", "i8"),
    ]
    assert mod._kv_launch_pairs(mod.resolve_family_spec("hy4_flash"), "fp8") == [
        ("MLA_KV_CACHE", "fp8"),
        ("SWA_KV_CACHE", "fp8"),
    ]


def test_inkling_mini_explicit_g8_config_uses_bundled_draft_and_both_unrotated_arms(tmp_path: Path, monkeypatch):
    mod = load_module()
    monkeypatch.setattr(mod, "git_provenance", lambda _root=ROOT: ("0" * 40, False))
    cfg = ROOT / "examples/configs/inkling2-mini-bms-qual.config"
    settings = mod.parse_config_file(cfg)
    assert {key: settings[key] for key in ("CONCURRENCY", "DECODE_ROWS", "PREFILL_ROWS", "PREFILL_WAVES",
        "HOST_CACHE_BYTES", "DECODE_GRAPHS", "VISION", "SWA_KV_CACHE", "DRAFT_KV_CACHE", "SPECULATOR")} == {
        "CONCURRENCY": "64", "DECODE_ROWS": "64", "PREFILL_ROWS": "64", "PREFILL_WAVES": "1",
        "HOST_CACHE_BYTES": "0", "DECODE_GRAPHS": "off", "VISION": "off", "SWA_KV_CACHE": "i8",
        "DRAFT_KV_CACHE": "fp8", "SPECULATOR": "dspark",
    }
    args = mod.build_parser().parse_args(["--family", "inkling2_mini", "--config", str(cfg),
        "--wip", "mini-qual", "--instance", "mini-g8-test", "--stages", "g8-invariance", "--bms-format", "i4m,i8:i4m",
        "--nonce-seed", "mini-opt-in", "--output-dir", str(tmp_path)])
    plan = mod.build_bms_qual_plan(args, session_id="mini-g8", env={}, repo_root=ROOT)
    assert {(a.kv_format, a.speculator) for a in plan.g8_arms} == {
        (kv, spec) for kv in ("i4m", "i8:i4m") for spec in ("off", "dspark")
    }
    assert len(plan.g8_arms) == 4
    refusal = next(c for c in plan.g8_refusal_checks if c.case_id == "refuse_decode_rows_gt_64")
    assert "DECODE_ROWS=128" in refusal.command


def test_every_family_emitted_launch_keys_are_accepted_by_family_keys_sh(tmp_path: Path, monkeypatch):
    """Every --set KEY emitted across G8-G11 for every registered family must exist in _family_allowed_keys."""
    mod = load_module()
    monkeypatch.setattr(mod, "git_provenance", lambda _root=ROOT: ("0" * 40, False))
    cfg = write_sample_config(tmp_path, model_id="org/All-Families-Test", spark_count=2, rtx_gpus=1)
    queried = _batch_query_family_keys_sh(
        [(n, s.canonical_family, s.checkpoint_family) for n, s in mod.FAMILY_REGISTRY.items()]
    )
    for name, spec in mod.FAMILY_REGISTRY.items():
        allowed = queried[name]["allowed"]
        args = mod.build_parser().parse_args(
            [
                "--family",
                name,
                "--config",
                str(cfg),
                "--wip",
                f"agy-{name}",
                "--stages",
                "all",
                "--nonce-seed",
                f"keys-seed-{name}",
                "--output-dir",
                str(tmp_path / f"out-{name}"),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id=f"keys-{name}", env={}, repo_root=ROOT)
        all_cmds = [
            *(a.launch_command for a in (*plan.g8_arms, *plan.g9_arms, *plan.g10_arms, *plan.g11_arms)),
            *(c.command for c in plan.g8_refusal_checks),
        ]
        for cmd in all_cmds:
            for idx, tok in enumerate(cmd):
                if tok == "--set" and idx + 1 < len(cmd):
                    key = cmd[idx + 1].split("=", 1)[0]
                    assert key in allowed, f"{name} ({spec.canonical_family}): emitted unaccepted launch key {key!r}"


@pytest.mark.parametrize("excluded", ["deepseek_v4", "deepseek_v41", "dsv4", "v4", "v41", "DeepSeek_V41"])
def test_excluded_deepseek_families_fail_closed_rfc_q9(tmp_path: Path, excluded: str):
    """RFC #402 Q9: DeepSeek V4/V4.1 (KvRecords::Native) must fail closed both in library and CLI."""
    mod = load_module()
    with pytest.raises(ValueError, match=r"RFC #402 Q9.*KvRecords::Native"):
        mod.resolve_family_spec(excluded)

    cfg = write_sample_config(tmp_path)
    rc = mod.main(
        [
            "--family",
            excluded,
            "--config",
            str(cfg),
            "--wip",
            "agy-bms-test",
            "--nonce-seed",
            "seed-q9",
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert rc == 2


# ---------------------------------------------------------------------------
# 2. Host-role provenance & CLI validation tests
# ---------------------------------------------------------------------------


def test_host_role_provenance_and_cli_validation(tmp_path: Path):
    """Validates RFC Q7 host-role provenance, required CUTEAFD_BENCH_NONCE_SEED, and non-zero HOST_CACHE_BYTES."""
    mod = load_module()
    cfg = write_sample_config(tmp_path)

    # Default host-role is correctness-indicative (never formal perf eligible).
    prov_ind = mod.resolve_host_role_provenance("correctness-indicative")
    assert prov_ind.indicative_only is True
    assert prov_ind.formal_perf_eligible is False

    # formal-sm121 requires --exclusive attestation.
    with pytest.raises(ValueError, match="--exclusive"):
        mod.resolve_host_role_provenance("formal-sm121", exclusive=False)
    prov_121 = mod.resolve_host_role_provenance("formal-sm121", exclusive=True)
    assert prov_121.formal_perf_eligible is True
    assert prov_121.exclusive_attested is True
    assert prov_121.indicative_only is False
    assert prov_121.arch_target == "sm121"

    # formal-sm120 is formal perf eligible.
    prov_120 = mod.resolve_host_role_provenance("formal-sm120")
    assert prov_120.formal_perf_eligible is True
    assert prov_120.indicative_only is False

    # Missing / blank / whitespace CUTEAFD_BENCH_NONCE_SEED fails closed.
    for bad_seed in (None, "", "   ", "seed with space"):
        with pytest.raises(ValueError, match="CUTEAFD_BENCH_NONCE_SEED"):
            mod.resolve_nonce_seed(bad_seed, env={})
    assert mod.resolve_nonce_seed(None, env={"CUTEAFD_BENCH_NONCE_SEED": "env-seed-406"}) == "env-seed-406"

    # Numeric-zero HOST_CACHE_BYTES rejected when g9-prefix-host is active.
    for zero_val in ("0", "0B", "0MiB", "0.0GiB", "0.000GB"):
        with pytest.raises(ValueError, match="cannot be zero"):
            mod.validate_host_cache_bytes(zero_val, require_enabled=True)
        assert mod.validate_host_cache_bytes(zero_val, require_enabled=False) == zero_val
    assert mod.validate_host_cache_bytes("auto", require_enabled=True) == "auto"
    assert mod.validate_host_cache_bytes("4GiB", require_enabled=True) == "4GiB"

    # Batch width validation: must include 1 and stay <= 64.
    assert mod.parse_batch_widths("1,4,16,64") == [1, 4, 16, 64]
    with pytest.raises(ValueError, match="1..=64"):
        mod.parse_batch_widths("1,128")
    with pytest.raises(ValueError, match="include 1"):
        mod.parse_batch_widths("4,16")

    # CLI enforces formal-sm121 --exclusive and non-zero HOST_CACHE_BYTES.
    rc_no_excl = mod.main(
        [
            "--family",
            "qwen4_moe",
            "--config",
            str(cfg),
            "--wip",
            "agy-bms-test",
            "--host-role",
            "formal-sm121",
            "--nonce-seed",
            "seed-121",
            "--output-dir",
            str(tmp_path / "out1"),
            "--dry-run",
        ]
    )
    assert rc_no_excl == 2

    rc_zero_hc = mod.main(
        [
            "--family",
            "qwen4_moe",
            "--config",
            str(cfg),
            "--wip",
            "agy-bms-test",
            "--stages",
            "g9-prefix-host",
            "--host-cache-bytes",
            "0.0GiB",
            "--nonce-seed",
            "seed-hc",
            "--output-dir",
            str(tmp_path / "out2"),
            "--dry-run",
        ]
    )
    assert rc_zero_hc == 2


# ---------------------------------------------------------------------------
# 3. Generated-row fidelity.rs verdict() parser tests
# ---------------------------------------------------------------------------


def test_generated_row_verdict_parser_strict_and_refuses_all_rows_substitution():
    """Fidelity parser must strictly accept generated-row verdict() and refuse all-rows/context substitution."""
    mod = load_module()

    # Valid decode-only generated-row verdict passes (even if context rows look terrible).
    good_payload = make_fidelity_verdict_payload(passed=True, gen_top1=0.991, gen_kl=0.008, ctx_top1=0.10, ctx_kl=9.9)
    parsed = mod.parse_generated_row_verdict(good_payload)
    assert parsed["pass"] is True
    assert parsed["gated_rows"] == "generated_only"
    assert parsed["decode_verdict"]["generated"]["positions"] == 2048
    assert parsed["decode_verdict"]["generated"]["top1"] == pytest.approx(0.991)
    assert parsed["decode_verdict"]["context_gated"] is False
    assert parsed["decode_verdict"]["all_rows_gated"] is False

    # Direct Verdict object is accepted too.
    direct = mod.parse_generated_row_verdict(good_payload["verdict"])
    assert direct["pass"] is True

    # Decode pass + prefill fail must fail overall.
    split_fail = make_fidelity_verdict_payload(passed=True, include_prefill=True, prefill_pass=False)
    parsed_split = mod.parse_generated_row_verdict(split_fail)
    assert parsed_split["pass"] is False
    assert parsed_split["decode_verdict"]["pass"] is True
    assert parsed_split["prefill_verdict"]["pass"] is False

    # Raw all-rows `score` without `verdict` MUST fail closed!
    all_rows_only = {
        "schema": "cuteafd.fidelity.run/2",
        "score": {"positions": 4096, "top1": 0.999, "kl": 0.001, "missing": 0, "non_finite": 0},
    }
    with pytest.raises(ValueError, match=r"all-rows `score`"):
        mod.parse_generated_row_verdict(all_rows_only)

    # Context-only payload MUST fail closed!
    context_only = {"context": {"positions": 2048, "top1": 0.99, "kl": 0.01}}
    with pytest.raises(ValueError, match=r"context"):
        mod.parse_generated_row_verdict(context_only)

    # Verdict with 0 generated positions MUST fail closed!
    zero_gen = make_fidelity_verdict_payload(passed=True, gen_positions=0)
    with pytest.raises(ValueError, match="positions > 0"):
        mod.parse_generated_row_verdict(zero_gen)

    # Malformed verdict (pass=True with failure reasons, or unknown scoring_policy) MUST fail closed!
    bad_reasons = make_fidelity_verdict_payload(passed=True, reasons=["unexpected failure"])
    with pytest.raises(ValueError, match="non-empty reasons"):
        mod.parse_generated_row_verdict(bad_reasons)

    bad_policy = make_fidelity_verdict_payload(passed=True)
    bad_policy["verdict"]["scoring_policy"] = "all-rows-hack"
    with pytest.raises(ValueError, match="unrecognized scoring_policy"):
        mod.parse_generated_row_verdict(bad_policy)

    # Comparison computes exact generated-row deltas.
    base_v = mod.parse_generated_row_verdict(make_fidelity_verdict_payload(gen_top1=0.990, gen_kl=0.007, gen_nll=0.40))
    cand_v = mod.parse_generated_row_verdict(make_fidelity_verdict_payload(gen_top1=0.985, gen_kl=0.011, gen_nll=0.41))
    cmp_fid = mod.compare_generated_fidelity(base_v, cand_v)
    assert cmp_fid["gated_rows"] == "generated_only"
    assert cmp_fid["decode_top1_delta"] == pytest.approx(-0.005)
    assert cmp_fid["decode_kl_delta"] == pytest.approx(0.004)
    assert cmp_fid["decode_nll_delta"] == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# 4. G8 exactness & verbatim refusal matching tests
# ---------------------------------------------------------------------------


def test_g8_exactness_invariance_and_exact_refusal_matching(tmp_path: Path):
    """G8 refusal evaluator must reject unknown-key/usage false positives and accept exact verbatim refusals."""
    mod = load_module()
    spec_q4 = mod.resolve_family_spec("qwen4_moe")
    checks = mod._build_g8_refusal_checks(
        repo_root=ROOT,
        config_path=str(tmp_path / "cfg"),
        wip_slot="agy-g8",
        spec=spec_q4,
        primary_bms="i4m",
        nonce_seed="seed-g8",
        live_fail_closed=False,
    )
    by_id = {c.case_id: c for c in checks}
    assert "refuse_rotated_i4mr" not in by_id
    assert "refuse_rotated_i8_i4mr" in by_id
    assert "refuse_native_mtp_with_bms" in by_id
    assert "refuse_decode_rows_gt_64" in by_id

    # Unknown-key / usage / generic errors MUST NEVER pass!
    for bogus in (
        "unknown configuration key: GQA_KV_CACHE",
        "unused configuration key: SPECULATOR_DEPTH",
        "usage: run.sh --set GQA_KV_CACHE=i4mr",
        "unrecognized option --mtp",
        "generic failure: cannot start",
    ):
        for chk in checks:
            res = mod.evaluate_fail_closed_output(1, bogus, chk.expected_error_patterns)
            assert res["passed"] is False, f"{chk.case_id} vacuously accepted {bogus!r}"

    # Zero exit code MUST fail even with verbatim refusal string!
    assert (
        mod.evaluate_fail_closed_output(
            0,
            "qwen4_moe BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off",
            by_id["refuse_native_mtp_with_bms"].expected_error_patterns,
        )["passed"]
        is False
    )

    # Exact verbatim refusal outputs MUST pass!
    exact_outputs = {
        "refuse_rotated_i8_i4mr": "GQA KV cache i8:i4mr is a BMS page format (Design B i4m) that no family serves in this build yet",
        "refuse_native_mtp_with_bms": "Error: qwen4_moe BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off",
        "refuse_decode_rows_gt_64": "Error: BMS KV pages need DECODE_ROWS of at most 64 (got 128)",
    }
    for cid, msg in exact_outputs.items():
        res = mod.evaluate_fail_closed_output(1, msg, by_id[cid].expected_error_patterns)
        assert res["passed"] is True, f"{cid} rejected valid verbatim message {msg!r}"
        assert res["forbidden_error_matched"] is None

    # Greedy output comparator catches token_ids and text divergence.
    ref = [
        {
            "id": "p0",
            "prompt_sha256": "aaa",
            "content": "hello world",
            "reasoning_content": "",
            "finish_reason": "stop",
            "completion_tokens": 2,
            "token_ids": [10, 20],
        }
    ]
    same = [dict(ref[0])]
    diff_tok = [{**ref[0], "token_ids": [10, 21]}]
    diff_txt = [{**ref[0], "content": "hello earth"}]
    assert mod.compare_greedy_outputs(ref, same)["text_exact"] is True
    assert mod.compare_greedy_outputs(ref, diff_tok)["text_exact"] is False
    assert mod.compare_greedy_outputs(ref, diff_txt)["text_exact"] is False


def test_step5_decode_rows_refusal_accepts_its_launcher_message(tmp_path: Path):
    """#417: Step-5 caps decode/verify rows at 64 for every KV format, so a BMS launch with
    DECODE_ROWS=128 is refused by that cap (the real launcher message on hardware); other
    families do not accept the Step-5 wording."""
    mod = load_module()
    message = ("Error: unsupported --decode-rows=128 for step5 (supported up to 64): Step-5 decode runtime "
               "currently caps verify rows at 64 (pending Step-5 port, #2184)")
    patterns = {}
    for family in ("step5", "qwen4_moe"):
        checks = mod._build_g8_refusal_checks(
            repo_root=ROOT, config_path=str(tmp_path / "cfg"), wip_slot="claude-g8",
            spec=mod.resolve_family_spec(family), primary_bms="i4m", nonce_seed="seed-g8",
            live_fail_closed=False)
        patterns[family] = {c.case_id: c for c in checks}["refuse_decode_rows_gt_64"].expected_error_patterns
    assert mod.evaluate_fail_closed_output(1, message, patterns["step5"])["passed"] is True
    assert mod.evaluate_fail_closed_output(1, message, patterns["qwen4_moe"])["passed"] is False


def test_g9_hostcache_metrics_detects_zero_spill_errors_and_page_mark_leaks():
    """G9 HostCache metrics must fail closed on zero spill/restore, nonzero errors, or idle page/mark leaks."""
    mod = load_module()
    before = {"host_cache": {"stores_completed": 0, "restores": 0}}
    clean_after = {
        "host_cache": {
            "stores_completed": 2,
            "store_bytes": 16 << 20,
            "store_latency_sum_ns": 4_000_000,
            "stores_failed": 0,
            "store_drain_timeouts": 0,
            "device_evictions": 2,
            "host_hits": 1,
            "restores": 1,
            "restore_bytes": 8 << 20,
            "restore_latency_sum_ns": 2_000_000,
            "restore_failures": 0,
            "restore_timeouts": 0,
        },
        "prefix_cache": {
            "pages": 1024,
            "pages_free": 1000,
            "pages_retained": 24,
            "entries_prompt": 1,
            "entries_turn": 0,
            "mark_family": True,
            "marks_in_use": 1,
            "marks_on_host": 0,
        },
    }
    assert mod.compute_hostcache_metrics(before, clean_after)["ok"] is True

    # Nonzero restore failure fails closed.
    bad_restore = json.loads(json.dumps(clean_after))
    bad_restore["host_cache"]["restore_failures"] = 1
    res_err = mod.compute_hostcache_metrics(before, bad_restore)
    assert res_err["ok"] is False
    assert any("restore_failures" in v for v in res_err["violations"])

    # Idle page leak fails closed.
    leaked_pages = json.loads(json.dumps(clean_after))
    leaked_pages["prefix_cache"]["pages_free"] = 999
    res_pages = mod.compute_hostcache_metrics(before, leaked_pages)
    assert res_pages["ok"] is False
    assert res_pages["pages_conserved"] is False

    # Idle mark leak fails closed.
    leaked_marks = json.loads(json.dumps(clean_after))
    leaked_marks["prefix_cache"]["marks_in_use"] = 2
    res_marks = mod.compute_hostcache_metrics(before, leaked_marks)
    assert res_marks["ok"] is False
    assert res_marks["marks_conserved"] is False


# ---------------------------------------------------------------------------
# 5. G10 /v1/memory other_bytes == 0 & G11 text-mismatch + thermal tests
# ---------------------------------------------------------------------------


def test_g10_memory_ledger_other_bytes_zero_and_bms_owners():
    """Memory ledger audit must enforce other_bytes == 0 across all stages and single-counted BMS owners."""
    mod = load_module()

    ok_payload = make_bms_memory_payload(is_bms=True, rtx_other_bytes=0, first_request_other_bytes=0)
    ok_audit = mod.audit_bms_memory_ledger(ok_payload, require_bms_owners=[mod.KV_BMS_STAGING_OWNER])
    assert ok_audit["ok"] is True
    assert ok_audit["other_bytes_total"] == 0
    assert ok_audit["bms_staging_bytes_total"] > 0

    # Nonzero other_bytes in `first_request` must fail even when `ready` was 0!
    bad_stage = make_bms_memory_payload(is_bms=True, rtx_other_bytes=0, first_request_other_bytes=4096)
    bad_audit = mod.audit_bms_memory_ledger(bad_stage, require_bms_owners=[mod.KV_BMS_STAGING_OWNER])
    assert bad_audit["ok"] is False
    assert any("first_request:rtx0" in v and "4096" in v for v in bad_audit["violations"])

    # Missing required BMS owner fails closed.
    no_bms = make_bms_memory_payload(is_bms=False, rtx_other_bytes=0)
    missing_owner = mod.audit_bms_memory_ledger(no_bms, require_bms_owners=[mod.KV_BMS_STAGING_OWNER])
    assert missing_owner["ok"] is False
    assert any("kv bms open pages" in v for v in missing_owner["violations"])

    # Duplicate BMS owner on the same device fails closed.
    dup_bms = make_bms_memory_payload(
        is_bms=True,
        bms_allocs=[
            {"space": "device", "scope": "kv bms open pages", "bytes": 16 << 20},
            {"space": "device", "scope": "kv bms open pages", "bytes": 16 << 20},
        ],
    )
    dup_audit = mod.audit_bms_memory_ledger(dup_bms, require_bms_owners=[mod.KV_BMS_STAGING_OWNER])
    assert dup_audit["ok"] is False
    assert any("duplicate BMS owner" in v for v in dup_audit["violations"])

    # Pinned RAM growth fails leak check.
    after_leaked = mod.audit_bms_memory_ledger(
        make_bms_memory_payload(is_bms=True, pinned_tracked=(64 << 20) + 8192),
        require_bms_owners=[mod.KV_BMS_STAGING_OWNER],
    )
    leak = mod.check_bms_memory_leak(ok_audit, after_leaked, tolerance_bytes=0)
    assert leak["ok"] is False
    assert leak["pinned_delta_bytes"] == 8192


def test_g11_text_mismatch_and_safe_get_thermal_confounded(tmp_path: Path):
    """G11 must flag not-like-for-like on text mismatch and CONFOUNDED on thermal error/throttling."""
    mod = load_module()

    # 1. Thermal error via HTTP 500 + malformed JSON + dead socket maps cleanly to CONFOUNDED.
    class BadThermalHandler(http.server.BaseHTTPRequestHandler):
        mode = "500"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/v1/thermal"):
                if self.mode == "500":
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"thermal error")
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b"{not-json")
                return
            self.send_response(404)
            self.end_headers()

    srv = socketserver.TCPServer(("127.0.0.1", 0), BadThermalHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    th.start()
    try:
        client = mod.ServeHttpClient(f"http://127.0.0.1:{port}")
        p1, e1 = mod.safe_get_thermal(client)
        assert p1 is None and e1 is not None and "HTTPError" in e1
        ev1 = mod.evaluate_thermal_window(p1, fetch_error=e1)
        assert ev1["confounded"] is True
        assert "thermal_payload_missing" in ev1["reasons"]

        BadThermalHandler.mode = "badjson"
        p2, e2 = mod.safe_get_thermal(client)
        assert p2 is None and e2 is not None and "JSONDecodeError" in e2
    finally:
        srv.shutdown()
        srv.server_close()

    # Thermal slowdown also triggers CONFOUNDED.
    throttled = make_clean_thermal_payload()
    throttled["window"]["gpus"][0]["interval"]["throttle_s"]["hw_thermal"] = 1.5
    throttled["window"]["gpus"][0]["interval"]["throttle_s"]["any"] = 1.5
    ev_th = mod.evaluate_thermal_window(throttled)
    assert ev_th["confounded"] is True
    assert any("thermal_slowdown" in r for r in ev_th["reasons"])

    # 2. VRAM headroom & bms/baseline ratio direction.
    ratios = mod.compute_bms_ab_ratios(
        {"decode_tok_s": 100.0, "prefill_tok_s": 4000.0, "median_ttft_s": 0.50, "median_decode_s": 0.64},
        {"decode_tok_s": 110.0, "prefill_tok_s": 4200.0, "median_ttft_s": 0.45, "median_decode_s": 0.58},
        baseline_vram={"kv_bytes_total": 32 << 30, "pool_tokens": 262144},
        candidate_vram={"kv_bytes_total": 32 << 30, "pool_tokens": 480000},
    )
    assert ratios["direction"] == "candidate / baseline (bms / baseline)"
    assert ratios["decode_tok_s_ratio"] == pytest.approx(1.1)
    assert ratios["kv_capacity_headroom_ratio"] > 1.8
    assert ratios["bytes_per_token_ratio"] < 0.6


# ---------------------------------------------------------------------------
# 6. Executable --dry-run CLI smoke for qwen4_moe and qwen3_8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "family,expected_canonical,expected_baseline,expect_sparks_lock",
    [
        ("qwen4_moe", "qwen4_moe", "fp8", True),
        ("qwen3_8", "qwen3_5", "i8", False),
    ],
)
def test_dry_run_cli_smoke_qwen4_moe_and_qwen3_8(
    tmp_path: Path,
    family: str,
    expected_canonical: str,
    expected_baseline: str,
    expect_sparks_lock: bool,
):
    """Executable --dry-run prints valid JSON plan with exact family keys, AB/BA order, and host-role provenance."""
    cfg = write_sample_config(tmp_path, model_id=f"org/{family}-Model", spark_count=2, rtx_gpus=1)
    out_dir = tmp_path / f"dry-{family}"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--family",
            family,
            "--config",
            str(cfg),
            "--wip",
            f"agy-{family}",
            "--host-role",
            "formal-sm121",
            "--exclusive",
            "--stages",
            "all",
            "--repeats",
            "2",
            "--nonce-seed",
            f"dry-seed-{family}",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["family"] == family
    assert plan["family_spec"]["canonical_family"] == expected_canonical
    assert plan["family_spec"]["kv_key"] == "GQA_KV_CACHE"
    assert plan["baseline_format"] == expected_baseline
    assert plan["bms_formats"] == ["i4m"]
    assert plan["host_role_provenance"]["host_role"] == "formal-sm121"
    assert plan["host_role_provenance"]["exclusive_attested"] is True
    assert ("sparks" in plan["required_locks"]) is expect_sparks_lock
    # Verify alternating AB/BA order across 2 repeats in G11.
    g11_roles = [a["role"] for a in plan["g11_arms"]]
    assert g11_roles == ["baseline", "candidate", "candidate", "baseline"]
    # Verify distinct pair seeds across repeats and identical seed within each pair.
    assert plan["g11_arms"][0]["nonce_seed"] == plan["g11_arms"][1]["nonce_seed"]
    assert plan["g11_arms"][2]["nonce_seed"] == plan["g11_arms"][3]["nonce_seed"]
    assert plan["g11_arms"][0]["nonce_seed"] != plan["g11_arms"][2]["nonce_seed"]
    # Verify unknown `KV_CACHE=` key is NEVER emitted anywhere in launch commands.
    all_cmds = [
        " ".join(a["launch_command"])
        for a in (*plan["g8_arms"], *plan["g9_arms"], *plan["g10_arms"], *plan["g11_arms"])
    ]
    assert all(" KV_CACHE=" not in c and "--set KV_CACHE=" not in c for c in all_cmds)
    assert any("GQA_KV_CACHE=i4m" in c for c in all_cmds)
    # Dry-run must not write artifacts.
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 7. Full in-process mocked 4-stage run, API-key isolation, BaseException & teardown tests
# ---------------------------------------------------------------------------


class MockServeState:
    def __init__(self, *, api_key: str, model_id: str = "org/Muse-Spark-Test") -> None:
        self.api_key = api_key
        self.model_id = model_id
        self.active_kv_format = "fp8"
        self.active_is_bms = False
        self.active_speculator = "off"
        self.spec_active_drafting = True
        self.g11_diverge_text = False
        # The family's admitted page geometry (`/v1/stats` kv_geometry); off = unreported.
        self.omit_kv_geometry = False
        self.thermal_fail_500 = False
        self.thermal_omit_now_s = False
        self.thermal_paths: list[str] = []
        self.early_host_restore_only = False
        self.force_prompt_tokens: int | None = None
        # A chat template's fixed prefix: added to every boundary prompt's word count.
        self.boundary_template_tokens = 0
        # G9 fillers before the device first spills to the host tier.
        self.evict_after_fillers = 0
        self.fillers_seen = 0
        # G9 fillers report a quarter of their system prompt's characters as prompt tokens.
        self.filler_tokens_by_length = False
        self.sse_mode = "normal"  # "normal" | "truncate_no_done" | "missing_usage" | "no_finish_reason"
        self.host_stores = 0
        self.host_restores = 0
        self.drafted_tokens = 0
        self.verified_drafts = 0
        self.accepted_drafts = 0
        self.draft_verify_passes = 0
        self.lock = threading.Lock()


def start_mock_server(state: MockServeState) -> tuple[socketserver.ThreadingTCPServer, int]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if state.api_key:
                want = f"Bearer {state.api_key}"
                if self.headers.get("Authorization") != want:
                    self.send_response(401)
                    self.end_headers()
                    return False
            return True

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send_json({"ok": True})
                return
            if self.path == "/v1/models":
                self._send_json({"data": [{"id": state.model_id}]})
                return
            if self.path == "/v1/memory":
                with state.lock:
                    is_bms = state.active_is_bms
                self._send_json(make_bms_memory_payload(is_bms=is_bms, kv_bytes=32 << 30))
                return
            if self.path == "/v1/stats":
                with state.lock:
                    is_bms = state.active_is_bms
                    stores = state.host_stores
                    restores = state.host_restores
                    drafted = state.drafted_tokens
                    verified = state.verified_drafts
                    accepted = state.accepted_drafts
                    passes = state.draft_verify_passes
                    omit_geometry = state.omit_kv_geometry
                pages = 8192 if is_bms else 4096
                geometry = {} if omit_geometry else {"kv_geometry": {"pages": pages, "tokens_per_page": 64}}
                self._send_json(
                    {
                        **geometry,
                        "active": 0,
                        "prefilling": 0,
                        "totals": {
                            "drafted_tokens": drafted,
                            "verified_drafts": verified,
                            "accepted_drafts": accepted,
                            "draft_verify_passes": passes,
                        },
                        "prefix_cache": {
                            "pages": pages,
                            "pages_free": pages - 32,
                            "pages_retained": 32,
                            "entries_prompt": 1,
                            "entries_turn": 0,
                            "mark_family": True,
                            "marks_in_use": 1,
                            "marks_on_host": 0,
                        },
                        "host_cache": {
                            "stores_completed": stores,
                            "store_bytes": stores * (8 << 20),
                            "store_latency_sum_ns": stores * 2_000_000,
                            "stores_failed": 0,
                            "store_drain_timeouts": 0,
                            "device_evictions": stores,
                            "host_hits": restores,
                            "restores": restores,
                            "restore_bytes": restores * (8 << 20),
                            "restore_latency_sum_ns": restores * 1_500_000,
                            "restore_failures": 0,
                            "restore_timeouts": 0,
                            "resident_snapshots": 1,
                            "bytes_used": 8 << 20,
                            "quota_bytes": 4 << 30,
                        },
                    }
                )
                return
            if self.path.startswith("/v1/thermal"):
                with state.lock:
                    state.thermal_paths.append(self.path)
                    fail_500 = state.thermal_fail_500
                    omit_now = state.thermal_omit_now_s
                if fail_500:
                    self.send_response(500)
                    self.end_headers()
                    return
                payload = make_clean_thermal_payload()
                if omit_now:
                    payload.pop("now_s", None)
                self._send_json(payload)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages") or []
            prompt_blob = json.dumps(messages, sort_keys=True)
            digest = hashlib.sha256(prompt_blob.encode("utf-8")).hexdigest()[:12]

            with state.lock:
                is_bms = state.active_is_bms
                diverge = state.g11_diverge_text and is_bms
                spec_mode = state.active_speculator
                spec_drafting = state.spec_active_drafting
                early_only = state.early_host_restore_only
                forced_pt = state.force_prompt_tokens
                sse_mode = state.sse_mode
                if "g9-bms-filler" in prompt_blob:
                    state.fillers_seen += 1
                if "g9-bms-filler" in prompt_blob and state.fillers_seen > state.evict_after_fillers:
                    state.host_stores += 1
                    if early_only and state.host_restores == 0:
                        # Simulate an earlier restore during fillers before stats_post_evict.
                        state.host_restores += 1
                hit_tokens = 0
                if "g9-bms-target" in prompt_blob and state.host_stores > 0:
                    hit_tokens = 1800
                    if not early_only:
                        state.host_restores += 1
                spec_usage = None
                if spec_mode != "off" and spec_drafting:
                    state.drafted_tokens += 4
                    state.verified_drafts += 4
                    state.accepted_drafts += 3
                    state.draft_verify_passes += 1
                    spec_usage = {"request_id": digest, "proposed": 4, "accepted": 3, "cycles": 1}

            if forced_pt is not None:
                ptok = forced_pt
            elif "g9-bms-filler" in prompt_blob and state.filler_tokens_by_length:
                ptok = len(str(messages[0].get("content") or "")) // 4
            elif "g9-bms-target" in prompt_blob:
                ptok = 2048
            elif "[bms-boundary-" in prompt_blob and messages:
                ptok = len(str(messages[0].get("content") or "").split()) + state.boundary_template_tokens
            else:
                ptok = 128

            text = f"deterministic-reply-{digest}" + ("-bms-diverged" if diverge else "")
            usage_obj: dict[str, Any] = {
                "prompt_tokens": ptok,
                "completion_tokens": 5,
                "prompt_cache_hit_tokens": hit_tokens,
            }
            if spec_usage is not None:
                usage_obj["speculation"] = spec_usage

            finish_val = None if sse_mode == "no_finish_reason" else "stop"
            ev2: dict[str, Any] = {
                "choices": [{"delta": {"content": text[12:]}, "finish_reason": finish_val, "token_ids": [4, 5]}],
            }
            if sse_mode != "missing_usage":
                ev2["usage"] = usage_obj

            events = [
                {"choices": [{"delta": {"content": text[:12]}, "finish_reason": None, "token_ids": [1, 2, 3]}]},
                ev2,
            ]
            chunks = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events)
            if sse_mode != "truncate_no_done":
                chunks += "data: [DONE]\n\n"
            raw = chunks.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class ReusableThreadingServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
        request_queue_size = 256

    srv = ReusableThreadingServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    th.start()
    return srv, port


def test_end_to_end_mocked_four_stage_run_with_sealed_artifacts_and_zero_api_key_leak(tmp_path: Path):
    """Full 4-stage mocked run (G8-G11) verifies verdicts, REPORT.md, SHA256SUMS, and zero API-key leak."""
    # The server admits 12 concurrent requests and a 300-token pool (fillers are 128 tokens each).
    mod = load_module(launch_report=(12, 300))
    secret_key = "SUPER_SECRET_BMS_API_KEY_DO_NOT_LEAK_9911"
    key_file = tmp_path / "api.key"
    key_file.write_text(secret_key + "\n", encoding="utf-8")

    state = MockServeState(api_key=secret_key)
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(
            tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=2, rtx_gpus=1, api_key_file=key_file
        )
        out_dir = tmp_path / "e2e-out"
        # Pre-seed stale artifact to prove invalidation works.
        out_dir.mkdir(parents=True)
        (out_dir / "REPORT.md").write_text("stale report", encoding="utf-8")

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                if "--dry-run" in cmd_list:
                    if "GQA_KV_CACHE=i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i4mr is not a muse_spark KV cache format\n"
                        )
                    if "GQA_KV_CACHE=i8:i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i8:i4mr is not a muse_spark KV cache format\n"
                        )
                    if "SWA_KV_CACHE=i4m" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "SWA_KV_CACHE=i4m is not a muse_spark windowed KV cache format\n"
                        )
                    if "DRAFT_KV_CACHE=i4m" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "DRAFT_KV_CACHE=i4m is not a muse_spark KV cache format\n"
                        )
                    if "DECODE_ROWS=128" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "BMS KV pages need DECODE_ROWS of at most 64 (got 128)\n"
                        )
                    return subprocess.CompletedProcess(cmd_list, 1, "", "unexpected dry-run\n")
                # Live launch: update mock server active KV format.
                with state.lock:
                    state.active_is_bms = "GQA_KV_CACHE=i4m" in joined
                    state.active_kv_format = "i4m" if state.active_is_bms else "i8"
                    state.active_speculator = "dflash2" if "SPECULATOR=dflash2" in joined else "off"
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            if cmd_list[0].endswith("stop.sh"):
                return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
            if cmd_list[0] == "cuteafd" and cmd_list[1:4] == ["bench", "fidelity", "run"]:
                # Ensure raw API key secret NEVER appears in subprocess argv!
                assert secret_key not in joined
                assert "--api-key-file" in cmd_list
                # Probe rows go under the run's output directory, where the server may write them.
                dump_dir = Path(cmd_list[cmd_list.index("--dump-dir") + 1])
                assert dump_dir.parent == tmp_path / "cache/bms-qual/e2e-sess" and dump_dir.parent.is_dir()
                out_idx = cmd_list.index("--out") + 1
                out_path = Path(cmd_list[out_idx])
                is_cand = "bms" in cmd_list[cmd_list.index("--arm") + 1]
                fid = make_fidelity_verdict_payload(
                    passed=True,
                    gen_top1=0.986 if is_cand else 0.990,
                    gen_kl=0.011 if is_cand else 0.007,
                    include_prefill=True,
                    kv_format="i4m" if is_cand else "i8",
                    model_id="org/Muse-Spark-Test",
                    model_revision="0123456789abcdef0123456789abcdef01234567",
                    tier="standard-v2",
                )
                out_path.write_text(json.dumps(fid, indent=2), encoding="utf-8")
                return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")
            if cmd_list[0] == "nvidia-smi":
                return subprocess.CompletedProcess(
                    cmd_list,
                    0,
                    "0, GPU-00000000-0000-0000-0000-000000000000, Mock GPU, 0000:01:00.0, Enabled, 600.0, P0\n",
                    "",
                )
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-bms-e2e",
                "--cuteafd-bin",
                "cuteafd",
                "--host-role",
                "formal-sm120",
                "--stages",
                "all",
                "--batch-widths",
                "1,4,16,64",
                "--g8-prompts",
                "2",
                "--g9-prefix-chars",
                "512",
                "--g9-eviction-fillers",
                "2",
                "--golden-prompt-lens",
                "64,65,128,8192",
                "--g11-prompts",
                "2",
                "--max-tokens",
                "16",
                "--nonce-seed",
                "e2e-seed-406",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="e2e-sess", env={"CUTEAFD_CACHE_ROOT": str(tmp_path / "cache")}, repo_root=ROOT)
        api_key = mod.read_api_key(args.api_key_file, plan.topology.api_key_file)
        assert api_key == secret_key
        results = mod.run_qualification(plan, api_key=api_key, repo_root=ROOT, run_subprocess=fake_run)

        assert results["overall_verdict"] == "PASS"
        assert results["teardown_ok"] is True
        # G10 probe rows live in the session's cache scratch; teardown removes it after each server stops.
        g10_events = results["stages"]["g10-fidelity-memory"]["teardown_events"]
        g10_teardown = [e["label"] for e in g10_events]
        cleanup = next(e for e in g10_events if e["label"] == "cleanup:g10-baseline-i8:probe-rows")
        assert cleanup["command"] == mod.remove_tree_command(
            str(tmp_path / "cache/bms-qual/e2e-sess"), str(tmp_path / "cache/bms-qual")
        )
        assert g10_teardown.index("stop:g10-baseline-i8") < g10_teardown.index("cleanup:g10-baseline-i8:probe-rows")
        assert results["interrupted"] is False
        assert results["stages"]["g8-invariance"]["verdict"] == "PASS"
        assert results["stages"]["g8-invariance"]["spec_decode_parity"] == "PASS"
        assert results["stages"]["g8-invariance"]["spec_vs_decode_tested"] is True
        assert results["stages"]["g8-invariance"]["spec_vs_decode_ok"] is True
        # 1,4,16,64 requested: widths stop below the admitted 12, which is always the top width.
        assert results["stages"]["g8-invariance"]["admitted_widths"] == {
            "i4m": {"admitted_concurrency": 12, "batch_widths": [1, 4, 12]}
        }
        assert {c["width"] for c in results["stages"]["g8-invariance"]["width_checks"]} == {4, 12}
        assert results["stages"]["g9-prefix-host"]["verdict"] == "PASS"
        g9_hc = results["stages"]["g9-prefix-host"]["arms"]["g9-i4m-hostcache"]
        # The mock spills on the first filler; fillers stop there so the target stays on the host.
        assert g9_hc["eviction"] == {
            "admitted_pool_tokens": 300, "target_tokens": 375, "filler_tokens": 128, "fillers": 1, "evicted": True
        }
        assert g9_hc["host_tier"] == {"exercised": True, "reason": None}
        assert results["stages"]["g10-fidelity-memory"]["verdict"] == "PASS"
        g10_bounds = results["stages"]["g10-fidelity-memory"]["golden_boundaries"]
        assert len(g10_bounds) == 4
        assert all(b["mode"] == "http-n1-vs-batch" for b in g10_bounds)
        assert all(b["n1_prompt_tokens"] == b["prompt_len"] for b in g10_bounds)
        assert all(b["batch_prompt_tokens"] == b["prompt_len"] for b in g10_bounds)
        assert results["stages"]["g10-fidelity-memory"]["golden_reference"] == "matched"
        assert all(b["n1_mode"]["mode"] == "n1_matched_ref" for b in g10_bounds)
        assert all(b["n1_mode"]["width"] == 1 and b["batch_mode"]["width"] == 4 for b in g10_bounds)
        assert all(b["n1_mode"]["arm_id"] != b["batch_mode"]["arm_id"] for b in g10_bounds)
        assert results["stages"]["g11-matched-ab"]["verdict"] == "PASS"
        assert results["stages"]["g11-matched-ab"]["comparisons"][0]["like_for_like"] is True
        assert results["stages"]["g11-matched-ab"]["comparisons"][0]["ratios"]["kv_capacity_headroom_ratio"] == 2.0

        sealed = verify_sha256sums(out_dir)
        for required_name in (
            "manifest.json",
            "g8-invariance.json",
            "g9-prefix-host.json",
            "g10-fidelity-memory.json",
            "g11-matched-ab.json",
            "results.json",
            "REPORT.md",
        ):
            assert required_name in sealed

        # Zero API-key leak across every artifact file on disk!
        for artifact in out_dir.iterdir():
            if artifact.is_file():
                assert secret_key not in artifact.read_text(encoding="utf-8"), f"API key leaked in {artifact.name}"

        report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
        assert "Generated rows only" in report_text or "generated rows only" in report_text
        assert "candidate / baseline" in report_text
        assert "8192" in report_text

        # Now test G11 text-mismatch + thermal CONFOUNDED in live mocked run!
        state.g11_diverge_text = True
        state.thermal_fail_500 = True
        out_dir_div = tmp_path / "e2e-g11-div"
        args_div = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-bms-div",
                "--stages",
                "g11-matched-ab",
                "--g11-prompts",
                "2",
                "--max-tokens",
                "16",
                "--nonce-seed",
                "div-seed-406",
                "--output-dir",
                str(out_dir_div),
            ]
        )
        plan_div = mod.build_bms_qual_plan(args_div, session_id="div-sess", env={}, repo_root=ROOT)
        res_div = mod.run_qualification(plan_div, api_key=api_key, repo_root=ROOT, run_subprocess=fake_run)
        assert res_div["overall_verdict"] == "CONFOUNDED"
        comp_div = res_div["stages"]["g11-matched-ab"]["comparisons"][0]
        assert comp_div["prompts_matched"] is True
        assert comp_div["like_for_like"] is False
        assert "NOT like-for-like" in comp_div["not_like_for_like_warning"]
        assert comp_div["thermal_confounded"] is True
        div_report = (out_dir_div / "REPORT.md").read_text(encoding="utf-8")
        assert "NO (text differs)" in div_report
        assert "NOT like-for-like" in div_report
        verify_sha256sums(out_dir_div)

        # A server that reports no page size fails G11 closed instead of guessing 64-token pages.
        state.g11_diverge_text = False
        state.thermal_fail_500 = False
        state.omit_kv_geometry = True
        out_dir_geo = tmp_path / "e2e-g11-no-geometry"
        args_geo = mod.build_parser().parse_args(
            [
                "--family", "muse_spark", "--config", str(cfg), "--wip", "agy-bms-geo",
                "--stages", "g11-matched-ab", "--g11-prompts", "2", "--max-tokens", "16",
                "--nonce-seed", "geo-seed-558", "--output-dir", str(out_dir_geo),
            ]
        )
        plan_geo = mod.build_bms_qual_plan(args_geo, session_id="geo-sess", env={}, repo_root=ROOT)
        res_geo = mod.run_qualification(plan_geo, api_key=api_key, repo_root=ROOT, run_subprocess=fake_run)
        assert res_geo["overall_verdict"] == "FAIL"
        comp_geo = res_geo["stages"]["g11-matched-ab"]["comparisons"][0]
        assert comp_geo["verdict"] == "FAIL"
        assert comp_geo["baseline_vram"]["pool_tokens"] is None
        assert comp_geo["ratios"]["kv_capacity_headroom_ratio"] is None
        assert [e.split(":", 1)[0] for e in comp_geo["capacity_errors"]] == ["baseline", "candidate"]
        assert "kv_pool_capacity_unreported" in (out_dir_geo / "REPORT.md").read_text(encoding="utf-8")
        verify_sha256sums(out_dir_geo)
    finally:
        srv.shutdown()
        srv.server_close()


def test_base_exception_keyboard_interrupt_seals_artifacts_and_tears_down(tmp_path: Path):
    """BaseException / KeyboardInterrupt mid-stage must tear down, seal SHA256SUMS, and exit non-zero."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=1, rtx_gpus=1)
    out_dir = tmp_path / "kbd-out"
    stops_called: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0].endswith("run.sh"):
            return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
        if cmd_list[0].endswith("stop.sh"):
            stops_called.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    class InterruptingClient(mod.ServeHttpClient):
        def wait_ready(self, timeout_s: float = 900.0, poll_interval_s: float = 1.0) -> None:
            raise KeyboardInterrupt("simulated SIGINT during readiness wait")

    args = mod.build_parser().parse_args(
        [
            "--family",
            "qwen4_moe",
            "--config",
            str(cfg),
            "--wip",
            "agy-kbd",
            "--stages",
            "g8-invariance,g11-matched-ab",
            "--nonce-seed",
            "kbd-seed",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_bms_qual_plan(args, session_id="kbd-sess", env={}, repo_root=ROOT)
    results = mod.run_qualification(
        plan,
        http_client=InterruptingClient(plan.topology.base_url),
        repo_root=ROOT,
        run_subprocess=fake_run,
    )

    assert results["interrupted"] is True
    assert results["overall_verdict"] == "FAIL"
    assert results["teardown_ok"] is True
    assert results["stages"]["g8-invariance"]["interrupted"] is True
    assert results["stages"]["g8-invariance"]["error"]["type"] == "KeyboardInterrupt"
    # Second stage was not started after interrupt.
    assert "g11-matched-ab" not in results["stages"]
    # Pre-launch stop + unconditional teardown stop both ran.
    assert len(stops_called) >= 2
    assert len(results["teardown_events"]) >= 1
    sealed = verify_sha256sums(out_dir)
    assert {"manifest.json", "g8-invariance.json", "results.json", "REPORT.md"} <= set(sealed)
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "Stage Interrupted" in report_text
    assert "KeyboardInterrupt" in report_text

    # Verify CLI main() exits with 130 on KeyboardInterrupt while sealing artifacts.
    out_dir_cli = tmp_path / "kbd-cli-out"
    rc = mod.main(
        [
            "--family",
            "qwen4_moe",
            "--config",
            str(cfg),
            "--wip",
            "agy-kbd-cli",
            "--stages",
            "g8-invariance",
            "--nonce-seed",
            "kbd-cli-seed",
            "--allow-unleased",
            "--output-dir",
            str(out_dir_cli),
        ],
        repo_root=ROOT,
        http_client=InterruptingClient(plan.topology.base_url),
        run_subprocess=fake_run,
    )
    assert rc == 130
    verify_sha256sums(out_dir_cli)


def test_in_loop_teardown_failure_propagates_to_teardown_ok_false(tmp_path: Path):
    """A failing in-loop stop.sh during live G8 refusal checks must flip teardown_ok=False and FAIL overall."""
    mod = load_module()
    state = MockServeState(api_key="")
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Qwen4-MoE-Test", port=port, spark_count=1, rtx_gpus=1)
        out_dir = tmp_path / "td-fail-out"
        stop_calls = 0

        def fake_run(cmd, **kwargs):
            nonlocal stop_calls
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                if "GQA_KV_CACHE=i4mr" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "GQA_KV_CACHE=i4mr is not a qwen4_moe KV cache format\n"
                    )
                if "GQA_KV_CACHE=i8:i4mr" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "GQA_KV_CACHE=i8:i4mr is not a qwen4_moe KV cache format\n"
                    )
                if "DRAFT_KV_CACHE=i4m" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "DRAFT_KV_CACHE=i4m is not a qwen4_moe KV cache format\n"
                    )
                if "SPECULATOR=mtp" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "qwen4_moe BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off\n"
                    )
                if "DECODE_ROWS=128" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "BMS KV pages need DECODE_ROWS of at most 64 (got 128)\n"
                    )
                with state.lock:
                    state.active_is_bms = True
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            if cmd_list[0].endswith("stop.sh"):
                stop_calls += 1
                # Fail the in-loop teardown of the first live refusal check (3rd stop.sh call:
                # call 1 = pre-launch stop of decode arm, call 2 = decode arm teardown, call 3 = live refusal teardown).
                if stop_calls == 3:
                    return subprocess.CompletedProcess(cmd_list, 1, "", "stop.sh failed: lingering container\n")
                return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "qwen4_moe",
                "--config",
                str(cfg),
                "--wip",
                "agy-td-fail",
                "--stages",
                "g8-invariance",
                "--batch-widths",
                "1,4",
                "--g8-prompts",
                "2",
                "--max-tokens",
                "8",
                "--live-fail-closed",
                "--nonce-seed",
                "td-seed-406",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="td-sess", env={}, repo_root=ROOT)
        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)

        g8 = results["stages"]["g8-invariance"]
        assert g8["widths_ok"] is True
        assert g8["refusals_ok"] is True
        assert g8["teardown_ok"] is False
        assert g8["verdict"] == "FAIL"
        assert results["teardown_ok"] is False
        assert results["overall_verdict"] == "FAIL"
        assert any(not ev["ok"] and "lingering container" in ev.get("stderr_tail", "") for ev in g8["teardown_events"])
        report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
        assert "**Teardown Hygiene (`teardown_ok`):** `FAIL`" in report_text
        verify_sha256sums(out_dir)
    finally:
        srv.shutdown()
        srv.server_close()


def test_g8_spec_vs_decode_divergence_fails_g8_verdict(tmp_path: Path):
    """Any greedy divergence between speculative and non-speculative BMS decode must fail G8."""
    mod = load_module()
    state = MockServeState(api_key="")
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)
        out_dir = tmp_path / "g8-spec-fail"

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                if "--dry-run" in cmd_list:
                    if "GQA_KV_CACHE=i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i4mr is not a muse_spark KV cache format\n"
                        )
                    if "GQA_KV_CACHE=i8:i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i8:i4mr is not a muse_spark KV cache format\n"
                        )
                    if "SWA_KV_CACHE=i4m" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "SWA_KV_CACHE=i4m is not a muse_spark windowed KV cache format\n"
                        )
                    if "DRAFT_KV_CACHE=i4m" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "DRAFT_KV_CACHE=i4m is not a muse_spark KV cache format\n"
                        )
                    if "DECODE_ROWS=128" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "BMS KV pages need DECODE_ROWS of at most 64 (got 128)\n"
                        )
                with state.lock:
                    state.active_is_bms = True
                    state.active_speculator = "dflash2" if "SPECULATOR=dflash2" in joined else "off"
                    # Force divergence ONLY when the speculator arm runs.
                    state.g11_diverge_text = "SPECULATOR=dflash2" in joined
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-spec-fail",
                "--stages",
                "g8-invariance",
                "--batch-widths",
                "1,4",
                "--g8-prompts",
                "2",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "spec-fail-seed",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="spec-fail-sess", env={}, repo_root=ROOT)
        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)
        g8 = results["stages"]["g8-invariance"]
        assert g8["widths_ok"] is True
        assert g8["refusals_ok"] is True
        assert g8["spec_decode_parity"] == "FAIL"
        assert g8["spec_checks"][0]["speculation_active"] is True
        assert g8["spec_vs_decode_tested"] is True
        assert g8["spec_vs_decode_ok"] is False
        assert g8["verdict"] == "FAIL"
        assert results["overall_verdict"] == "FAIL"
        verify_sha256sums(out_dir)
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 8. Review #1311 (I1-I8) targeted regression tests
# ---------------------------------------------------------------------------


def test_i1_g9_requires_post_evict_to_after_host_restore_delta(tmp_path: Path):
    """I1: Earlier restore before eviction followed by a pure device-cache replay (delta == 0) must FAIL G9."""
    mod = load_module()
    before = {"host_cache": {"stores_completed": 0, "store_bytes": 0, "host_hits": 0, "restores": 0, "restore_bytes": 0}}
    post_evict_with_prior_restore = {
        "host_cache": {
            "stores_completed": 2,
            "store_bytes": 16 << 20,
            "store_latency_sum_ns": 4_000_000,
            "stores_failed": 0,
            "store_drain_timeouts": 0,
            "device_evictions": 2,
            "host_hits": 1,
            "restores": 1,
            "restore_bytes": 8 << 20,
            "restore_latency_sum_ns": 2_000_000,
            "restore_failures": 0,
            "restore_timeouts": 0,
        },
    }
    after_device_only_replay = {
        "host_cache": dict(post_evict_with_prior_restore["host_cache"]),
        "prefix_cache": {
            "pages": 1024,
            "pages_free": 1000,
            "pages_retained": 24,
            "entries_prompt": 1,
            "entries_turn": 0,
            "mark_family": True,
            "marks_in_use": 1,
            "marks_on_host": 0,
        },
    }
    # Whole-workload restore delta is 1, but post_evict -> after delta is 0 -> MUST FAIL!
    res_zero = mod.compute_hostcache_metrics(
        before, after_device_only_replay, post_evict_stats=post_evict_with_prior_restore
    )
    assert res_zero["ok"] is False
    assert res_zero["post_evict_checked"] is True
    assert res_zero["post_evict_host_hits"] == 0
    assert res_zero["post_evict_restores"] == 0
    assert any("post-eviction host restore delta" in v for v in res_zero["violations"])

    # Positive host_hits delta without restores delta -> MUST FAIL!
    hits_only = json.loads(json.dumps(after_device_only_replay))
    hits_only["host_cache"]["host_hits"] = 2
    assert mod.compute_hostcache_metrics(before, hits_only, post_evict_stats=post_evict_with_prior_restore)["ok"] is False

    # Positive restores delta without host_hits delta -> MUST FAIL!
    restores_only = json.loads(json.dumps(after_device_only_replay))
    restores_only["host_cache"]["restores"] = 2
    restores_only["host_cache"]["restore_bytes"] = 16 << 20
    assert (
        mod.compute_hostcache_metrics(before, restores_only, post_evict_stats=post_evict_with_prior_restore)["ok"]
        is False
    )

    # Positive post_evict -> after host_hits AND restores AND restore_bytes -> PASS!
    genuine_restore = json.loads(json.dumps(after_device_only_replay))
    genuine_restore["host_cache"]["host_hits"] = 2
    genuine_restore["host_cache"]["restores"] = 2
    genuine_restore["host_cache"]["restore_bytes"] = 16 << 20
    genuine_restore["host_cache"]["restore_latency_sum_ns"] = 4_000_000
    res_ok = mod.compute_hostcache_metrics(before, genuine_restore, post_evict_stats=post_evict_with_prior_restore)
    assert res_ok["ok"] is True
    assert res_ok["post_evict_host_hits"] == 1
    assert res_ok["post_evict_restores"] == 1

    # End-to-end mocked G9 stage where an earlier restore runs before post_evict and final replay hits device cache.
    state = MockServeState(api_key="")
    state.early_host_restore_only = True
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)
        out_dir = tmp_path / "g9-i1-fail"

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0].endswith("run.sh"):
                with state.lock:
                    state.active_is_bms = True
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-g9-i1",
                "--stages",
                "g9-prefix-host",
                "--g9-prefix-chars",
                "512",
                "--g9-eviction-fillers",
                "2",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "g9-i1-seed",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="g9-i1", env={}, repo_root=ROOT)
        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)
        g9 = results["stages"]["g9-prefix-host"]
        assert g9["verdict"] == "FAIL"
        hc_arm = g9["arms"]["g9-i4m-hostcache"]["host_cache"]
        assert hc_arm["restores"] >= 1
        assert hc_arm["post_evict_restores"] == 0
        assert hc_arm["post_evict_host_hits"] == 0
        assert hc_arm["ok"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_thermal_missing_busy_stats_keep_window_clocks_separate():
    mod = load_module()
    payload = make_clean_thermal_payload()
    gpu = payload["window"]["gpus"][0]
    del gpu["busy"]
    gpu["sm_clock_mhz"] = {"min": 2782.0, "mean": 2786.0}
    gpu["interval"]["sm_clock_mean_mhz"] = 2785.1
    row = mod.evaluate_thermal_window(payload)["gpus"][0]
    assert row["busy_fraction"] is None
    assert row["busy_sm_clock_mean_mhz"] is None and row["busy_sm_clock_min_mhz"] is None
    assert (row["sm_clock_min_mhz"], row["sm_clock_mean_mhz"]) == (2782.0, 2786.0)
    assert row["interval_sm_clock_mean_mhz"] == 2785.1


def test_i2_thermal_zero_coverage_and_missing_now_s_mark_confounded(tmp_path: Path):
    """I2: Zero/incomplete thermal coverage or missing start now_s must mark CONFOUNDED without unbounded fallback."""
    mod = load_module()

    # 1. Zero covered_s and zero reason_covered_s with zero throttle map -> CONFOUNDED (never clean).
    zero_cov = make_clean_thermal_payload()
    zero_cov["window"]["gpus"][0]["interval"]["covered_s"] = 0.0
    zero_cov["window"]["gpus"][0]["interval"]["reason_covered_s"] = 0.0
    ev_zero = mod.evaluate_thermal_window(zero_cov)
    assert ev_zero["confounded"] is True
    assert any("missing_or_zero_coverage" in r for r in ev_zero["reasons"])
    assert any("missing_or_zero_reason_coverage" in r for r in ev_zero["reasons"])

    # 2. Empty throttle map even with positive coverage -> CONFOUNDED.
    empty_map = make_clean_thermal_payload()
    empty_map["window"]["gpus"][0]["interval"]["throttle_s"] = {}
    ev_empty = mod.evaluate_thermal_window(empty_map)
    assert ev_empty["confounded"] is True
    assert any("throttle_reasons_unknown" in r for r in ev_empty["reasons"])

    # 3. Partial sample coverage (2s of 10s timed window) -> CONFOUNDED.
    partial_cov = make_clean_thermal_payload()
    partial_cov["window"]["gpus"][0]["interval"]["covered_s"] = 2.0
    partial_cov["window"]["gpus"][0]["interval"]["reason_covered_s"] = 2.0
    ev_partial = mod.evaluate_thermal_window(partial_cov)
    assert ev_partial["confounded"] is True
    assert any("incomplete_sample_coverage" in r for r in ev_partial["reasons"])

    # 4. Missing reason_covered_s field -> CONFOUNDED (must not silently copy covered_s).
    missing_rcov = make_clean_thermal_payload()
    del missing_rcov["window"]["gpus"][0]["interval"]["reason_covered_s"]
    ev_mrcov = mod.evaluate_thermal_window(missing_rcov)
    assert ev_mrcov["confounded"] is True
    assert any("missing_or_zero_reason_coverage" in r for r in ev_mrcov["reasons"])

    # 5. Live G11 run where thermal_start omits now_s -> CONFOUNDED directly, NO unbounded end query.
    state = MockServeState(api_key="")
    state.thermal_omit_now_s = True
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)
        out_dir = tmp_path / "g11-i2-missing-now"

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0].endswith("run.sh"):
                with state.lock:
                    state.active_is_bms = "GQA_KV_CACHE=i4m" in " ".join(cmd_list)
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-g11-i2",
                "--stages",
                "g11-matched-ab",
                "--g11-prompts",
                "2",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "g11-i2-seed",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="g11-i2", env={}, repo_root=ROOT)
        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)
        g11 = results["stages"]["g11-matched-ab"]
        assert g11["verdict"] == "CONFOUNDED"
        assert results["overall_verdict"] == "CONFOUNDED"
        # Exactly 2 arms -> exactly 2 start queries (never a second unbounded end query per arm!).
        assert state.thermal_paths == ["/v1/thermal", "/v1/thermal"]
        for arm_rec in g11["arms"].values():
            assert arm_rec["thermal"]["confounded"] is True
            assert any("missing_or_invalid_thermal_start_now_s" in r for r in arm_rec["thermal"]["reasons"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_i3_sse_truncation_and_missing_usage_fail_cleanly(tmp_path: Path):
    """I3: Truncated SSE (missing [DONE]), missing finish_reason, or missing usage must raise RuntimeError."""
    mod = load_module()
    state = MockServeState(api_key="")
    srv, port = start_mock_server(state)
    try:
        client = mod.ServeHttpClient(f"http://127.0.0.1:{port}")

        # 1. Truncated SSE before data: [DONE] raises cleanly.
        state.sse_mode = "truncate_no_done"
        with pytest.raises(RuntimeError, match=r"\[DONE\]"):
            client.chat_completion_greedy(
                model="org/Test", messages=[{"role": "user", "content": "hi"}], max_tokens=8
            )

        # 2. Missing finish_reason before [DONE] raises cleanly.
        state.sse_mode = "no_finish_reason"
        with pytest.raises(RuntimeError, match="finish_reason"):
            client.chat_completion_greedy(
                model="org/Test", messages=[{"role": "user", "content": "hi"}], max_tokens=8
            )

        # 3. Missing usage raises cleanly so G11 can never pass with missing throughput ratios.
        state.sse_mode = "missing_usage"
        with pytest.raises(RuntimeError, match="usage"):
            client.chat_completion_greedy(
                model="org/Test", messages=[{"role": "user", "content": "hi"}], max_tokens=8
            )

        # 4. Two identically truncated replies in G11 fail the stage rather than passing exactness/throughput.
        state.sse_mode = "truncate_no_done"
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)
        out_dir = tmp_path / "g11-i3-trunc"

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0].endswith("run.sh"):
                with state.lock:
                    state.active_is_bms = "GQA_KV_CACHE=i4m" in " ".join(cmd_list)
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-g11-i3",
                "--stages",
                "g11-matched-ab",
                "--g11-prompts",
                "1",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "g11-i3-seed",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="g11-i3", env={}, repo_root=ROOT)
        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)
        assert results["stages"]["g11-matched-ab"]["verdict"] == "FAIL"
        assert results["overall_verdict"] == "FAIL"
        assert "[DONE]" in results["stages"]["g11-matched-ab"]["error"]["message"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_i4_instance_override_uses_effective_config_for_stop_launch_and_refusals(tmp_path: Path):
    """I4: --instance override must synthesize one effective config used by pre-launch stop, launch, teardown, and refusals."""
    mod = load_module()
    state = MockServeState(api_key="")
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(
            tmp_path,
            model_id="org/Qwen4-MoE-Test",
            port=port,
            spark_count=1,
            rtx_gpus=1,
            instance="prod-unrelated",
        )
        out_dir = tmp_path / "i4-effective-cfg"
        seen_stop_cfgs: list[dict[str, str]] = []
        seen_launch_cfgs: list[dict[str, str]] = []
        seen_cfg_paths: list[str] = []

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith(("stop.sh", "run.sh")):
                cfg_idx = cmd_list.index("--config") + 1
                used_cfg_path = Path(cmd_list[cfg_idx])
                seen_cfg_paths.append(str(used_cfg_path))
                parsed_cfg = mod.parse_config_file(used_cfg_path)
                if cmd_list[0].endswith("stop.sh"):
                    seen_stop_cfgs.append(parsed_cfg)
                    return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
                seen_launch_cfgs.append(parsed_cfg)
                if "GQA_KV_CACHE=i4mr" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "GQA_KV_CACHE=i4mr is not a qwen4_moe KV cache format\n"
                    )
                if "GQA_KV_CACHE=i8:i4mr" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "GQA_KV_CACHE=i8:i4mr is not a qwen4_moe KV cache format\n"
                    )
                if "DRAFT_KV_CACHE=i4m" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "DRAFT_KV_CACHE=i4m is not a qwen4_moe KV cache format\n"
                    )
                if "SPECULATOR=mtp" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "qwen4_moe BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off\n"
                    )
                if "DECODE_ROWS=128" in joined:
                    return subprocess.CompletedProcess(
                        cmd_list, 1, "", "BMS KV pages need DECODE_ROWS of at most 64 (got 128)\n"
                    )
                with state.lock:
                    state.active_is_bms = True
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "qwen4_moe",
                "--config",
                str(cfg),
                "--wip",
                "agy-i4",
                "--instance",
                "custom-inst",
                "--hosts",
                "spark-custom",
                "--peer-ips",
                "192.0.2.77",
                "--stages",
                "g8-invariance",
                "--batch-widths",
                "1,4",
                "--g8-prompts",
                "1",
                "--max-tokens",
                "8",
                "--live-fail-closed",
                "--nonce-seed",
                "i4-seed",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="i4-sess", env={}, repo_root=ROOT)
        # Building the plan alone (as in --dry-run) must not create output_dir.
        assert not out_dir.exists()
        assert plan.effective_config_path != str(cfg)
        assert plan.effective_config_text is not None
        assert "INSTANCE=custom-inst" in plan.effective_config_text
        assert "prod-unrelated" not in plan.effective_config_text

        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)
        assert results["overall_verdict"] == "PASS"
        # Pre-launch stop, arm teardown stop, and live refusal teardown stops all ran.
        assert len(seen_stop_cfgs) >= 4
        assert len(seen_launch_cfgs) >= 5
        # Original source config was NEVER passed to stop.sh or run.sh!
        assert all(p == plan.effective_config_path for p in seen_cfg_paths)
        assert str(cfg) not in seen_cfg_paths
        for parsed in (*seen_stop_cfgs, *seen_launch_cfgs):
            assert parsed.get("INSTANCE") == "custom-inst"
            assert parsed.get("SPARK_0_HOST") == "spark-custom"
            assert parsed.get("SPARK_0_LANE_A") == "192.0.2.77"
            assert parsed.get("SPARK_COUNT") == "1"
        sealed = verify_sha256sums(out_dir)
        assert "effective.config" in sealed
    finally:
        srv.shutdown()
        srv.server_close()


def test_i5_explicit_locks_cannot_weaken_inferred_topology_locks(tmp_path: Path):
    """I5: Explicit --locks must fail closed whenever it omits any GPU/Spark lock required by effective topology."""
    mod = load_module()
    cfg_2gpu_sparks = write_sample_config(
        tmp_path, model_id="org/Qwen4-MoE-Test", spark_count=2, rtx_gpus=2
    )
    spec_q4 = mod.resolve_family_spec("qwen4_moe")
    topo_2gpu = mod.extract_topology(cfg_2gpu_sparks, mod.parse_config_file(cfg_2gpu_sparks))
    assert mod.infer_required_locks(topo_2gpu, spec_q4) == ["sparks", "gpu0", "gpu1"]

    # Explicit --locks gpu0 omits sparks and gpu1 -> MUST FAIL CLOSED!
    with pytest.raises(ValueError, match=r"omits required hardware lock"):
        mod.compute_required_locks(topo_2gpu, spec_q4, "gpu0")

    # Explicit --locks sparks,gpu0 omits gpu1 -> MUST FAIL CLOSED!
    with pytest.raises(ValueError, match="gpu1"):
        mod.compute_required_locks(topo_2gpu, spec_q4, "sparks,gpu0")

    # Exact match (any order) or superset -> ACCEPTED and canonicalized.
    assert mod.compute_required_locks(topo_2gpu, spec_q4, "gpu1,gpu0,sparks") == ["sparks", "gpu0", "gpu1"]

    # CLI exits 2 when --locks weakens inferred locks.
    rc_weak = mod.main(
        [
            "--family",
            "qwen4_moe",
            "--config",
            str(cfg_2gpu_sparks),
            "--wip",
            "agy-i5",
            "--locks",
            "gpu0",
            "--nonce-seed",
            "i5-seed",
            "--output-dir",
            str(tmp_path / "out-weak"),
            "--dry-run",
        ]
    )
    assert rc_weak == 2

    # Host/peer-IP overrides adding Sparks to a 0-Spark config MUST require sparks lock!
    cfg_0spark = tmp_path / "zero-spark.config"
    cfg_0spark.write_text(
        "\n".join(
            [
                "MODEL_ID=org/Qwen4-MoE-Test",
                "RTX_GPUS=1",
                "COORDINATOR_GPUS=0",
                "SPARK_COUNT=0",
                "ADDR=127.0.0.1:8000",
                "EXPERT_PORT=19441",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc_override_weak = mod.main(
        [
            "--family",
            "qwen4_moe",
            "--config",
            str(cfg_0spark),
            "--wip",
            "agy-i5-ov",
            "--hosts",
            "spark-a,spark-b",
            "--peer-ips",
            "192.0.2.10,192.0.2.11",
            "--locks",
            "gpu0",
            "--nonce-seed",
            "i5-ov-seed",
            "--output-dir",
            str(tmp_path / "out-ov-weak"),
            "--dry-run",
        ]
    )
    assert rc_override_weak == 2

    # Disabling Sparks via --hosts "" drops sparks from effective topology so --locks gpu0,gpu1 passes.
    args_no_sparks = mod.build_parser().parse_args(
        [
            "--family",
            "qwen4_moe",
            "--config",
            str(cfg_2gpu_sparks),
            "--wip",
            "agy-i5-nospark",
            "--hosts",
            "",
            "--locks",
            "gpu0,gpu1",
            "--nonce-seed",
            "i5-ns-seed",
            "--output-dir",
            str(tmp_path / "out-ns"),
        ]
    )
    plan_ns = mod.build_bms_qual_plan(args_no_sparks, session_id="i5-ns", env={}, repo_root=ROOT)
    assert plan_ns.required_locks == ["gpu0", "gpu1"]
    assert plan_ns.effective_config_text is not None
    assert "SPARK_COUNT=0" in plan_ns.effective_config_text


def test_i6_g10_golden_requires_distinct_n1_vs_batch_and_exact_prompt_tokens(tmp_path: Path):
    """I6: Identical single-mode calls or wrong usage.prompt_tokens must fail G10 golden boundary checks."""
    mod = load_module()

    base_rec = {
        "id": "boundary_64",
        "prompt_sha256": "abc123",
        "content": "same",
        "reasoning_content": "",
        "finish_reason": "stop",
        "prompt_tokens": 64,
        "completion_tokens": 4,
    }
    n1_mode = {"mode": "n1_exact_ref", "arm_id": "g10-bms-i4m-n1-ref", "width": 1}
    batch_mode = {"mode": "batched_n", "arm_id": "g10-bms-i4m", "width": 4}

    # 1. Identical single-mode calls (same mode / width=1 on both sides) MUST FAIL!
    ev_same_mode = mod.evaluate_golden_boundary_check(
        target_prompt_len=64,
        n1_record=base_rec,
        batch_record=dict(base_rec),
        n1_mode=n1_mode,
        batch_mode=dict(n1_mode),
    )
    assert ev_same_mode["passed"] is False
    assert any("identical_or_non_batched_golden_mode" in v for v in ev_same_mode["violations"])

    # 2. Wrong prompt_tokens (e.g. 128 when boundary is 64) MUST FAIL!
    ev_wrong_pt = mod.evaluate_golden_boundary_check(
        target_prompt_len=64,
        n1_record={**base_rec, "prompt_tokens": 128},
        batch_record={**base_rec, "prompt_tokens": 128},
        n1_mode=n1_mode,
        batch_mode=batch_mode,
    )
    assert ev_wrong_pt["passed"] is False
    assert any("n1_prompt_tokens_mismatch" in v for v in ev_wrong_pt["violations"])
    assert any("batch_prompt_tokens_mismatch" in v for v in ev_wrong_pt["violations"])

    # 3. Distinct N=1 vs N=4 modes + exact prompt_tokens == 64 + exact match -> PASS!
    ev_ok = mod.evaluate_golden_boundary_check(
        target_prompt_len=64,
        n1_record=base_rec,
        batch_record=dict(base_rec),
        n1_mode=n1_mode,
        batch_mode=batch_mode,
    )
    assert ev_ok["passed"] is True

    # 4. --golden-command missing {prompt_len} fails closed.
    cfg_dummy = write_sample_config(tmp_path)
    with pytest.raises(ValueError, match=r"\{prompt_len\}"):
        args_bad_gcmd = mod.build_parser().parse_args(
            [
                "--family",
                "qwen4_moe",
                "--config",
                str(cfg_dummy),
                "--wip",
                "agy-i6-cmd",
                "--stages",
                "g10-fidelity-memory",
                "--golden-command",
                "echo fixed-length",
                "--nonce-seed",
                "i6-cmd-seed",
                "--output-dir",
                str(tmp_path / "out-bad-cmd"),
            ]
        )
        mod.build_bms_qual_plan(args_bad_gcmd, session_id="i6-bad", env={}, repo_root=ROOT)

    # 5. Live mocked G10 run where server returns constant prompt_tokens=128 fails G10 on 64/65/8192!
    state = MockServeState(api_key="")
    state.force_prompt_tokens = 128
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)
        out_dir = tmp_path / "g10-i6-wrong-pt"

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                with state.lock:
                    state.active_is_bms = "GQA_KV_CACHE=i4m" in joined
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            if cmd_list[0] == "cuteafd" and cmd_list[1:4] == ["bench", "fidelity", "run"]:
                out_path = Path(cmd_list[cmd_list.index("--out") + 1])
                is_cand = "bms" in cmd_list[cmd_list.index("--arm") + 1]
                fid = make_fidelity_verdict_payload(
                    passed=True,
                    include_prefill=True,
                    kv_format="i4m" if is_cand else "i8",
                    model_id="org/Muse-Spark-Test",
                    model_revision="0123456789abcdef0123456789abcdef01234567",
                    tier="standard-v2",
                )
                out_path.write_text(json.dumps(fid), encoding="utf-8")
                return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-g10-i6",
                "--cuteafd-bin",
                "cuteafd",
                "--stages",
                "g10-fidelity-memory",
                "--golden-prompt-lens",
                "64,65,128",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "g10-i6-seed",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="g10-i6", env={"CUTEAFD_CACHE_ROOT": str(tmp_path / "cache")}, repo_root=ROOT)
        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)
        g10 = results["stages"]["g10-fidelity-memory"]
        assert g10["verdict"] == "FAIL"
        assert g10["comparisons"][0]["golden_boundaries_ok"] is False
        by_len = {b["requested_prompt_len"]: b for b in g10["golden_boundaries"]}
        assert by_len[64]["passed"] is False
        assert by_len[65]["passed"] is False
        # The constant 128 is also the template floor, so 128 moves past it (#416) and misses too.
        assert {n: b["prompt_len"] for n, b in by_len.items()} == {64: 192, 65: 193, 128: 256}
        assert all(b["template_floor_tokens"] == 128 and b["passed"] is False for b in by_len.values())
    finally:
        srv.shutdown()
        srv.server_close()


def test_i7_per_format_fidelity_binding_and_metadata_validation(tmp_path: Path):
    """I7: Sharing one fidelity artifact across formats or mismatched format/model/revision/tier must fail closed."""
    mod = load_module()
    model_id = "org/Muse-Spark-Test"
    rev = "0123456789abcdef0123456789abcdef01234567"

    base_file = tmp_path / "fid-i8.json"
    cand1_file = tmp_path / "fid-i4m.json"
    cand2_file = tmp_path / "fid-i8_i4m.json"
    base_file.write_text(
        json.dumps(
            make_fidelity_verdict_payload(
                passed=True, include_prefill=True, kv_format="i8", model_id=model_id, model_revision=rev, tier="standard-v2"
            )
        ),
        encoding="utf-8",
    )
    cand1_file.write_text(
        json.dumps(
            make_fidelity_verdict_payload(
                passed=True, include_prefill=True, kv_format="i4m", model_id=model_id, model_revision=rev, tier="standard-v2"
            )
        ),
        encoding="utf-8",
    )
    cand2_file.write_text(
        json.dumps(
            make_fidelity_verdict_payload(
                passed=True, include_prefill=True, kv_format="i8:i4m", model_id=model_id, model_revision=rev, tier="standard"
            )
        ),
        encoding="utf-8",
    )

    # 1. Bare --fidelity-candidate-json path refused when >1 BMS format is qualified!
    with pytest.raises(ValueError, match="bare --fidelity-candidate-json path is refused"):
        mod.parse_fidelity_artifact_bindings(
            baseline_format="i8",
            bms_formats=["i4m", "i8:i4m"],
            candidate_json_raw=[str(cand1_file)],
        )

    # 2. Bare --fidelity-json file path always refused!
    with pytest.raises(ValueError, match="bare --fidelity-json file path is refused"):
        mod.parse_fidelity_artifact_bindings(
            baseline_format="i8",
            bms_formats=["i4m"],
            fidelity_json_raw=[str(cand1_file)],
        )

    # 3. Reusing the exact same file for two formats via <format>=<path> refused!
    with pytest.raises(ValueError, match="fidelity artifact reuse refused"):
        mod.parse_fidelity_artifact_bindings(
            baseline_format="i8",
            bms_formats=["i4m", "i8:i4m"],
            fidelity_json_raw=[f"i4m={cand1_file}", f"i8:i4m={cand1_file}"],
        )

    # 4. Partial candidate bindings (missing second format) refused!
    with pytest.raises(ValueError, match="missing artifact"):
        mod.parse_fidelity_artifact_bindings(
            baseline_format="i8",
            bms_formats=["i4m", "i8:i4m"],
            fidelity_json_raw=[f"i4m={cand1_file}"],
        )

    # 5. Metadata validator rejects wrong kv_format, wrong model, wrong revision, wrong tier, and missing metadata!
    good_payload = json.loads(cand1_file.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="kv_format mismatch"):
        mod.validate_fidelity_artifact_metadata(
            good_payload,
            expected_kv_format="i8:i4m",
            expected_kv_key="GQA_KV_CACHE",
            expected_model_id=model_id,
            expected_model_revision=rev,
            expected_tier="standard",
        )
    with pytest.raises(ValueError, match="model mismatch"):
        mod.validate_fidelity_artifact_metadata(
            good_payload,
            expected_kv_format="i4m",
            expected_kv_key="GQA_KV_CACHE",
            expected_model_id="org/Other-Model",
            expected_model_revision=rev,
            expected_tier="standard",
        )
    with pytest.raises(ValueError, match="revision mismatch"):
        mod.validate_fidelity_artifact_metadata(
            good_payload,
            expected_kv_format="i4m",
            expected_kv_key="GQA_KV_CACHE",
            expected_model_id=model_id,
            expected_model_revision="ffffffffffffffffffffffffffffffffffffffff",
            expected_tier="standard",
        )
    with pytest.raises(ValueError, match="tier mismatch"):
        mod.validate_fidelity_artifact_metadata(
            good_payload,
            expected_kv_format="i4m",
            expected_kv_key="GQA_KV_CACHE",
            expected_model_id=model_id,
            expected_model_revision=rev,
            expected_tier="full",
        )
    bare_verdict = make_fidelity_verdict_payload(passed=True, include_prefill=True)
    with pytest.raises(ValueError, match="missing kv_format"):
        mod.validate_fidelity_artifact_metadata(
            bare_verdict,
            expected_kv_format="i4m",
            expected_kv_key="GQA_KV_CACHE",
            expected_model_id=model_id,
            expected_model_revision=rev,
            expected_tier="standard",
            strict_required=True,
        )

    # 6. End-to-end G10 run with valid per-format --fidelity-json bindings across 2 BMS formats succeeds,
    #    and swapping wrong format metadata into cand2 fails G10 cleanly!
    state = MockServeState(api_key="")
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id=model_id, port=port, spark_count=1, rtx_gpus=1)

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                with state.lock:
                    state.active_is_bms = ("GQA_KV_CACHE=i4m" in joined) or ("GQA_KV_CACHE=i8:i4m" in joined)
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args_ok = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-i7-ok",
                "--bms-format",
                "i4m,i8:i4m",
                "--stages",
                "g10-fidelity-memory",
                "--golden-prompt-lens",
                "64,65",
                "--fidelity-json",
                f"i8={base_file}",
                "--fidelity-json",
                f"i4m={cand1_file}",
                "--fidelity-json",
                f"i8:i4m={cand2_file}",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "i7-ok-seed",
                "--output-dir",
                str(tmp_path / "g10-i7-ok"),
            ]
        )
        plan_ok = mod.build_bms_qual_plan(args_ok, session_id="i7-ok", env={"CUTEAFD_CACHE_ROOT": str(tmp_path / "cache")}, repo_root=ROOT)
        res_ok = mod.run_qualification(plan_ok, repo_root=ROOT, run_subprocess=fake_run)
        assert res_ok["stages"]["g10-fidelity-memory"]["verdict"] == "PASS"
        assert len(res_ok["stages"]["g10-fidelity-memory"]["comparisons"]) == 2

        # Now copy cand1 (kv_format="i4m") into a separate file bound to i8:i4m -> metadata mismatch MUST FAIL!
        spoofed_file = tmp_path / "fid-spoofed-i8_i4m.json"
        spoofed_file.write_text(cand1_file.read_text(encoding="utf-8"), encoding="utf-8")
        args_bad = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg),
                "--wip",
                "agy-i7-bad",
                "--bms-format",
                "i4m,i8:i4m",
                "--stages",
                "g10-fidelity-memory",
                "--golden-prompt-lens",
                "64",
                "--fidelity-json",
                f"i8={base_file}",
                "--fidelity-json",
                f"i4m={cand1_file}",
                "--fidelity-json",
                f"i8:i4m={spoofed_file}",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "i7-bad-seed",
                "--output-dir",
                str(tmp_path / "g10-i7-bad"),
            ]
        )
        plan_bad = mod.build_bms_qual_plan(args_bad, session_id="i7-bad", env={"CUTEAFD_CACHE_ROOT": str(tmp_path / "cache")}, repo_root=ROOT)
        res_bad = mod.run_qualification(plan_bad, repo_root=ROOT, run_subprocess=fake_run)
        assert res_bad["stages"]["g10-fidelity-memory"]["verdict"] == "FAIL"
        assert "kv_format mismatch" in res_bad["stages"]["g10-fidelity-memory"]["error"]["message"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_i8_g8_spec_decode_parity_empty_off_inactive_and_active(tmp_path: Path):
    """I8: Empty comparison list never passes; off -> UNTESTED; auto with 0 drafted -> INACTIVE_SPECULATION; drafted>0 -> PASS."""
    mod = load_module()

    # 1. Direct helper: empty comparison list NEVER awards PASS!
    empty_default = mod.evaluate_g8_spec_parity([])
    assert empty_default["spec_decode_parity"] != "PASS"
    assert empty_default["spec_vs_decode_ok"] is False
    assert empty_default["blocks_stage"] is True

    empty_planned = mod.evaluate_g8_spec_parity([], spec_arms_planned=1)
    assert empty_planned["spec_decode_parity"] == "FAIL"
    assert empty_planned["spec_vs_decode_ok"] is False
    assert empty_planned["blocks_stage"] is True

    empty_off = mod.evaluate_g8_spec_parity([], spec_arms_planned=0)
    assert empty_off["spec_decode_parity"] == "UNTESTED"
    assert empty_off["spec_vs_decode_tested"] is False
    assert empty_off["spec_vs_decode_ok"] is False

    # 2. Family defaulting to SPECULATOR=off (qwen4_moe) -> spec_decode_parity == "UNTESTED" (never PASS!).
    state = MockServeState(api_key="")
    srv, port = start_mock_server(state)
    try:
        cfg_q4 = write_sample_config(tmp_path, model_id="org/Qwen4-MoE-Test", port=port, spark_count=1, rtx_gpus=1)

        def fake_run_q4(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                if "--dry-run" in cmd_list:
                    if "GQA_KV_CACHE=i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i4mr is not a qwen4_moe KV cache format\n"
                        )
                    if "GQA_KV_CACHE=i8:i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i8:i4mr is not a qwen4_moe KV cache format\n"
                        )
                    if "SPECULATOR=mtp" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "qwen4_moe BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off\n"
                        )
                    if "DECODE_ROWS=128" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "BMS KV pages need DECODE_ROWS of at most 64 (got 128)\n"
                        )
                with state.lock:
                    state.active_is_bms = True
                    state.active_speculator = "off"
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        out_off = tmp_path / "g8-i8-off"
        args_off = mod.build_parser().parse_args(
            [
                "--family",
                "qwen4_moe",
                "--config",
                str(cfg_q4),
                "--wip",
                "agy-i8-off",
                "--stages",
                "g8-invariance",
                "--batch-widths",
                "1,4",
                "--g8-prompts",
                "2",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "i8-off-seed",
                "--output-dir",
                str(out_off),
            ]
        )
        plan_off = mod.build_bms_qual_plan(args_off, session_id="i8-off", env={}, repo_root=ROOT)
        res_off = mod.run_qualification(plan_off, repo_root=ROOT, run_subprocess=fake_run_q4)
        g8_off = res_off["stages"]["g8-invariance"]
        assert g8_off["spec_decode_parity"] == "UNTESTED"
        assert g8_off["spec_vs_decode_tested"] is False
        assert g8_off["spec_vs_decode_ok"] is False
        assert "UNTESTED" in (out_off / "REPORT.md").read_text(encoding="utf-8")

        # 3. Active SPECULATOR=auto family (muse_spark) with drafted_tokens == 0 -> INACTIVE_SPECULATION & FAIL!
        cfg_ms = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)

        def fake_run_ms(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                if "--dry-run" in cmd_list:
                    if "GQA_KV_CACHE=i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i4mr is not a muse_spark KV cache format\n"
                        )
                    if "GQA_KV_CACHE=i8:i4mr" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "GQA_KV_CACHE=i8:i4mr is not a muse_spark KV cache format\n"
                        )
                    if "SWA_KV_CACHE=i4m" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "SWA_KV_CACHE=i4m is not a muse_spark windowed KV cache format\n"
                        )
                    if "DRAFT_KV_CACHE=i4m" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "DRAFT_KV_CACHE=i4m is not a muse_spark KV cache format\n"
                        )
                    if "DECODE_ROWS=128" in joined:
                        return subprocess.CompletedProcess(
                            cmd_list, 1, "", "BMS KV pages need DECODE_ROWS of at most 64 (got 128)\n"
                        )
                with state.lock:
                    state.active_is_bms = True
                    state.active_speculator = "dflash2" if "SPECULATOR=dflash2" in joined else "off"
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        state.spec_active_drafting = False
        out_inactive = tmp_path / "g8-i8-inactive"
        args_inact = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg_ms),
                "--wip",
                "agy-i8-inact",
                "--stages",
                "g8-invariance",
                "--batch-widths",
                "1,4",
                "--g8-prompts",
                "2",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "i8-inact-seed",
                "--output-dir",
                str(out_inactive),
            ]
        )
        plan_inact = mod.build_bms_qual_plan(args_inact, session_id="i8-inact", env={}, repo_root=ROOT)
        res_inact = mod.run_qualification(plan_inact, repo_root=ROOT, run_subprocess=fake_run_ms)
        g8_inact = res_inact["stages"]["g8-invariance"]
        assert g8_inact["spec_decode_parity"] == "INACTIVE_SPECULATION"
        assert g8_inact["spec_vs_decode_tested"] is True
        assert g8_inact["spec_vs_decode_ok"] is False
        assert g8_inact["spec_checks"][0]["speculation_active"] is False
        assert g8_inact["spec_checks"][0]["speculation_activity"]["drafted_tokens"] == 0
        assert g8_inact["verdict"] == "FAIL"
        assert res_inact["overall_verdict"] == "FAIL"

        # 4. Active SPECULATOR=auto with drafted_tokens > 0 + exact match -> PASS!
        state.spec_active_drafting = True
        out_active = tmp_path / "g8-i8-active"
        args_act = mod.build_parser().parse_args(
            [
                "--family",
                "muse_spark",
                "--config",
                str(cfg_ms),
                "--wip",
                "agy-i8-act",
                "--stages",
                "g8-invariance",
                "--batch-widths",
                "1,4",
                "--g8-prompts",
                "2",
                "--max-tokens",
                "8",
                "--nonce-seed",
                "i8-act-seed",
                "--output-dir",
                str(out_active),
            ]
        )
        plan_act = mod.build_bms_qual_plan(args_act, session_id="i8-act", env={}, repo_root=ROOT)
        res_act = mod.run_qualification(plan_act, repo_root=ROOT, run_subprocess=fake_run_ms)
        g8_act = res_act["stages"]["g8-invariance"]
        assert g8_act["spec_decode_parity"] == "PASS"
        assert g8_act["spec_vs_decode_tested"] is True
        assert g8_act["spec_vs_decode_ok"] is True
        assert g8_act["spec_checks"][0]["speculation_active"] is True
        assert g8_act["spec_checks"][0]["speculation_activity"]["drafted_tokens"] > 0
        assert g8_act["verdict"] == "PASS"
        assert res_act["overall_verdict"] == "PASS"
    finally:
        srv.shutdown()
        srv.server_close()


def test_r2_lease_command_preserves_every_non_dry_run_parser_option(tmp_path: Path):
    """Review #1315: lease_command must preserve --model-id/--model-revision/--api-key-file and every non-excluded CLI option."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, model_id="org/Qwen4-MoE-Test", port=18080, spark_count=2, rtx_gpus=1)
    api_key_file = tmp_path / "override-api.key"
    api_key_file.write_text("secret-token\n", encoding="utf-8")
    console_secret_file = tmp_path / "console.secret"
    console_secret_file.write_text("console-token\n", encoding="utf-8")
    fid_base = tmp_path / "base-fid.json"
    fid_base.write_text("{}\n", encoding="utf-8")
    fid_i4m = tmp_path / "cand-i4m.json"
    fid_i4m.write_text("{}\n", encoding="utf-8")
    fid_i8i4m = tmp_path / "cand-i8i4m.json"
    fid_i8i4m.write_text("{}\n", encoding="utf-8")
    out_dir = tmp_path / "lease-roundtrip-out"

    cli_values: dict[str, list[str]] = {
        "family": ["--family", "qwen4_moe"],
        "config": ["--config", str(cfg)],
        "wip": ["--wip", "agy-lease-rt"],
        "bms_format": ["--bms-format", "i4m,i8:i4m"],
        "allow_rotated_bms": ["--allow-rotated-bms"],
        "boundary_reasoning_effort": ["--boundary-reasoning-effort", "medium"],
        "baseline_format": ["--baseline-format", "fp8"],
        "host_role": ["--host-role", "formal-sm121"],
        "exclusive": ["--exclusive"],
        "stages": ["--stages", "g8-invariance,g9-prefix-host,g10-fidelity-memory,g11-matched-ab"],
        "nonce_seed": ["--nonce-seed", "lease-rt-seed-406"],
        "repeats": ["--repeats", "3"],
        "no_interleave": ["--no-interleave"],
        "batch_widths": ["--batch-widths", "1,8,32"],
        "g8_speculator": ["--g8-speculator", "off"],
        "g8_prompts": ["--g8-prompts", "5"],
        "mini_g8_role_receipt": ["--mini-g8-role-receipt", str(tmp_path / "ordinary-role.json")],
        "mini_g9_role_receipt": ["--mini-g9-role-receipt", str(tmp_path / "g9-ordinary-role.json")],
        "speculator": ["--speculator", "off"],
        "host_cache_bytes": ["--host-cache-bytes", "6GiB"],
        "g9_prefix_chars": ["--g9-prefix-chars", "16384"],
        "g9_eviction_fillers": ["--g9-eviction-fillers", "6"],
        "g9_pool_tokens": ["--g9-pool-tokens", "65536"],
        "g9_prefix_entries": ["--g9-prefix-entries", "128"],
        "g9_skip_chunk1_ref": ["--g9-skip-chunk1-ref"],
        "golden_prompt_lens": ["--golden-prompt-lens", "64,65,256"],
        "golden_batch_n": ["--golden-batch-n", "6"],
        "golden_command": ["--golden-command", "echo {prompt_len} {bms_format}"],
        "golden_reference": ["--golden-reference", "exact"],
        "golden_control_format": ["--golden-control-format", "fp8"],
        "fidelity_tier": ["--fidelity-tier", "full"],
        "cuteafd_bin": ["--cuteafd-bin", "/usr/local/bin/cuteafd-custom"],
        "g9_filler_chars": ["--g9-filler-chars", "4096"],
        "fidelity_json": ["--fidelity-json", f"i4m={fid_i4m}", "--fidelity-json", f"i8:i4m={fid_i8i4m}"],
        "fidelity_baseline_json": ["--fidelity-baseline-json", str(fid_base)],
        "fidelity_candidate_json": [
            "--fidelity-candidate-json",
            f"i4m={fid_i4m}",
            "--fidelity-candidate-json",
            f"i8:i4m={fid_i8i4m}",
        ],
        "g11_prompts": ["--g11-prompts", "7"],
        "max_tokens": ["--max-tokens", "96"],
        "strict_like_for_like": ["--strict-like-for-like"],
        "base_url": ["--base-url", "http://127.0.0.1:19999"],
        "memory_endpoint": ["--memory-endpoint", "/console/memory"],
        "api_key_file": ["--api-key-file", str(api_key_file)],
        "console_secret_file": ["--console-secret-file", str(console_secret_file)],
        "model_id": ["--model-id", "org/Override-Qwen4-MoE"],
        "model_revision": ["--model-revision", "deadbeefcafebabe1234567890abcdef12345678"],
        "instance": ["--instance", "custom-qual-inst"],
        "hosts": ["--hosts", "spark-a,spark-b"],
        "peer_ips": ["--peer-ips", "192.0.2.50,192.0.2.51"],
        "locks": ["--locks", "sparks,gpu0,gpu1"],
        "ready_timeout_s": ["--ready-timeout-s", "450.5"],
        "request_timeout_s": ["--request-timeout-s", "125.0"],
        "max_throttle_fraction": ["--max-throttle-fraction", "0.02"],
        "strict_zero_power_cap": ["--strict-zero-power-cap"],
        "max_host_load_ratio": ["--max-host-load-ratio", "0.75"],
        "memory_leak_tolerance_bytes": ["--memory-leak-tolerance-bytes", "4096"],
        "dry_run_fail_closed": ["--dry-run-fail-closed"],
        "live_fail_closed": ["--live-fail-closed"],
        "output_dir": ["--output-dir", str(out_dir)],
    }

    parser = mod.build_parser()
    parser_dests = {
        action.dest
        for action in parser._actions
        if action.dest not in ({"help"} | set(mod.LEASE_COMMAND_EXCLUDED_DESTS))
    }
    assert set(cli_values.keys()) == parser_dests, (
        f"Missing or extra parser dests in round-trip test: "
        f"missing={sorted(parser_dests - set(cli_values.keys()))}, "
        f"extra={sorted(set(cli_values.keys()) - parser_dests)}"
    )

    # Pass 1: every non-excluded option except mutually exclusive --dry-run-fail-closed / --fidelity-json
    # (and --golden-control-format, which --golden-command replaces).
    pass1_dests = sorted(
        d for d in cli_values if d not in {"dry_run_fail_closed", "fidelity_json", "golden_control_format"}
    )
    raw_argv = [tok for dest in pass1_dests for tok in cli_values[dest]] + [
        "--dry-run",
        "--allow-unleased",
    ]
    args = parser.parse_args(raw_argv)
    plan = mod.build_bms_qual_plan(args, session_id="lease-rt-sess", env={}, repo_root=ROOT)

    assert "--" in plan.lease_command
    sep_idx = plan.lease_command.index("--")
    child_argv = plan.lease_command[sep_idx + 1 :]
    assert child_argv[:2] == ["python3", "scripts/qualify/bms_kv_qual.py"]
    assert "--dry-run" not in child_argv
    assert "--allow-unleased" not in child_argv
    assert "--model-id" in child_argv and "org/Override-Qwen4-MoE" in child_argv
    assert "--model-revision" in child_argv and "deadbeefcafebabe1234567890abcdef12345678" in child_argv
    assert "--api-key-file" in child_argv and str(api_key_file) in child_argv

    reparsed = parser.parse_args(child_argv[2:])
    for dest in pass1_dests:
        assert getattr(reparsed, dest) == getattr(args, dest), f"round-trip mismatch for {dest}"
    assert reparsed.dry_run is False
    assert reparsed.allow_unleased is False

    rebuilt_plan = mod.build_bms_qual_plan(reparsed, session_id="lease-rt-sess", env={}, repo_root=ROOT)
    assert mod.asdict(rebuilt_plan) == mod.asdict(plan)

    # Pass 2: mutually exclusive --dry-run-fail-closed and --fidelity-json plus falsy 0/0.0 values.
    pass2_argv = [
        "--family",
        "qwen4_moe",
        "--config",
        str(cfg),
        "--wip",
        "agy-lease-rt2",
        "--bms-format",
        "i4m,i8:i4m",
        "--nonce-seed",
        "lease-rt2-seed",
        "--dry-run-fail-closed",
        "--fidelity-json",
        f"i4m={fid_i4m}",
        "--fidelity-json",
        f"i8:i4m={fid_i8i4m}",
        "--max-throttle-fraction",
        "0.0",
        "--memory-leak-tolerance-bytes",
        "0",
        "--golden-reference",
        "matched",
        "--golden-control-format",
        "fp8",
        "--output-dir",
        str(out_dir),
        "--dry-run",
    ]
    args2 = parser.parse_args(pass2_argv)
    plan2 = mod.build_bms_qual_plan(args2, session_id="lease-rt-sess2", env={}, repo_root=ROOT)
    child_argv2 = plan2.lease_command[plan2.lease_command.index("--") + 1 :]
    reparsed2 = parser.parse_args(child_argv2[2:])
    assert reparsed2.dry_run_fail_closed is True
    assert reparsed2.live_fail_closed is False
    assert reparsed2.fidelity_json == [f"i4m={fid_i4m}", f"i8:i4m={fid_i8i4m}"]
    assert reparsed2.max_throttle_fraction == 0.0
    assert reparsed2.memory_leak_tolerance_bytes == 0
    assert reparsed2.golden_reference == "matched"
    assert reparsed2.golden_control_format == "fp8"
    assert mod.asdict(
        mod.build_bms_qual_plan(reparsed2, session_id="lease-rt-sess2", env={}, repo_root=ROOT)
    ) == mod.asdict(plan2)


# ---------------------------------------------------------------------------
# 9. Privacy & legacy cache path hygiene
# ---------------------------------------------------------------------------


def test_harness_and_tests_have_no_private_hostnames_or_legacy_cache_paths():
    """Committed harness and tests must never contain internal hostnames, private IPs, or legacy cache paths."""
    legacy_cache_needle = "".join((".ca", "che/cu", "teafd"))
    forbidden = (
        "raptor",
        "ostrich",
        "dodo",
        "emu",
        "kiwi",
        "rhea",
        "moa",
        "kakapo",
        "cassowary",
        "maxq",
        "10.55.",
        "/home/",
        legacy_cache_needle,
    )
    for path in (SCRIPT, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        if path == Path(__file__):
            # Exclude the literal tuple definition inside this test function.
            lines = text.splitlines()
            start = next(i for i, l in enumerate(lines) if "forbidden = (" in l)
            end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == ")")
            text = "\n".join(lines[:start] + lines[end + 1 :])
        found = [tok for tok in forbidden if tok in text]
        assert not found, f"{path.name} contains forbidden private/legacy tokens: {found}"


def test_instance_defaults_to_wip_instance_and_refuses_shared_default(tmp_path: Path):
    mod = load_module()
    only_wip = write_sample_config(tmp_path, instance=None)
    only_wip.write_text(only_wip.read_text(encoding="utf-8") + "WIP_INSTANCE=claude-qual\n", encoding="utf-8")
    topo = mod.extract_topology(only_wip, mod.parse_config_file(only_wip))
    assert topo.instance == "claude-qual"
    both = write_sample_config(tmp_path, instance="serve-a")
    both.write_text(both.read_text(encoding="utf-8") + "WIP_INSTANCE=claude-qual\n", encoding="utf-8")
    assert mod.extract_topology(both, mod.parse_config_file(both)).instance == "serve-a"
    neither = write_sample_config(tmp_path, instance=None)
    with pytest.raises(ValueError, match="shared default container"):
        mod.extract_topology(neither, mod.parse_config_file(neither))
    topo = mod.extract_topology(neither, mod.parse_config_file(neither), instance_override="cli-inst")
    assert topo.instance == "cli-inst"


LAUNCH_REPORT_TEXT = """verified SparkInfer revision=0123
Resolved prefill: PREFILL_ROWS=4096 PREFILL_WAVES=1
{
  "family": "hy4_flash",
  "admission": {"pool_tokens": 0},
  "estimated_placement": {"pool_tokens": 7, "attention_placement": "heads"},
  "report": {
    "memory_layout": {"pool_tokens": 1114112},
    "cache_requirements": {"checkpoint_max_context_tokens": 1048576, "concurrency": 16, "state_slots": 16}
  }
}
"""


def test_launch_report_reads_admitted_concurrency_and_pool():
    mod = load_module(launch_report=None)
    assert mod.parse_launch_report(LAUNCH_REPORT_TEXT) == mod.LaunchReport(concurrency=16, pool_tokens=1114112)
    with pytest.raises(ValueError, match="no admitted concurrency"):
        mod.parse_launch_report(LAUNCH_REPORT_TEXT.replace('"concurrency": 16, ', ""))
    with pytest.raises(ValueError, match="no admitted pool"):
        mod.parse_launch_report(LAUNCH_REPORT_TEXT.replace('"pool_tokens": 1114112', '"pool_tokens": 0'))
    with pytest.raises(ValueError, match="no plan JSON"):
        mod.parse_launch_report("Resolved prefill only\n")


def test_read_launch_report_dry_runs_the_arms_own_launch():
    mod = load_module(launch_report=None)
    arm = mod.ArmSpec(
        stage="g8-invariance", pair_index=0, arm_id="g8-i4m-decode", role="decode_ref", label="x",
        kv_key="MLA_KV_CACHE", kv_format="i4m", is_bms=True, speculator="off", decode_rows=64,
        host_cache_bytes=None, nonce_seed="s", config_path="/c.config",
        launch_command=["/r/run.sh", "--config", "/c.config", "--wip", "slot", "--restart", "--set", "MLA_KV_CACHE=i4m"],
        stop_command=["/r/stop.sh"], launch_env={"CUTEAFD_BENCH_NONCE_SEED": "s"},
    )
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((list(cmd), kwargs["env"]))
        return subprocess.CompletedProcess(cmd, 0, LAUNCH_REPORT_TEXT, "")

    assert mod.read_launch_report(arm, run_subprocess=fake_run).concurrency == 16
    cmd, env = seen[0]
    assert cmd == ["/r/run.sh", "--config", "/c.config", "--wip", "slot", "--set", "MLA_KV_CACHE=i4m", "--dry-run"]
    assert env["CUTEAFD_BENCH_NONCE_SEED"] == "s"
    with pytest.raises(RuntimeError, match="launch report failed"):
        mod.read_launch_report(arm, run_subprocess=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "refused"))


def test_g8_widths_stop_at_the_admitted_concurrency():
    mod = load_module(launch_report=None)
    assert mod.cap_batch_widths([1, 4, 16, 64], 16) == [1, 4, 16]
    assert mod.cap_batch_widths([1, 4, 16, 64], 12) == [1, 4, 12]
    assert mod.cap_batch_widths([1, 4, 16, 64], 64) == [1, 4, 16, 64]
    assert mod.cap_batch_widths([1, 4], 1) == [1]
    with pytest.raises(ValueError):
        mod.cap_batch_widths([1], 0)


def test_g9_fails_by_name_when_the_host_tier_was_not_exercised():
    mod = load_module(launch_report=None)
    exercised = {"device_evictions": 3, "stores_completed": 3, "restores": 1, "host_hits": 1}
    assert mod.host_tier_exercise(exercised, eviction_target=100, filler_tokens=120) == {"exercised": True, "reason": None}
    idle = mod.host_tier_exercise({**exercised, "device_evictions": 0, "restores": 0}, eviction_target=100, filler_tokens=120)
    assert idle["exercised"] is False
    assert idle["reason"].startswith("host tier not exercised: ")
    assert "no device eviction (device_evictions=0)" in idle["reason"] and "no host restore (restores=0)" in idle["reason"]
    assert "(fillers sent 120 prompt tokens; eviction bound 100)" in idle["reason"]


def test_g10_fidelity_runs_bench_fidelity_from_path_or_the_sealed_slot(tmp_path: Path, monkeypatch):
    mod = load_module(launch_report=None)
    cfg = tmp_path / "c.config"
    cfg.write_text("WIP_INSTANCE=cb1\n", encoding="utf-8")

    class Plan:
        cuteafd_bin = None
        effective_config_path = str(cfg)
        wip_slot = "slot-a"

        class topology:
            config_path = str(cfg)

    monkeypatch.setenv("CUTEAFD_BUILD_ROOT", str(tmp_path / "builds"))
    assert mod.resolve_cuteafd_bin(Plan, which=lambda name: "/usr/bin/cuteafd") == "/usr/bin/cuteafd"
    with pytest.raises(FileNotFoundError, match="--cuteafd-bin"):
        mod.resolve_cuteafd_bin(Plan, which=lambda name: None)
    sealed = tmp_path / "builds/wip-cb1/slots/slot-a/coordinator/workspace/.cuteafd-wip/cuteafd"
    sealed.parent.mkdir(parents=True)
    sealed.write_text("", encoding="utf-8")
    assert mod.resolve_cuteafd_bin(Plan, which=lambda name: None) == str(sealed)
    Plan.cuteafd_bin = "/opt/cuteafd"
    assert mod.resolve_cuteafd_bin(Plan, which=lambda name: None) == "/opt/cuteafd"


def test_teardown_finishes_every_stop_before_a_signal_lands():
    """A job stop signals the whole unit; a SIGTERM arriving mid-teardown must not drop the
    stop command already taken off the list (2026-12-08: an orphaned server held gpu1)."""
    mod = load_module(launch_report=None)
    ran = []

    def fake_run(cmd, **kwargs):
        ran.append(cmd[0])
        if len(ran) == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def on_signal(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    # A live non-main thread (an HTTP or worker thread) leaves SIGTERM unblocked: the kernel
    # delivers the process-directed signal there, and Python runs the handler on the main thread.
    release = threading.Event()
    helper = threading.Thread(target=release.wait, daemon=True)
    helper.start()
    tracker = mod.TeardownTracker(run_subprocess=fake_run)
    tracker.register_stop("stop:a", ["stop-a"])
    tracker.register_stop("stop:b", ["stop-b"])
    previous = signal.signal(signal.SIGTERM, on_signal)
    try:
        with pytest.raises(KeyboardInterrupt):
            tracker.teardown_all()
    finally:
        signal.signal(signal.SIGTERM, previous)
        release.set()
        helper.join()
    assert ran == ["stop-b", "stop-a"]
    assert [event["label"] for event in tracker.events] == ["stop:b", "stop:a"]
    assert signal.getsignal(signal.SIGTERM) is previous


@pytest.mark.parametrize("evict_after, by_length, filler_chars, fillers, tokens, verdict", [
    (2, False, 512, 3, 384, "PASS"),
    (99, False, 512, 3, 384, "FAIL"),
    # 1024 chars = 256 tokens; the second filler is sized to the 119 tokens left under 375.
    (99, True, 1024, 2, 375, "FAIL"),
])
def test_g9_fillers_run_until_eviction_bounded_by_the_admitted_pool(
    tmp_path: Path, evict_after, by_length, filler_chars, fillers, tokens, verdict
):
    """Fillers continue past --g9-eviction-fillers until the device spills to the host tier; a
    server that never spills stops at 1.25x the admitted pool and fails G9 by name."""
    mod = load_module(launch_report=(16, 300))
    state = MockServeState(api_key="")
    state.evict_after_fillers = evict_after
    state.filler_tokens_by_length = by_length
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0].endswith("run.sh"):
                with state.lock:
                    state.active_is_bms = True
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args([
            "--family", "muse_spark", "--config", str(cfg), "--wip", "g9-fill", "--stages", "g9-prefix-host",
            "--g9-prefix-chars", "512", "--g9-filler-chars", str(filler_chars), "--g9-eviction-fillers", "1",
            "--g9-skip-chunk1-ref", "--max-tokens", "8", "--nonce-seed", "g9-fill", "--output-dir", str(tmp_path / "out"),
        ])
        plan = mod.build_bms_qual_plan(args, session_id="g9-fill", env={}, repo_root=ROOT)
        g9 = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)["stages"]["g9-prefix-host"]
        arm = g9["arms"]["g9-i4m-hostcache"]
        assert (arm["eviction"]["fillers"], arm["eviction"]["filler_tokens"]) == (fillers, tokens)
        assert g9["verdict"] == verdict
        comparison = g9["comparisons"][0]
        assert comparison["host_tier_exercised"] is (verdict == "PASS")
        if verdict == "FAIL":
            assert comparison["host_tier_reason"].startswith("host tier not exercised: no device eviction")
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("ref_onboard, ok, reason", [
    (11, True, None),
    (0, False, "placement differs: onboard_layers reference=0 cache arm=11"),
    (None, False, "placement unverified: onboard_layers reference=None cache arm=11"),
])
def test_g9_chunk1_reference_compares_only_the_same_expert_placement(tmp_path: Path, ref_onboard, ok, reason):
    """#421 Hy4: the pool cap decides how many expert layers are onboarded onto the RTX. The
    chunk-1 reference keeps the cache arm's caps, and a reference whose plan onboards a different
    count is a different computation: G9 fails it by name instead of comparing the text."""
    mod = load_module(launch_report=None)

    def fake_launch_report(arm, *, run_subprocess=None):
        onboard = ref_onboard if arm.role == "chunk1_ref" else 11
        return mod.LaunchReport(concurrency=16, pool_tokens=300, onboard_layers=onboard)

    mod.read_launch_report = fake_launch_report
    state = MockServeState(api_key="")
    state.evict_after_fillers = 2
    srv, port = start_mock_server(state)
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0].endswith("run.sh"):
                with state.lock:
                    state.active_is_bms = True
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args([
            "--family", "muse_spark", "--config", str(cfg), "--wip", "g9-place", "--stages", "g9-prefix-host",
            "--g9-prefix-chars", "512", "--g9-filler-chars", "512", "--g9-eviction-fillers", "1",
            "--max-tokens", "8", "--nonce-seed", "g9-place", "--output-dir", str(tmp_path / "out"),
        ])
        plan = mod.build_bms_qual_plan(args, session_id="g9-place", env={}, repo_root=ROOT)
        g9 = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)["stages"]["g9-prefix-host"]
        comparison = g9["comparisons"][0]
        assert comparison["chunk1_ref_ok"] is ok
        assert g9["arms"]["g9-i4m-chunk1-ref"]["onboard_layers"] == ref_onboard
        if not ok:
            assert comparison["vs_chunk1_ref_exact"]["confound_reason"] == reason
            assert g9["verdict"] == "FAIL"
    finally:
        srv.shutdown()
        srv.server_close()


def test_g9_eviction_fillers_above_the_cap_are_refused(tmp_path: Path):
    mod = load_module(launch_report=None)
    args = mod.build_parser().parse_args([
        "--family", "muse_spark", "--config", str(write_sample_config(tmp_path)), "--wip", "cap",
        "--stages", "g9-prefix-host", "--g9-eviction-fillers", "4097", "--nonce-seed", "cap",
        "--output-dir", str(tmp_path / "out"),
    ])
    with pytest.raises(ValueError, match="--g9-eviction-fillers must be <= 4096"):
        mod.build_bms_qual_plan(args, session_id="cap", env={}, repo_root=ROOT)


def test_g10_fidelity_arms_mount_the_probe_dump_root_and_decode_rows_refusals_match_hy4f():
    mod = load_module(launch_report=None)
    # Hy4-flash refuses every format past 64 decode rows (its decode exports stop there).
    hy4f = ("Error: unsupported --decode-rows=128 for hy4_flash (supported up to 64): "
            "Hy4-flash split-K decode exports cover at most 64 rows (hy4f / hy4f2 MLA)")
    for family, message in (("hy4_flash", hy4f), ("step5", "unsupported --decode-rows=128 for step5 (supported up to 64): x")):
        checks = mod._build_g8_refusal_checks(
            repo_root=ROOT, config_path="/c.config", wip_slot="slot", spec=mod.resolve_family_spec(family),
            primary_bms=mod.resolve_family_spec(family).supported_bms[0], nonce_seed="s", live_fail_closed=False,
        )
        patterns = next(c for c in checks if c.case_id == "refuse_decode_rows_gt_64").expected_error_patterns
        assert mod.evaluate_fail_closed_output(2, message, patterns)["passed"] is True, family
    # Another family's cap message is not this family's refusal.
    assert mod.evaluate_fail_closed_output(2, hy4f.replace("hy4_flash", "glm5"), patterns)["passed"] is False
    assert mod.g10_dump_root("sess", env={"CUTEAFD_CACHE_ROOT": "/nvme/caches"}) == Path("/nvme/caches/bms-qual/sess")


def test_remove_tree_command_removes_only_session_scratch_and_fails_loudly(tmp_path: Path):
    mod = load_module(launch_report=None)
    root = tmp_path / "bms-qual"
    scratch = root / "sess"
    (scratch / "g10-baseline-i8").mkdir(parents=True)
    (scratch / "g10-baseline-i8" / "rows.bin").write_bytes(b"x")

    def run(path, under=root):
        return subprocess.run(mod.remove_tree_command(str(path), str(under)), capture_output=True, text=True, check=False)

    # Anything but a session directory directly under a bms-qual root is refused and kept.
    for path, under in ((root, root), (tmp_path, root), (scratch / "g10-baseline-i8", root), (tmp_path / "x", tmp_path)):
        refused = run(path, under)
        assert refused.returncode != 0 and "refusing to remove" in refused.stderr, path
    assert (scratch / "g10-baseline-i8" / "rows.bin").is_file()
    # A directory that survives removal fails the command, so its teardown event is not ok.
    (scratch / "g10-baseline-i8").chmod(0o500)
    try:
        stuck = run(scratch)
        assert stuck.returncode != 0 and scratch.exists()
        tracker = mod.TeardownTracker()
        tracker.register_stop("cleanup:g10-baseline-i8:probe-rows", mod.remove_tree_command(str(scratch), str(root)))
        tracker.teardown_all()
        assert tracker.events[0]["ok"] is False
    finally:
        (scratch / "g10-baseline-i8").chmod(0o700)
    # Removed, then absent: both succeed.
    for _ in range(2):
        assert run(scratch).returncode == 0
    assert not scratch.exists() and root.is_dir()


def _fidelity_run_artifact(*, kv: str, snapshot_rev: str, model_id: str, prefill_kv: str | None = None,
                           prefill_snapshot_rev: str | None = None) -> dict[str, Any]:
    """The `cuteafd bench fidelity run` artifact shape: the top-level `revision` is the reference
    dataset's; each scored run records the served model, snapshot and KV format in its settings."""
    dataset_rev = "0b1a914773c77072e768ee20ea2899806f554476"
    payload = make_fidelity_verdict_payload(passed=True, include_prefill=True, tier="standard")
    payload["dataset"] = {"revision": dataset_rev, "root_checkpoint": {"id": "org/Root", "revision": "d" * 40}}
    payload["revision"] = dataset_rev
    payload["text_checkpoint"] = "org/Root"

    def run(kv_value: str, rev: str) -> dict[str, Any]:
        snapshot = f"/hf/hub/models--org--x/snapshots/{rev}"
        return {"checkpoint": model_id, "revision": dataset_rev, "settings": {
            "model": model_id, "family": "hy4_flash", "snapshot": snapshot,
            "settings": [{"name": "snapshot", "value": snapshot, "source": "cli"},
                         {"name": "mla-kv-cache", "value": kv_value, "source": "cli"}]}}

    payload["decode"] = run(kv, snapshot_rev)
    payload["prefill"] = run(prefill_kv or kv, prefill_snapshot_rev or snapshot_rev)
    return payload


def test_fidelity_run_artifact_identity_comes_from_each_run_not_the_dataset_revision():
    """Step 1f: the validator read the artifact's top-level (dataset) `revision` as the model's.
    The served snapshot was the pinned one; each run's settings are the identity to check."""
    mod = load_module()
    model_id, rev = "org/Hy4-flash-Test", "cc72179113573d751ed3245e3e58d3640694378d"
    expected = dict(expected_kv_format="i8", expected_kv_key="MLA_KV_CACHE", expected_model_id=model_id,
                    expected_model_revision=rev, expected_tier="standard", strict_required=False)
    meta = mod.validate_fidelity_artifact_metadata(
        _fidelity_run_artifact(kv="i8", snapshot_rev=rev, model_id=model_id), **expected)
    assert (meta["kv_format"], meta["model"], meta["revision"], meta["runs"]) == ("i8", model_id, rev, ["decode", "prefill"])
    for kwargs, needle in (
        (dict(prefill_snapshot_rev="f" * 40), "prefill: revision mismatch"),
        (dict(prefill_kv="i4m:i8"), "prefill: kv_format mismatch"),
        (dict(snapshot_rev="e" * 40), "decode: revision mismatch"),
    ):
        args = {"kv": "i8", "snapshot_rev": rev, "model_id": model_id, **kwargs}
        with pytest.raises(ValueError, match=needle):
            mod.validate_fidelity_artifact_metadata(_fidelity_run_artifact(**args), **expected)
    # A run section that drops its identity fails even for a live (non-strict) artifact.
    bare = _fidelity_run_artifact(kv="i8", snapshot_rev=rev, model_id=model_id)
    del bare["prefill"]["settings"]["snapshot"]
    bare["prefill"]["settings"]["settings"] = [{"name": "mla-kv-cache", "value": "i8"}]
    with pytest.raises(ValueError, match="prefill: missing revision"):
        mod.validate_fidelity_artifact_metadata(bare, **expected)
    # Every scored run must carry its settings: a scored prefill (prefill_verdict) without its
    # run, or a run whose settings are absent, empty or malformed, fails by name.
    for mutate in (lambda a: a.pop("prefill"), lambda a: a["prefill"].pop("settings"),
                   lambda a: a["prefill"].__setitem__("settings", {}),
                   lambda a: a["decode"].__setitem__("settings", ["x"]),
                   lambda a: a.__setitem__("decode", None)):
        art = _fidelity_run_artifact(kv="i8", snapshot_rev=rev, model_id=model_id)
        mutate(art)
        with pytest.raises(ValueError, match="scored run records no settings"):
            mod.validate_fidelity_artifact_metadata(art, **expected)
    # A decode-only artifact (no prefill run, no prefill_verdict) checks decode alone.
    decode_only = _fidelity_run_artifact(kv="i8", snapshot_rev=rev, model_id=model_id)
    del decode_only["prefill"], decode_only["prefill_verdict"]
    assert mod.validate_fidelity_artifact_metadata(decode_only, **expected)["runs"] == ["decode"]
    # A genuinely legacy flat artifact (no dataset/decode/prefill envelope) keeps the flat reading.
    legacy = make_fidelity_verdict_payload(passed=True, include_prefill=True, kv_format="i8",
                                           model_id=model_id, model_revision=rev, tier="standard")
    assert mod.validate_fidelity_artifact_metadata(
        legacy, **{**expected, "expected_kv_key": "GQA_KV_CACHE"})["runs"] == []


def test_g10_plan_refuses_live_fidelity_without_an_api_key(tmp_path: Path):
    """Step 1e: G10 live fidelity without the server key got 403 on /v1/bench/probe (a client
    'Broken pipe') only after a full arm launch; the plan now refuses up front."""
    mod = load_module()
    cfg = tmp_path / "nokey.config"
    write_sample_config(tmp_path, model_id="org/Hy4-flash-Test", spark_count=0)
    cfg.write_text("".join(line for line in (tmp_path / "test-bms.config").read_text().splitlines(True)
                           if not line.startswith("API_KEY_FILE=")), encoding="utf-8")

    def plan(config: Path, *extra: str, env: dict[str, str] | None = None):
        args = mod.build_parser().parse_args([
            "--family", "hy4_flash", "--config", str(config), "--wip", "slot", "--bms-format", "i4m:i8",
            "--stages", "g10-fidelity-memory", "--nonce-seed", "s", "--output-dir", str(tmp_path / "out"), *extra])
        return mod.build_bms_qual_plan(args, session_id="g10-key", env=env or {}, repo_root=ROOT)

    with pytest.raises(ValueError, match="G10 live fidelity for i8, i4m:i8 needs the server API key"):
        plan(cfg)
    assert plan(cfg, env={"CUTEAFD_API_KEY": "k"}).g10_arms
    empty = tmp_path / "empty.key"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="is missing, unreadable, empty"):
        plan(cfg, "--api-key-file", str(empty))
    with pytest.raises(ValueError, match="is missing, unreadable, empty"):
        plan(cfg, "--api-key-file", str(tmp_path / "absent.key"))
    # The CLI's rule: the file is trimmed, then one token without whitespace or control characters;
    # CUTEAFD_API_KEY is not trimmed. The key never appears in the refusal.
    for bad in ("two tokens\n", "tab\tkey", "bell\x07key"):
        spaced = tmp_path / "bad.key"
        spaced.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="not one token") as err:
            plan(cfg, "--api-key-file", str(spaced))
        assert bad.strip() not in str(err.value)
    trimmed = tmp_path / "trimmed.key"
    trimmed.write_text("  token-123\n", encoding="utf-8")
    assert plan(cfg, "--api-key-file", str(trimmed)).g10_arms
    with pytest.raises(ValueError, match="CUTEAFD_API_KEY must be non-empty") as err:
        plan(cfg, env={"CUTEAFD_API_KEY": "secret-value\n"})
    assert "secret-value" not in str(err.value)
    with pytest.raises(ValueError, match="CUTEAFD_API_KEY must be non-empty"):
        plan(cfg, env={"CUTEAFD_API_KEY": ""})
    assert mod.valid_cli_api_key("abc.DEF-123") and not mod.valid_cli_api_key("a\u00a0b")
    # Review #1422 N: Rust's trim keeps the C0 separators U+001C-U+001F (Python's strip would
    # drop them), so a key file edged with one is refused, as the CLI would.
    for sep in "\x1c\x1d\x1e\x1f":
        assert mod.cli_api_key_file_text(f"{sep}token\n") == f"{sep}token"
        edged = tmp_path / "edged.key"
        edged.write_text(f"token{sep}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not one token"):
            plan(cfg, "--api-key-file", str(edged))
    assert mod.cli_api_key_file_text("\u3000 token\u2028\n") == "token"
    assert plan(tmp_path / "test-bms.config").g10_arms
    # Precomputed artifacts for every arm need no key; one live arm still does.
    assert mod.require_g10_api_key(baseline_format="i8", bms_formats=["i4m:i8"], fidelity_baseline_json="b.json",
                                   fidelity_candidate_json_map={"i4m:i8": "c.json"}, api_key_file=None, env={}) is None
    with pytest.raises(ValueError, match="G10 live fidelity for i4m "):
        mod.require_g10_api_key(baseline_format="i8", bms_formats=["i4m:i8", "i4m"], fidelity_baseline_json="b.json",
                                fidelity_candidate_json_map={"i4m:i8": "c.json"}, api_key_file=None, env={})
    # Other stages never need it.
    args = mod.build_parser().parse_args([
        "--family", "hy4_flash", "--config", str(cfg), "--wip", "slot", "--bms-format", "i4m:i8",
        "--stages", "g8-invariance", "--nonce-seed", "s", "--output-dir", str(tmp_path / "out8")])
    assert mod.build_bms_qual_plan(args, session_id="g8", env={}, repo_root=ROOT).g8_arms


def test_glm5_flash_decode_rows_refusals_accept_placement_and_engine_messages(tmp_path: Path):
    """#419 GLMF step 1 (#8484): on a BMS slot DECODE_ROWS=128 is refused at placement (no 128-row
    BMS step programs), or by the engine (bms_flash_gap) should placement pass. Only GLM Flash
    accepts those messages."""
    mod = load_module(launch_report=None)
    placement = ("Error: GLM Flash pool-first placement: GLM Flash program manifest lacks the requested "
                 "step scratch geometry")
    engine = "Error: MLA_KV_CACHE=i4m: its BMS engine decodes at most 64 rows a step"
    patterns = {}
    for family in ("glm5_flash", "hy4_flash", "glm5"):
        if family not in mod.FAMILY_REGISTRY:
            continue
        spec = mod.resolve_family_spec(family)
        checks = mod._build_g8_refusal_checks(
            repo_root=ROOT, config_path=str(tmp_path / "cfg"), wip_slot="slot", spec=spec,
            primary_bms=spec.supported_bms[0], nonce_seed="s", live_fail_closed=False)
        patterns[family] = next(c for c in checks if c.case_id == "refuse_decode_rows_gt_64").expected_error_patterns
    for message in (placement, engine):
        assert mod.evaluate_fail_closed_output(2, message, patterns["glm5_flash"])["passed"] is True, message
        for other in set(patterns) - {"glm5_flash"}:
            assert mod.evaluate_fail_closed_output(2, message, patterns[other])["passed"] is False, (other, message)
    # A launch that succeeds is never a refusal.
    assert mod.evaluate_fail_closed_output(0, placement, patterns["glm5_flash"])["passed"] is False


def test_glm5_and_ml4_decode_rows_refusals_accept_their_placement_messages(tmp_path: Path):
    """#419: on a BMS slot (no 128-row step programs) GLM 5.3 and Mistral Large 4 refuse
    DECODE_ROWS=128 at placement, each with its own message; each family accepts only its own."""
    mod = load_module(launch_report=None)
    messages = {
        "glm5": "Error: GLM placement: GLM step needs program glm_producer_m128",
        "mistral_large4": "Error: GLM placement: Mistral Large 4 K6 requires ml4_rank_pack_m128",
    }
    patterns = {}
    for family in ("glm5", "mistral_large4", "glm5_flash"):
        spec = mod.resolve_family_spec(family)
        checks = mod._build_g8_refusal_checks(
            repo_root=ROOT, config_path=str(tmp_path / "cfg"), wip_slot="slot", spec=spec,
            primary_bms=spec.supported_bms[0], nonce_seed="s", live_fail_closed=False)
        patterns[family] = next(c for c in checks if c.case_id == "refuse_decode_rows_gt_64").expected_error_patterns
    for family, message in messages.items():
        assert mod.evaluate_fail_closed_output(2, message, patterns[family])["passed"] is True, family
        for other in set(patterns) - {family}:
            assert mod.evaluate_fail_closed_output(2, message, patterns[other])["passed"] is False, (other, family)
        # A launch that succeeds is never a refusal.
        assert mod.evaluate_fail_closed_output(0, message, patterns[family])["passed"] is False


def test_hy4_decode_rows_probe_keeps_default_speculator(tmp_path: Path):
    """#421: Hy4 and Hy4-flash serve DECODE_ROWS=128 with their speculator. With SPECULATOR=off
    the plan refuses 128 rows on boot verify demand before the BMS check, so their probe keeps
    the family's default speculator and must see the BMS refusal; other families still force
    SPECULATOR=off."""
    mod = load_module(launch_report=None)
    keeps = [name for name, spec in mod.FAMILY_REGISTRY.items() if spec.decode_rows_refusal_keeps_speculator]
    assert sorted(keeps) == ["hy4", "hy4_flash"]
    bms = "Error: Hy4-flash component contract: BMS KV pages need DECODE_ROWS of at most 64 (got 128)"
    boot = ("Error: invalid --decode-rows: 128 exceeds boot verify demand 64 (concurrency 16 x "
            "(max draft 0 + 1)); raise CONCURRENCY or lower DECODE_ROWS")
    for family in ("hy4", "hy4_flash", "glm5"):
        spec = mod.resolve_family_spec(family)
        checks = mod._build_g8_refusal_checks(
            repo_root=ROOT, config_path=str(tmp_path / "cfg"), wip_slot="slot", spec=spec,
            primary_bms=spec.supported_bms[0], nonce_seed="s", live_fail_closed=False)
        check = next(c for c in checks if c.case_id == "refuse_decode_rows_gt_64")
        cmd = check.command
        assert cmd[-2:] == ["--set", "DECODE_ROWS=128"], family
        assert f"{spec.kv_key}={spec.supported_bms[0]}" in cmd, family
        assert ("SPECULATOR=off" in cmd) is (family == "glm5"), family
        assert not any(tok.startswith("SPECULATOR=") and tok != "SPECULATOR=off" for tok in cmd), family
        if family != "glm5":
            patterns = check.expected_error_patterns
            assert mod.evaluate_fail_closed_output(2, bms, patterns)["passed"] is True, family
            # The boot-demand refusal never reaches the BMS check, so it is not a pass.
            assert mod.evaluate_fail_closed_output(2, boot, patterns)["passed"] is False, family
            assert mod.evaluate_fail_closed_output(0, bms, patterns)["passed"] is False, family


def test_g9_host_cache_stats_exemption_applies_only_when_none_are_published():
    """#419/#494: GLM Flash publishes no host_cache stats yet. With none in any snapshot, its
    host_cache-derived checks are recorded as not measured (with the reason); page/mark
    conservation still applies; any published stats are checked in full, and other families
    get no exemption."""
    mod = load_module(launch_report=None)
    reason = mod.resolve_family_spec("glm5_flash").host_cache_stats_exempt
    assert reason == "GLM Flash publishes no host_cache stats yet: item #494"
    assert [name for name, spec in mod.FAMILY_REGISTRY.items() if spec.host_cache_stats_exempt] == ["glm5_flash"]
    prefix = {"prefix_cache": {"pages": 64, "pages_free": 60, "pages_retained": 4,
                               "entries_prompt": 1, "entries_turn": 0, "mark_family": True,
                               "marks_in_use": 1, "marks_on_host": 0}}
    bare = mod.compute_hostcache_metrics({}, prefix, post_evict_stats={}, stats_exempt=reason)
    assert bare["ok"] is True and bare["telemetry_exempt"] == reason and bare["violations"] == []
    tier = mod.host_tier_exercise(bare, eviction_target=100, filler_tokens=120)
    assert tier["exercised"] is None and tier["reason"].startswith(f"host tier not measured: {reason}")
    # Without the exemption the same snapshots fail on the missing telemetry.
    strict = mod.compute_hostcache_metrics({}, prefix, post_evict_stats={})
    assert strict["ok"] is False and "missing host_cache telemetry in /v1/stats" in strict["violations"]
    assert "missing post_evict host_cache telemetry in /v1/stats" in strict["violations"]
    assert mod.host_tier_exercise(strict, eviction_target=100, filler_tokens=120)["exercised"] is False
    # Page conservation still applies under the exemption.
    leaked = json.loads(json.dumps(prefix))
    leaked["prefix_cache"]["pages_free"] = 59
    assert mod.compute_hostcache_metrics({}, leaked, stats_exempt=reason)["ok"] is False
    # Published stats (here: no spill) are checked in full even for GLM Flash.
    zero = {**prefix, "host_cache": {"stores_completed": 0, "restores": 0, "device_evictions": 0}}
    published = mod.compute_hostcache_metrics({"host_cache": {"stores_completed": 0}}, zero, stats_exempt=reason)
    assert published["telemetry_exempt"] is None and published["ok"] is False
    assert any(v.startswith("expected nonzero host-tier spill") for v in published["violations"])
    # A null, empty or non-mapping host_cache is malformed telemetry, never genuine absence.
    for bad in (None, {}, [], "n/a"):
        res = mod.compute_hostcache_metrics({}, {**prefix, "host_cache": bad}, post_evict_stats={}, stats_exempt=reason)
        assert res["telemetry_exempt"] is None and res["ok"] is False, bad
        assert any(v.startswith("malformed host_cache telemetry in /v1/stats (after") for v in res["violations"]), bad


def test_g9_partial_host_cache_snapshots_are_incomplete_never_an_implicit_zero():
    """Review #1422 I: when some /v1/stats snapshots publish host_cache and others do not, no
    delta is measured from an implicit zero: the host tier is NOT_MEASURED (INCOMPLETE), for any
    family, and a complete published set is still checked in full."""
    mod = load_module(launch_report=None)
    prefix = {"prefix_cache": {"pages": 64, "pages_free": 60, "pages_retained": 4}}
    after = {**prefix, "host_cache": {"stores_completed": 2, "store_bytes": 1 << 20, "store_latency_sum_ns": 10,
                                      "device_evictions": 2, "host_hits": 1, "restores": 1,
                                      "restore_bytes": 1 << 20, "restore_latency_sum_ns": 10}}
    post = {"host_cache": {"stores_completed": 2, "store_bytes": 1 << 20, "device_evictions": 2}}
    reason = mod.resolve_family_spec("glm5_flash").host_cache_stats_exempt
    for exempt in (None, reason):
        for before, post_evict, missing in (({}, post, "before"), ({"x": 1}, {}, "before, post_evict")):
            res = mod.compute_hostcache_metrics(before, after, post_evict_stats=post_evict, stats_exempt=exempt)
            assert res["telemetry_exempt"] is None
            assert res["telemetry_incomplete"].startswith(f"host_cache missing from the {missing} /v1/stats"), res
            assert res["ok"] is True and res["violations"] == []
            tier = mod.host_tier_exercise(res, eviction_target=10, filler_tokens=12)
            assert tier["exercised"] is None and "host_cache missing from the" in tier["reason"]
            assert mod.g9_comparison_verdict(within_ok=True, chunk1_ok=True, memory_ok=True,
                                             host_checks_ok=res["ok"], exercised=tier["exercised"])[0] == "PASS_HOST_NOT_MEASURED"
    # The complete set measures the deltas.
    full = mod.compute_hostcache_metrics({"host_cache": {"stores_completed": 0}}, after, post_evict_stats=post)
    assert full["telemetry_incomplete"] is None and full["ok"] is True and full["stores_completed"] == 2
    assert mod.host_tier_exercise(full, eviction_target=10, filler_tokens=12)["exercised"] is True


def test_g9_host_not_measured_is_never_a_pass():
    """Review #1420 I1: a NOT_MEASURED host tier is never a host-cache pass or a full PASS: the
    format and stage read PASS_HOST_NOT_MEASURED, the run INCOMPLETE (exit 3), with the reason in
    the report; any failed measured check still fails."""
    mod = load_module(launch_report=None)
    ok = dict(within_ok=True, chunk1_ok=True, memory_ok=True, host_checks_ok=True)
    assert mod.g9_comparison_verdict(**ok, exercised=True) == ("PASS", True, "PASS")
    assert mod.g9_comparison_verdict(**ok, exercised=None) == ("PASS_HOST_NOT_MEASURED", None, "NOT_MEASURED")
    assert mod.g9_comparison_verdict(**ok, exercised=False) == ("FAIL", False, "FAIL")
    for key in ok:
        verdict, host_ok, _ = mod.g9_comparison_verdict(**{**ok, key: False}, exercised=None)
        assert verdict == "FAIL", key
        assert host_ok is (False if key == "host_checks_ok" else None), key
    assert mod.g9_stage_verdict(["PASS", "PASS_HOST_NOT_MEASURED"], teardown_ok=True) == "PASS_HOST_NOT_MEASURED"
    assert mod.g9_stage_verdict(["PASS_HOST_NOT_MEASURED", "FAIL"], teardown_ok=True) == "FAIL"
    assert mod.g9_stage_verdict(["PASS_HOST_NOT_MEASURED"], teardown_ok=False) == "FAIL"
    assert mod.g9_stage_verdict(["PASS", "PASS"], teardown_ok=True) == "PASS"
    overall = lambda *v, **kw: mod.overall_verdict_of(list(v), interrupted=kw.get("i", False), teardown_ok=True)
    assert overall("PASS", "PASS_HOST_NOT_MEASURED", "PASS") == "INCOMPLETE"
    assert overall("PASS_HOST_NOT_MEASURED", "CONFOUNDED") == "CONFOUNDED"
    assert overall("PASS_HOST_NOT_MEASURED", "FAIL") == "FAIL"
    assert overall("PASS_HOST_NOT_MEASURED", i=True) == "FAIL"
    assert overall("PASS", "PASS") == "PASS"


def test_g9_report_shows_host_not_measured_with_its_reason():
    mod = load_module(launch_report=None)
    manifest = {
        "topology": {"model_id": "org/GLMF", "model_revision": "r"},
        "family_spec": {"canonical_family": "glm5_flash", "kv_key": "MLA_KV_CACHE", "reuse_rule": "exact"},
        "host_role_provenance": {"host_role": "formal-sm120", "formal_perf_eligible": True, "indicative_only": False,
                                 "exclusive_attested": False, "claim_policy": "x"},
        "session_id": "s", "git_sha": "g", "git_dirty": False, "family": "glm5_flash", "baseline_format": "fp8",
        "bms_formats": ["i4m"], "wip_slot": "w", "stages": ["g9-prefix-host"], "nonce_seed": "n",
    }
    reason = "host tier not measured: GLM Flash publishes no host_cache stats yet: item #494 (fillers sent 9 prompt tokens)"
    results = {
        "overall_verdict": "INCOMPLETE", "teardown_ok": True, "completed_utc": "t",
        "stages": {"g9-prefix-host": {"verdict": "PASS_HOST_NOT_MEASURED", "comparisons": [{
            "bms_format": "i4m", "within_arm_exact_ok": True, "chunk1_ref_ok": True, "host_cache_ok": None,
            "memory_ok": True, "verdict": "PASS_HOST_NOT_MEASURED", "host_tier_status": "NOT_MEASURED",
            "host_tier_reason": reason}]}},
    }
    md = mod.render_report_md(manifest, results)
    assert "- **Overall Verdict:** `INCOMPLETE`" in md
    assert "| `i4m` | PASS | PASS | NOT_MEASURED | PASS | `PASS_HOST_NOT_MEASURED` |" in md
    assert f"- `i4m` host tier NOT_MEASURED: {reason}" in md


# ---------------------------------------------------------------------------
# G10 golden reference modes and the non-BMS golden control (#419)
# ---------------------------------------------------------------------------


def _glmf_g10_dry_run(tmp_path: Path, *extra: str) -> dict[str, Any]:
    cfg = write_sample_config(tmp_path, model_id="org/GLM-5.3-Flash-Test", spark_count=2, rtx_gpus=1)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--family", "glm5_flash", "--config", str(cfg), "--wip", "slot-419",
         "--stages", "g10-fidelity-memory", "--nonce-seed", "s-419", "--output-dir", str(tmp_path / "out"),
         *extra, "--dry-run"],
        capture_output=True, text=True, check=False, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.parametrize("reference_arg", [(), ("--golden-reference", "matched")], ids=["default", "explicit"])
def test_g10_matched_golden_reference_launches_exactly_as_the_batch_arm(tmp_path: Path, reference_arg):
    """#535: default and explicit matched use the batch arm's command and env, so only
    the request count differs (1 vs --golden-batch-n)."""
    plan = _glmf_g10_dry_run(tmp_path, *reference_arg, "--golden-batch-n", "4")
    assert plan["golden_reference"] == "matched"
    arms = {a["arm_id"]: a for a in plan["g10_arms"]}
    ref, batch = arms["g10-bms-i4m-n1-ref"], arms["g10-bms-i4m"]
    assert ref["role"] == "golden_n1_ref" and batch["role"] == "candidate"
    assert ref["launch_command"] == batch["launch_command"]
    assert ref["launch_env"] == batch["launch_env"]
    assert ref["stop_command"] == batch["stop_command"]
    joined = " ".join(ref["launch_command"])
    for absent in ("CONCURRENCY=1", "PREFIX_CACHE_ENTRIES=0", "PREFILL_PACKING=exact"):
        assert absent not in joined
    assert "MLA_KV_CACHE=i4m" in joined
    # The request count is the one difference: each N=1 check sends one request, its batch N.
    checks = plan["g10_golden_checks"]
    assert {c["prompt_len"] for c in checks} == {64, 65, 128, 8192}
    assert all(c["mode"] == "http-n1-vs-batch" and c["batch_n"] == 4 and not c["control"] for c in checks)

@pytest.mark.parametrize("override", ["PREFILL_PACKING=exact", "PREFILL_WAVES=2"])
def test_g10_matched_rejects_changed_launch_inputs(tmp_path: Path, override: str, monkeypatch):
    monkeypatch.delenv(override.split("=")[0], raising=False)
    mod = load_module()
    cfg = tmp_path / "qwen.config"
    cfg.write_bytes((ROOT / "examples/configs/qwen4-35b-a3b-fp8-min.config").read_bytes())
    with cfg.open("a") as stream:
        stream.write("\nINSTANCE=g10-535\nPREFILL_PACKING=unrestricted\nPREFILL_WAVES=1\n")
    args = mod.build_parser().parse_args([
        "--family", "qwen4_moe", "--config", str(cfg), "--wip", "slot-535",
        "--dry-run", "--stages", "g10-fidelity-memory", "--bms-format", "i4m,i8:i4m",
        "--output-dir", str(tmp_path / "out"), "--nonce-seed", "g10-535",
    ])
    plan = mod.build_bms_qual_plan(args, session_id="g10-535", env={"CUTEAFD_API_KEY": "test"}, repo_root=ROOT)
    for fmt in ("i4m", "i8:i4m"):
        ref, batch = [arm for arm in plan.g10_arms if arm.kv_format == fmt]
        assert ref.launch_command == batch.launch_command
        config = mod.parse_config_file(Path(ref.config_path))
        assert config["PREFILL_PACKING"] == "unrestricted" and config["PREFILL_WAVES"] == "1"
        assert not any(arg.startswith(("PREFILL_PACKING=", "PREFILL_WAVES=")) for arg in ref.launch_command)
        inputs = mod._matched_g10_inputs(ref)
        mod._require_matched_g10_inputs(batch, inputs)
        batch.launch_command.extend(["--set", override])
        with pytest.raises(ValueError, match="changed launch_command"):
            mod._require_matched_g10_inputs(batch, inputs)
        del batch.launch_command[-2:]
        key, value = override.split("=")
        batch.launch_env[key] = value
        with pytest.raises(ValueError, match="changed launch_env"):
            mod._require_matched_g10_inputs(batch, inputs)
        del batch.launch_env[key]
        original = cfg.read_text()
        cfg.write_text(original.replace(next(line for line in original.splitlines() if line.startswith(key + "=")), override))
        with pytest.raises(ValueError, match="changed config_sha256"):
            mod._require_matched_g10_inputs(batch, inputs)
        cfg.write_text(original)


def test_g10_exact_golden_reference_is_an_opt_in_packing_sensitivity_probe(tmp_path: Path):
    exact = _glmf_g10_dry_run(tmp_path, "--golden-reference", "exact")
    assert exact["golden_reference"] == "exact"
    eref = {a["arm_id"]: a for a in exact["g10_arms"]}["g10-bms-i4m-n1-ref"]
    assert "packing-sensitivity probe" in eref["label"]
    ejoined = " ".join(eref["launch_command"])
    for present in ("CONCURRENCY=1", "PREFIX_CACHE_ENTRIES=0", "PREFILL_PACKING=exact", "PREFILL_WAVES=1"):
        assert present in ejoined


def test_mini_g10_exact_probe_uses_exact_packing_only_for_the_reference(tmp_path: Path):
    mod = load_module(launch_report=None)
    cfg = write_sample_config(tmp_path, model_id="org/Inkling-2-Mini", spark_count=0, instance="mini-g10-exact")
    args = mod.build_parser().parse_args([
        "--family", "inkling2_mini", "--config", str(cfg), "--wip", "mini-g10",
        "--stages", "g10-fidelity-memory", "--golden-reference", "exact",
        "--nonce-seed", "g10-exact", "--output-dir", str(tmp_path / "out"),
    ])
    plan = mod.build_bms_qual_plan(args, session_id="g10-exact", env={}, repo_root=ROOT)
    probes = [a for a in plan.g10_arms if "PREFILL_PACKING=exact" in a.launch_command]
    assert probes and probes == [a for a in plan.g10_arms if a.arm_id.endswith("-n1-ref")]


def test_g10_external_command_without_reference_stays_supported(tmp_path: Path):
    plan = _glmf_g10_dry_run(tmp_path, "--golden-command", "echo {prompt_len}")
    assert plan["golden_reference"] == "command"
    assert not any(a["role"] == "golden_n1_ref" for a in plan["g10_arms"])
    assert all(c["mode"] == "command" for c in plan["g10_golden_checks"])


def test_g10_golden_control_format_plans_an_ungated_non_bms_pair(tmp_path: Path):
    """#419: `--golden-control-format fp8` adds an N=1 reference and a batch arm on fp8, whose
    boundary checks are marked control; no fidelity arm and no BMS owners are expected."""
    plan = _glmf_g10_dry_run(tmp_path, "--golden-control-format", "fp8", "--golden-reference", "matched")
    assert plan["golden_control_format"] == "fp8"
    arms = {a["arm_id"]: a for a in plan["g10_arms"]}
    ref, ctl = arms["g10-control-fp8-n1-ref"], arms["g10-control-fp8"]
    assert ctl["role"] == "golden_control" and ref["role"] == "golden_n1_ref"
    assert not ctl["is_bms"] and not ref["is_bms"]
    assert ctl["expected_bms_owners"] == [] and ref["expected_bms_owners"] == []
    assert ref["launch_command"] == ctl["launch_command"] and ref["launch_env"] == ctl["launch_env"]
    assert "MLA_KV_CACHE=fp8" in " ".join(ctl["launch_command"])
    # The control mirrors the BMS arm's launch except for the KV record.
    bms = arms["g10-bms-i4m"]
    assert [p.replace("MLA_KV_CACHE=i4m", "MLA_KV_CACHE=fp8") for p in bms["launch_command"]] == ctl["launch_command"]
    ctl_checks = [c for c in plan["g10_golden_checks"] if c["control"]]
    assert {c["bms_format"] for c in ctl_checks} == {"fp8"} and len(ctl_checks) == 4

    def refused(*extra: str, match: str) -> None:
        mod = load_module()
        cfg = write_sample_config(tmp_path / "r", model_id="org/GLM-5.3-Flash-Test") if not (tmp_path / "r").exists() \
            else tmp_path / "r" / "test-bms.config"
        args = mod.build_parser().parse_args([
            "--family", "glm5_flash", "--config", str(cfg), "--wip", "slot", "--nonce-seed", "s",
            "--output-dir", str(tmp_path / "out-r"), *extra])
        with pytest.raises(ValueError, match=match):
            mod.build_bms_qual_plan(args, session_id="r", env={}, repo_root=ROOT)

    (tmp_path / "r").mkdir()
    refused("--stages", "g10-fidelity-memory", "--golden-control-format", "i4m", match="is a BMS format")
    refused("--stages", "g10-fidelity-memory", "--golden-control-format", "i8:i4", match="unsupported for glm5_flash")
    refused("--stages", "g8-invariance", "--golden-control-format", "fp8", match="add g10-fidelity-memory")
    refused("--stages", "g10-fidelity-memory", "--golden-control-format", "fp8",
            "--golden-command", "echo {prompt_len}", match="--golden-command replaces it")
    refused("--stages", "g10-fidelity-memory", "--golden-reference", "matched",
            "--golden-command", "echo {prompt_len}", match="--golden-command replaces it")
    with pytest.raises(SystemExit):
        load_module().build_parser().parse_args(["--golden-reference", "warm"])


def _run_g10_matched_with_control(tmp_path: Path, monkeypatch, *, control_launch_fails: bool = False,
                                  control_stop_fails: bool = False, control_port_stays_bound: bool = False,
                                  stages: str = "g10-fidelity-memory", boundary_template_tokens: int = 0,
                                  golden_prompt_lens: str = "64,128", reference: str = "matched",
                                  drift: str | None = None):
    """Mocked muse_spark G10 with a reference and `--golden-control-format fp8`.
    Returns (results, log): log holds ("launch", label), ("chat", max_tokens) and ("fidelity", arm)
    in order, labels being i4m, fp8-control or fp8-baseline, plus ("stop", ok) and ("docker-ps",).
    The mock HTTP server always listens, so the server-gone port check follows a simulated server:
    up from launch until a stop that works."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    mod = load_module()
    log: list[tuple[str, Any]] = []
    real_chat = mod.ServeHttpClient.chat_completion_greedy

    def logged_chat(self, *, model, messages, max_tokens):
        log.append(("chat", max_tokens))
        return real_chat(self, model=model, messages=messages, max_tokens=max_tokens)

    monkeypatch.setattr(mod.ServeHttpClient, "chat_completion_greedy", logged_chat)
    state = MockServeState(api_key="")
    state.boundary_template_tokens = boundary_template_tokens
    srv, port = start_mock_server(state)
    active = {"label": "", "alive": False}
    monkeypatch.setattr(mod, "endpoint_listening", lambda base_url, **_: active["alive"])
    try:
        cfg = write_sample_config(tmp_path, model_id="org/Muse-Spark-Test", port=port, spark_count=1, rtx_gpus=1)

        original_model_id = mod.ServeHttpClient.get_model_id

        def model_id(client):
            launches = log.count(("launch", "i4m"))
            if drift == f"model-{launches}":
                return "org/Changed"
            return original_model_id(client)

        monkeypatch.setattr(mod.ServeHttpClient, "get_model_id", model_id)

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            joined = " ".join(cmd_list)
            if cmd_list[0].endswith("run.sh"):
                label = ("i4m" if "GQA_KV_CACHE=i4m" in joined
                         else "fp8-control" if "DECODE_ROWS=" in joined else "fp8-baseline")
                active["label"] = label
                active["alive"] = True
                log.append(("launch", label))
                if label == "fp8-control" and control_launch_fails:
                    return subprocess.CompletedProcess(cmd_list, 1, "", "control launch failed\n")
                with state.lock:
                    state.active_is_bms = label == "i4m"
                    # The control sees a different prompt-token count, so its checks fail.
                    state.force_prompt_tokens = 1 if label == "fp8-control" else None
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            if cmd_list[0].endswith("stop.sh"):
                if active["label"] == "i4m" and active["alive"]:
                    if drift == "config":
                        with cfg.open("a") as stream:
                            stream.write("\nPREFILL_WAVES=2\n")
                    elif drift == "command":
                        batch = next(a for a in plan.g10_arms if a.role == "candidate")
                        batch.launch_command.extend(["--set", "PREFILL_PACKING=exact"])
                    elif drift and not drift.startswith("model-"):
                        monkeypatch.setenv(drift, "17")
                ok = not (control_stop_fails and active["label"] == "fp8-control")
                if ok and not (control_port_stays_bound and active["label"] == "fp8-control"):
                    active["alive"] = False
                log.append(("stop", ok))
                return subprocess.CompletedProcess(cmd_list, 0 if ok else 1, "", "" if ok else "stop failed\n")
            if cmd_list[:2] == ["docker", "ps"]:
                log.append(("docker-ps",))
                return subprocess.CompletedProcess(cmd_list, 0, "", "")
            if cmd_list[0] == "cuteafd" and cmd_list[1:4] == ["bench", "fidelity", "run"]:
                arm = cmd_list[cmd_list.index("--arm") + 1]
                log.append(("fidelity", arm))
                out_path = Path(cmd_list[cmd_list.index("--out") + 1])
                out_path.write_text(json.dumps(make_fidelity_verdict_payload(
                    passed=True, include_prefill=True, kv_format="i4m" if "bms" in arm else "i8",
                    model_id="org/Muse-Spark-Test", model_revision="0123456789abcdef0123456789abcdef01234567",
                    tier="standard-v2")), encoding="utf-8")
                return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        args = mod.build_parser().parse_args([
            "--family", "muse_spark", "--config", str(cfg), "--wip", "slot-419", "--cuteafd-bin", "cuteafd",
            "--stages", stages, "--golden-prompt-lens", golden_prompt_lens, "--max-tokens", "8",
            "--golden-reference", reference, "--golden-control-format", "fp8",
            "--nonce-seed", "g10-419", "--output-dir", str(tmp_path / "out")])
        plan = mod.build_bms_qual_plan(args, session_id="g10-419", env={"CUTEAFD_CACHE_ROOT": str(tmp_path / "c")},
                                       repo_root=ROOT)
        results = mod.run_qualification(plan, repo_root=ROOT, run_subprocess=fake_run)
    finally:
        srv.shutdown()
        srv.server_close()
    return results, log


def _segments(log: list[tuple[str, Any]], label: str) -> list[list[tuple[str, Any]]]:
    """The requests (chat, fidelity) after each launch of `label`, up to the next launch."""
    out: list[list[tuple[str, Any]]] = []
    for idx, ev in enumerate(log):
        if ev == ("launch", label):
            nxt = next((j for j in range(idx + 1, len(log)) if log[j][0] == "launch"), len(log))
            out.append([e for e in log[idx + 1 : nxt] if e[0] in ("chat", "fidelity")])
    return out


@pytest.mark.parametrize("drift, reason, launches", [
    ("config", "changed config_sha256", 2),
    ("command", "changed launch_command", 2),
    ("CONCURRENCY", "changed launch_env", 2),
    ("PREFIX_CACHE_ENTRIES", "changed launch_env", 2),
    ("DECODE_ROWS", "changed launch_env", 2),
    ("model-2", "served model changed after G10 calibration", 2),
    ("model-3", "mismatched G10 reference model ID", 3),
])
def test_g10_matched_rejects_drift(tmp_path: Path, monkeypatch, drift, reason, launches):
    monkeypatch.delenv(drift, raising=False)
    results, log = _run_g10_matched_with_control(tmp_path, monkeypatch, drift=drift)
    stage = results["stages"]["g10-fidelity-memory"]
    assert stage["verdict"] == "FAIL"
    assert reason in stage["error"]["message"]
    assert log.count(("launch", "i4m")) == launches
    if drift != "command":
        assert not _segments(log, "i4m")[-1]  # No requests on a mismatched launch.


def test_g10_matched_ignores_unrelated_inherited_values(tmp_path: Path, monkeypatch):
    results, log = _run_g10_matched_with_control(tmp_path, monkeypatch, drift="UNRELATED_TOKEN")
    assert results["stages"]["g10-fidelity-memory"]["verdict"] == "PASS"
    assert log.count(("launch", "i4m")) == 3
    assert "UNRELATED_TOKEN" not in json.dumps(results)


def test_g10_matched_reference_and_batch_arm_serve_the_same_requests_from_launch(tmp_path: Path, monkeypatch):
    """Review #1444 (1): in matched mode the N=1 reference and the batch arm each serve the golden
    requests first on a fresh launch: the reference relaunches after prompt calibration, and the
    batch arm runs its golden checks before fidelity. Only the request count differs."""
    results, log = _run_g10_matched_with_control(tmp_path, monkeypatch)
    g10 = results["stages"]["g10-fidelity-memory"]
    assert g10["golden_reference"] == "matched"
    for label in ("i4m", "fp8-control"):
        ref_calibrate, ref_cold, batch = _segments(log, label)
        assert ref_calibrate and all(ev == ("chat", 1) for ev in ref_calibrate)
        # Two boundaries: one N=1 request each, nothing before them.
        assert ref_cold == [("chat", 8), ("chat", 8)]
        # The batch arm: golden requests (N=4 per boundary) first, then fidelity (BMS only).
        golden = [ev for ev in batch if ev[0] == "chat"]
        assert golden == [("chat", 8)] * 8
        fid = [i for i, ev in enumerate(batch) if ev[0] == "fidelity"]
        if label == "i4m":
            assert len(fid) == 1
            assert max(i for i, ev in enumerate(batch) if ev[0] == "chat") < fid[0]
        else:
            assert fid == []
    bms_rows = [b for b in g10["golden_boundaries"] if not b["control"]]
    assert len(bms_rows) == 2 and all(b["passed"] for b in bms_rows)
    assert all(b["n1_mode"]["mode"] == "n1_matched_ref" for b in bms_rows)
    assert g10["comparisons"][0]["golden_boundaries_ok"] is True
    assert g10["arms"]["g10-control-fp8"]["fidelity"] is None


def test_g10_exact_probe_results_and_legacy_report_keep_exact_provenance(tmp_path: Path, monkeypatch):
    results, _ = _run_g10_matched_with_control(tmp_path, monkeypatch, reference="exact")
    mod = load_module()
    g10 = results["stages"]["g10-fidelity-memory"]
    assert g10["golden_reference"] == "exact"
    assert all(row["n1_mode"]["comparison_scope"] == "packing_sensitivity" for row in g10["golden_boundaries"])
    report = (tmp_path / "out" / "REPORT.md").read_text(encoding="utf-8")
    assert "N=1 reference: `exact` (packing-sensitivity probe, not like-for-like" in report
    # Reports from before the reference-mode field was introduced are still exact receipts.
    del g10["golden_reference"]
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert "N=1 reference: `exact` (packing-sensitivity probe, not like-for-like" in mod.render_report_md(manifest, results)


def test_g10_golden_control_failures_never_gate(tmp_path: Path, monkeypatch):
    """Review #1444 (2): a control whose checks fail, whose launch fails, or whose stop fails leaves
    G10, the overall verdict and teardown_ok as the BMS arms make them; it is reported apart."""
    results, _ = _run_g10_matched_with_control(tmp_path / "checks", monkeypatch)
    g10 = results["stages"]["g10-fidelity-memory"]
    ctl_rows = [b for b in g10["golden_boundaries"] if b["control"]]
    assert len(ctl_rows) == 2 and not any(b["passed"] for b in ctl_rows)
    assert g10["golden_controls"] == [{"format": "fp8", "gated": False, "boundaries_ok": False, "errors": {},
                                       "teardown_ok": True, "passed": False}]
    assert [c["bms_format"] for c in g10["comparisons"]] == ["i4m"]
    assert g10["verdict"] == "PASS" and results["overall_verdict"] == "PASS"
    report = (tmp_path / "checks" / "out" / "REPORT.md").read_text(encoding="utf-8")
    assert "`fp8` (control)" in report and "N=1 reference: `matched`" in report
    assert "Golden control `fp8` (not gated):** boundaries `FAIL`" in report
    assert "launch-matched; only the request count differs" in report

    results, _ = _run_g10_matched_with_control(tmp_path / "launch", monkeypatch, control_launch_fails=True)
    g10 = results["stages"]["g10-fidelity-memory"]
    ctl = g10["golden_controls"][0]
    assert "N=1 control reference failed" in ctl["errors"]["g10-control-fp8"]
    assert set(ctl["errors"]) == {"g10-control-fp8-n1-ref", "g10-control-fp8"} and ctl["passed"] is False
    assert g10["verdict"] == "PASS" and results["overall_verdict"] == "PASS"

    # The control's cleanup is checked after each control arm: docker ps and the port.
    results, log = _run_g10_matched_with_control(tmp_path / "clean", monkeypatch)
    assert sum(ev == ("docker-ps",) for ev in log) == 2
    assert results["teardown_ok"] is True and results["endpoint_unclean"] is False


@pytest.mark.parametrize("failure", ["stop_fails", "port_stays_bound"])
def test_g10_control_server_left_behind_stops_the_run(tmp_path: Path, monkeypatch, failure: str):
    """Review #1447: the control's verdict never gates, but its cleanup does. A control server
    that outlives its stop (stop.sh fails, or its port stays bound) keeps its stop queued for
    retry and stops the run before any later arm or stage launches on that endpoint."""
    results, log = _run_g10_matched_with_control(
        tmp_path, monkeypatch, stages="g10-fidelity-memory,g11-matched-ab",
        control_stop_fails=failure == "stop_fails", control_port_stays_bound=failure == "port_stays_bound")
    launches = [ev[1] for ev in log if ev[0] == "launch"]
    # Only the control's N=1 reference launched, twice (calibration, then cold); its batch arm and
    # G11 never launched on the endpoint it still holds.
    assert launches[-2:] == ["fp8-control", "fp8-control"] and launches.count("fp8-control") == 2
    assert "g11-matched-ab" not in results["stages"]
    g10 = results["stages"]["g10-fidelity-memory"]
    assert g10["verdict"] == "FAIL" and "left its server behind" in json.dumps(g10)
    assert results["endpoint_unclean"] is True and results["overall_verdict"] == "FAIL"
    # The stop was retried after the failure (queued again), not dropped.
    labels = [ev["label"] for ev in results["teardown_events"]]
    assert any(lbl.startswith("retry-stop:g10-control-fp8-n1-ref") for lbl in labels)
    if failure == "stop_fails":
        assert results["teardown_ok"] is False
    report = (tmp_path / "out" / "REPORT.md").read_text(encoding="utf-8")
    assert "Endpoint Left Unclean (run stopped):** `True`" in report


def test_settled_stats_wait_for_an_idle_scheduler():
    """A reply reaches the client before its request's pages are released: the stats a check
    reads are the first snapshot with `active == 0` and `prefilling == 0`."""
    mod = load_module()
    snapshots = iter([
        {"active": 1, "prefilling": 0, "prefix_cache": {"pages": 10, "pages_free": 4, "pages_retained": 3}},
        {"active": 0, "prefilling": 1, "prefix_cache": {"pages": 10, "pages_free": 4, "pages_retained": 3}},
        {"active": 0, "prefilling": 0, "prefix_cache": {"pages": 10, "pages_free": 7, "pages_retained": 3}},
        {"active": 0, "prefilling": 0, "prefix_cache": {"pages": 10, "pages_free": 0, "pages_retained": 0}},
    ])
    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    stats = mod.wait_settled_stats(lambda timeout: next(snapshots), timeout_s=1.0, poll_s=0.05,
                                   clock=lambda: now[0], sleep=sleep)
    assert stats["prefix_cache"]["pages_free"] == 7
    assert sleeps == [0.05, 0.05]


def test_unsettled_stats_fail_instead_of_passing():
    """A scheduler that never goes idle within the bound, or stats without the idle counters,
    raise `UnsettledStatsError` (the stage fails) rather than yielding a snapshot to check."""
    mod = load_module()
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    busy = {"active": 1, "prefilling": 0}
    with pytest.raises(mod.UnsettledStatsError, match=r"unsettled: /v1/stats still active=1 prefilling=0 after 0.2s"):
        mod.wait_settled_stats(lambda timeout: busy, timeout_s=0.2, poll_s=0.05, clock=lambda: now[0], sleep=sleep)
    assert now[0] <= 0.2 + 1e-9
    for missing in ({}, {"active": 0}, {"active": "0", "prefilling": 0}, {"active": 0, "prefilling": None}):
        with pytest.raises(mod.UnsettledStatsError, match="publishes no integer active/prefilling"):
            mod.wait_settled_stats(lambda timeout: missing, timeout_s=0.2, clock=lambda: now[0], sleep=sleep)


def test_the_settle_deadline_bounds_each_stats_fetch():
    """Each fetch gets only the remaining budget (with a floor), and a snapshot that arrives
    after the deadline is rejected even when it shows an idle scheduler."""
    mod = load_module()
    now = [0.0]
    timeouts: list[float] = []

    def slow_busy(timeout: float) -> dict:
        timeouts.append(timeout)
        now[0] += 0.4
        return {"active": 1, "prefilling": 0}

    with pytest.raises(mod.UnsettledStatsError):
        mod.wait_settled_stats(slow_busy, timeout_s=1.0, poll_s=0.05, min_fetch_s=0.1,
                               clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    assert timeouts[0] == pytest.approx(1.0)
    assert all(b < a for a, b in zip(timeouts, timeouts[1:]))
    assert now[0] <= 1.0 + 0.4 + 1e-9

    now[0] = 0.0
    late: list[float] = []

    def slow_idle(timeout: float) -> dict:
        late.append(timeout)
        now[0] += 2.0
        return {"active": 0, "prefilling": 0}

    with pytest.raises(mod.UnsettledStatsError, match="no idle /v1/stats snapshot within 1s"):
        mod.wait_settled_stats(slow_idle, timeout_s=1.0, min_fetch_s=0.1, clock=lambda: now[0], sleep=lambda s: None)
    assert late == [pytest.approx(1.0)]

    now[0] = 0.0
    floors: list[float] = []

    def at_deadline(timeout: float) -> dict:
        floors.append(timeout)
        return {"active": 0, "prefilling": 0}

    now[0] = 0.0
    clock_values = iter([0.0, 0.99, 0.995])
    assert mod.wait_settled_stats(at_deadline, timeout_s=1.0, min_fetch_s=0.25, clock=lambda: next(clock_values),
                                  sleep=lambda s: None)["active"] == 0
    assert floors == [pytest.approx(0.25)]


def test_every_stage_stats_check_reads_settled_stats():
    """Post-request stage checks read settled stats. Two intentional exceptions: the
    eviction progress poll and Mini G8's pre-first-request READY admission witness (the
    scheduler may not have published active/prefilling counters until the first request)."""
    source = SCRIPT.read_text(encoding="utf-8")
    raw = [line.strip() for line in source.splitlines() if "client.get_stats()" in line]
    assert raw == ['raw_ready = client.get_stats()', 'hc_now = client.get_stats().get("host_cache")']
    # Mini G9 has a separate bounded publication-aware poll for fresh READY
    # and first_request; the original settled reads remain exactly routed.
    settled = [line.strip() for line in source.splitlines() if "client.get_settled_stats()" in line]
    assert settled == [
        "before = client.get_settled_stats()",
        "activity = extract_speculation_activity(before, client.get_settled_stats(), records)",
        "spec_stats_before = client.get_settled_stats()",
        "spec_stats_after = client.get_settled_stats()",
        "before = client.get_settled_stats()",
        "activity = extract_speculation_activity(before, client.get_settled_stats(), primary)",
        "stats_before = raw_ready if raw_ready is not None else client.get_settled_stats()",
        "stats_post_evict = client.get_settled_stats()",
        "stats_after = client.get_settled_stats()",
        "stats_after = client.get_settled_stats()",
    ]
    # Check complete calls (including multiline exact request-count arguments),
    # not just matching first source lines. The private pinned cut adds one
    # quiet recheck, and candidate repeat/filler/restore each settle separately.
    import ast
    tree = ast.parse(source)
    def calls(name):
        return [ast.unparse(node) for node in sorted(
            (n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == name),
            key=lambda n: n.lineno)]
    assert calls("_wait_mini_g9_evidence") == [
        "_wait_mini_g9_evidence(plan, arm, client, role, 'after-pinned-cut' if n > 0 else 'before-pinned-cut', after_request=n > 0, expected_requests=n)",
        "_wait_mini_g9_evidence(plan, arm, client, mini_role, 'ready', after_request=False)",
        "_wait_mini_g9_evidence(plan, arm, client, mini_role, 'after', after_request=True, expected_requests=1)",
        "_wait_mini_g9_evidence(plan, arm, client, mini_role, 'device-only', after_request=True, expected_requests=2)",
        "_wait_mini_g9_evidence(plan, arm, client, mini_role, 'after-seed', after_request=True, expected_requests=1)",
        "_wait_mini_g9_evidence(plan, arm, client, mini_role, 'after-repeat', after_request=True, expected_requests=2)",
        "_wait_mini_g9_evidence(plan, arm, client, mini_role, f'after-filler-{len(filler_records) - 1}', after_request=True, expected_requests=2 + len(filler_records))",
        "_wait_mini_g9_evidence(plan, arm, client, mini_role, 'after', after_request=True, expected_requests=3 + len(filler_records))",
    ]
    assert calls("wait_mini_g9_snapshot") == [
        "wait_mini_g9_snapshot(client.get_stats, record, after_request=after_request, expected_requests=expected_requests)",
    ]


def test_template_aware_boundaries_move_short_classes_above_the_template_floor():
    """#416: a template whose shortest prompt exceeds the short lengths tests the same boundary
    classes (page end, page end + 1, next page end) at the first page boundary above its floor;
    the long length stays, and a family whose floor allows 64/65/128 keeps them."""
    mod = load_module()
    lens = [64, 65, 128, 8192]
    assert mod.template_aware_boundaries(lens, 20) == {n: n for n in lens}
    assert mod.template_aware_boundaries(lens, 64 - mod.GOLDEN_FLOOR_SLACK_TOKENS) == {n: n for n in lens}
    # MiniMax: 206 tokens with no filler.
    assert mod.template_aware_boundaries(lens, 206) == {64: 256, 65: 257, 128: 320, 8192: 8192}
    assert mod.template_aware_boundaries(lens, 100) == {64: 128, 65: 129, 128: 192, 8192: 8192}
    # Review #1470: longer lengths are explicit context targets and never move; one the template
    # cannot reach (a sole long target too) fails closed instead of running as other coverage.
    assert mod.template_aware_boundaries([64, 400], 300) == {64: 320, 400: 400}
    for lens, floor in (([64, 200], 300), ([8192], 9000), ([200, 8192], 300)):
        with pytest.raises(mod.GoldenBoundaryUnreachable, match="unreachable under this template"):
            mod.template_aware_boundaries(lens, floor)
    # Lengths never collide silently.
    with pytest.raises(ValueError, match="collide"):
        mod.template_aware_boundaries([64, 320], 300)
    assert mod.template_aware_boundaries([], 500) == {}


def test_g10_golden_boundaries_follow_the_template_floor_and_report_the_chosen_lengths(
    tmp_path: Path, monkeypatch
):
    """#416: with a 150-token template prefix, 64 and 128 are unreachable; the floor probe (152:
    prefix + header + suffix) moves them to 192 and 256, both arms check those lengths, and the
    report records requested, floor and chosen lengths."""
    results, _ = _run_g10_matched_with_control(tmp_path, monkeypatch, boundary_template_tokens=150)
    g10 = results["stages"]["g10-fidelity-memory"]
    rows = sorted((b for b in g10["golden_boundaries"] if not b["control"]), key=lambda b: b["prompt_len"])
    assert [(b["requested_prompt_len"], b["prompt_len"], b["template_floor_tokens"]) for b in rows] == [
        (64, 192, 152),
        (128, 256, 152),
    ]
    assert all(b["passed"] and b["n1_prompt_tokens"] == b["batch_prompt_tokens"] == b["prompt_len"] for b in rows)
    assert g10["comparisons"][0]["golden_boundaries_ok"] is True
    ref = g10["arms"]["g10-bms-i4m-n1-ref"]["n1_boundaries"]
    assert {k: (v["prompt_len"], v["observed_prompt_tokens"]) for k, v in ref.items()} == {
        "64": (192, 192),
        "128": (256, 256),
    }
    report = (tmp_path / "out" / "REPORT.md").read_text(encoding="utf-8")
    assert "| `i4m` | 64 | 152 | 192 | 192 | 192 |" in report
    assert "| `i4m` | 128 | 152 | 256 | 256 | 256 |" in report


def test_g10_unreachable_long_golden_length_fails_closed(tmp_path: Path, monkeypatch):
    """Review #1470: a requested 155-token target below a 152-token template floor + slack is not
    a short class, so G10 fails closed with the unreachable error rather than passing without it."""
    results, _ = _run_g10_matched_with_control(
        tmp_path, monkeypatch, boundary_template_tokens=150, golden_prompt_lens="64,155"
    )
    g10 = results["stages"]["g10-fidelity-memory"]
    assert g10["verdict"] == "FAIL"
    assert g10["error"]["type"] == "GoldenBoundaryUnreachable"
    assert "[155] unreachable under this template" in g10["error"]["message"]
    assert results["teardown_ok"] is True


def test_allow_rotated_bms_opt_in_admits_i4mr_with_rht128_owner_and_keeps_i8_i4mr_refused(tmp_path: Path):
    mod = load_module(launch_report=None)
    q38 = mod.resolve_family_spec("qwen3_8")
    q35 = mod.resolve_family_spec("qwen3_5")
    q4moe = mod.resolve_family_spec("qwen4_moe")
    glm5 = mod.resolve_family_spec("glm5")

    # Public promotion (#493): 1xRTX qwen3_8, qwen3_5, and 1xRTX 0-Spark qwen4_moe accept i4mr
    # without --allow-rotated-bms while keeping i8:i4mr refused; still-private families (qwen4, lfm3)
    # remain strictly fail-closed.
    q4 = mod.resolve_family_spec("qwen4")
    assert mod.parse_bms_formats("i4mr,i4m", q38) == ["i4mr", "i4m"]
    assert mod.parse_bms_formats("i4mr,i4m", q35) == ["i4mr", "i4m"]
    assert mod.parse_bms_formats("i4mr,i4m", q4moe) == ["i4mr", "i4m"]
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4mr", q38)
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4mr", q35)
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4mr", q4moe)
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i4mr", q4)
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i4mr", mod.resolve_family_spec("lfm3"))

    # Opt-in accepts i4mr on still-private GQA families while keeping i8:i4mr and MLA i4mr refused.
    assert mod.parse_bms_formats("i4mr,i4m", q4, allow_rotated_bms=True) == ["i4mr", "i4m"]
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4mr", q38, allow_rotated_bms=True)
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4mr", q35, allow_rotated_bms=True)
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i8:i4mr", q4moe, allow_rotated_bms=True)
    with pytest.raises(ValueError, match="unsupported"):
        mod.parse_bms_formats("i4mr", glm5, allow_rotated_bms=True)

    # 1xRTX 0-Spark qwen3_8, qwen3_5, and qwen4_moe build full i4mr plans without --allow-rotated-bms,
    # while 2xRTX, 3xRTX, and Spark configs stay refused unless --allow-rotated-bms is passed.
    plan = None
    for fam, model_id, base_fmt, base_port in [
        ("qwen3_8", "Qwen/Qwen3.8-27B-FP8", "fp8", 8797),
        ("qwen3_5", "Qwen/Qwen3.5-9B", "i8", 8810),
        ("qwen4_moe", "Qwen/Qwen4-35B-A3B-FP8", "fp8", 8798),
    ]:
        fam_dir = tmp_path / fam
        fam_dir.mkdir()
        cfg = write_sample_config(fam_dir, model_id=model_id, port=base_port, spark_count=0, rtx_gpus=1)
        args = mod.build_parser().parse_args([
            "--family", fam, "--config", str(cfg), "--wip", f"agy-rht493-{fam}",
            "--bms-format", "i4mr,i4m", "--baseline-format", base_fmt,
            "--boundary-reasoning-effort", "medium",
            "--golden-reference", "matched", "--golden-control-format", base_fmt,
            "--stages", "all", "--nonce-seed", "rht493-test", "--output-dir", str(fam_dir / "out"),
        ])
        fam_plan = mod.build_bms_qual_plan(args, session_id="rht493-test", env={"CUTEAFD_API_KEY": "k"}, repo_root=ROOT)
        assert fam_plan.allow_rotated_bms is False
        assert fam_plan.boundary_reasoning_effort == "medium"
        if fam == "qwen3_8":
            plan = fam_plan

        rtx2_dir = fam_dir / "rtx2"
        rtx2_dir.mkdir()
        cfg_2rtx = write_sample_config(rtx2_dir, model_id=model_id, port=base_port + 1, spark_count=0, rtx_gpus=2)
        args_2rtx = mod.build_parser().parse_args([
            "--family", fam, "--config", str(cfg_2rtx), "--wip", f"agy-rht493-{fam}",
            "--bms-format", "i4mr", "--baseline-format", base_fmt,
            "--stages", "g8-invariance", "--nonce-seed", "rht493-test", "--output-dir", str(fam_dir / "out2"),
        ])
        with pytest.raises(ValueError, match="1x RTX only"):
            mod.build_bms_qual_plan(args_2rtx, session_id="rht493-test", env={"CUTEAFD_API_KEY": "k"}, repo_root=ROOT)

        # Review #1490 (1): RTX_GPUS=3 even with a single-entry COORDINATOR_GPUS=0, and Spark configs, must fail closed.
        rtx3_dir = fam_dir / "rtx3"
        rtx3_dir.mkdir()
        cfg_3rtx = write_sample_config(rtx3_dir, model_id=model_id, port=base_port + 2, spark_count=0, rtx_gpus=3)
        cfg_3rtx.write_text(cfg_3rtx.read_text() + "COORDINATOR_GPUS=0\n")
        args_3rtx = mod.build_parser().parse_args([
            "--family", fam, "--config", str(cfg_3rtx), "--wip", f"agy-rht493-{fam}",
            "--bms-format", "i4mr", "--baseline-format", base_fmt,
            "--stages", "g8-invariance", "--nonce-seed", "rht493-test", "--output-dir", str(fam_dir / "out3"),
        ])
        with pytest.raises(ValueError, match="1x RTX only"):
            mod.build_bms_qual_plan(args_3rtx, session_id="rht493-test", env={"CUTEAFD_API_KEY": "k"}, repo_root=ROOT)

        spark_dir = fam_dir / "spark1"
        spark_dir.mkdir()
        cfg_spark = write_sample_config(spark_dir, model_id=model_id, port=base_port + 3, spark_count=1, rtx_gpus=1)
        args_spark = mod.build_parser().parse_args([
            "--family", fam, "--config", str(cfg_spark), "--wip", f"agy-rht493-{fam}",
            "--bms-format", "i4mr", "--baseline-format", base_fmt,
            "--stages", "g8-invariance", "--nonce-seed", "rht493-test", "--output-dir", str(fam_dir / "out4"),
        ])
        with pytest.raises(ValueError, match="1x RTX only"):
            mod.build_bms_qual_plan(args_spark, session_id="rht493-test", env={"CUTEAFD_API_KEY": "k"}, repo_root=ROOT)

        # Review #1517 (2): ambiguous RTX_GPUS=auto (or unset) must fail closed on public 1x RTX i4mr.
        auto_dir = fam_dir / "rtx_auto"
        auto_dir.mkdir()
        cfg_auto = write_sample_config(auto_dir, model_id=model_id, port=base_port + 4, spark_count=0, rtx_gpus=1)
        cfg_auto.write_text(cfg_auto.read_text().replace("RTX_GPUS=1\n", "RTX_GPUS=auto\n"))
        args_auto = mod.build_parser().parse_args([
            "--family", fam, "--config", str(cfg_auto), "--wip", f"agy-rht493-{fam}",
            "--bms-format", "i4mr", "--baseline-format", base_fmt,
            "--stages", "g8-invariance", "--nonce-seed", "rht493-test", "--output-dir", str(fam_dir / "out5"),
        ])
        with pytest.raises(ValueError, match="1x RTX only"):
            mod.build_bms_qual_plan(args_auto, session_id="rht493-test", env={"CUTEAFD_API_KEY": "k"}, repo_root=ROOT)
    assert plan is not None

    refusal_ids = {chk.case_id for chk in plan.g8_refusal_checks}
    assert "refuse_rotated_i4mr" not in refusal_ids
    assert {"refuse_rotated_i8_i4mr", "refuse_draft_i4m", "refuse_native_mtp_with_bms", "refuse_decode_rows_gt_64"} <= refusal_ids

    all_arms = [*plan.g8_arms, *plan.g9_arms, *plan.g10_arms, *plan.g11_arms]
    for arm in all_arms:
        if arm.kv_format == "i4mr":
            assert arm.expected_bms_owners == [mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER]
            assert arm.forbidden_bms_owners == []
        elif arm.is_bms:
            assert arm.expected_bms_owners == [mod.KV_BMS_STAGING_OWNER]
            assert arm.forbidden_bms_owners == [mod.RHT128_SIGN_TABLES_OWNER]
        else:
            assert arm.expected_bms_owners == []
            assert arm.forbidden_bms_owners == [mod.RHT128_SIGN_TABLES_OWNER]

    # Memory ledger audit requires rht128-sign-tables on i4mr and rejects it on i4m/fp8.
    with_rht = {
        "devices": [{
            "device": "rtx0",
            "owners": {"other_bytes": 0, "kv_bytes": 1024},
            "allocations": [
                {"owner": mod.KV_BMS_STAGING_OWNER, "bytes": 4096},
                {"owner": mod.RHT128_SIGN_TABLES_OWNER, "bytes": 8192},
            ],
        }],
    }
    without_rht = {
        "devices": [{
            "device": "rtx0",
            "owners": {"other_bytes": 0, "kv_bytes": 1024},
            "allocations": [{"owner": mod.KV_BMS_STAGING_OWNER, "bytes": 4096}],
        }],
    }
    assert mod.audit_bms_memory_ledger(with_rht, require_bms_owners=[mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER])["ok"] is True
    assert mod.audit_bms_memory_ledger(without_rht, require_bms_owners=[mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER])["ok"] is False
    assert mod.audit_bms_memory_ledger(without_rht, require_bms_owners=[mod.KV_BMS_STAGING_OWNER], forbid_bms_owners=[mod.RHT128_SIGN_TABLES_OWNER])["ok"] is True
    assert mod.audit_bms_memory_ledger(with_rht, require_bms_owners=[mod.KV_BMS_STAGING_OWNER], forbid_bms_owners=[mod.RHT128_SIGN_TABLES_OWNER])["ok"] is False


def test_boundary_reasoning_effort_propagates_to_calibration_and_concurrent_width():
    mod = load_module(launch_report=None)
    seen: list[str | None] = []

    class FakeClient:
        def chat_completion_greedy(self, *, model, messages, max_tokens, reasoning_effort=None):
            seen.append(reasoning_effort)
            return {
                "prompt_tokens": 64,
                "completion_tokens": 4,
                "content": "ok",
                "reasoning_content": "",
                "finish_reason": "stop",
                "token_ids": [1, 2, 3, 4],
            }

    assert mod.measure_boundary_prompt_floor(FakeClient(), "m", "seed", 64, reasoning_effort="medium") == 64
    bp, matched, pt, _ = mod.calibrate_boundary_prompt(FakeClient(), "m", "seed", 64, reasoning_effort="medium")
    assert matched is True and pt == 64
    res = mod._run_concurrent_width(FakeClient(), "m", [bp], width=2, max_tokens=8, reasoning_effort="medium")
    assert len(res) == 1
    assert seen == ["medium", "medium", "medium", "medium"]


def test_memory_ledger_audit_catches_forbidden_and_missing_rht128_owners_across_stages():
    """Review #1485 (2): a later `first_request` row omitting `rht128-sign-tables` must never
    mask a forbidden RHT128 allocation present in `ready`, nor mask a missing required owner."""
    mod = load_module(launch_report=None)

    def stage_device(allocs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{
            "device": "rtx0",
            "owners": {"other_bytes": 0, "kv_bytes": 1024},
            "provenance": {"owner_ledger": {"rank": 0, "runtime": {"detail": {"allocations": allocs}}}},
        }]

    rht_ready_only = {
        "memory_reconciliation": {
            "ready": {
                "devices": stage_device([
                    {"space": "device", "scope": mod.KV_BMS_STAGING_OWNER, "bytes": 4096},
                    {"space": "device", "scope": mod.RHT128_SIGN_TABLES_OWNER, "bytes": 8192},
                ]),
            },
            "first_request": {
                "devices": stage_device([
                    {"space": "device", "scope": mod.KV_BMS_STAGING_OWNER, "bytes": 4096},
                ]),
            },
        },
        "pinned": {"tracked": 64 << 20},
    }

    # Forbidden RHT128 owner present only in `ready` (omitted in `first_request`) MUST fail closed.
    forbid_res = mod.audit_bms_memory_ledger(
        rht_ready_only,
        require_bms_owners=[mod.KV_BMS_STAGING_OWNER],
        forbid_bms_owners=[mod.RHT128_SIGN_TABLES_OWNER],
    )
    assert forbid_res["ok"] is False
    assert any(
        mod.RHT128_SIGN_TABLES_OWNER in v and "ready:rtx0" in v
        for v in forbid_res["violations"]
    ), forbid_res["violations"]
    # Latest stage (`first_request`) stays canonical in `bms_owners` / `bms_staging_bytes_total`
    # (no stale `ready`-only bytes retained), while `violations` still catches `ready:rtx0`.
    assert mod.RHT128_SIGN_TABLES_OWNER not in forbid_res["bms_owners"]["rtx0"]
    assert forbid_res["bms_staging_bytes_total"] == 4096

    # Non-BMS arm where `ready` leaks RHT128 and `first_request` has zero BMS allocs MUST fail closed.
    non_bms_ready_only = {
        "memory_reconciliation": {
            "ready": {
                "devices": stage_device([
                    {"space": "device", "scope": mod.RHT128_SIGN_TABLES_OWNER, "bytes": 8192},
                ]),
            },
            "first_request": {"devices": stage_device([])},
        },
    }
    non_bms_forbid = mod.audit_bms_memory_ledger(
        non_bms_ready_only,
        forbid_bms_owners=[mod.RHT128_SIGN_TABLES_OWNER],
    )
    assert non_bms_forbid["ok"] is False
    assert any("ready:rtx0" in v for v in non_bms_forbid["violations"]), non_bms_forbid["violations"]

    # Required RHT128 owner dropped in `first_request` MUST fail closed.
    req_dropped = mod.audit_bms_memory_ledger(
        rht_ready_only,
        require_bms_owners=[mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER],
    )
    assert req_dropped["ok"] is False
    assert any(
        mod.RHT128_SIGN_TABLES_OWNER in v and "first_request" in v
        for v in req_dropped["violations"]
    ), req_dropped["violations"]

    # Consistent `ready`-only before and `ready`+`first_request` after pass audit and leak check cleanly.
    full_allocs = [
        {"space": "device", "scope": mod.KV_BMS_STAGING_OWNER, "bytes": 4096},
        {"space": "device", "scope": mod.RHT128_SIGN_TABLES_OWNER, "bytes": 8192},
    ]
    before_audit = mod.audit_bms_memory_ledger(
        {"memory_reconciliation": {"ready": {"devices": stage_device(full_allocs)}}, "pinned": {"tracked": 64 << 20}},
        require_bms_owners=[mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER],
    )
    after_audit = mod.audit_bms_memory_ledger(
        {
            "memory_reconciliation": {
                "ready": {"devices": stage_device(full_allocs)},
                "first_request": {"devices": stage_device(full_allocs)},
            },
            "pinned": {"tracked": 64 << 20},
        },
        require_bms_owners=[mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER],
    )
    assert before_audit["ok"] is True
    assert after_audit["ok"] is True
    assert after_audit["bms_staging_bytes_total"] == 4096 + 8192
    assert mod.check_bms_memory_leak(before_audit, after_audit, tolerance_bytes=0)["ok"] is True


def test_g9_pool_tokens_also_caps_the_context_the_launch_admits(tmp_path: Path, monkeypatch):
    """#419: GLM 5.3 refused the G9 host-cache arm with POOL_TOKENS=262144 alone ("pool 262144
    cannot hold selected context 1048576"). --g9-pool-tokens therefore also sets MAX_CONTEXT_TOKENS:
    the pool, or the config's explicit context when it is already smaller. A non-numeric explicit
    context is refused by name; other stages and the reference arm keep the config's context."""
    mod = load_module()
    monkeypatch.setattr(mod, "git_provenance", lambda _root=ROOT: ("0" * 40, False))
    assert mod.g9_context_tokens({}, 262144) == 262144
    assert mod.g9_context_tokens({"MAX_CONTEXT_TOKENS": "auto"}, 262144) == 262144
    assert mod.g9_context_tokens({"MAX_CONTEXT_TOKENS": "1048576"}, 262144) == 262144
    assert mod.g9_context_tokens({"MAX_CONTEXT_TOKENS": "131072"}, 262144) == 131072
    with pytest.raises(ValueError, match="MAX_CONTEXT_TOKENS='lots' is not a token count"):
        mod.g9_context_tokens({"MAX_CONTEXT_TOKENS": "lots"}, 262144)
    with pytest.raises(ValueError, match="--g9-pool-tokens must be >= 1"):
        mod.g9_context_tokens({}, 0)
    cfg = write_sample_config(tmp_path, model_id="org/G9-Pool-Test", spark_count=1, rtx_gpus=1)

    def plan(*extra: str):
        args = mod.build_parser().parse_args([
            "--family", "glm5", "--config", str(cfg), "--wip", "claude-g9pool", "--stages", "all",
            "--nonce-seed", "g9-pool", "--output-dir", str(tmp_path / "out"), *extra])
        return mod.build_bms_qual_plan(args, session_id="g9-pool", env={}, repo_root=ROOT)

    def sets(arm):
        cmd = arm.launch_command
        return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--set"]

    capped = plan("--g9-pool-tokens", "262144")
    # The chunk-1 reference keeps the cache arm's caps (#421: the pool decides expert onboarding).
    host = [a for a in capped.g9_arms if a.arm_id.endswith(("-hostcache", "-chunk1-ref"))]
    assert len(host) == 2 * len(capped.bms_formats)
    assert all({"POOL_TOKENS=262144", "MAX_CONTEXT_TOKENS=262144"} <= set(sets(a)) for a in host)
    others = [a for a in (*capped.g8_arms, *capped.g9_arms, *capped.g10_arms) if a not in host]
    assert others and not any(s.startswith(("POOL_TOKENS=", "MAX_CONTEXT_TOKENS=")) for a in others for s in sets(a))
    uncapped = plan()
    assert not any(s.startswith("MAX_CONTEXT_TOKENS=") for a in uncapped.g9_arms for s in sets(a))


def test_launch_report_reads_onboard_layers():
    """#421: the plan's onboarded expert layers are part of an arm's placement."""
    mod = load_module(launch_report=None)
    body = lambda extra: '{\n"report": {"cache_requirements": {"concurrency": 16}, "memory_layout": {"pool_tokens": 262144}' + extra + '}}\n'
    assert mod.parse_launch_report(body(', "onboard_layers": 11')).onboard_layers == 11
    assert mod.parse_launch_report(body('')).onboard_layers is None


def test_launch_errors_keep_stderr_tail_apart_from_stdout_provenance():
    """#419 (ML4 G9 rc=1): run.sh wrote its error to stderr while stdout ended with "verified
    SparkInfer" provenance lines; one tail of the joined streams kept only those. Every failing
    launch, launch report, stop timeout and fidelity command now reports each stream's own tail."""
    mod = load_module(launch_report=None)
    provenance = "\n".join(f"verified SparkInfer revision={'0' * 40} source_tree_sha256={'f' * 64}" for _ in range(12))
    cause = "Error: ML4 placement: the real cause\ncuteafd release: invalid deployment specification"
    tails = mod.output_tails(cause, provenance, 300)
    assert tails.startswith("[stderr] Error: ML4 placement: the real cause") and "\n[stdout] " in tails
    assert tails.split("\n[stdout] ")[1] == provenance[-300:]
    assert mod.output_tails(b"bytes err", None, 10) == "[stderr] bytes err"
    assert mod.output_tails("", "  ", 10) == ""
    arm = mod.ArmSpec(
        stage="g9-prefix-host", pair_index=0, arm_id="g9-i4m_i8-chunk1-ref", role="chunk1_ref", label="x",
        kv_key="MLA_KV_CACHE", kv_format="i4m:i8", is_bms=True, speculator="off", decode_rows=64,
        host_cache_bytes="0", nonce_seed="s", config_path="/c.config",
        launch_command=["/r/run.sh", "--restart"], stop_command=["/r/stop.sh"], launch_env={},
    )

    def failing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1 if "--restart" in cmd or "--dry-run" in cmd else 0, provenance, cause)

    tracker = mod.TeardownTracker(run_subprocess=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    with pytest.raises(RuntimeError, match="launch failed \\(rc=1\\): \\[stderr\\] Error: ML4 placement: the real cause"):
        mod._launch_arm(arm, tracker, client=None, ready_timeout_s=1.0, run_subprocess=failing)
    with pytest.raises(RuntimeError, match="launch report failed \\(rc=1\\): \\[stderr\\] Error: ML4 placement"):
        mod.read_launch_report(arm, run_subprocess=failing)

    def stop_hangs(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 120, output=provenance.encode(), stderr=cause.encode())

    with pytest.raises(RuntimeError, match="pre-launch stop timed out after 120s: \\[stderr\\] Error: ML4"):
        mod._launch_arm(arm, tracker, client=None, ready_timeout_s=1.0, run_subprocess=stop_hangs)


# ---------------------------------------------------------------------------
# G11 KV pool capacity: the family's reported page size, never a guessed 64
# ---------------------------------------------------------------------------


def test_kv_pool_capacity_uses_the_reported_page_size_of_a_256_token_family():
    """ERNIE's pool pages hold 256 tokens: its /v1/stats `prefix_cache.pages` alone is not a token
    count (the old 64-row guess reported a quarter of the pool, #418 G11)."""
    mod = load_module()
    geometry = {"pages": 10365, "tokens_per_page": 256}
    stats = {"prefix_cache": {"pages": 10365, "pages_free": 10365}, "kv_geometry": geometry}
    assert mod.extract_kv_pool_capacity(stats) == {
        "pool_tokens": 10365 * 256, "pages": 10365, "page_rows": 256, "pool_error": None,
    }
    # An admitted capacity is taken as reported.
    with_capacity = {**stats, "kv_geometry": {**geometry, "capacity_tokens": 2_653_440}}
    assert mod.extract_kv_pool_capacity(with_capacity)["pool_tokens"] == 2_653_440


def test_kv_pool_capacity_uses_the_reported_page_size_of_a_64_token_family():
    mod = load_module()
    stats = {"prefix_cache": {"pages": 4096, "pages_free": 4000}, "kv_geometry": {"pages": 4096, "tokens_per_page": 64}}
    cap = mod.extract_kv_pool_capacity(stats)
    assert (cap["pool_tokens"], cap["page_rows"], cap["pool_error"]) == (4096 * 64, 64, None)


def test_kv_pool_capacity_fails_closed_without_a_reported_page_size():
    mod = load_module()
    for stats in [
        {"prefix_cache": {"pages": 10365}},
        {"prefix_cache": {"pages": 10365}, "kv_geometry": None},
        {"prefix_cache": {"pages": 10365}, "kv_geometry": {"pages": 10365, "tokens_per_page": 0}},
        # Only /v1/stats is read: a console inventory is never consulted.
        {"prefix_cache": {"pages": 10365}, "inventory": {"kv_geometry": {"tokens_per_page": 256}}},
        None,
    ]:
        cap = mod.extract_kv_pool_capacity(stats)
        assert cap["pool_tokens"] is None and cap["page_rows"] is None, cap
        assert cap["pool_error"] == mod.KV_POOL_CAPACITY_UNREPORTED


@pytest.mark.parametrize("pinned_spec, matched", [(17, True), (16, False)])
def test_g8_pins_the_spec_and_decode_arms_to_one_expert_placement(pinned_spec, matched):
    """#483 Hy4 2 RTX: the drafter cost the spec arm one onboarded layer (decode 18, spec 17). Both
    arms pin RTX_EXPERT_LAYERS to the smaller count; pinned plans that still differ are refused."""
    mod = load_module(launch_report=None)

    def fake_launch_report(arm, *, run_subprocess=None):
        pins = [t.split("=", 1)[1] for t in arm.launch_command if t.startswith("RTX_EXPERT_LAYERS=")]
        spec = "SPECULATOR=auto" in arm.launch_command
        onboard = (pinned_spec if spec else int(pins[-1])) if pins else (17 if spec else 18)
        return mod.LaunchReport(concurrency=16, pool_tokens=300, onboard_layers=onboard)

    mod.read_launch_report = fake_launch_report

    def arm(arm_id, speculator):
        return mod.ArmSpec(
            stage="g8-invariance", pair_index=0, arm_id=arm_id, role="decode_ref", label=arm_id,
            kv_key="MLA_KV_CACHE", kv_format="i4m", is_bms=True, speculator=speculator, decode_rows=64,
            host_cache_bytes="0", nonce_seed="n", config_path="c",
            launch_command=["run.sh", "--restart", "--set", f"SPECULATOR={speculator}"],
            stop_command=["stop.sh"], launch_env={})

    decode, spec, info = mod.pin_pair_placement(arm("g8-i4m-decode", "off"), arm("g8-i4m-spec", "auto"), spark_count=6)
    assert info["onboard_layers_before"] == [18, 17]
    assert info["pinned_rtx_expert_layers"] == 17
    assert decode.launch_command[-2:] == spec.launch_command[-2:] == ["--set", "RTX_EXPERT_LAYERS=17"]
    assert info["onboard_layers"] == [17, pinned_spec]
    assert info["matched"] is matched


def test_g8_leaves_arms_with_the_same_placement_unpinned():
    mod = load_module(launch_report=None)
    mod.read_launch_report = lambda arm, *, run_subprocess=None: mod.LaunchReport(16, 300, onboard_layers=0)
    a = mod.ArmSpec(
        stage="g8-invariance", pair_index=0, arm_id="a", role="decode_ref", label="a", kv_key="MLA_KV_CACHE",
        kv_format="i4m", is_bms=True, speculator="off", decode_rows=64, host_cache_bytes="0", nonce_seed="n",
        config_path="c", launch_command=["run.sh"], stop_command=["stop.sh"], launch_env={})
    first, second, info = mod.pin_pair_placement(a, a, spark_count=6)
    assert (first, second) == (a, a)
    assert info == {"onboard_layers_before": [0, 0], "pinned_rtx_expert_layers": None,
                    "onboard_layers": [0, 0], "matched": True, "reason": None}


def _g8_arm(mod, arm_id="a"):
    return mod.ArmSpec(
        stage="g8-invariance", pair_index=0, arm_id=arm_id, role="decode_ref", label=arm_id, kv_key="MLA_KV_CACHE",
        kv_format="i4m", is_bms=True, speculator="off", decode_rows=64, host_cache_bytes="0", nonce_seed="n",
        config_path="c", launch_command=["run.sh"], stop_command=["stop.sh"], launch_env={})


def test_g8_placement_preflight_failure_is_an_unverified_placement_not_a_crash():
    """Review #1671: a launch report that times out or fails leaves the pair unverified; G8 keeps
    going and fails the spec check by name."""
    mod = load_module(launch_report=None)

    def broken(arm, *, run_subprocess=None):
        raise RuntimeError("arm a launch report timed out after 120s")

    mod.read_launch_report = broken
    a = _g8_arm(mod)
    first, second, info = mod.pin_pair_placement(a, a, spark_count=6)
    assert (first, second) == (a, a) and info["matched"] is False
    assert info["reason"] == "placement unverified: launch report failed: arm a launch report timed out after 120s"


@pytest.mark.parametrize("counts, sparks, matched, reason", [
    ((None, None), 6, False, "placement unverified: onboard_layers decode=None spec=None"),
    ((None, 3), 6, False, "placement unverified: onboard_layers decode=None spec=3"),
    ((None, None), 0, True, None),
    ((3, 3), 6, True, None),
    ((3, 2), 6, False, "placement differs: onboard_layers decode=3 spec=2"),
])
def test_placement_needs_known_counts_unless_every_expert_is_local(counts, sparks, matched, reason):
    """Review #1671: unknown onboard counts never match on a Spark topology; without Sparks there is
    only one placement."""
    mod = load_module()
    assert mod.placement_verdict(*counts, spark_count=sparks, names=("decode", "spec")) == (matched, reason)


def test_launch_report_refuses_an_invalid_onboard_count():
    mod = load_module(launch_report=None)
    body = '{\n"report": {"cache_requirements": {"concurrency": 16}, "memory_layout": {"pool_tokens": 262144}, "onboard_layers": "11"}}\n'
    with pytest.raises(ValueError, match="invalid onboard count"):
        mod.parse_launch_report(body)


def test_g8_a_pin_that_fails_its_preflight_is_never_launched():
    """Review #1675: when the pinned plans cannot be read, G8 keeps the original unpinned arms and
    records why; it never launches an arm carrying an unverified pin."""
    mod = load_module(launch_report=None)

    def report(arm, *, run_subprocess=None):
        if any(t.startswith("RTX_EXPERT_LAYERS=") for t in arm.launch_command):
            raise RuntimeError("pinned launch report failed (rc=2)")
        spec = "SPECULATOR=auto" in arm.launch_command
        return mod.LaunchReport(concurrency=16, pool_tokens=300, onboard_layers=17 if spec else 18)

    mod.read_launch_report = report
    decode = _g8_arm(mod, "g8-i4m-decode")
    spec = mod.ArmSpec(**{**mod.asdict(decode), "arm_id": "g8-i4m-spec",
                                        "launch_command": ["run.sh", "--set", "SPECULATOR=auto"]})
    first, second, info = mod.pin_pair_placement(decode, spec, spark_count=6)
    assert (first, second) == (decode, spec)
    assert info["matched"] is False and info["pinned_rtx_expert_layers"] is None
    assert info["onboard_layers"] == [18, 17]
    assert info["reason"] == ("placement unverified: pinned launch report failed (RTX_EXPERT_LAYERS=17): "
                              "pinned launch report failed (rc=2)")


def test_wave2_minimax_i4mr_and_mimo_i8_i4mr_public_optin_contract(tmp_path: Path):
    """Wave 2 (#493): minimax_m3 `i4mr` and mimo_v2 V-only `i8:i4mr` are publicly opt-in
    without `--allow-rotated-bms` (with `rht128-sign-tables` required), while permanently
    unsupported formats (`minimax_m3` `i8:i4mr`, `mimo_v2` `i4mr`, `muse_spark`/`step5` rotated)
    remain refused even with `--allow-rotated-bms`."""
    mod = load_module(launch_report=None)
    minimax = mod.resolve_family_spec("minimax_m3")
    mimo = mod.resolve_family_spec("mimo_v2")
    muse = mod.resolve_family_spec("muse_spark")
    step5 = mod.resolve_family_spec("step5")
    q4moe = mod.resolve_family_spec("qwen4_moe")
    lfm3 = mod.resolve_family_spec("lfm3")

    # Wave 2 public opt-in admits ONLY each family's qualified rotated format without --allow-rotated-bms.
    assert mod.parse_bms_formats("i4mr,i4m", minimax) == ["i4mr", "i4m"]
    assert mod.parse_bms_formats("i8:i4mr,i8:i4m", mimo) == ["i8:i4mr", "i8:i4m"]
    # Unpromoted families and unsupported partner formats stay refused publicly.
    q4 = mod.resolve_family_spec("qwen4")
    for fmt, spec in [
        ("i8:i4mr", minimax),
        ("i4mr", mimo),
        ("i8:i4mr", q4moe),
        ("i4mr", q4),
        ("i4mr", lfm3),
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            mod.parse_bms_formats(fmt, spec)

    # Permanently unsupported rotated formats stay refused even under --allow-rotated-bms.
    for fmt, spec in [
        ("i8:i4mr", minimax),
        ("i4mr", mimo),
        ("i4mr", muse),
        ("i8:i4mr", muse),
        ("i4mr", step5),
        ("i8:i4mr", step5),
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            mod.parse_bms_formats(fmt, spec, allow_rotated_bms=True)

    # Memory ledger owner expectations require rht128-sign-tables on both i4mr and i8:i4mr,
    # and forbid it on unrotated BMS (i4m, i8:i4m) and baselines.
    assert mod.expected_bms_owners_for_format("i4mr", is_bms=True) == (
        [mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER],
        [],
    )
    assert mod.expected_bms_owners_for_format("i8:i4mr", is_bms=True) == (
        [mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER],
        [],
    )
    assert mod.expected_bms_owners_for_format("i8:i4m", is_bms=True) == (
        [mod.KV_BMS_STAGING_OWNER],
        [mod.RHT128_SIGN_TABLES_OWNER],
    )
    assert mod.expected_bms_owners_for_format("i8:i4mr", is_bms=False) == (
        [],
        [mod.RHT128_SIGN_TABLES_OWNER],
    )

    # Public Wave 2 plans build WITHOUT --allow-rotated-bms, skipping ONLY the qualified rotated
    # format from G8 refusal probes while keeping the permanently refused partner in G8 refusal checks.
    for fam, model_id, rot_fmt, refused_fmt, base_fmt, port in [
        ("minimax_m3", "MiniMaxAI/MiniMax-M3", "i4mr", "i8_i4mr", "fp8", 8830),
        ("mimo_v2", "XiaomiMiMo/MiMo-V2-Pro", "i8:i4mr", "i4mr", "i8", 8831),
    ]:
        fam_dir = tmp_path / fam
        fam_dir.mkdir()
        cfg = write_sample_config(fam_dir, model_id=model_id, port=port, spark_count=0, rtx_gpus=1)
        args = mod.build_parser().parse_args([
            "--family", fam, "--config", str(cfg), "--wip", f"agy-rht493-{fam}",
            "--bms-format", rot_fmt, "--baseline-format", base_fmt,
            "--stages", "all", "--nonce-seed", "rht493-w2", "--output-dir", str(fam_dir / "out"),
        ])
        plan = mod.build_bms_qual_plan(args, session_id="rht493-w2", env={"CUTEAFD_API_KEY": "k"}, repo_root=ROOT)
        assert plan.allow_rotated_bms is False
        refusal_ids = {chk.case_id for chk in plan.g8_refusal_checks}
        assert f"refuse_rotated_{rot_fmt.replace(':', '_')}" not in refusal_ids
        assert f"refuse_rotated_{refused_fmt}" in refusal_ids
        for arm in [*plan.g8_arms, *plan.g9_arms, *plan.g10_arms, *plan.g11_arms]:
            if arm.kv_format == rot_fmt:
                assert arm.expected_bms_owners == [mod.KV_BMS_STAGING_OWNER, mod.RHT128_SIGN_TABLES_OWNER]
                assert arm.forbidden_bms_owners == []
            elif not arm.is_bms:
                assert arm.expected_bms_owners == []
                assert arm.forbidden_bms_owners == [mod.RHT128_SIGN_TABLES_OWNER]



# Typed protocol fixtures for harness control-flow tests only. These are not model
# references, runtime receipts, measured owners, or admission/correctness evidence.
def mini_g8_contract(tmp_path: Path, mod):
    config = tmp_path / "mini.config"
    config.write_text((ROOT / "examples/configs/inkling2-mini-bms-qual.config").read_text()
                      + "\nWIP_INSTANCE=test-mini-role\nINSTANCE=test-mini-g8\n")
    role_path = tmp_path / "role.json"
    role_path.write_text(json.dumps({
        "ordinary_feature": "none", "source_commit": "a" * 40,
        "ordinary_executable_sha256": "b" * 64, "dso_sha256": "c" * 64,
        "program_manifest_sha256": "d" * 64, "slot": "test-mini-slot",
        "wip_instance": "test-mini-role",
    }))
    args = mod.build_parser().parse_args([
        "--family", "inkling2_mini", "--config", str(config),
        "--wip", "test-mini-slot", "--stages", "g8-invariance",
        "--bms-format", "i4m,i8:i4m", "--nonce-seed", "contract-only",
        "--mini-g8-role-receipt", str(role_path), "--output-dir", str(tmp_path / "out"),
    ])
    plan = mod.build_bms_qual_plan(args, session_id="contract-only", repo_root=ROOT, env={})
    mod.ensure_effective_config_written(plan)
    role = mod.read_mini_g8_role(plan)
    return plan, role


def mini_g8_plan_contract(plan, arm):
    snapshot = (f"/test/models--{plan.topology.model_id.replace('/', '--')}"
                f"/snapshots/{plan.topology.model_revision}")
    layout = {"pool_tokens": 65536, "devices": [{"kind": "rtx", "index": 0, "kv_tokens": 65536}]}
    return {
        "family": "inkling2_mini", "snapshot": snapshot, "executable": True,
        "wip_launchable": True, "rtx_gpus": 1, "spark_ranks": 0,
        "spark_expert_world": 0, "peers": [], "spark_roles": [],
        "prefill_unit_rows": 64, "prefill_waves": 1, "decode_rows": 64,
        "speculator": arm.speculator, "memory_layout": layout,
        "report": {"snapshot": snapshot, "fits": True, "config_error": None,
                   "missing_shards": [], "unclassified": [], "placement": {"kind": "local"},
                   "onboard_layers": 24, "vision": "off", "audio": "off", "host_budget_bytes": 0,
                   "cache_requirements": None, "memory_layout": layout},
    }


def mini_g8_ready_contract(role, arm):
    device = {"device": 0}
    prov = {"schema_version": 1, "family": "inkling2_mini", "source_commit": role.source_commit,
            "source_dirty": "0", "native_sha256": role.native_sha256, "programs_sha256": role.programs_sha256,
            "spark_world": 0, "decode_rows": 64, "sequences": 64,
            "host_cache_bytes": 0, "gqa_kv_cache": arm.kv_format, "swa_kv_cache": "i8",
            "decode_graphs": False, "prefill": {"unit_rows": 64, "waves": 1},
            "devices": [device], "device_sample": dict(device), "pool_tokens": 65536,
            "context_tokens": 65536}
    return {
        "memory_reconciliation": {"schema_version": 1, "ready": {"stage": "ready", "devices": [
            {"device": "rtx0", "measured_bytes": 123, "provenance": prov,
             "allocations": [{"owner": "kv bms open pages", "bytes": 1}],
             "owners": {"other_bytes": 0, "kv_bytes": 1}}]}, "first_request": None},
        "kv_geometry": {"capacity_tokens": 65536, "pages": 1024, "tokens_per_page": 64},
        "drafter": {"kind": "dspark", "placement": "whole", "ranks": [{"cuda_rank": 0}]}
                   if arm.speculator == "dspark" else {"kind": "none", "ranks": []},
    }


def test_mini_g8_plan_fit_is_not_admitted_width(tmp_path):
    mod = load_module(launch_report=None)
    plan, _ = mini_g8_contract(tmp_path, mod)
    for arm in plan.g8_arms:
        payload = mini_g8_plan_contract(plan, arm)
        text = json.dumps(payload, indent=2)
        fit = mod.parse_mini_g8_plan(text, plan.topology, arm)
        assert fit["pool_tokens"] == 65536 and fit["onboard_layers"] == 24
        assert "concurrency" not in fit
        with pytest.raises(ValueError, match="no admitted concurrency"):
            mod.parse_launch_report(text)
        for key, bad in (("fits", False), ("onboard_layers", 23), ("host_budget_bytes", 1),
                         ("missing_shards", ["missing"]), ("placement", {"kind": "split"})):
            saved = payload["report"][key]
            payload["report"][key] = bad
            with pytest.raises(ValueError, match="invalid fit"):
                mod.parse_mini_g8_plan(json.dumps(payload, indent=2), plan.topology, arm)
            payload["report"][key] = saved


def test_mini_g8_role_receipt_required_and_no_feature(tmp_path):
    from dataclasses import replace
    mod = load_module(launch_report=None)
    plan, role = mini_g8_contract(tmp_path, mod)
    assert role.slot == plan.wip_slot
    with pytest.raises(ValueError, match="requires --mini-g8-role-receipt"):
        mod.read_mini_g8_role(replace(plan, mini_g8_role_receipt=None))
    with pytest.raises(ValueError, match="exact TP1"):
        mod.read_mini_g8_role(replace(plan, batch_widths=[1, 4, 16]))
    p = Path(plan.mini_g8_role_receipt)
    d = json.loads(p.read_text())
    d["ordinary_feature"] = "dev-inkling-fp8-swa-qual"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="ordinary_feature='none'"):
        mod.read_mini_g8_role(plan)


@pytest.mark.parametrize("field,bad", [
    ("schema_version", True), ("family", "inkling2"), ("source_commit", "f" * 40),
    ("source_dirty", "1"), ("native_sha256", "f" * 64), ("programs_sha256", None),
    ("spark_world", 1), ("sequences", 63), ("sequences", True), ("sequences", "64"),
    ("decode_rows", 128), ("prefill", {"unit_rows": 32, "waves": 1}),
    ("host_cache_bytes", 1), ("gqa_kv_cache", "i8"), ("swa_kv_cache", "fp8"),
    ("decode_graphs", True), ("pool_tokens", 0), ("context_tokens", None),
])
def test_mini_g8_ready_exact_provenance_rejects(tmp_path, field, bad):
    mod = load_module(launch_report=None)
    plan, role = mini_g8_contract(tmp_path, mod)
    arm = plan.g8_arms[0]
    ready = mini_g8_ready_contract(role, arm)
    assert mod.parse_mini_g8_ready(ready, role, arm) == {"concurrency": 64, "pool_tokens": 65536}
    ready["memory_reconciliation"]["ready"]["devices"][0]["provenance"][field] = bad
    with pytest.raises(ValueError, match="Mini G8 READY"):
        mod.parse_mini_g8_ready(ready, role, arm)


def test_mini_g8_ready_rejects_missing_stale_devices_pool_and_wrong_drafter(tmp_path):
    mod = load_module(launch_report=None)
    plan, role = mini_g8_contract(tmp_path, mod)
    for arm in plan.g8_arms:
        make = lambda: mini_g8_ready_contract(role, arm)
        assert mod.parse_mini_g8_ready(make(), role, arm)["concurrency"] == 64
        for mutate in (
            lambda x: x.pop("memory_reconciliation"),
            lambda x: x["memory_reconciliation"].update(ready=None),
            lambda x: x["memory_reconciliation"].update(first_request={"stage": "first_request"}),
            lambda x: x["memory_reconciliation"].pop("first_request"),
            lambda x: x["memory_reconciliation"]["ready"].update(stage="preweight"),
            lambda x: x["memory_reconciliation"]["ready"]["devices"].append({"device": "rtx1"}),
            lambda x: x["memory_reconciliation"]["ready"]["devices"][0].update(device="rtx1"),
            lambda x: x["memory_reconciliation"]["ready"]["devices"][0]["provenance"].update(device_sample={"device": 1}),
            lambda x: x["memory_reconciliation"]["ready"]["devices"][0].update(measured_bytes=None),
            lambda x: x["kv_geometry"].update(pages=1023),
            lambda x: x["drafter"].update(kind="dflash2"),
        ):
            ready = make()
            mutate(ready)
            with pytest.raises(ValueError, match="Mini G8"):
                mod.parse_mini_g8_ready(ready, role, arm)


def test_mini_g8_container_requires_actual_uuid_and_artifacts(tmp_path):
    mod = load_module(launch_report=None)
    plan, role = mini_g8_contract(tmp_path, mod)
    uuid = "GPU-abcd-1234"
    paths = ["/opt/cuteafd/bin/cuteafd", "/opt/cuteafd/lib/libcuteafd_native.so",
             "/opt/cuteafd/share/PROGRAMS.json"]
    hashes = dict(zip(paths, (role.ordinary_sha256, role.native_sha256, role.programs_sha256)))
    def run(cmd, **kw):
        value = "\n".join(f"{v}  {k}" for k, v in hashes.items()) if "sha256sum" in cmd else uuid
        return subprocess.CompletedProcess(cmd, 0, value, "")
    assert mod.verify_mini_g8_container(plan, role, run)["artifact_sha256"] == hashes
    plan.topology.coordinator_gpus[0] = 1
    def granted(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            assert cmd[1:3] == ["-i", "1"]
        return run(cmd, **kw)
    assert mod.verify_mini_g8_container(plan, role, granted)["gpu_uuid"] == uuid
    plan.topology.coordinator_gpus[0] = 0
    def wrong_uuid(cmd, **kw):
        result = run(cmd, **kw)
        if cmd[0] == "docker" and "nvidia-smi" in cmd:
            result.stdout = uuid + "\nGPU-other"
        return result
    with pytest.raises(RuntimeError, match="sole GPU0"):
        mod.verify_mini_g8_container(plan, role, wrong_uuid)
    hashes[paths[0]] = "f" * 64
    with pytest.raises(RuntimeError, match="artifact hashes differ"):
        mod.verify_mini_g8_container(plan, role, run)


def test_mini_g8_ready_red_is_sealed_before_no_prompt_and_teardown(tmp_path, monkeypatch):
    mod = load_module(launch_report=None)
    plan, role = mini_g8_contract(tmp_path, mod)
    seen = []
    def launch(arm, tracker, client, **kw):
        seen.append(arm.arm_id)
        tracker.register_stop("test", arm.stop_command)
        return 0.0
    monkeypatch.setattr(mod, "_launch_arm", launch)
    monkeypatch.setattr(mod, "_read_launch_report_text",
                        lambda arm, **kw: json.dumps(mini_g8_plan_contract(plan, arm), indent=2))
    monkeypatch.setattr(mod, "verify_mini_g8_container", lambda *args: {"unit-test": True})
    monkeypatch.setattr(mod, "query_gpu_inventory", lambda **kw: [])
    monkeypatch.setattr(mod, "_run_concurrent_width",
                        lambda *a, **kw: pytest.fail("no requests before READY admission"))
    class Client:
        def get_stats(self):
            ready = mini_g8_ready_contract(role, plan.g8_arms[0])
            ready["memory_reconciliation"]["ready"]["devices"][0]["provenance"]["sequences"] = 63
            return ready
    def stop(cmd, **kw):
        seen.append("stop")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    result = mod.run_qualification(plan, http_client=Client(), run_subprocess=stop)
    assert result["overall_verdict"] == "FAIL" and seen == [plan.g8_arms[0].arm_id, "stop"]
    evidence = Path(plan.output_dir) / f"mini-g8-evidence-{plan.g8_arms[0].arm_id}-ready.json"
    assert evidence.exists()
    assert evidence.name in (Path(plan.output_dir) / "SHA256SUMS").read_text()


def test_mini_g8_probe_uses_authenticated_ordinary_chat(monkeypatch):
    import io
    mod = load_module()
    client = mod.ServeHttpClient("http://localhost", api_key="test")
    prompts = [{"prompt": "test"}]
    body = client._greedy_payload(model="mini", messages=[{"role": "user", "content": "test"}], max_tokens=64)
    reply = mini_g8_probe_reply("mini")
    batch = [reply] * 4
    def request(req, timeout):
        assert req.get_header("Authorization") == "Bearer test"
        if req.full_url == "http://localhost/v1/bench/probe":
            assert json.loads(req.data) == {"spec": {}, "body": body}
            return io.BytesIO(json.dumps(reply).encode())
        assert req.full_url == "http://localhost/v1/bench/probe-batch"
        assert json.loads(req.data) == {"members": [{"body": body, "prompt_ids": [i]} for i in range(4)]}
        return io.BytesIO(json.dumps(batch).encode())
    monkeypatch.setattr(mod.urllib.request, "urlopen", request)
    assert client.mini_g8_probe("mini", prompts, 64) == [reply]
    ids = [[i] for i in range(4)]
    assert client.mini_g8_probe("mini", prompts * 4, 64, prompt_ids=ids) == batch
    batch.pop()
    with pytest.raises(RuntimeError, match="invalid probe-batch"):
        client.mini_g8_probe("mini", prompts * 4, 64, prompt_ids=ids)


def mini_g8_probe_reply(model):
    return {"server": {"model": model}, "timing": {"finish_reason": "stop"},
            "content": "contract", "reasoning": "",
            "probe": {"engine": "inkling2_mini", "prompt_ids": [1], "generated": [2],
                      "cold": False, "no_speculation": False, "error": None},
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


@pytest.mark.parametrize("bad", [None, [], [True], [-1], [2 ** 32], [1.0], ["2"], [2, 3]])
def test_mini_g8_rejects_invalid_primary_ids(bad):
    mod = load_module()
    reply = mini_g8_probe_reply("mini")
    reply["probe"]["generated"] = bad
    with pytest.raises(RuntimeError, match="generated IDs"):
        mod._mini_g8_primary(reply, "mini", {"id": "test"})


@pytest.mark.parametrize("fault", [None, "different_ids", "different_prompt", "missing_ids", "inactive",
                                    "replica", "prompt_replica", "batch_inactive"])
def test_mini_g8_mock_flow_requires_four_ready_receipts_and_exact_widths(tmp_path, monkeypatch, fault):
    mod = load_module(launch_report=None)
    plan, role = mini_g8_contract(tmp_path, mod)
    seen = []
    state = {"arm": None, "validated": False}
    def launch(arm, tracker, client, **kw):
        state.update(arm=arm, validated=False)
        tracker.register_stop("test", arm.stop_command)
        return 0.0
    monkeypatch.setattr(mod, "_launch_arm", launch)
    monkeypatch.setattr(mod, "_read_launch_report_text",
                        lambda arm, **kw: json.dumps(mini_g8_plan_contract(plan, arm), indent=2))
    monkeypatch.setattr(mod, "verify_mini_g8_container", lambda *args: {"unit-test": True})
    actual_parser = mod.parse_mini_g8_ready
    def validate(stats, role, arm):
        result = actual_parser(stats, role, arm)
        state["validated"] = True
        return result
    monkeypatch.setattr(mod, "parse_mini_g8_ready", validate)
    def width(client, model, prompts, *, width, max_tokens):
        assert state["validated"] and model == plan.topology.model_id
        seen.append((state["arm"].arm_id, width))
        # Protocol-only mocked responses. Not reference model outputs.
        return [{**p, "content": "contract", "finish_reason": "stop", "completion_tokens": 1,
                 "speculation": {"proposed": 1, "accepted": 1, "cycles": 1} if state["arm"].role == "spec_cand" else None}
                for p in prompts]
    monkeypatch.setattr(mod, "_run_concurrent_width", width)
    class Client:
        def mini_g8_probe(self, model, prompts, max_tokens, *, prompt_ids=None):
            reply = mini_g8_probe_reply(model)
            if fault == "missing_ids":
                del reply["probe"]["generated"]
            if state["arm"].role == "spec_cand":
                if fault == "different_ids":
                    reply["probe"]["generated"] = [3]
                if fault == "different_prompt":
                    reply["probe"]["prompt_ids"] = [4]
                if fault != "inactive":
                    reply["usage"]["speculation"] = {"proposed": 1, "accepted": 1, "cycles": 1}
            if prompt_ids is None:
                return [reply]
            assert prompt_ids == [[1]] * len(prompts)
            replies = [reply] * len(prompts)
            if state["arm"].role == "spec_cand" and len(prompts) == 16:
                if fault in ("replica", "prompt_replica"):
                    key = "generated" if fault == "replica" else "prompt_ids"
                    replies[0] = {**reply, "probe": {**reply["probe"], key: [5]}}
                if fault == "batch_inactive":
                    del reply["usage"]["speculation"]
            return replies

        def get_stats(self):
            return mini_g8_ready_contract(role, state["arm"])
        def get_model_id(self):
            return plan.topology.model_id
        def get_settled_stats(self):
            return {}
    def run(cmd, **kw):
        for refusal in plan.g8_refusal_checks:
            if cmd == refusal.command:
                return subprocess.CompletedProcess(cmd, 2, "", refusal.expected_error_patterns[0])
        return subprocess.CompletedProcess(cmd, 0, "", "")
    tracker = mod.TeardownTracker(run_subprocess=run)
    if fault:
        with pytest.raises(RuntimeError, match="generated IDs|W1(6)? (member 0 differs|inactive)"):
            mod.run_g8_invariance_stage(plan, Client(), tracker, run_subprocess=run)
        assert tracker.events and all(e["ok"] for e in tracker.events)
        return
    result = mod.run_g8_invariance_stage(plan, Client(), tracker, run_subprocess=run)
    assert result["verdict"] == "PASS"
    assert result["primary_token_ids"] == "PASS"
    assert result["concurrent_token_ids"] == {"4": "PASS", "16": "PASS", "64": "UNTESTED"}
    for arm in result["arms"].values():
        assert [len(batch[0]["records"]) for batch in arm["probe_batches"].values()] == [4, 16]
    assert seen == [(a.arm_id, width) for a in plan.g8_arms
                    for width in ([1, 4, 16, 64] if a.role == "decode_ref" else [1])]
    assert len(list(Path(plan.output_dir).glob("mini-g8-evidence-*-ready.json"))) == 4
    assert all(r["matched"] for r in (c["placement"] for c in result["spec_checks"]))


@pytest.mark.parametrize("family", ["minimax_m3", "mimo_v2", "glm5", "hy4", "hy4_flash", "ernie55_flash"])
def test_g9_chunk1_ref_preserves_hostcache_prefill_waves(tmp_path: Path, family: str):
    """#493: G9 chunk1-ref must NOT inject PREFILL_WAVES=1 on wave-capable families, so its
    prefill unit_rows and workspace match the hostcache arm (avoiding chunk-boundary and
    onboard_layers shifts on Spark families)."""
    mod = load_module(launch_report=None)
    assert mod.FAMILY_REGISTRY[family].supports_prefill_waves
    cfg = write_sample_config(tmp_path, model_id=f"org/{family}-Test", spark_count=4, rtx_gpus=2)
    args = mod.build_parser().parse_args([
        "--family", family, "--config", str(cfg), "--wip", "agy-g9waves",
        "--stages", "g9-prefix-host", "--nonce-seed", "g9-waves",
        "--output-dir", str(tmp_path / "out"),
    ])
    plan = mod.build_bms_qual_plan(args, session_id="g9-waves", env={}, repo_root=ROOT)

    def sets(arm):
        cmd = arm.launch_command
        return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--set"]

    ref_arms = [a for a in plan.g9_arms if a.role == "chunk1_ref"]
    hc_arms = [a for a in plan.g9_arms if a.role == "candidate"]
    assert ref_arms and len(ref_arms) == len(hc_arms)
    for ref_arm, hc_arm in zip(ref_arms, hc_arms):
        ref_sets = sets(ref_arm)
        hc_sets = sets(hc_arm)
        assert not any(s.startswith("PREFILL_WAVES=") for s in ref_sets), (
            f"{family} {ref_arm.arm_id} unexpectedly overrode PREFILL_WAVES: {ref_sets}"
        )
        assert not any(s.startswith("PREFILL_WAVES=") for s in hc_sets), (
            f"{family} {hc_arm.arm_id} unexpectedly overrode PREFILL_WAVES: {hc_sets}"
        )
        assert {"SPECULATOR=off", "PREFIX_CACHE_ENTRIES=0", "HOST_CACHE_BYTES=0", "PREFILL_PACKING=exact"} <= set(ref_sets)


def test_every_family_default_g8_speculator_is_accepted_by_run_family_sh(tmp_path: Path):
    """#493 / #10007: every FamilyKvSpec.default_g8_speculator must be accepted by
    scripts/launch/run-family.sh (in particular, families that reject `SPECULATOR=auto`
    such as mimo_v2, muse_spark, glm5, mistral_large4, and glm5_flash must declare their
    concrete speculator rather than `auto`)."""
    mod = load_module(launch_report=None)
    run_family_sh = (ROOT / "scripts/launch/run-family.sh").read_text(encoding="utf-8")

    # Parse accepted `$family:$speculator` pairs from run-family.sh's case guard, plus families
    # that normalize `SPECULATOR=auto` before that guard (lines 1939-1967) or handle mistral_large4.
    case_block = run_family_sh.split('case "$family:$speculator" in', 1)[1].split("esac", 1)[0]
    accepted_pairs: set[str] = set()
    for line in case_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("*)"):
            continue
        pattern = stripped.split(")", 1)[0]
        for token in pattern.split("|"):
            tok = token.strip()
            if ":" in tok:
                accepted_pairs.add(tok)

    # Families whose `run-family.sh` accepts `SPECULATOR=auto` explicitly (either normalizing
    # `auto` before the case guard or forwarding `kimi_requested_speculator` to `cuteafd plan`).
    auto_normalizing_families = {
        "minimax_m3", "inkling2", "inkling2_mini", "ernie55_flash", "ergo", "lfm3",
        "qwen4", "qwen4_moe", "hy4", "hy4_flash", "kimi_k3",
    }
    for name, spec in sorted(mod.FAMILY_REGISTRY.items()):
        val = spec.default_g8_speculator
        assert val, f"{name}: default_g8_speculator must be non-empty"
        if spec.checkpoint_family == "mistral_large4":
            assert val in ("dspark", "off"), f"mistral_large4 rejects SPECULATOR={val}"
            continue
        if val == "off":
            assert "*:off" in accepted_pairs
            continue
        if val == "auto":
            assert spec.canonical_family in auto_normalizing_families, (
                f"{name} (canonical {spec.canonical_family}) uses default_g8_speculator='auto', "
                "which scripts/launch/run-family.sh rejects with exit 2"
            )
            continue
        pair = f"{spec.canonical_family}:{val}"
        assert pair in accepted_pairs, (
            f"{name}: default_g8_speculator={val!r} ({pair}) is not accepted by run-family.sh"
        )

    # Specifically verify MiMo-V2.6 G8 spec arm passes SPECULATOR=dflash2 (not SPECULATOR=auto).
    cfg = write_sample_config(tmp_path, model_id="org/MiMo-V2.6-Flash-Test", spark_count=4, rtx_gpus=2)
    args = mod.build_parser().parse_args([
        "--family", "mimo_v2", "--config", str(cfg), "--wip", "agy-mimo-g8",
        "--stages", "g8-invariance", "--nonce-seed", "mimo-g8", "--output-dir", str(tmp_path / "out"),
    ])
    plan = mod.build_bms_qual_plan(args, session_id="mimo-g8", env={}, repo_root=ROOT)
    spec_arms = [a for a in plan.g8_arms if a.role == "spec_cand"]
    assert spec_arms and all(a.speculator == "dflash2" for a in spec_arms)
    for arm in spec_arms:
        joined = " ".join(arm.launch_command)
        assert "SPECULATOR=dflash2" in joined and "SPECULATOR=auto" not in joined




def mini_g9_contract(tmp_path, mod, fmt="i4m"):
    """Role/launch contract only. No G9 reference or live response is fabricated."""
    from dataclasses import replace

    fixture = json.loads((ROOT / "scripts/tests/fixtures/mini-g8-9956-null-plan-ready.json").read_text())
    identity = fixture["expected_role"]
    config = tmp_path / "mini-g9.config"
    config.write_text((ROOT / "examples/configs/inkling2-mini-bms-qual.config").read_text()
                      + "\nCONCURRENCY=4\nPREFILL_PACKING=unrestricted\nGRAPH_PREWARM=off\n"
                        "MAX_CONTEXT_TOKENS=4096\nPOOL_TOKENS=8192\n"
                      + f"WIP_INSTANCE={identity['wip_instance']}\nINSTANCE=test-mini-g9\n")
    receipt = tmp_path / "role.json"
    receipt.write_text(json.dumps({
        "ordinary_feature": "dev-mini-bms-host-qualification", "source_commit": identity["source_commit"],
        "ordinary_executable_sha256": identity["ordinary_sha256"],
        "dso_sha256": identity["native_sha256"], "program_manifest_sha256": identity["programs_sha256"],
        "slot": identity["slot"], "wip_instance": identity["wip_instance"],
    }))
    args = mod.build_parser().parse_args([
        "--family", "inkling2_mini", "--config", str(config), "--wip", identity["slot"],
        "--stages", "g9-prefix-host", "--bms-format", fmt, "--nonce-seed", "contract-only",
        "--mini-g9-role-receipt", str(receipt), "--output-dir", str(tmp_path / "out"),
        "--g9-pool-tokens", "8192", "--g9-prefix-entries", "4",
        "--g9-prefix-chars", "4096", "--g9-filler-chars", "8192",
    ])
    plan = mod.build_bms_qual_plan(args, session_id="contract-only", repo_root=ROOT, env={})
    # Bind the historical role only to exercise the reader's contract, not evidence of current B12.
    plan = replace(plan, git_sha=identity["source_commit"], git_dirty=False)
    mod.ensure_effective_config_written(plan)
    return plan, fixture


@pytest.mark.parametrize("fmt", ["i4m", "i8:i4m"])
def test_mini_g9_requires_exact_dev_feature(tmp_path, fmt):
    mod = load_module(launch_report=None)
    plan, _ = mini_g9_contract(tmp_path, mod, fmt=fmt)
    role = mod.read_mini_g9_role(plan)
    assert role.source_commit == plan.git_sha

    receipt = Path(plan.mini_g9_role_receipt)
    valid = json.loads(receipt.read_text())
    missing = {key: value for key, value in valid.items() if key != "ordinary_feature"}
    for invalid in (missing, {**valid, "ordinary_feature": "none"},
                    {**valid, "ordinary_feature": "dev-inkling-fp8-swa-qual"}):
        receipt.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="ordinary_feature='dev-mini-bms-host-qualification'"):
            mod.read_mini_g9_role(plan)


def test_mini_g9_real_g8_fixture_not_a_g9_admission(tmp_path):
    mod = load_module(launch_report=None)
    plan, receipt = mini_g9_contract(tmp_path, mod)
    role = mod.read_mini_g9_role(plan)
    arm = plan.g9_arms[0]
    raw = json.dumps(receipt["plan"], indent=2)
    with pytest.raises(ValueError, match="cache_requirements.concurrency=None"):
        mod.parse_launch_report(raw)
    g8 = mod.parse_mini_g8_plan(raw, plan.topology, arm)
    assert g8["pool_tokens"] == 7854400 and "concurrency" not in g8
    assert mod.parse_mini_g8_ready(receipt["ready"], role, arm)["concurrency"] == 64
    mod._validate_mini_g9_memory_row(receipt["ready"]["memory_reconciliation"]["ready"]["devices"][0])
    with pytest.raises(ValueError, match="fixed pool"):
        mod.parse_mini_g9_plan(raw, plan.topology, arm)
    with pytest.raises(ValueError, match="sequences"):
        mod.parse_mini_g9_ready(receipt["ready"], role, arm, {"pool_tokens": 8192})


def test_mini_g9_role_and_arm_scope_fail_closed(tmp_path):
    from dataclasses import replace

    mod = load_module(launch_report=None)
    plan, _ = mini_g9_contract(tmp_path, mod)
    mod.read_mini_g9_role(plan)
    assert "PREFILL_PACKING=unrestricted" in plan.g9_arms[0].launch_command
    assert "PREFILL_PACKING=exact" not in plan.g9_arms[1].launch_command
    assert mod.parse_config_file(Path(plan.effective_config_path))["PREFILL_PACKING"] == "unrestricted"
    assert "--mini-g9-role-receipt" in plan.lease_command
    assert plan.lease_command[plan.lease_command.index("--mini-g9-role-receipt") + 1] == plan.mini_g9_role_receipt
    for bad in (
        replace(plan, mini_g9_role_receipt=None),
        replace(plan, git_sha="0" * 40),
        replace(plan, git_dirty=True),
        replace(plan, g9_pool_tokens=4096),
        replace(plan, g9_use_chunk1_ref=False),
        replace(plan, bms_formats=["i8:i4m"]),
        replace(plan, stages=["g9-prefix-host", "g10-fidelity-memory"]),
        replace(plan, g9_arms=[plan.g9_arms[0], replace(plan.g9_arms[1], host_cache_bytes="0")]),
        replace(plan, g9_arms=[plan.g9_arms[0], replace(plan.g9_arms[1],
                launch_command=plan.g9_arms[1].launch_command+["--set", "PREFILL_WAVES=2"])]),
    ):
        with pytest.raises(ValueError, match="Mini G9"):
            mod.read_mini_g9_role(bad)


def mini_g9_typed_plan(fixture, arm):
    """Typed unit-test projection for the new guard, not a real G9 plan or reference."""
    from copy import deepcopy
    obj = deepcopy(fixture["plan"])
    obj["memory_layout"]["pool_tokens"] = 8192
    obj["memory_layout"]["devices"][0]["kv_tokens"] = 8192
    obj["report"]["memory_layout"] = deepcopy(obj["memory_layout"])
    obj["report"]["host_budget_bytes"] = 0 if arm.role == "chunk1_ref" else 4 << 30
    return json.dumps(obj, indent=2)


def mini_g9_typed_ready(fixture, arm):
    """Typed guard-only values, deliberately not G9 rollout/quality/admission evidence."""
    from copy import deepcopy
    stats = deepcopy(fixture["ready"])
    row = stats["memory_reconciliation"]["ready"]["devices"][0]
    quota = 0 if arm.role == "chunk1_ref" else 4 << 30
    row["provenance"].update(sequences=4, pool_tokens=8192, context_tokens=4096, host_cache_bytes=quota)
    stats["kv_geometry"].update(capacity_tokens=8192, pages=128)
    # The historical G8 READY excerpt has no prefix_cache; the actual G8
    # arm disabled it. Instantiate an explicit *protocol mock*, not an
    # amended historical receipt or new measured G9 fixture. Wire keys and
    # types follow cuteafd-engine/src/prefix/cache.rs PrefixStats (including
    # serde rename host_promotions -> promotions); Mini's positional SWA
    # mark is defined by families/inkling2_mini/cache.rs.
    stats["prefix_cache"] = {
        "captures_prompt": 0, "hits": 0, "hit_tokens": 0, "device_hits": 0, "host_hits": 0,
        "promotions": 0, "mark_promotions": 0, "restore_failures": 0,
        "approximate_replay_hits": 0, "approximate_lineage_hits": 0,
        "dead_marks": 0, "quarantined": 0, "captures_aborted": 0,
        "pages": 128, "pages_free": 128, "pages_retained": 0,
        "entries_prompt": 0, "entries_turn": 0, "marks_in_use": 0,
        "marks_on_host": 0, "marks_lost": 0, "mark_family": True, "host": None,
    }
    if quota:
        # cuteafd-hostcache/src/metrics.rs Snapshot typed counter projection.
        stats["host_cache"] = dict.fromkeys(
            ("device_evictions", "stores_completed", "store_bytes", "restores", "host_hits", "restore_bytes",
             "stores_failed", "store_drain_timeouts", "restore_failures", "restore_timeouts",
             "store_latency_sum_ns", "restore_latency_sum_ns"), 0)
        stats["host_cache"]["quota_bytes"] = quota
        stats["prefix_cache"]["host"] = deepcopy(stats["host_cache"])
        stats["host_cache_config"] = {"bytes": quota, "chunk_bytes": 256 << 20}
    return stats


@pytest.mark.parametrize("arm_index", [0, 1])
def test_mini_g9_bounded_typed_contract_negatives(tmp_path, arm_index):
    from copy import deepcopy

    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    role, arm = mod.read_mini_g9_role(plan), plan.g9_arms[arm_index]
    fitted = mod.parse_mini_g9_plan(mini_g9_typed_plan(fixture, arm), plan.topology, arm)
    assert fitted["pool_tokens"] == 8192 and "concurrency" not in fitted
    good = mini_g9_typed_ready(fixture, arm)
    assert mod.parse_mini_g9_ready(good, role, arm, fitted) == {"pool_tokens": 8192, "concurrency": 4}
    for key, value in (("source_commit", "0" * 40), ("sequences", 64), ("context_tokens", 8192),
                       ("host_cache_bytes", 1), ("gqa_kv_cache", "i8"), ("decode_graphs", True)):
        bad = deepcopy(good)
        bad["memory_reconciliation"]["ready"]["devices"][0]["provenance"][key] = value
        with pytest.raises(ValueError, match="Mini G9"):
            mod.parse_mini_g9_ready(bad, role, arm, fitted)
    for key, value in (("beyond_half_padding", True), ("delta_vs_measured", 0), ("allocations", [])):
        bad = deepcopy(good)
        bad["memory_reconciliation"]["ready"]["devices"][0][key] = value
        with pytest.raises(ValueError, match="Mini G9"):
            mod.parse_mini_g9_ready(bad, role, arm, fitted)
    bad = deepcopy(good)
    bad["requests"] = 1
    with pytest.raises(ValueError, match="fresh/idle"):
        mod.parse_mini_g9_ready(bad, role, arm, fitted)
    bad = deepcopy(good)
    bad["host_cache_config"] = None if arm_index else {"bytes": 1}
    with pytest.raises(ValueError, match="host tier"):
        mod.parse_mini_g9_ready(bad, role, arm, fitted)
    with pytest.raises(ValueError, match="first_request"):
        mod._validate_mini_g9_after(good, good)


def test_mini_g9_before_prompt_failure_seals_and_tears_down(tmp_path, monkeypatch):
    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    seen = []
    monkeypatch.setattr(mod, "_read_launch_report_text", lambda arm, **kw: mini_g9_typed_plan(fixture, arm))
    monkeypatch.setattr(mod, "_verify_mini_container", lambda *args: {"unit-test": True})
    monkeypatch.setattr(mod, "query_gpu_inventory", lambda **kw: [])
    def launch(arm, tracker, client, **kw):
        seen.append(arm.arm_id)
        tracker.register_stop("test", arm.stop_command)
        return 0.0
    monkeypatch.setattr(mod, "_launch_arm", launch)
    class Client:
        def preflight_mini_g9_console_secret(self):
            pass  # injected protocol client, no local credential access
        def get_stats(self, timeout=30.0):
            # Authentic old READY is not the bounded new G9 arm; must stop before prompt.
            return fixture["ready"]
        def chat_completion_greedy(self, **kw):
            pytest.fail("no request before strict Mini G9 READY")
    def stop(cmd, **kw):
        seen.append("stop")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    result = mod.run_qualification(plan, http_client=Client(), run_subprocess=stop)
    assert result["overall_verdict"] == "FAIL"
    assert seen == [plan.g9_arms[0].arm_id, "stop"]
    evidence = Path(plan.output_dir) / f"mini-g9-evidence-{plan.g9_arms[0].arm_id}-ready.json"
    assert evidence.exists() and evidence.name in (Path(plan.output_dir) / "SHA256SUMS").read_text()


def mini_g9_typed_after(fixture, arm, requests=1):
    """Mock-only first_request publication, not a measured G9 row."""
    from copy import deepcopy

    stats = mini_g9_typed_ready(fixture, arm)
    stats.update(requests=requests, generated_tokens=requests)
    stats["memory_reconciliation"]["first_request"] = deepcopy(stats["memory_reconciliation"]["ready"])
    stats["memory_reconciliation"]["first_request"]["stage"] = "first_request"
    return stats


def test_mini_g9_publication_poll_waits_for_initial_and_first_request(tmp_path):
    from copy import deepcopy

    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    arm = plan.g9_arms[1]
    ready = mini_g9_typed_ready(fixture, arm)
    after = mini_g9_typed_after(fixture, arm)
    race = deepcopy(after)
    race["memory_reconciliation"]["first_request"] = None
    busy = deepcopy(after)
    busy["active"] = 1
    for snapshots, post in (
        ([None, {"memory_reconciliation": ready["memory_reconciliation"]}, ready], False),
        ([ready, race, busy, after], True),
    ):
        time_s = [0.]
        recorded = []
        pending = iter(snapshots)
        result = mod.wait_mini_g9_snapshot(
            lambda timeout: next(pending), recorded.append, after_request=post,
            timeout_s=1., poll_s=.1, clock=lambda: time_s[0],
            sleep=lambda dt: time_s.__setitem__(0, time_s[0]+dt))
        assert recorded == snapshots and result == snapshots[-1]


@pytest.mark.parametrize("after_request", [False, True])
def test_mini_g9_poll_timeout_and_malformed_retain_last_raw(tmp_path, after_request):
    from copy import deepcopy

    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    arm = plan.g9_arms[0]
    waiting = mini_g9_typed_after(fixture, arm) if after_request else {}
    if after_request:
        waiting["memory_reconciliation"]["first_request"] = None
    time_s = [0.]
    recorded = []
    with pytest.raises(mod.UnsettledStatsError, match="publication not settled"):
        mod.wait_mini_g9_snapshot(
            lambda timeout: waiting, recorded.append, after_request=after_request,
            timeout_s=.3, poll_s=.1, clock=lambda: time_s[0],
            sleep=lambda dt: time_s.__setitem__(0, time_s[0]+dt))
    assert recorded and recorded[-1] == waiting and time_s[0] < .3
    malformed = deepcopy(mini_g9_typed_ready(fixture, arm))
    malformed["active"] = True
    recorded.clear()
    with pytest.raises(mod.UnsettledStatsError, match="malformed scheduler"):
        mod.wait_mini_g9_snapshot(lambda timeout: malformed, recorded.append,
                                   after_request=after_request)
    assert recorded == [malformed]


def test_mini_g9_named_memory_and_first_request_invariants(tmp_path):
    from copy import deepcopy

    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    arm = plan.g9_arms[1]
    role = mod.read_mini_g9_role(plan)
    ready = mini_g9_typed_ready(fixture, arm)
    fitted = mod.parse_mini_g9_plan(mini_g9_typed_plan(fixture, arm), plan.topology, arm)
    assert mod.parse_mini_g9_ready(ready, role, arm, fitted)["concurrency"] == 4
    empty_host = deepcopy(ready)
    empty_host["host_cache"] = {}
    with pytest.raises(ValueError, match="host tier"):
        mod.parse_mini_g9_ready(empty_host, role, arm, fitted)

    row = ready["memory_reconciliation"]["ready"]["devices"][0]
    mod._validate_mini_g9_memory_row(row)
    def add_rht(r):
        r["allocations"].append({"owner": mod.RHT128_SIGN_TABLES_OWNER, "bytes": 1})
    def missing_seal(r):
        r["allocations"] = [a for a in r["allocations"] if a["owner"] != mod.KV_BMS_SEAL_LIST_OWNER]
    def duplicate_launch(r):
        r["allocations"].append(next(a for a in r["allocations"] if a["owner"] == mod.KV_BMS_LAUNCH_ROWS_OWNER))
    def drift(r):
        for key in ("raw_used_bytes", "measured_bytes", "delta_vs_admitted", "delta_vs_measured"):
            r[key] += 64 << 20
    for change, reason in (
        (lambda r: r["owners"].update(other_bytes=1), "reconciliation unavailable"),
        (add_rht, "RHT128"),
        (missing_seal, "BMS owner"),
        (duplicate_launch, "BMS owner"),
        (lambda r: r["owners"]["reserve"].append(r["owners"]["reserve"][0]), "duplicate named reserve"),
        (lambda r: r.update(graph_reserve_bytes=1), "arithmetic"),
        (lambda r: r.update(graph_arena_bytes=1), "arithmetic"),
        (lambda r: r.update(graph_reserve_slack=1), "arithmetic"),
        (lambda r: r.update(raw_used_bytes=r["raw_used_bytes"]+1), "arithmetic"),
        (drift, "arithmetic"),
    ):
        bad = deepcopy(row)
        change(bad)
        with pytest.raises(ValueError, match=reason):
            mod._validate_mini_g9_memory_row(bad)

    after = mini_g9_typed_after(fixture, arm)
    mod._validate_mini_g9_after(after, ready)
    bad = deepcopy(after)
    bad["memory_reconciliation"]["schema_version"] = True
    with pytest.raises(ValueError, match="missing measured"):
        mod._validate_mini_g9_after(bad, ready)
    bad = deepcopy(after)
    bad["memory_reconciliation"]["first_request"]["devices"][0]["provenance"]["source_commit"] = "0"*40
    with pytest.raises(ValueError, match="first_request provenance"):
        mod._validate_mini_g9_after(bad, ready)
    bad = deepcopy(after)
    drift(bad["memory_reconciliation"]["first_request"]["devices"][0])
    with pytest.raises(ValueError, match="arithmetic"):
        mod._validate_mini_g9_after(bad, ready)


@pytest.mark.parametrize("failure", [None, "model", "memory", "ready-owners", "device-miss",
    "host-mark-only", "host-counter-absent", "count-mismatch", "no-eviction", "cold-mismatch", "pinned-growth",
    "partial-host-hit", "restore-miss", "device-mismatch", "filler-hit", "short-restore", "extra-mark",
    "missing-state", "host-state", "control-state", "mark-position"])
@pytest.mark.parametrize("fmt", ["i4m", "i8:i4m"])
def test_mini_g9_mock_only_two_arm_wiring_and_sealing(tmp_path, monkeypatch, failure, fmt):
    """Pure mocked client/launch; no socket/server, model, or reference data."""
    from copy import deepcopy

    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod, fmt)
    # Mock publications advance on each fetch, independently of wall time.
    for name in ("wait_mini_g9_snapshot", "wait_mini_g9_pinned_inventory"):
        import functools
        monkeypatch.setattr(mod, name, functools.partial(getattr(mod, name), sleep=lambda _: None))
    fixture["ready"]["memory_reconciliation"]["ready"]["devices"][0]["provenance"]["gqa_kv_cache"] = fmt
    state = {"arm": None, "requests": 0, "poll": 0, "after_poll": 0,
             "fillers": 0, "restored": False}
    seen = []
    monkeypatch.setattr(mod, "_read_launch_report_text", lambda arm, **kw: mini_g9_typed_plan(fixture, arm))
    monkeypatch.setattr(mod, "_verify_mini_container", lambda *args: {"mock-only": True})
    monkeypatch.setattr(mod, "query_gpu_inventory", lambda **kw: [])
    def launch(arm, tracker, client, **kw):
        assert arm.launch_env["CUTEAFD_PRIVATE_MINI_G9"] == "1"
        state.update(arm=arm, requests=0, poll=0, after_poll=0, fillers=0, restored=False)
        seen.append(("launch", arm.arm_id))
        tracker.register_stop("mock-stop", arm.stop_command)
        return 0.0
    monkeypatch.setattr(mod, "_launch_arm", launch)

    class Client:
        def preflight_mini_g9_console_secret(self):
            pass  # injected protocol client, no local credential access
        def snapshot(self):
            arm, n = state["arm"], state["requests"]
            stats = mini_g9_typed_after(fixture, arm, n) if n else mini_g9_typed_ready(fixture, arm)
            pc = stats["prefix_cache"]
            if n:
                pc.update(pages_free=127, pages_retained=1, entries_prompt=1, marks_in_use=1, captures_prompt=1)
            if arm.role == "chunk1_ref" and n == 2:
                pc.update(hits=1, hit_tokens=65, device_hits=1)
            if arm.role == "candidate":
                hc = stats["host_cache"]
                if state["fillers"] >= 2 and failure != "no-eviction":
                    hc.update(device_evictions=1, stores_completed=1, store_bytes=128)
                    pc.update(captures_prompt=2)
                if n >= 2 and failure != "device-miss":
                    pc.update(hits=1, hit_tokens=65, host_hits=1, mark_promotions=2 if failure == "extra-mark" else 1)
                    hc.update(restores=1, host_hits=1, restore_bytes=64)
                if state["restored"]:
                    hc.update(restores=2, host_hits=2, restore_bytes=128 if failure == "short-restore" else 192)
                    pc.update(hits=2, hit_tokens=97 if failure == "partial-host-hit" else 130, host_hits=2,
                              promotions=0 if failure == "host-mark-only" else 1,
                              mark_promotions=2 if failure == "host-mark-only" else 1)
                    if failure == "host-counter-absent":
                        hc.pop("restore_failures")
                pc["host"] = deepcopy(hc)
            return stats
        def get_stats(self, timeout=30.0):
            stats = self.snapshot()
            if state["requests"] == 0:
                state["poll"] += 1
                if state["poll"] == 1:
                    return None
                if state["poll"] == 2:
                    return {"memory_reconciliation": stats["memory_reconciliation"]}
            elif state["requests"] == 1 and state["after_poll"] == 0:
                state["after_poll"] += 1
                stats["memory_reconciliation"]["first_request"] = None
            return stats
        def get_settled_stats(self):
            return self.snapshot()
        def get_model_id(self):
            return "wrong" if failure == "model" else plan.topology.model_id
        def get_memory_snapshot(self):
            stats = self.snapshot()
            if failure == "memory":
                stats["memory_reconciliation"]["ready"]["devices"][0]["owners"]["other_bytes"] = 1
            return stats
        def get_mini_g9_pinned_inventory(self, timeout=10.0):
            import time
            return {"inventory": {"stage": "coordinator", "sampled_unix_s": time.time(),
                "pinned": {"tracked": 128 + int(failure == "pinned-growth" and state["requests"] > 0)}}}
        def count_greedy_prompt_tokens(self, *, model, messages, max_tokens):
            assert model == plan.topology.model_id
            filler = messages[0]["content"].startswith("[g9-bms-filler-")
            count = (4000, 4000, 2240)[state["fillers"]] if filler and failure == "no-eviction" else 256
            seen.append(("count", state["arm"].arm_id, filler, count))
            return {"input_tokens": count, "exact_token_count": True}
        def chat_completion_greedy(self, *, model, messages, max_tokens, raw_cache_usage):
            assert raw_cache_usage and state["poll"] >= 3 and model == plan.topology.model_id
            if state["requests"] > 0:
                assert state["after_poll"] == 1  # waited through first_request null
            state["requests"] += 1
            txt = messages[0]["content"]
            filler = txt.startswith("[g9-bms-filler-")
            count = (4000, 4000, 2240)[state["fillers"]] if filler and failure == "no-eviction" else 256
            if filler:
                state["fillers"] += 1
                if failure == "count-mismatch":
                    count += 1
            elif state["fillers"]:
                state["restored"] = True
            seen.append(("prompt", state["arm"].arm_id, filler))
            hit = 65 if not filler and state["requests"] > 1 and (state["arm"].role == "chunk1_ref" or failure != "device-miss") else 0
            if state["restored"]:
                hit = 32 if failure == "partial-host-hit" else 0 if failure == "restore-miss" else hit
            if filler and failure == "filler-hit":
                hit = 64
            usage = {"prompt_tokens": count, "completion_tokens": 1, "prompt_cache_hit_tokens": hit}
            different = (failure == "cold-mismatch" and state["arm"].role == "candidate"
                         or failure == "device-mismatch" and state["arm"].role == "candidate"
                         and state["requests"] == 2)
            content = "mock-only different" if different else "mock-only constant"
            return {"content": content, "reasoning_content": "", "finish_reason":"stop", **usage,
                    "raw_usage": usage}
    if failure == "ready-owners":
        audit = mod.audit_bms_memory_ledger
        def rejected(*args, **kwargs):
            r = audit(*args, **kwargs)
            return {**r, "ok": False}
        monkeypatch.setattr(mod, "audit_bms_memory_ledger", rejected)
    def stop(cmd, **kw):
        if cmd[:2] == ["docker", "logs"]:
            control = state["arm"].role == "chunk1_ref"
            h = ("b" if control and failure == "control-state" else "a") * 64
            pos = 63 if not control and failure == "mark-position" else 65
            lines = [f"MINI_G9_STATE capture {fmt} 65 {h} {h} {h} {h}",
                     f"MINI_G9_STATE restore {fmt} {pos} {h} {h} {h} {h}"]
            if not control and failure != "missing-state":
                staging = "c" * 64 if failure == "host-state" else h
                lines.append(f"MINI_G9_STATE restore {fmt} 65 {h} {staging} {h} {h}")
            return subprocess.CompletedProcess(cmd, 0, "", "\n".join(lines))
        seen.append(("stop", state["arm"].arm_id))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    result = mod.run_qualification(plan, http_client=Client(), run_subprocess=stop)
    out = Path(plan.output_dir)
    sums = (out/"SHA256SUMS").read_text()
    if failure:
        assert result["overall_verdict"] == "FAIL"
        prompts = [x for x in seen if x[0] == "prompt" and x[1] == plan.g9_arms[1].arm_id]
        if failure in {"model", "memory", "ready-owners"}:
            assert not prompts
            assert len([x for x in seen if x[0]=="stop"]) == 1
        elif failure in {"short-restore", "extra-mark"}:
            expected = "did not exceed" if failure == "short-restore" else "inconsistent mark"
            assert expected in result["stages"]["g9-prefix-host"]["error"]["message"]
        elif failure in {"missing-state", "host-state", "control-state", "mark-position"}:
            expected = {"missing-state": "requires all state restores", "host-state": "host state differs",
                        "control-state": "host seed state differs", "mark-position": "mark state differs"}
            assert expected[failure] in result["stages"]["g9-prefix-host"]["error"]["message"]
            assert f"mini-g9-evidence-{plan.g9_arms[1].arm_id}-state.json" in sums
        elif failure == "device-miss":
            assert len(prompts) == 2 and not any(x[2] for x in prompts)
        elif failure == "count-mismatch":
            assert len(prompts) == 3 and sum(x[2] for x in prompts) == 1
        elif failure == "no-eviction":
            assert len(prompts) == 5 and sum(x[2] for x in prompts) == 3
            assert sum(x[3] for x in seen if x[0] == "count" and x[2]) == 10240
            assert not state["restored"]
        elif failure == "cold-mismatch":
            assert len(prompts) == 1 and not state["restored"]
        elif failure in {"host-mark-only", "host-counter-absent"}:
            assert len(prompts) == 5 and state["restored"]
        elif failure == "pinned-growth":
            assert any(x[0] == "prompt" for x in seen)
        elif failure in {"partial-host-hit", "restore-miss"}:
            assert len(prompts) == 5 and state["restored"]
            expected_error = ("full mark-repeat hit" if failure == "partial-host-hit" else "unexpected zero/positive")
            assert expected_error in result["stages"]["g9-prefix-host"]["error"]["message"]
            # Both independent raw hit witnesses survive the failed equality gate.
            c = plan.g9_arms[1].arm_id
            device = json.loads((out / f"mini-g9-evidence-{c}-device-repeat-reply.json").read_text())
            restore = json.loads((out / f"mini-g9-evidence-{c}-restore-reply.json").read_text())
            assert device["raw_usage"]["prompt_cache_hit_tokens"] == 65
            assert restore["raw_usage"]["prompt_cache_hit_tokens"] == (32 if failure == "partial-host-hit" else 0)
            if failure == "partial-host-hit":
                after = json.loads((out / f"mini-g9-evidence-{c}-after.json").read_text())
                post_evict = json.loads((out / f"mini-g9-evidence-{c}-post-evict.json").read_text())
                assert after["prefix_cache"]["hit_tokens"] - post_evict["prefix_cache"]["hit_tokens"] == 32
                assert after["host_cache"]["restores"] - post_evict["host_cache"]["restores"] == 1
        elif failure == "device-mismatch":
            assert len(prompts) == 2 and not any(x[2] for x in prompts)
            assert "immediate host-mark repeat differs" in result["stages"]["g9-prefix-host"]["error"]["message"]
        elif failure == "filler-hit":
            assert len(prompts) == 3 and sum(x[2] for x in prompts) == 1
            assert "unexpected zero/positive" in result["stages"]["g9-prefix-host"]["error"]["message"]
        assert f"mini-g9-evidence-{plan.g9_arms[0].arm_id}-ready.json" in sums
        return
    assert result["overall_verdict"] == "PASS"
    stage = result["stages"]["g9-prefix-host"]
    assert stage["verdict"] == "PASS" and stage["teardown_ok"]
    a, b = plan.g9_arms
    assert [x for x in seen if x[0]=="launch"] == [("launch", a.arm_id), ("launch", b.arm_id)]
    assert len([x for x in seen if x[0]=="stop"]) == 2
    assert len([x for x in seen if x[0]=="prompt"]) == 7  # cold+device+seed+mark+2 fillers+restore
    assert f"mini-g9-evidence-{a.arm_id}-device-only-reply.json" in sums
    host = stage["arms"][b.arm_id]
    assert stage["arms"][a.arm_id]["device_delta"]["prefix.device_hits"] == 1
    assert "after full host restore (128 bytes)" in (out / "REPORT.md").read_text()
    assert host["mark_delta"]["host.restore_bytes"] == 64
    assert host["full_delta"]["host.restore_bytes"] == 128
    assert host["eviction"]["admitted_pool_tokens"] == 8192
    assert host["eviction"]["target_tokens"] == 10240
    assert host["eviction"]["fillers"] == 2 and host["host_tier"]["exercised"]
    assert host["host_cache"]["post_evict_restores"] == 1
    for arm, kinds in ((a, ("plan","ready","container","ready-owners","after")),
                       (b, ("plan","ready","container","ready-owners","after-seed","post-evict","after"))):
        for kind in (*kinds, "state"):
            name = f"mini-g9-evidence-{arm.arm_id}-{kind}.json"
            assert (out/name).is_file() and name in sums


@pytest.mark.parametrize("phase", ["ready", "after"])
def test_mini_g9_mock_timeout_seals_last_publication_before_cleanup(tmp_path, monkeypatch, phase):
    """A publication timeout is a sealed red; no actual serving or reference."""
    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    state = {"requests": 0, "stops": 0}
    arm = plan.g9_arms[0]
    monkeypatch.setattr(mod, "_read_launch_report_text", lambda a, **kw: mini_g9_typed_plan(fixture, a))
    monkeypatch.setattr(mod, "_verify_mini_container", lambda *args: {"mock-only": True})
    monkeypatch.setattr(mod, "query_gpu_inventory", lambda **kw: [])
    def launch(a, tracker, client, **kw):
        assert a == mod.replace(arm, launch_env={**arm.launch_env, "CUTEAFD_PRIVATE_MINI_G9": "1"})
        tracker.register_stop("mock-stop", a.stop_command)
        return 0.0
    monkeypatch.setattr(mod, "_launch_arm", launch)
    real_wait = mod.wait_mini_g9_snapshot
    def bounded(fetch, record, *, after_request, expected_requests=None):
        now = [0.]
        return real_wait(fetch, record, after_request=after_request, expected_requests=expected_requests,
                         timeout_s=.2, poll_s=.05,
                         clock=lambda: now[0], sleep=lambda dt: now.__setitem__(0, now[0]+dt))
    monkeypatch.setattr(mod, "wait_mini_g9_snapshot", bounded)

    class Client:
        def preflight_mini_g9_console_secret(self):
            pass  # injected protocol client, no local credential access
        def get_stats(self, timeout=30.0):
            if phase == "ready":
                return None
            if state["requests"]:
                r = mini_g9_typed_after(fixture, arm)
                r["memory_reconciliation"]["first_request"] = None
                return r
            return mini_g9_typed_ready(fixture, arm)
        def get_model_id(self):
            return plan.topology.model_id
        def get_memory_snapshot(self):
            return mini_g9_typed_ready(fixture, arm)
        def get_mini_g9_pinned_inventory(self, timeout=10.0):
            import time
            return {"inventory": {"stage": "coordinator", "sampled_unix_s": time.time(),
                                  "pinned": {"tracked": 128}}}
        def count_greedy_prompt_tokens(self, **kw):
            return {"input_tokens": 256, "exact_token_count": True}
        def chat_completion_greedy(self, **kw):
            assert phase == "after" and state["requests"] == 0
            state["requests"] += 1
            usage = {"prompt_tokens": 256, "completion_tokens": 1, "prompt_cache_hit_tokens": 0}
            return {"content": "mock-only", "reasoning_content": "", "finish_reason": "stop",
                    **usage, "raw_usage": usage}
    def stop(cmd, **kw):
        state["stops"] += 1
        return subprocess.CompletedProcess(cmd, 0, "", "")
    r = mod.run_qualification(plan, http_client=Client(), run_subprocess=stop)
    assert r["overall_verdict"] == "FAIL" and state["stops"] == 1
    assert state["requests"] == (1 if phase == "after" else 0)
    out = Path(plan.output_dir)
    file = f"mini-g9-evidence-{arm.arm_id}-{phase}.json"
    raw = json.loads((out/file).read_text())
    assert file in (out/"SHA256SUMS").read_text()
    if phase == "ready":
        assert raw["stats"] is None
    else:
        assert raw["requests"] == 1 and raw["memory_reconciliation"]["first_request"] is None


def test_mini_g9_count_and_completion_use_identical_chat_body(monkeypatch):
    """Protocol unit test with an injected transport; no model or tokenizer fixture."""
    mod = load_module(launch_report=None)
    seen = []

    class Response:
        headers = {"Content-Type": "application/json"}
        def __init__(self, value):
            self.value = value
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return None
        def read(self):
            return json.dumps(self.value).encode()

    def urlopen(req, **kwargs):
        seen.append((req.full_url, req.data, req.headers))
        if req.full_url.endswith("/v1/bench/count_tokens"):
            return Response({"input_tokens": 321, "exact_token_count": True})
        return Response({"choices": [{"message": {"content": "mock-only"},
            "finish_reason": "stop"}], "usage": {
                "prompt_tokens": 321, "completion_tokens": 1, "prompt_cache_hit_tokens": 0}})

    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    client = mod.ServeHttpClient("http://unused.invalid", api_key="mock-token")
    args = {"model": "mock-only", "messages": [{"role": "user", "content": "test"}], "max_tokens": 24}
    raw = client.count_greedy_prompt_tokens(**args)
    reply = client.chat_completion_greedy(**args, raw_cache_usage=True)
    assert mod._mini_g9_exact_count(raw) == 321
    assert mod._mini_g9_reply(reply, expected_prompt=321, hit=False) == 0
    assert seen[0][1:] == seen[1][1:]


@pytest.mark.parametrize("bad", [None, {}, {"input_tokens": True, "exact_token_count": True},
    {"input_tokens": 123, "exact_token_count": False}, {"input_tokens": "123", "exact_token_count": True},
    {"input_tokens": 0, "exact_token_count": True}])
def test_mini_g9_exact_count_rejects_untyped_or_estimated(bad):
    mod = load_module(launch_report=None)
    with pytest.raises(ValueError, match="exact serving-tokenizer"):
        mod._mini_g9_exact_count(bad)


def test_mini_g9_filler_preflight_recounts_and_stops_without_admission(tmp_path):
    mod = load_module(launch_report=None)
    plan, _ = mini_g9_contract(tmp_path, mod)
    arm = plan.g9_arms[1]
    calls = []

    class Client:
        def count_greedy_prompt_tokens(self, **kw):
            calls.append(kw)
            return {"input_tokens": len(kw["messages"][0]["content"]) // 4,
                    "exact_token_count": True}

    filler, count = mod._mini_g9_filler_preflight(plan, arm, Client(), plan.topology.model_id,
                                                 "mock-seed", 0, 700)
    assert 0 < count <= 700
    assert len(calls) == 3  # 8192,4096,2048 characters re-counted, not estimated
    assert calls[-1]["messages"] == filler["messages"]
    calls.clear()
    with pytest.raises(RuntimeError, match="no exact-count filler fits"):
        mod._mini_g9_filler_preflight(plan, arm, Client(), plan.topology.model_id, "mock-seed", 1, 1)
    assert len(calls) == 6  # 8192 down to 256; never issues a completion


@pytest.mark.parametrize("raw_hit", [None, True, "64", -1, 257])
def test_mini_g9_reply_rejects_bad_raw_hit_even_if_normalized(raw_hit):
    mod = load_module(launch_report=None)
    reply = {"content": "mock-only", "reasoning_content": "", "finish_reason": "length",
             "prompt_tokens": 256, "completion_tokens": 1, "prompt_cache_hit_tokens": 64,
             "raw_usage": {"prompt_tokens": 256, "completion_tokens": 1}}
    if raw_hit is not None:
        reply["raw_usage"]["prompt_cache_hit_tokens"] = raw_hit
    with pytest.raises(ValueError, match="Mini G9"):
        mod._mini_g9_reply(reply, expected_prompt=256, hit=True)


def test_mini_g9_pinned_inventory_requires_two_fresh_distinct_publications():
    mod = load_module(launch_report=None)
    now = [0.0]
    records = []

    def sample(t, tracked=128):
        return {"inventory": {"stage": "coordinator", "sampled_unix_s": t, "pinned": {"tracked": tracked}}}

    replies = iter([sample(99), sample(100), sample(100), sample(101)])
    value = mod.wait_mini_g9_pinned_inventory(lambda timeout: next(replies), records.append,
        not_before=100, timeout_s=5, clock=lambda: now[0], wall=lambda: 102,
        sleep=lambda dt: now.__setitem__(0, now[0] + dt))
    assert value == 128 and len(records) == 4
    now[0] = 0
    with pytest.raises(mod.UnsettledStatsError, match="did not refresh"):
        mod.wait_mini_g9_pinned_inventory(lambda timeout: sample(100), records.append,
            not_before=100, timeout_s=1, clock=lambda: now[0], wall=lambda: 102,
            sleep=lambda dt: now.__setitem__(0, now[0] + dt))
    now[0] = 0
    with pytest.raises(ValueError, match="invalid typed pinned"):
        mod.wait_mini_g9_pinned_inventory(lambda timeout: sample(101, True), records.append,
            not_before=100, timeout_s=1, clock=lambda: now[0], wall=lambda: 102,
            sleep=lambda dt: now.__setitem__(0, now[0] + dt))


@pytest.mark.parametrize("failure", ["negative-delta", "request-jump"])
def test_mini_g9_transition_rejects_reset_or_concurrent_request(tmp_path, failure):
    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    arm = plan.g9_arms[0]
    before = mini_g9_typed_after(fixture, arm, 1)
    after = mini_g9_typed_after(fixture, arm, 3 if failure == "request-jump" else 2)
    if failure == "negative-delta":
        before["prefix_cache"].update(hits=1, hit_tokens=64, device_hits=1)
    with pytest.raises(ValueError, match="stale/reset counters or unexpected request transition"):
        mod._mini_g9_transition(before, after, host=False, hit_tokens=0, source="cold")


def test_mini_g9_snapshot_rejects_request_overshoot(tmp_path):
    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    raw = mini_g9_typed_after(fixture, plan.g9_arms[0], 2)
    records = []
    with pytest.raises(mod.UnsettledStatsError, match="unexpected concurrent retired requests"):
        mod.wait_mini_g9_snapshot(lambda timeout: raw, records.append,
                                  after_request=True, expected_requests=1)
    assert records == [raw]


@pytest.mark.parametrize("traffic", ["generated", "prefix", "host"])
def test_mini_g9_quiet_recheck_rejects_intervening_traffic(tmp_path, monkeypatch, traffic):
    from copy import deepcopy
    mod = load_module(launch_report=None)
    plan, fixture = mini_g9_contract(tmp_path, mod)
    arm = plan.g9_arms[1]
    before = mini_g9_typed_after(fixture, arm)
    after = deepcopy(before)
    if traffic == "generated":
        after["generated_tokens"] += 1
    elif traffic == "prefix":
        after["prefix_cache"].update(hits=1, hit_tokens=64, device_hits=1)
    else:
        after["host_cache"].update(host_hits=1, restores=1, restore_bytes=128)
        after["prefix_cache"]["host"] = deepcopy(after["host_cache"])

    def publish(*args, **kwargs):
        assert kwargs == {"after_request": True, "expected_requests": 1}
        return after
    monkeypatch.setattr(mod, "_wait_mini_g9_evidence", publish)
    with pytest.raises(ValueError, match="unexpected traffic/reset"):
        mod._mini_g9_quiet_recheck(plan, arm, object(), mod.read_mini_g9_role(plan), before, host=True)


@pytest.mark.parametrize("kind", ["missing-option", "missing-file", "blank", "invalid-utf8"])
def test_mini_g9_secret_preflight_stops_before_plan_or_launch(tmp_path, monkeypatch, kind):
    """Real client auth preflight, mock local credentials only; never a socket or real secret."""
    mod = load_module(launch_report=None)
    plan, _ = mini_g9_contract(tmp_path, mod)
    secret = tmp_path / "mock-console-secret"
    if kind == "blank":
        secret.write_text(" \n")
    elif kind == "invalid-utf8":
        secret.write_bytes(b"\xff")
    client = mod.ServeHttpClient("http://unused.invalid",
        console_secret_file=None if kind == "missing-option" else str(secret))
    monkeypatch.setattr(mod, "query_gpu_inventory", lambda **kw: [])
    monkeypatch.setattr(mod, "_read_launch_report_text", lambda *a, **kw: pytest.fail("plan before console preflight"))
    monkeypatch.setattr(mod, "_launch_arm", lambda *a, **kw: pytest.fail("launch before console preflight"))
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected network access"))
    result = mod.run_qualification(plan, http_client=client)
    stage = result["stages"]["g9-prefix-host"]
    assert result["overall_verdict"] == "FAIL"
    assert stage["error"]["message"] == "Mini G9 requires a readable nonempty configured console secret"
    assert str(secret) not in stage["error"]["traceback_tail"]


def test_mini_g9_console_redirect_cookie(tmp_path, monkeypatch):
    import io
    import urllib.response

    mod = load_module(launch_report=None)
    secret = tmp_path / "mock-console-secret"
    secret.write_text("unit-test-only")
    client = mod.ServeHttpClient("http://localhost", console_secret_file=str(secret))
    paths = []

    def respond(handler, req):
        path = req.selector.split("?")[0]
        paths.append(path)
        headers = mod.http.client.HTTPMessage()
        status, body = 200, b""
        if path == "/console/unlock":
            status = 303
            headers["Location"] = "/"
            headers["Set-Cookie"] = "cuteafd_console=test; HttpOnly; SameSite=Lax; Path=/"
        elif path == "/console/memory":
            assert req.get_header("Cookie") == "cuteafd_console=test"
            body = b'{"inventory":{"pinned":{"tracked":42}}}'
        response = urllib.response.addinfourl(io.BytesIO(body), headers, req.full_url, status)
        response.msg = "mock"
        return response

    monkeypatch.setattr(mod.urllib.request.HTTPHandler, "http_open", respond)
    monkeypatch.setattr(mod.urllib.request, "_opener", mod.urllib.request.build_opener())
    assert client.get_mini_g9_pinned_inventory()["inventory"]["pinned"]["tracked"] == 42
    assert paths == ["/console/unlock", "/", "/console/memory"]


def test_mini_g9_console_preflight_is_local_and_pinned_read_requires_auth(tmp_path, monkeypatch):
    mod = load_module(launch_report=None)
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected network access"))
    client = mod.ServeHttpClient("http://unused.invalid")
    with pytest.raises(RuntimeError, match="requires configured console authentication"):
        client.get_mini_g9_pinned_inventory()
    secret = tmp_path / "mock-console-secret"
    secret.write_text("unit-test-only-not-a-real-secret")
    client = mod.ServeHttpClient("http://unused.invalid", console_secret_file=str(secret))
    assert client.preflight_mini_g9_console_secret() is None
    assert client._console_cookie is None


# ---------------------------------------------------------------------------
# GLM-5.4 BMS (i4m / i4m:i8) qualification contract & stand-in rehearsal (#1273)
# ---------------------------------------------------------------------------


GLM54_STANDIN = "test/GLM-5.4-FITQ2-standin"


def _write_glm54_config(
    tmp_path: Path,
    *,
    name: str = "glm54-bms.config",
    model_id: str = GLM54_STANDIN,
    port: int = 8000,
    rtx_gpus: str = "1",
    coordinator_gpus: str | None = "0",
    spark_count: int = 2,
    spark_host_count: int | None = None,
    api_key_file: Path | None = None,
    instance: str = "glm54-bms-qual",
    extra_lines: list[str] | None = None,
) -> Path:
    if api_key_file is None:
        api_key_file = tmp_path / "glm54-api.key"
        api_key_file.write_text("glm54-test-key\n", encoding="utf-8")
    host_total = spark_count if spark_host_count is None else spark_host_count
    lines = [
        f"MODEL_ID={model_id}",
        "MODEL_REVISION=0123456789abcdef0123456789abcdef01234567",
        "FAMILY=glm54",
        "SPECULATOR=auto",
        "VISION=auto",
        "AUDIO=off",
        "POOL_TOKENS=auto",
        "HOST_CACHE_BYTES=auto",
        "EXPERT_BACKEND=spark",
        f"RTX_GPUS={rtx_gpus}",
        f"SPARK_COUNT={spark_count}",
        f"ADDR=127.0.0.1:{port}",
        "EXPERT_PORT=19441",
        f"INSTANCE={instance}",
        f"API_KEY_FILE={api_key_file}",
    ]
    if coordinator_gpus is not None:
        lines.append(f"COORDINATOR_GPUS={coordinator_gpus}")
    for i in range(host_total):
        lines.append(f"SPARK_{i}_HOST=spark-{i}")
        lines.append(f"SPARK_{i}_LANE_A=192.0.2.{i + 1}")
    if extra_lines:
        lines.extend(extra_lines)
    cfg = tmp_path / name
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def _extract_sets(cmd: list[str]) -> list[str]:
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--set" and i + 1 < len(cmd)]


@pytest.mark.parametrize(
    "spark_count,model_id",
    [
        (2, GLM54_STANDIN),
        (4, "wrldsuksgo2mars/GLM-5.4-FITQ2-K4"),
    ],
)
def test_glm54_cli_dry_run_and_launch_wiring(
    tmp_path: Path, monkeypatch, capsys, spark_count: int, model_id: str
):
    """GLM-5.4 CLI dry-run emits exact MLA_KV_CACHE, DECODE_GRAPHS=off, PREFILL_WAVES=1,
    dflash2 G8 speculator, locks, and refusal checks for both 2-Spark and 4-Spark 1-RTX layouts."""
    mod = load_module(launch_report=None)
    monkeypatch.setattr(mod, "git_provenance", lambda _root=ROOT: ("0" * 40, False))
    cfg = _write_glm54_config(tmp_path, model_id=model_id, spark_count=spark_count)
    out_dir = tmp_path / f"dry-{spark_count}"
    rc = mod.main(
        [
            "--family",
            "glm54",
            "--config",
            str(cfg),
            "--wip",
            "agy-glm54-bms",
            "--bms-format",
            "i4m,i4m:i8",
            "--host-role",
            "formal-sm120",
            "--stages",
            "all",
            "--nonce-seed",
            "glm54-dry-1273",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        repo_root=ROOT,
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["family"] == "glm54"
    assert plan["baseline_format"] == "fp8"
    assert plan["bms_formats"] == ["i4m", "i4m:i8"]
    assert plan["required_locks"] == ["sparks", "gpu0"]
    assert plan["lease_command"][:5] == ["peerswarm", "resource", "exec", "--locks", "sparks,gpu0"]
    assert plan["topology"]["spark_count"] == spark_count
    assert plan["family_spec"]["golden_family"] == "glm54"
    assert plan["family_spec"]["golden_kv_flag"] == "--mla-kv-cache"
    assert plan["family_spec"]["reuse_rule"] == "exact"

    # G8: decode + dflash2 spec arms for both i4m and i4m:i8, all enforcing DECODE_GRAPHS=off + PREFILL_WAVES=1.
    g8_arms = plan["g8_arms"]
    assert [(a["kv_format"], a["speculator"]) for a in g8_arms] == [
        ("i4m", "off"),
        ("i4m", "dflash2"),
        ("i4m:i8", "off"),
        ("i4m:i8", "dflash2"),
    ]
    for arm in g8_arms:
        sets = _extract_sets(arm["launch_command"])
        assert f"MLA_KV_CACHE={arm['kv_format']}" in sets
        assert "DECODE_GRAPHS=off" in sets
        assert "PREFILL_WAVES=1" in sets
        assert "DECODE_ROWS=64" in sets
        assert f"SPECULATOR={arm['speculator']}" in sets
        assert arm["launch_env"]["CUTEAFD_BENCH_NONCE_SEED"] == "glm54-dry-1273-g8-p0"

    # G8 fail-closed refusal suite covers rotated i4mr, draft i4m, DECODE_ROWS=128, and per-format
    # DECODE_GRAPHS=on + PREFILL_WAVES=2 checks for EVERY selected BMS format (i4m and i4m:i8).
    refusals = {c["case_id"]: c for c in plan["g8_refusal_checks"]}
    assert set(refusals) == {
        "refuse_rotated_i4mr",
        "refuse_draft_i4m",
        "refuse_decode_rows_gt_64",
        "refuse_decode_graphs_on_with_bms_i4m",
        "refuse_decode_graphs_on_with_bms_i4m_i8",
        "refuse_multi_wave_prefill_with_bms_i4m",
        "refuse_multi_wave_prefill_with_bms_i4m_i8",
    }
    assert "MLA_KV_CACHE=i4mr" in _extract_sets(refusals["refuse_rotated_i4mr"]["command"])
    assert "DRAFT_KV_CACHE=i4m" in _extract_sets(refusals["refuse_draft_i4m"]["command"])
    assert {"MLA_KV_CACHE=i4m", "DECODE_GRAPHS=off", "PREFILL_WAVES=1", "SPECULATOR=off", "DECODE_ROWS=128"} <= set(
        _extract_sets(refusals["refuse_decode_rows_gt_64"]["command"])
    )
    for fmt, safe_id in (("i4m", "i4m"), ("i4m:i8", "i4m_i8")):
        g_chk = refusals[f"refuse_decode_graphs_on_with_bms_{safe_id}"]
        assert {f"MLA_KV_CACHE={fmt}", "PREFILL_WAVES=1", "DECODE_GRAPHS=on"} <= set(_extract_sets(g_chk["command"]))
        assert any(f"with {fmt} KV: DECODE_GRAPHS=off" in pat for pat in g_chk["expected_error_patterns"])
        w_chk = refusals[f"refuse_multi_wave_prefill_with_bms_{safe_id}"]
        assert {f"MLA_KV_CACHE={fmt}", "DECODE_GRAPHS=off", "PREFILL_WAVES=2"} <= set(_extract_sets(w_chk["command"]))
        assert any(f"with {fmt} KV" in pat for pat in w_chk["expected_error_patterns"])

    # G9: chunk1-ref and hostcache arms both pin DECODE_GRAPHS=off and PREFILL_WAVES=1 (matching waves).
    assert len(plan["g9_arms"]) == 4
    for arm in plan["g9_arms"]:
        sets = _extract_sets(arm["launch_command"])
        assert f"MLA_KV_CACHE={arm['kv_format']}" in sets
        assert "DECODE_GRAPHS=off" in sets
        assert "PREFILL_WAVES=1" in sets

    # G10: baseline fp8 keeps its default prefill waves; BMS arms pin DECODE_GRAPHS=off and PREFILL_WAVES=1.
    g10_base = next(a for a in plan["g10_arms"] if a["role"] == "baseline")
    base_sets = _extract_sets(g10_base["launch_command"])
    assert "MLA_KV_CACHE=fp8" in base_sets
    assert not any(s.startswith("PREFILL_WAVES=") for s in base_sets)
    for arm in (a for a in plan["g10_arms"] if a["role"] != "baseline"):
        sets = _extract_sets(arm["launch_command"])
        assert f"MLA_KV_CACHE={arm['kv_format']}" in sets
        assert "DECODE_GRAPHS=off" in sets
        assert sets.count("PREFILL_WAVES=1") == 1

    # G11: baseline fp8 vs BMS i4m & i4m:i8.
    g11_base = next(a for a in plan["g11_arms"] if a["role"] == "baseline")
    assert "MLA_KV_CACHE=fp8" in _extract_sets(g11_base["launch_command"])
    assert not any(s.startswith("PREFILL_WAVES=") for s in _extract_sets(g11_base["launch_command"]))
    for arm in (a for a in plan["g11_arms"] if a["role"] == "candidate"):
        sets = _extract_sets(arm["launch_command"])
        assert f"MLA_KV_CACHE={arm['kv_format']}" in sets
        assert "DECODE_GRAPHS=off" in sets
        assert "PREFILL_WAVES=1" in sets

    # G10 --golden-reference exact must not emit duplicate PREFILL_WAVES=1 on BMS arms,
    # and --golden-command receives --mla-kv-cache + glm54.
    args_exact = mod.build_parser().parse_args(
        [
            "--family", "glm54", "--config", str(cfg), "--wip", "agy-glm54-bms",
            "--bms-format", "i4m", "--baseline-format", "i8",
            "--stages", "g10-fidelity-memory", "--golden-reference", "exact",
            "--nonce-seed", "glm54-exact", "--output-dir", str(tmp_path / f"exact-{spark_count}"),
        ]
    )
    plan_exact = mod.build_bms_qual_plan(args_exact, session_id="glm54-exact", env={}, repo_root=ROOT)
    assert plan_exact.baseline_format == "i8"
    n1_exact = next(a for a in plan_exact.g10_arms if a.role == "golden_n1_ref")
    assert _extract_sets(n1_exact.launch_command).count("PREFILL_WAVES=1") == 1

    args_gcmd = mod.build_parser().parse_args(
        [
            "--family", "glm54", "--config", str(cfg), "--wip", "agy-glm54-bms",
            "--bms-format", "i4m:i8", "--stages", "g10-fidelity-memory",
            "--golden-prompt-lens", "64,128",
            "--golden-command", "scripts/bench/golden-run.py --family {family} {kv_flag} {bms_format} --len {prompt_len}",
            "--nonce-seed", "glm54-gcmd", "--output-dir", str(tmp_path / f"gcmd-{spark_count}"),
        ]
    )
    plan_gcmd = mod.build_bms_qual_plan(args_gcmd, session_id="glm54-gcmd", env={}, repo_root=ROOT)
    assert plan_gcmd.g10_golden_checks[0].command == [
        "scripts/bench/golden-run.py", "--family", "glm54", "--mla-kv-cache", "i4m:i8", "--len", "64",
    ]


@pytest.mark.parametrize(
    "case_name,cfg_kwargs,extra_cli,match",
    [
        (
            "two_rtx_i4m",
            {"rtx_gpus": "2", "coordinator_gpus": "0,1", "spark_count": 4},
            ["--bms-format", "i4m"],
            r"require 1\.\.=1 RTX GPU",
        ),
        (
            "two_rtx_i4m_i8",
            {"rtx_gpus": "2", "coordinator_gpus": "0,1", "spark_count": 4},
            ["--bms-format", "i4m:i8"],
            r"require 1\.\.=1 RTX GPU",
        ),
        (
            "auto_rtx_ambiguous",
            {"rtx_gpus": "auto", "coordinator_gpus": None, "spark_count": 2},
            ["--bms-format", "i4m"],
            r"require 1\.\.=1 RTX GPU",
        ),
        (
            "rtx1_two_coordinator_gpus",
            {"rtx_gpus": "1", "coordinator_gpus": "0,1", "spark_count": 2},
            ["--bms-format", "i4m"],
            r"require 1\.\.=1 RTX GPU",
        ),
        (
            "decode_graphs_on",
            {"extra_lines": ["DECODE_GRAPHS=on"]},
            ["--bms-format", "i4m"],
            r"DECODE_GRAPHS='on' is unsupported.*DECODE_GRAPHS=off",
        ),
        (
            "decode_graphs_invalid",
            {"extra_lines": ["DECODE_GRAPHS=true"]},
            ["--bms-format", "i4m:i8"],
            r"DECODE_GRAPHS='true' is unsupported.*DECODE_GRAPHS=off",
        ),
        (
            "prefill_waves_2",
            {"extra_lines": ["PREFILL_WAVES=2"]},
            ["--bms-format", "i4m"],
            r"PREFILL_WAVES='2' is unsupported.*PREFILL_WAVES=1",
        ),
        (
            "prefill_waves_3",
            {"extra_lines": ["PREFILL_WAVES=3"]},
            ["--bms-format", "i4m:i8"],
            r"PREFILL_WAVES='3' is unsupported.*PREFILL_WAVES=1",
        ),
        (
            "prefill_waves_0",
            {"extra_lines": ["PREFILL_WAVES=0"]},
            ["--bms-format", "i4m"],
            r"PREFILL_WAVES='0' is unsupported.*PREFILL_WAVES=1",
        ),
        (
            "prefill_waves_non_numeric",
            {"extra_lines": ["PREFILL_WAVES=many"]},
            ["--bms-format", "i4m"],
            r"PREFILL_WAVES='many' is unsupported.*PREFILL_WAVES=1",
        ),
        (
            "zero_sparks",
            {"spark_count": 0},
            ["--bms-format", "i4m"],
            r"SPARK_COUNT='0' is unsupported for glm54",
        ),
        (
            "one_spark",
            {"spark_count": 1},
            ["--bms-format", "i4m"],
            r"SPARK_COUNT='1' is unsupported for glm54",
        ),
        (
            "three_sparks",
            {"spark_count": 3},
            ["--bms-format", "i4m"],
            r"SPARK_COUNT='3' is unsupported for glm54",
        ),
        (
            "five_sparks",
            {"spark_count": 5},
            ["--bms-format", "i4m"],
            r"SPARK_COUNT='5' is unsupported for glm54",
        ),
        (
            "spark_count_host_mismatch",
            {"spark_count": 4, "spark_host_count": 2},
            ["--bms-format", "i4m"],
            r"SPARK_COUNT=4 on glm54 does not match resolved Spark host count 2",
        ),
        (
            "hosts_override_three_sparks",
            {"spark_count": 4},
            ["--bms-format", "i4m", "--hosts", "spark-0,spark-1,spark-2"],
            r"glm54 requires \[2, 4\] Spark hosts \(resolved 3",
        ),
        (
            "unsupported_bms_gqa_format",
            {},
            ["--bms-format", "i8:i4m"],
            r"BMS format 'i8:i4m' is unsupported for glm54",
        ),
        (
            "unsupported_bms_rotated",
            {},
            ["--bms-format", "i4mr"],
            r"BMS format 'i4mr' is unsupported for glm54",
        ),
        (
            "unsupported_bms_fp8",
            {},
            ["--bms-format", "fp8"],
            r"BMS format 'fp8' is unsupported for glm54",
        ),
        (
            "unsupported_baseline_i4m",
            {},
            ["--baseline-format", "i4m"],
            r"baseline format 'i4m' is unsupported for glm54",
        ),
        (
            "unsupported_baseline_gqa_split",
            {},
            ["--baseline-format", "i8:i4"],
            r"baseline format 'i8:i4' is unsupported for glm54",
        ),
    ],
)
def test_glm54_refuses_unsupported_configs_and_formats(
    tmp_path: Path, capsys, case_name: str, cfg_kwargs: dict[str, Any], extra_cli: list[str], match: str
):
    """GLM-5.4 fails closed before launch on 2 RTX, DECODE_GRAPHS!=off, PREFILL_WAVES>1,
    unsupported Spark counts, and unsupported KV formats."""
    mod = load_module(launch_report=None)
    cfg = _write_glm54_config(tmp_path, name=f"{case_name}.config", **cfg_kwargs)
    argv = [
        "--family",
        "glm54",
        "--config",
        str(cfg),
        "--wip",
        "agy-glm54-refuse",
        "--stages",
        "g8-invariance",
        "--nonce-seed",
        f"refuse-{case_name}",
        "--output-dir",
        str(tmp_path / f"out-{case_name}"),
        *extra_cli,
    ]
    args = mod.build_parser().parse_args(argv)
    with pytest.raises(ValueError, match=match):
        mod.build_bms_qual_plan(args, session_id=f"sess-{case_name}", env={}, repo_root=ROOT)

    rc = mod.main([*argv, "--dry-run"], repo_root=ROOT)
    assert rc == 2
    assert re.search(match, capsys.readouterr().err)


def test_glm54_accepts_explicit_valid_bms_settings_and_hosts_override(tmp_path: Path, monkeypatch):
    """Explicit DECODE_GRAPHS=off, PREFILL_WAVES=1/auto, and valid 2-Spark --hosts override succeed."""
    mod = load_module(launch_report=None)
    monkeypatch.setattr(mod, "git_provenance", lambda _root=ROOT: ("0" * 40, False))
    for waves_line in ("PREFILL_WAVES=1", "PREFILL_WAVES=auto"):
        cfg = _write_glm54_config(
            tmp_path,
            name=f"valid-{waves_line}.config",
            spark_count=4,
            extra_lines=["DECODE_GRAPHS=off", waves_line],
        )
        args = mod.build_parser().parse_args(
            [
                "--family", "glm54", "--config", str(cfg), "--wip", "agy-glm54-ok",
                "--bms-format", "i4m:i8", "--hosts", "spark-0,spark-1",
                "--stages", "g8-invariance", "--nonce-seed", "ok-seed",
                "--output-dir", str(tmp_path / f"ok-{waves_line}"),
            ]
        )
        plan = mod.build_bms_qual_plan(args, session_id="ok-sess", env={}, repo_root=ROOT)
        assert plan.topology.spark_count == 2
        assert plan.bms_formats == ["i4m:i8"]


@pytest.mark.parametrize("primary_bms", ["i4m", "i4m:i8"])
def test_glm54_g8_refusal_pattern_matching(tmp_path: Path, primary_bms: str):
    """GLM-5.4 G8 refusal checks match exact Rust/launcher messages, reject rc=0 and parser errors,
    and do not leak GLM-5.4-specific DECODE_ROWS patterns to other MLA families."""
    mod = load_module(launch_report=None)
    spec = mod.resolve_family_spec("glm54")
    checks = {
        c.case_id: c
        for c in mod._build_g8_refusal_checks(
            repo_root=ROOT,
            config_path=str(tmp_path / "glm54.config"),
            wip_slot="agy-glm54",
            spec=spec,
            primary_bms=primary_bms,
            nonce_seed="glm54-ref-seed",
            live_fail_closed=False,
        )
    }

    safe_id = primary_bms.replace(":", "_")
    exact_messages = {
        "refuse_rotated_i4mr": [
            "MLA_KV_CACHE=i4mr is not a glm54 KV cache format",
        ],
        "refuse_draft_i4m": [
            "DRAFT_KV_CACHE=i4m is not a glm54 KV cache format",
        ],
        "refuse_decode_rows_gt_64": [
            "Error: GLM-5.4 with 1 card(s) and 2 Spark(s): DECODE_ROWS is 128, and the INT8 decode kernels of GLM-5.4's experts stop at 64",
            f"Error: {primary_bms} pages take at most 64 decode rows, not 128",
            f"Error: GLM-5.4 decodes up to 64 rows a step with {primary_bms} KV, not 128",
        ],
        f"refuse_decode_graphs_on_with_bms_{safe_id}": [
            f"Error: GLM-5.4 with 1 card(s) and 2 Spark(s): GLM-5.4 decodes without graphs with {primary_bms} KV: DECODE_GRAPHS=off",
        ],
        f"refuse_multi_wave_prefill_with_bms_{safe_id}": [
            f"Error: GLM-5.4 with 1 card(s) and 2 Spark(s): GLM-5.4 prefills one unit at a time with {primary_bms} KV, not 2 (#1252); set PREFILL_WAVES=1 or leave it out",
            f"Error: GLM-5.4 prefills one unit at a time with {primary_bms} KV: PREFILL_WAVES=1, not 2",
        ],
    }

    for case_id, messages in exact_messages.items():
        patterns = checks[case_id].expected_error_patterns
        for msg in messages:
            assert mod.evaluate_fail_closed_output(1, msg, patterns)["passed"] is True, (case_id, msg)
            assert mod.evaluate_fail_closed_output(0, msg, patterns)["passed"] is False, (case_id, msg)
            assert (
                mod.evaluate_fail_closed_output(2, f"unknown configuration key: {msg}", patterns)["passed"] is False
            ), (case_id, msg)

    # Two-format invocation (including deduplication) emits distinct per-format graph/wave checks
    # whose expected patterns bind strictly to their own format.
    dual_checks = mod._build_g8_refusal_checks(
        repo_root=ROOT,
        config_path=str(tmp_path / "glm54.config"),
        wip_slot="agy-glm54",
        spec=spec,
        primary_bms="i4m",
        nonce_seed="glm54-dual-ref-seed",
        live_fail_closed=False,
        bms_formats=("i4m", "i4m:i8", "i4m"),
    )
    dual_ids = [c.case_id for c in dual_checks]
    assert len(dual_ids) == len(set(dual_ids))
    dual_map = {c.case_id: c for c in dual_checks}
    assert {
        "refuse_decode_graphs_on_with_bms_i4m",
        "refuse_decode_graphs_on_with_bms_i4m_i8",
        "refuse_multi_wave_prefill_with_bms_i4m",
        "refuse_multi_wave_prefill_with_bms_i4m_i8",
    } <= set(dual_map)
    assert (
        mod.evaluate_fail_closed_output(
            1,
            "GLM-5.4 decodes without graphs with i4m KV: DECODE_GRAPHS=off",
            dual_map["refuse_decode_graphs_on_with_bms_i4m_i8"].expected_error_patterns,
        )["passed"]
        is False
    )
    assert (
        mod.evaluate_fail_closed_output(
            1,
            "GLM-5.4 prefills one unit at a time with i4m KV, not 2 (#1252)",
            dual_map["refuse_multi_wave_prefill_with_bms_i4m_i8"].expected_error_patterns,
        )["passed"]
        is False
    )

    # GLM-5.4 DECODE_ROWS refusal messages must not pass on unrelated MLA families.
    glm5_checks = {
        c.case_id: c
        for c in mod._build_g8_refusal_checks(
            repo_root=ROOT,
            config_path=str(tmp_path / "glm5.config"),
            wip_slot="agy-glm5",
            spec=mod.resolve_family_spec("glm5"),
            primary_bms="i4m",
            nonce_seed="glm5-ref-seed",
            live_fail_closed=False,
        )
    }
    for msg in exact_messages["refuse_decode_rows_gt_64"]:
        assert (
            mod.evaluate_fail_closed_output(2, msg, glm5_checks["refuse_decode_rows_gt_64"].expected_error_patterns)[
                "passed"
            ]
            is False
        )


def test_glm54_end_to_end_standin_rehearsal_four_stages(tmp_path: Path, monkeypatch):
    """Full 4-stage mocked stand-in rehearsal for GLM-5.4 across baseline fp8 and BMS i4m + i4m:i8,
    exercising CLI main(), lease check, launcher/refusal orchestration, report/artifact emission,
    SHA256SUMS sealing, zero API-key leak, and clean exit."""
    mod = load_module(launch_report=(16, 300))
    secret_key = "SUPER_SECRET_GLM54_API_KEY_DO_NOT_LEAK_1273"
    key_file = tmp_path / "glm54-api.key"
    key_file.write_text(secret_key + "\n", encoding="utf-8")
    model_id = GLM54_STANDIN

    state = MockServeState(api_key=secret_key, model_id=model_id)
    srv, port = start_mock_server(state)
    launched_arms: list[list[str]] = []
    dry_run_refusals: list[list[str]] = []
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "sparks,gpu0")
    monkeypatch.setenv("CUTEAFD_CACHE_ROOT", str(tmp_path / "cache"))

    try:
        cfg = _write_glm54_config(
            tmp_path,
            model_id=model_id,
            port=port,
            rtx_gpus="1",
            coordinator_gpus="0",
            spark_count=2,
            api_key_file=key_file,
        )
        out_dir = tmp_path / "glm54-rehearsal-out"

        def fake_run(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            sets = _extract_sets(cmd_list)
            set_map = dict(s.split("=", 1) for s in sets if "=" in s)
            if cmd_list[0].endswith("run.sh"):
                if "--dry-run" in cmd_list:
                    dry_run_refusals.append(sets)
                    if set_map.get("MLA_KV_CACHE") == "i4mr":
                        return subprocess.CompletedProcess(
                            cmd_list, 2, "", "MLA_KV_CACHE=i4mr is not a glm54 KV cache format\n"
                        )
                    if set_map.get("DRAFT_KV_CACHE") == "i4m":
                        return subprocess.CompletedProcess(
                            cmd_list, 2, "", "DRAFT_KV_CACHE=i4m is not a glm54 KV cache format\n"
                        )
                    if set_map.get("DECODE_ROWS") == "128":
                        return subprocess.CompletedProcess(
                            cmd_list,
                            1,
                            "",
                            "GLM-5.4 with 1 card(s) and 2 Spark(s): DECODE_ROWS is 128, "
                            "and the INT8 decode kernels of GLM-5.4's experts stop at 64\n",
                        )
                    if set_map.get("DECODE_GRAPHS") == "on":
                        kv = set_map["MLA_KV_CACHE"]
                        return subprocess.CompletedProcess(
                            cmd_list,
                            1,
                            "",
                            f"GLM-5.4 with 1 card(s) and 2 Spark(s): GLM-5.4 decodes without graphs with {kv} KV: DECODE_GRAPHS=off\n",
                        )
                    if set_map.get("PREFILL_WAVES") == "2":
                        kv = set_map["MLA_KV_CACHE"]
                        return subprocess.CompletedProcess(
                            cmd_list,
                            1,
                            "",
                            f"GLM-5.4 with 1 card(s) and 2 Spark(s): GLM-5.4 prefills one unit at a time with {kv} KV, "
                            "not 2 (#1252); set PREFILL_WAVES=1 or leave it out\n",
                        )
                    return subprocess.CompletedProcess(cmd_list, 1, "", f"unexpected dry-run sets: {sets}\n")

                launched_arms.append(sets)
                kv = set_map["MLA_KV_CACHE"]
                is_bms = kv in ("i4m", "i4m:i8")
                if is_bms:
                    assert set_map.get("DECODE_GRAPHS") == "off", sets
                    assert set_map.get("PREFILL_WAVES") == "1", sets
                with state.lock:
                    state.active_is_bms = is_bms
                    state.active_kv_format = kv
                    state.active_speculator = set_map.get("SPECULATOR", "off")
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")

            if cmd_list[0].endswith("stop.sh"):
                return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")

            if cmd_list[0] == "cuteafd" and cmd_list[1:4] == ["bench", "fidelity", "run"]:
                joined = " ".join(cmd_list)
                assert secret_key not in joined
                assert "--api-key-file" in cmd_list
                arm_name = cmd_list[cmd_list.index("--arm") + 1]
                out_path = Path(cmd_list[cmd_list.index("--out") + 1])
                if "i4m_i8" in arm_name:
                    kv_fmt, top1, kl = "i4m:i8", 0.985, 0.012
                elif "i4m" in arm_name:
                    kv_fmt, top1, kl = "i4m", 0.987, 0.010
                else:
                    kv_fmt, top1, kl = "fp8", 0.991, 0.006
                fid = make_fidelity_verdict_payload(
                    passed=True,
                    gen_top1=top1,
                    gen_kl=kl,
                    include_prefill=True,
                    kv_format=kv_fmt,
                    kv_setting_name="mla-kv-cache",
                    model_id=model_id,
                    model_revision="0123456789abcdef0123456789abcdef01234567",
                    tier="standard-v2",
                )
                out_path.write_text(json.dumps(fid, indent=2), encoding="utf-8")
                return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

            if cmd_list[0] == "nvidia-smi":
                return subprocess.CompletedProcess(
                    cmd_list,
                    0,
                    "0, GPU-00000000-0000-0000-0000-000000000000, Mock RTX PRO 6000, 0000:01:00.0, Enabled, 600.0, P0\n",
                    "",
                )
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        rc = mod.main(
            [
                "--family",
                "glm54",
                "--config",
                str(cfg),
                "--wip",
                "agy-glm54-rehearsal",
                "--bms-format",
                "i4m,i4m:i8",
                "--cuteafd-bin",
                "cuteafd",
                "--host-role",
                "formal-sm120",
                "--stages",
                "all",
                "--batch-widths",
                "1,4,16,64",
                "--g8-prompts",
                "2",
                "--g9-prefix-chars",
                "512",
                "--g9-eviction-fillers",
                "2",
                "--golden-prompt-lens",
                "64,65,128,8192",
                "--g11-prompts",
                "2",
                "--max-tokens",
                "16",
                "--nonce-seed",
                "glm54-rehearsal-1273",
                "--output-dir",
                str(out_dir),
            ],
            repo_root=ROOT,
            run_subprocess=fake_run,
        )
        assert rc == 0
        assert len(dry_run_refusals) == 7
        assert len(launched_arms) >= 16

        # Confirm both i4m and i4m:i8 actually exercised DECODE_GRAPHS=on and PREFILL_WAVES=2 probes.
        refusal_maps = [dict(s.split("=", 1) for s in sets if "=" in s) for sets in dry_run_refusals]
        assert {
            m["MLA_KV_CACHE"] for m in refusal_maps if m.get("DECODE_GRAPHS") == "on"
        } == {"i4m", "i4m:i8"}
        assert {
            m["MLA_KV_CACHE"] for m in refusal_maps if m.get("PREFILL_WAVES") == "2"
        } == {"i4m", "i4m:i8"}

        results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        assert results["family"] == "glm54"
        assert results["overall_verdict"] == "PASS"
        assert results["teardown_ok"] is True
        assert results["interrupted"] is False

        g8 = results["stages"]["g8-invariance"]
        assert g8["verdict"] == "PASS"
        assert g8["spec_decode_parity"] == "PASS"
        assert {c["bms_format"] for c in g8["spec_checks"]} == {"i4m", "i4m:i8"}
        assert {c["case_id"] for c in g8["fail_closed_checks"] if c["passed"]} == {
            "refuse_rotated_i4mr",
            "refuse_draft_i4m",
            "refuse_decode_rows_gt_64",
            "refuse_decode_graphs_on_with_bms_i4m",
            "refuse_decode_graphs_on_with_bms_i4m_i8",
            "refuse_multi_wave_prefill_with_bms_i4m",
            "refuse_multi_wave_prefill_with_bms_i4m_i8",
        }

        g9 = results["stages"]["g9-prefix-host"]
        assert g9["verdict"] == "PASS"
        assert g9["reuse_rule"] == "exact"
        assert {c["bms_format"] for c in g9["comparisons"] if c["verdict"] == "PASS"} == {"i4m", "i4m:i8"}

        g10 = results["stages"]["g10-fidelity-memory"]
        assert g10["verdict"] == "PASS"
        assert {c["bms_format"] for c in g10["comparisons"] if c["verdict"] == "PASS"} == {"i4m", "i4m:i8"}
        assert len(g10["golden_boundaries"]) == 8

        g11 = results["stages"]["g11-matched-ab"]
        assert g11["verdict"] == "PASS"
        assert {c["bms_format"] for c in g11["comparisons"] if c["verdict"] == "PASS"} == {"i4m", "i4m:i8"}
        assert all(c["ratios"]["kv_capacity_headroom_ratio"] == 2.0 for c in g11["comparisons"])

        sealed = verify_sha256sums(out_dir)
        for required_name in (
            "manifest.json",
            "g8-invariance.json",
            "g9-prefix-host.json",
            "g10-fidelity-memory.json",
            "g11-matched-ab.json",
            "results.json",
            "REPORT.md",
        ):
            assert required_name in sealed

        for artifact in out_dir.iterdir():
            if artifact.is_file():
                assert secret_key not in artifact.read_text(encoding="utf-8"), f"API key leaked in {artifact.name}"

        report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
        assert "`glm54`" in report_text
        assert "`fp8` vs `i4m, i4m:i8`" in report_text
        assert "`MLA_KV_CACHE`" in report_text

        # Second-format regression guard: if i4m:i8 unexpectedly accepts DECODE_GRAPHS=on or
        # PREFILL_WAVES=2 in a two-format G8 run, G8 must fail closed.
        for leak_key, leak_val, expected_failed_id in (
            ("DECODE_GRAPHS", "on", "refuse_decode_graphs_on_with_bms_i4m_i8"),
            ("PREFILL_WAVES", "2", "refuse_multi_wave_prefill_with_bms_i4m_i8"),
        ):
            def leaky_run(cmd, *, _lk=leak_key, _lv=leak_val, **kwargs):
                cmd_list = [str(x) for x in cmd]
                sets = _extract_sets(cmd_list)
                set_map = dict(s.split("=", 1) for s in sets if "=" in s)
                if (
                    cmd_list[0].endswith("run.sh")
                    and "--dry-run" in cmd_list
                    and set_map.get("MLA_KV_CACHE") == "i4m:i8"
                    and set_map.get(_lk) == _lv
                ):
                    return subprocess.CompletedProcess(cmd_list, 0, "accepted unexpectedly\n", "")
                return fake_run(cmd, **kwargs)

            leak_dir = tmp_path / f"glm54-leak-{leak_key.lower()}"
            rc_leak = mod.main(
                [
                    "--family", "glm54", "--config", str(cfg), "--wip", "agy-glm54-leak",
                    "--bms-format", "i4m,i4m:i8", "--stages", "g8-invariance",
                    "--batch-widths", "1,4", "--g8-prompts", "1", "--max-tokens", "8",
                    "--nonce-seed", f"glm54-leak-{leak_key.lower()}",
                    "--output-dir", str(leak_dir),
                ],
                repo_root=ROOT,
                run_subprocess=leaky_run,
            )
            assert rc_leak == 1
            leak_res = json.loads((leak_dir / "results.json").read_text(encoding="utf-8"))
            assert leak_res["overall_verdict"] == "FAIL"
            g8_leak = leak_res["stages"]["g8-invariance"]
            assert g8_leak["verdict"] == "FAIL"
            assert g8_leak["refusals_ok"] is False
            failed_ids = {c["case_id"] for c in g8_leak["fail_closed_checks"] if not c["passed"]}
            assert failed_ids == {expected_failed_id}
    finally:
        srv.shutdown()
        srv.server_close()
