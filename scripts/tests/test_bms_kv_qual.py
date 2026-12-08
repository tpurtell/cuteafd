"""Fast mocked unit & end-to-end tests for scripts/qualify/bms_kv_qual.py (BMS B5 G8-G11 harness)."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
from pathlib import Path
import socketserver
import subprocess
import sys
import threading
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/qualify/bms_kv_qual.py"


def load_module():
    spec = importlib.util.spec_from_file_location("bms_kv_qual", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_sample_config(
    tmp_path: Path,
    *,
    model_id: str = "org/Qwen4-MoE-Test",
    port: int = 8000,
    spark_count: int = 2,
    rtx_gpus: int = 1,
    api_key_file: Path | None = None,
) -> Path:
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
        "active_tier": "3 to <6 bpw",
        "label": "standard-v2",
    }
    payload: dict[str, Any] = {
        "tier": "standard" if include_prefill else "quick",
        "verdict": dec_verdict,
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
        mod.parse_bms_formats("i4mr", mod.resolve_family_spec("qwen4_moe"))

    # hy4_flash integer/BMS pairing emits SWA_KV_CACHE=i8 automatically.
    assert mod._kv_launch_pairs(mod.resolve_family_spec("hy4_flash"), "i4m") == [
        ("MLA_KV_CACHE", "i4m"),
        ("SWA_KV_CACHE", "i8"),
    ]
    assert mod._kv_launch_pairs(mod.resolve_family_spec("hy4_flash"), "fp8") == [
        ("MLA_KV_CACHE", "fp8"),
        ("SWA_KV_CACHE", "fp8"),
    ]


def test_every_family_emitted_launch_keys_are_accepted_by_family_keys_sh(tmp_path: Path, monkeypatch):
    """Every --set KEY emitted across G8-G11 for every registered family must exist in _family_allowed_keys."""
    mod = load_module()
    monkeypatch.setattr(mod, "git_provenance", lambda _root=ROOT: ("0" * 40, False))
    cfg = write_sample_config(tmp_path, model_id="org/All-Families-Test", spark_count=1, rtx_gpus=1)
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
    assert "refuse_rotated_i4mr" in by_id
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
        "refuse_rotated_i4mr": "GQA_KV_CACHE=i4mr is not a qwen4_moe KV cache format (supported: fp8, bf16, i8, i8:i4, i4, i8:i4m, i4m)",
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
    def __init__(self, *, api_key: str) -> None:
        self.api_key = api_key
        self.active_kv_format = "fp8"
        self.active_is_bms = False
        self.active_speculator = "off"
        self.g11_diverge_text = False
        self.thermal_fail_500 = False
        self.host_stores = 0
        self.host_restores = 0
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
                self._send_json({"data": [{"id": "org/Muse-Spark-Test"}]})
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
                pages = 8192 if is_bms else 4096
                self._send_json(
                    {
                        "prefix_cache": {
                            "pages": pages,
                            "pages_free": pages - 32,
                            "pages_retained": 32,
                            "page_rows": 64,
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
                if state.thermal_fail_500:
                    self.send_response(500)
                    self.end_headers()
                    return
                self._send_json(make_clean_thermal_payload())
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
                if "g9-bms-filler" in prompt_blob:
                    state.host_stores += 1
                hit_tokens = 0
                if "g9-bms-target" in prompt_blob and state.host_stores > 0:
                    state.host_restores += 1
                    hit_tokens = 1800

            text = f"deterministic-reply-{digest}" + ("-bms-diverged" if diverge else "")
            events = [
                {"choices": [{"delta": {"content": text[:12]}, "finish_reason": None, "token_ids": [1, 2, 3]}]},
                {
                    "choices": [{"delta": {"content": text[12:]}, "finish_reason": "stop", "token_ids": [4, 5]}],
                    "usage": {
                        "prompt_tokens": 2048 if "g9-bms-target" in prompt_blob else 128,
                        "completion_tokens": 5,
                        "prompt_cache_hit_tokens": hit_tokens,
                    },
                },
            ]
            chunks = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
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
    mod = load_module()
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
                    state.active_speculator = "auto" if "SPECULATOR=auto" in joined else "off"
                return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
            if cmd_list[0].endswith("stop.sh"):
                return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
            if cmd_list[0] == "cuteafd" and cmd_list[1:3] == ["fidelity", "run"]:
                # Ensure raw API key secret NEVER appears in subprocess argv!
                assert secret_key not in joined
                assert "--api-key-file" in cmd_list
                out_idx = cmd_list.index("--out") + 1
                out_path = Path(cmd_list[out_idx])
                is_cand = "bms" in cmd_list[cmd_list.index("--arm") + 1]
                fid = make_fidelity_verdict_payload(
                    passed=True,
                    gen_top1=0.986 if is_cand else 0.990,
                    gen_kl=0.011 if is_cand else 0.007,
                    include_prefill=True,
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
        plan = mod.build_bms_qual_plan(args, session_id="e2e-sess", env={}, repo_root=ROOT)
        api_key = mod.read_api_key(args.api_key_file, plan.topology.api_key_file)
        assert api_key == secret_key
        results = mod.run_qualification(plan, api_key=api_key, repo_root=ROOT, run_subprocess=fake_run)

        assert results["overall_verdict"] == "PASS"
        assert results["teardown_ok"] is True
        assert results["interrupted"] is False
        assert results["stages"]["g8-invariance"]["verdict"] == "PASS"
        assert results["stages"]["g8-invariance"]["spec_vs_decode_tested"] is True
        assert results["stages"]["g8-invariance"]["spec_vs_decode_ok"] is True
        assert results["stages"]["g9-prefix-host"]["verdict"] == "PASS"
        assert results["stages"]["g10-fidelity-memory"]["verdict"] == "PASS"
        assert len(results["stages"]["g10-fidelity-memory"]["golden_boundaries"]) == 4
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
                    # Force divergence ONLY when the speculator arm runs.
                    state.g11_diverge_text = "SPECULATOR=auto" in joined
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
        assert g8["spec_vs_decode_tested"] is True
        assert g8["spec_vs_decode_ok"] is False
        assert g8["verdict"] == "FAIL"
        assert results["overall_verdict"] == "FAIL"
        verify_sha256sums(out_dir)
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 8. Privacy & legacy cache path hygiene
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
