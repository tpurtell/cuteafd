"""Fast mocked unit & end-to-end tests for scripts/bench/remote-arena-qual.py (G2-G4 harness)."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import signal
import socketserver
import subprocess
import sys
import threading
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/bench/remote-arena-qual.py"


def load_module():
    spec = importlib.util.spec_from_file_location("remote_arena_qual", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_sample_config(tmp_path: Path, *, port: int = 8000, spark_count: int = 6) -> Path:
    lines = [
        "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170",
        "RTX_GPUS=2",
        "COORDINATOR_GPUS=0,1",
        f"SPARK_COUNT={spark_count}",
        f"ADDR=127.0.0.1:{port}",
        "EXPERT_PORT=19441",
        "HOST_CACHE_BYTES=4GiB",
    ]
    for i in range(spark_count):
        lines.append(f"SPARK_{i}_HOST=spark-{i}")
        lines.append(f"SPARK_{i}_LANE_A=192.0.2.{i + 1}")
    cfg = tmp_path / "test-v41.config"
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def write_fake_repo_root(tmp_path: Path, *, with_host_cache_placement: bool = True) -> Path:
    repo = tmp_path / ("repo-with-473" if with_host_cache_placement else "repo-pre-473")
    lib_dir = repo / "scripts" / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    hc_key = "|HOST_CACHE_PLACEMENT" if with_host_cache_placement else ""
    comment_trap = "\n    # HOST_CACHE_PLACEMENT is commented out pre-#473" if not with_host_cache_placement else ""
    (lib_dir / "release-common.sh").write_text(
        "#!/usr/bin/env bash\n"
        "release_known_key() {\n"
        '  case "$1" in\n'
        f"    ENGRAM_WARM|ENGRAM_PLACEMENT|HOST_CACHE_BYTES{hc_key}|SPARK_COUNT) return 0 ;;{comment_trap}\n"
        "    *) return 1 ;;\n"
        "  esac\n"
        "}\n",
        encoding="utf-8",
    )
    return repo


def make_reconciliation_payload(
    *,
    spark_count: int = 2,
    rtx_other_bytes: int = 0,
    spark_other_bytes: int = 0,
    spark_allocs: list[dict[str, Any]] | None = None,
    first_request_rtx_other_bytes: int | None = None,
    pinned_tracked: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    def build_devices(rtx_other: int) -> list[dict[str, Any]]:
        devs: list[dict[str, Any]] = [
            {
                "device": "rtx0",
                "owners": {
                    "device": "rtx0",
                    "weights_bytes": 32 << 30,
                    "workspace_bytes": 2 << 30,
                    "kv_bytes": 48 << 30,
                    "other_bytes": rtx_other,
                },
            }
        ]
        for rank in range(spark_count):
            allocs = (
                list(spark_allocs)
                if spark_allocs is not None
                else [
                    {"space": "pinned", "scope": "remote-arena/engram", "bytes": 31 << 30},
                    {"space": "pinned", "scope": "remote-arena/registration", "bytes": 2 << 20},
                ]
            )
            devs.append(
                {
                    "device": f"spark{rank}",
                    "rank": rank,
                    "owners": {
                        "device": f"spark{rank}",
                        "weights_bytes": 60 << 30,
                        "workspace_bytes": 512 << 20,
                        "kv_bytes": 0,
                        "other_bytes": spark_other_bytes,
                    },
                    "provenance": {
                        "owner_ledger": {
                            "rank": rank,
                            "runtime": {"detail": {"allocations": allocs}},
                        }
                    },
                }
            )
        return devs

    mr: dict[str, Any] = {"schema_version": 1, "ready": {"stage": "ready", "devices": build_devices(rtx_other_bytes)}}
    if first_request_rtx_other_bytes is not None:
        mr["first_request"] = {"stage": "first_request", "devices": build_devices(first_request_rtx_other_bytes)}
    return {"memory_reconciliation": mr, "pinned": {"tracked": pinned_tracked}}


# ---------------------------------------------------------------------------
# 1. CLI validation & explicit CUTEAFD_BENCH_NONCE_SEED enforcement
# ---------------------------------------------------------------------------


def test_cli_validation_stages_engram_fill_and_explicit_nonce_seed(tmp_path: Path):
    mod = load_module()
    cfg = write_sample_config(tmp_path)

    assert mod.parse_stages("all") == ["g2-engram", "g3-hostcache", "g4-hygiene"]
    assert mod.parse_stages("g2-engram") == ["g2-engram"]
    assert mod.parse_stages("g3-hostcache, g4-hygiene") == ["g3-hostcache", "g4-hygiene"]

    for bad_stage in ("", "g9-unknown", "g2-engram,g2-engram", "g2-engram,bogus"):
        with pytest.raises(ValueError):
            mod.parse_stages(bad_stage)

    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(
            ["--config", str(cfg), "--wip", "agy-slot", "--engram-fill", "ftp", "--output-dir", str(tmp_path / "o")]
        )

    # Explicit CUTEAFD_BENCH_NONCE_SEED is mandatory (no silent random default).
    with pytest.raises(ValueError, match="CUTEAFD_BENCH_NONCE_SEED"):
        mod.resolve_nonce_seed(None, env={})
    with pytest.raises(ValueError, match="CUTEAFD_BENCH_NONCE_SEED"):
        mod.resolve_nonce_seed("   ", env={})
    with pytest.raises(ValueError, match="whitespace"):
        mod.resolve_nonce_seed("seed with space", env={})
    assert mod.resolve_nonce_seed(None, env={"CUTEAFD_BENCH_NONCE_SEED": "env-seed-407"}) == "env-seed-407"
    assert mod.resolve_nonce_seed("cli-seed", env={"CUTEAFD_BENCH_NONCE_SEED": "env-seed"}) == "cli-seed"

    # Reject HOST_CACHE_BYTES=0 when g3-hostcache is requested.
    bad_g3_args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-407",
            "--stages",
            "g3-hostcache",
            "--host-cache-bytes",
            "0",
            "--nonce-seed",
            "seed-g3",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="HOST_CACHE_BYTES"):
        mod.build_qual_plan(bad_g3_args, session_id="s-bad", env={})

    # Reject invalid WIP slot name.
    bad_wip_args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "../bad/slot",
            "--nonce-seed",
            "seed-bad",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="--wip"):
        mod.build_qual_plan(bad_wip_args, session_id="s-bad", env={})


def test_host_cache_bytes_numeric_zero_variants_rejected_for_g3(tmp_path: Path):
    """N2: Numeric-prefix zero forms (0.0GB, 00, 0.000000MiB, etc.) must be rejected for G3."""
    mod = load_module()
    cfg = write_sample_config(tmp_path)

    for zero_val in ("0", "00", "0.0", "0.0GB", "0.000000MiB", "00.000GiB", "0B", "0MB"):
        # Valid syntax when G3 does not require an enabled host cache.
        assert mod.validate_host_cache_bytes(zero_val, require_enabled=False) == zero_val
        # Rejected when G3 requires an enabled host cache.
        with pytest.raises(ValueError, match="HOST_CACHE_BYTES"):
            mod.validate_host_cache_bytes(zero_val, require_enabled=True)
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-407",
                "--stages",
                "g3-hostcache",
                "--host-cache-bytes",
                zero_val,
                "--nonce-seed",
                "seed-zero",
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
        with pytest.raises(ValueError, match="HOST_CACHE_BYTES"):
            mod.build_qual_plan(args, session_id="s-zero", env={})

    for enabled_val in ("auto", "1B", "0.5GiB", "4GiB", "512MiB"):
        assert mod.validate_host_cache_bytes(enabled_val, require_enabled=True) == enabled_val


# ---------------------------------------------------------------------------
# 2. Exact #473 env/flag wiring, locked RDMA defaults, and containerized probe
# ---------------------------------------------------------------------------


def test_exact_473_wiring_locked_defaults_container_gpus_and_leases(tmp_path: Path):
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=6)
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-m2d-473",
            "--stages",
            "all",
            "--engram-fill",
            "both",
            "--rdma-hf-home",
            str(tmp_path / "local-hf"),
            "--nonce-seed",
            "seed-20261208",
            "--repeats",
            "2",
            "--g3-pool-tokens",
            "32768",
            "--g3-prefix-entries",
            "8",
            "--spark-image",
            "cuteafd-spark-expert-dev",
            "--rdma-device",
            "mlx5_0",
            "--rdma-port",
            "1",
            "--gid-index",
            "5",
            "--spark-rdma-device",
            "rocep1s0f0",
            "--spark-rdma-port",
            "1",
            "--output-dir",
            str(tmp_path / "qual-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="qual-test-1", env={})

    assert plan.locked_rdma_defaults == {
        "max_inflight_write_bytes": "unbounded",
        "use_ro1_write_source": False,
        "spark_gid_auto_discover": True,
    }
    assert plan.rdma_overrides["spark_gid_index"] is None
    assert plan.rdma_overrides["spark_gid_auto_discover"] is True

    # G2: 2 pairs x (1 local + 2 spark fills) = 6 arms; pair 0 starts local, pair 1 interleaves spark first.
    assert len(plan.g2_arms) == 6
    assert [a.arm_id for a in plan.g2_arms[:3]] == [
        "g2-p0-local",
        "g2-p0-spark-sparknest",
        "g2-p0-spark-rdma",
    ]
    assert [a.arm_id for a in plan.g2_arms[3:]] == [
        "g2-p1-spark-sparknest",
        "g2-p1-spark-rdma",
        "g2-p1-local",
    ]
    # Identical seed within pair 0, distinct seed between pair 0 and pair 1.
    p0_seeds = {a.launch_env["CUTEAFD_BENCH_NONCE_SEED"] for a in plan.g2_arms[:3]}
    p1_seeds = {a.launch_env["CUTEAFD_BENCH_NONCE_SEED"] for a in plan.g2_arms[3:]}
    assert len(p0_seeds) == 1 and len(p1_seeds) == 1 and p0_seeds != p1_seeds

    local_arm = plan.g2_arms[0]
    nest_arm = plan.g2_arms[1]
    rdma_arm = plan.g2_arms[2]
    assert "--wip" in local_arm.launch_command and "agy-m2d-473" in local_arm.launch_command
    assert "ENGRAM_PLACEMENT=local" in local_arm.launch_command
    assert "ENGRAM_WARM=off" in local_arm.launch_command
    assert "ENGRAM_PLACEMENT=spark" in nest_arm.launch_command
    assert "ENGRAM_WARM=off" in nest_arm.launch_command
    assert "CUTEAFD_SPARKNEST_RUN_DIR" not in nest_arm.launch_env
    assert "CUTEAFD_REMOTE_ARENA_SPARK_GID_INDEX" not in nest_arm.launch_env

    assert "ENGRAM_PLACEMENT=spark" in rdma_arm.launch_command
    assert rdma_arm.launch_env["CUTEAFD_SPARKNEST_RUN_DIR"] == "/nonexistent/remote-arena-rdma-fill"
    assert rdma_arm.launch_env["HF_HOME"] == str(tmp_path / "local-hf")
    assert nest_arm.expected_spark_owners == ["remote-arena/engram", "remote-arena/registration"]

    # G3: HOST_CACHE_PLACEMENT=local vs spark + POOL_TOKENS / PREFIX_CACHE_ENTRIES.
    assert len(plan.g3_arms) == 4
    g3_local = next(a for a in plan.g3_arms if a.arm_id == "g3-p0-local")
    g3_spark = next(a for a in plan.g3_arms if a.arm_id == "g3-p0-spark")
    assert "HOST_CACHE_PLACEMENT=local" in g3_local.launch_command
    assert "HOST_CACHE_PLACEMENT=spark" in g3_spark.launch_command
    assert "HOST_CACHE_BYTES=4GiB" in g3_spark.launch_command
    assert "POOL_TOKENS=32768" in g3_spark.launch_command
    assert "PREFIX_CACHE_ENTRIES=8" in g3_spark.launch_command
    assert g3_local.launch_env["CUTEAFD_BENCH_NONCE_SEED"] == g3_spark.launch_env["CUTEAFD_BENCH_NONCE_SEED"]
    assert g3_spark.expected_spark_owners == ["remote-arena/kv", "remote-arena/registration"]

    # Containerized Spark probe honors --gpus all, /dev/infiniband, memlock, and docker rm -f cleanup.
    probe_cmd = plan.container_probe_commands["spark-0"][-1]
    assert "--gpus all" in probe_cmd
    assert "--device=/dev/infiniband" in probe_cmd
    assert "--ulimit memlock=-1:-1" in probe_cmd
    assert "--cap-add IPC_LOCK" in probe_cmd
    assert "docker rm -f cuteafd-qual-qual-test-1-r0" in plan.container_probe_cleanups["spark-0"][-1]

    # Enclosing lease validation.
    assert plan.required_locks == ["sparks", "gpu0", "gpu1"]
    with pytest.raises(RuntimeError, match="missing required PeerSwarm hardware locks"):
        mod.check_enclosing_lease(plan.required_locks, env={"PEERSWARM_LOCKS_HELD": "gpu0"})
    mod.check_enclosing_lease(plan.required_locks, env={"PEERSWARM_LOCKS_HELD": "sparks,gpu0,gpu1"})


# ---------------------------------------------------------------------------
# 3. Greedy exactness comparison & thermal confounding detection
# ---------------------------------------------------------------------------


def test_greedy_exactness_comparison_pass_and_confounded_mismatch():
    mod = load_module()
    base = [
        {
            "id": "p0",
            "prompt_sha256": "aaa",
            "content": "Exact greedy answer 42.",
            "reasoning_content": "Step 1: 6 * 7 = 42.",
            "finish_reason": "stop",
            "completion_tokens": 12,
            "token_ids": [1, 2, 3, 4],
        }
    ]
    exact = mod.compare_greedy_outputs(base, [dict(base[0])])
    assert exact["prompts_matched"] is True
    assert exact["text_exact"] is True
    assert exact["confounded"] is False
    assert exact["output_mismatches"] == []

    # Single-character output divergence flags exactness failure + confounded (not like-for-like).
    diverged = [dict(base[0], content="Exact greedy answer 43.")]
    mismatch = mod.compare_greedy_outputs(base, diverged)
    assert mismatch["prompts_matched"] is True
    assert mismatch["text_exact"] is False
    assert mismatch["confounded"] is True
    assert mismatch["confound_reason"] == "generated_text_mismatch_not_like_for_like"
    assert mismatch["output_mismatches"][0]["field"] == "content"
    assert mismatch["output_mismatches"][0]["first_diff_char"] == len("Exact greedy answer 4")

    # Token ID mismatch fails closed even if text happened to match.
    tok_diff = [dict(base[0], token_ids=[1, 2, 99, 4])]
    tok_res = mod.compare_greedy_outputs(base, tok_diff)
    assert tok_res["text_exact"] is False
    assert any(m["field"] == "token_ids" for m in tok_res["output_mismatches"])

    # Prompt hash mismatch fails closed.
    bad_prompt = [dict(base[0], prompt_sha256="bbb")]
    p_res = mod.compare_greedy_outputs(base, bad_prompt)
    assert p_res["prompts_matched"] is False
    assert p_res["confounded"] is True
    assert p_res["confound_reason"] == "prompt_hash_mismatch"


def test_thermal_window_confounding_detection():
    mod = load_module()
    clean_payload = {
        "now_s": 50.0,
        "available": True,
        "window": {
            "from_s": 10.0,
            "to_s": 50.0,
            "seconds": 40.0,
            "governor_name": "gpu-powerd",
            "gpus": [
                {
                    "index": 0,
                    "uuid": "GPU-0000",
                    "pci_bus_id": "0000:11:00.0",
                    "samples": 40,
                    "covered_s": 40.0,
                    "throttle_s": {"sw_power_cap": 0.0, "sw_thermal": 0.0, "hw_thermal": 0.0, "hw_power_brake": 0.0},
                    "busy": {"sm_clock_mean_mhz": 2650.0, "sm_clock_min_mhz": 2600.0},
                    "temperature_c": {"max": 68.0, "mean": 64.0},
                    "tlimit_margin_c": {"min": 18.0, "mean": 21.0},
                    "power_w": {"mean": 310.0},
                    "power_limit_w": {"mean": 450.0},
                    "interval": {
                        "covered_s": 40.0,
                        "reason_covered_s": 40.0,
                        "throttle_s": {
                            "sw_power_cap": 0.0,
                            "sw_thermal": 0.0,
                            "hw_thermal": 0.0,
                            "hw_power_brake": 0.0,
                            "any": 0.0,
                        },
                    },
                }
            ],
        },
    }
    clean = mod.evaluate_thermal_window(clean_payload, host_load={"loadavg_1m": 1.5, "cpu_count": 32, "load_per_cpu_1m": 0.05})
    assert clean["confounded"] is False
    assert clean["reasons"] == []
    assert clean["gpus"][0]["uuid"] == "GPU-0000"

    # Any thermal slowdown marks confounded immediately.
    thermal_hit = json.loads(json.dumps(clean_payload))
    thermal_hit["window"]["gpus"][0]["interval"]["throttle_s"]["hw_thermal"] = 0.5
    thermal_hit["window"]["gpus"][0]["interval"]["throttle_s"]["any"] = 0.5
    res_th = mod.evaluate_thermal_window(thermal_hit)
    assert res_th["confounded"] is True
    assert any("thermal_slowdown" in r for r in res_th["reasons"])

    # Power cap >= 10% marks confounded; small power cap only fails when strict_zero_power_cap=True.
    pcap_low = json.loads(json.dumps(clean_payload))
    pcap_low["window"]["gpus"][0]["interval"]["throttle_s"]["sw_power_cap"] = 1.0
    pcap_low["window"]["gpus"][0]["interval"]["throttle_s"]["any"] = 1.0
    assert mod.evaluate_thermal_window(pcap_low, max_throttle_fraction=0.10)["confounded"] is False
    assert mod.evaluate_thermal_window(pcap_low, strict_zero_power_cap=True)["confounded"] is True

    pcap_high = json.loads(json.dumps(clean_payload))
    pcap_high["window"]["gpus"][0]["interval"]["throttle_s"]["sw_power_cap"] = 6.0
    pcap_high["window"]["gpus"][0]["interval"]["throttle_s"]["any"] = 6.0
    assert mod.evaluate_thermal_window(pcap_high, max_throttle_fraction=0.10)["confounded"] is True

    # Missing reason coverage or unavailable sampler marks confounded.
    incomplete = json.loads(json.dumps(clean_payload))
    incomplete["window"]["gpus"][0]["interval"]["reason_covered_s"] = 20.0
    assert mod.evaluate_thermal_window(incomplete)["confounded"] is True
    assert mod.evaluate_thermal_window({"available": False, "window": None})["confounded"] is True


# ---------------------------------------------------------------------------
# 4. /v1/memory other_bytes == 0, Spark pinned arena accounting & leak checks
# ---------------------------------------------------------------------------


def test_memory_ledger_audit_and_leak_detection():
    mod = load_module()

    # Pass: reconciliation format with 2 Spark ranks, other_bytes == 0, remote-arena/engram + registration once each.
    good = make_reconciliation_payload(spark_count=2, first_request_rtx_other_bytes=0)
    audit_ok = mod.audit_memory_ledger(
        good,
        expected_spark_ranks=2,
        require_owners=("remote-arena/engram", "remote-arena/registration"),
    )
    assert audit_ok["ok"] is True
    assert audit_ok["other_bytes_total"] == 0
    assert audit_ok["spark_ranks_checked"] == 2

    # Pass: direct /v1/memory format with spark_ranks for HostCache KV.
    direct_kv = {
        "devices": [{"device": "rtx0", "other_bytes": 0}],
        "spark_ranks": [
            {
                "rank": 0,
                "other_bytes": 0,
                "pinned": {"scopes": {"remote-arena/kv": 1 << 30, "remote-arena/registration": 65536}},
            }
        ],
        "pinned": {"tracked": 16 << 20},
    }
    kv_ok = mod.audit_memory_ledger(
        direct_kv,
        expected_spark_ranks=1,
        require_owners=("remote-arena/kv", "remote-arena/registration"),
    )
    assert kv_ok["ok"] is True

    # Fail: nonzero other_bytes in first_request stage is caught even when ready == 0.
    bad_other = make_reconciliation_payload(spark_count=2, rtx_other_bytes=0, first_request_rtx_other_bytes=4096)
    res_other = mod.audit_memory_ledger(bad_other)
    assert res_other["ok"] is False
    assert any("nonzero other_bytes=4096" in v for v in res_other["violations"])

    # Fail: missing required Spark owner.
    missing_reg = make_reconciliation_payload(
        spark_count=2,
        spark_allocs=[{"space": "pinned", "scope": "remote-arena/engram", "bytes": 31 << 30}],
    )
    res_miss = mod.audit_memory_ledger(
        missing_reg,
        expected_spark_ranks=2,
        require_owners=("remote-arena/engram", "remote-arena/registration"),
    )
    assert res_miss["ok"] is False
    assert any("missing required Spark owner `remote-arena/registration`" in v for v in res_miss["violations"])

    # Fail: duplicate accounting of same remote-arena scope on one Spark rank.
    dup_engram = make_reconciliation_payload(
        spark_count=1,
        spark_allocs=[
            {"space": "pinned", "scope": "remote-arena/engram", "bytes": 31 << 30},
            {"space": "pinned", "scope": "remote-arena/engram", "bytes": 31 << 30},
            {"space": "pinned", "scope": "remote-arena/registration", "bytes": 2 << 20},
        ],
    )
    res_dup = mod.audit_memory_ledger(
        dup_engram,
        expected_spark_ranks=1,
        require_owners=("remote-arena/engram", "remote-arena/registration"),
    )
    assert res_dup["ok"] is False
    assert any("duplicate Spark owner `remote-arena/engram`" in v for v in res_dup["violations"])

    # Leak check across requests: identical snapshots pass; pinned growth or arena drift fails.
    assert mod.check_memory_leak(audit_ok, audit_ok, tolerance_bytes=0)["ok"] is True
    leaked = make_reconciliation_payload(spark_count=2, pinned_tracked=(64 * 1024 * 1024) + 4096)
    audit_leaked = mod.audit_memory_ledger(
        leaked,
        expected_spark_ranks=2,
        require_owners=("remote-arena/engram", "remote-arena/registration"),
    )
    leak_res = mod.check_memory_leak(audit_ok, audit_leaked, tolerance_bytes=0)
    assert leak_res["ok"] is False
    assert leak_res["pinned_delta_bytes"] == 4096


def test_hostcache_metrics_computation_and_page_conservation():
    mod = load_module()
    before = {
        "host_cache": {
            "stores_completed": 0,
            "store_bytes": 0,
            "store_latency_sum_ns": 0,
            "stores_failed": 0,
            "store_drain_timeouts": 0,
            "device_evictions": 0,
            "host_hits": 0,
            "restores": 0,
            "restore_bytes": 0,
            "restore_latency_sum_ns": 0,
            "restore_failures": 0,
            "restore_timeouts": 0,
        },
        "prefix_cache": {"pages": 100, "pages_free": 100, "pages_retained": 0},
    }
    after = {
        "host_cache": {
            "stores_completed": 2,
            "store_bytes": 200_000_000,
            "store_latency_sum_ns": 10_000_000,  # 20.0 GB/s, 5.0 ms mean
            "stores_failed": 0,
            "store_drain_timeouts": 0,
            "device_evictions": 2,
            "host_hits": 1,
            "restores": 1,
            "restore_bytes": 100_000_000,
            "restore_latency_sum_ns": 2_500_000,  # 40.0 GB/s, 2.5 ms mean
            "restore_failures": 0,
            "restore_timeouts": 0,
            "resident_snapshots": 2,
            "bytes_used": 200_000_000,
            "quota_bytes": 4 << 30,
        },
        "prefix_cache": {"pages": 100, "pages_free": 80, "pages_retained": 20},
    }
    ok = mod.compute_hostcache_metrics(before, after)
    assert ok["ok"] is True
    assert ok["spill_gbps"] == 20.0
    assert ok["spill_mean_ms"] == 5.0
    assert ok["restore_gbps"] == 40.0
    assert ok["restore_mean_ms"] == 2.5
    assert ok["pages_conserved"] is True

    # Leaked prefix page or nonzero restore failure fails closed.
    broken = json.loads(json.dumps(after))
    broken["host_cache"]["restore_failures"] = 1
    broken["prefix_cache"]["pages_free"] = 79
    bad = mod.compute_hostcache_metrics(before, broken)
    assert bad["ok"] is False
    assert bad["pages_conserved"] is False
    assert any("restore_failures=1" in v for v in bad["violations"])
    assert any("pages leaked" in v for v in bad["violations"])


# ---------------------------------------------------------------------------
# 5. End-to-end --dry-run, mocked HTTP/subprocess full run, & mid-stage teardown
# ---------------------------------------------------------------------------


def test_dry_run_prints_json_plan_without_touching_disk_or_hardware(tmp_path: Path, capsys):
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=6)
    out_dir = tmp_path / "never-created-dir"
    rc = mod.main(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-m2d-dry",
            "--stages",
            "all",
            "--engram-fill",
            "both",
            "--nonce-seed",
            "dry-seed-407",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()
    plan = json.loads(capsys.readouterr().out)
    assert plan["wip_slot"] == "agy-m2d-dry"
    assert plan["nonce_seed"] == "dry-seed-407"
    assert plan["host_cache_placement_supported"] is True
    assert plan["host_cache_placement_detail"] == "ok"
    assert plan["stages"] == ["g2-engram", "g3-hostcache", "g4-hygiene"]
    assert len(plan["g2_arms"]) == 3
    assert len(plan["g3_arms"]) == 2
    assert len(plan["g4_checks"]) == 5


class _MockDaemonState:
    """In-memory state for local mocked HTTP serving across G2 + G3 arms."""

    def __init__(self, expected_api_key: str) -> None:
        self.expected_api_key = expected_api_key
        self.active_mode = "local"
        self.memory_404 = False
        self.thermal_status = 200
        self.thermal_bad_json = False
        self.seen_prompts: dict[str, int] = {}
        self.hc_stores = 0
        self.hc_store_bytes = 0
        self.hc_store_ns = 0
        self.hc_hits = 0
        self.hc_restores = 0
        self.hc_restore_bytes = 0
        self.hc_restore_ns = 0
        self.chat_calls = 0
        self.fail_on_chat_call: int | None = None

    def reset_for_arm(self, mode: str, *, memory_404: bool = False) -> None:
        self.active_mode = mode
        self.memory_404 = memory_404
        self.seen_prompts.clear()
        self.hc_stores = 0
        self.hc_store_bytes = 0
        self.hc_store_ns = 0
        self.hc_hits = 0
        self.hc_restores = 0
        self.hc_restore_bytes = 0
        self.hc_restore_ns = 0
        self.chat_calls = 0


def _start_mock_server(state: _MockDaemonState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _check_auth(self) -> bool:
            if state.expected_api_key:
                got = self.headers.get("Authorization")
                if got != f"Bearer {state.expected_api_key}":
                    self.send_response(401)
                    self.end_headers()
                    return False
            return True

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _memory_payload(self) -> dict[str, Any]:
            if state.active_mode == "engram-spark":
                allocs = [
                    {"space": "pinned", "scope": "remote-arena/engram", "bytes": 31 << 30},
                    {"space": "pinned", "scope": "remote-arena/registration", "bytes": 2 << 20},
                ]
            elif state.active_mode == "kv-spark":
                allocs = [
                    {"space": "pinned", "scope": "remote-arena/kv", "bytes": 1 << 30},
                    {"space": "pinned", "scope": "remote-arena/registration", "bytes": 65536},
                ]
            else:
                allocs = []
            return make_reconciliation_payload(spark_count=2, spark_allocs=allocs, first_request_rtx_other_bytes=0)

        def do_GET(self):
            if not self._check_auth():
                return
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok"})
            elif path == "/v1/models":
                self._send_json(200, {"data": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}]})
            elif path == "/v1/memory":
                if state.memory_404:
                    self._send_json(404, {"error": "not found"})
                else:
                    self._send_json(200, self._memory_payload())
            elif path == "/v1/stats":
                payload = self._memory_payload()
                payload["prefix_cache"] = {"pages": 64, "pages_free": 48, "pages_retained": 16}
                payload["host_cache"] = {
                    "stores_completed": state.hc_stores,
                    "store_bytes": state.hc_store_bytes,
                    "store_latency_sum_ns": state.hc_store_ns,
                    "stores_failed": 0,
                    "store_drain_timeouts": 0,
                    "device_evictions": state.hc_stores,
                    "host_hits": state.hc_hits,
                    "restores": state.hc_restores,
                    "restore_bytes": state.hc_restore_bytes,
                    "restore_latency_sum_ns": state.hc_restore_ns,
                    "restore_failures": 0,
                    "restore_timeouts": 0,
                    "resident_snapshots": state.hc_stores,
                    "bytes_used": state.hc_store_bytes,
                    "quota_bytes": 4 << 30,
                }
                self._send_json(200, payload)
            elif path == "/v1/thermal":
                if state.thermal_status != 200:
                    self._send_json(state.thermal_status, {"error": "thermal unavailable"})
                    return
                if state.thermal_bad_json:
                    raw = b"{not-valid-json"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send_json(
                    200,
                    {
                        "now_s": 120.0,
                        "available": True,
                        "window": {
                            "from_s": 100.0,
                            "to_s": 120.0,
                            "seconds": 20.0,
                            "governor_name": "gpu-powerd",
                            "gpus": [
                                {
                                    "index": 0,
                                    "uuid": "GPU-1111-2222",
                                    "pci_bus_id": "0000:11:00.0",
                                    "samples": 20,
                                    "covered_s": 20.0,
                                    "throttle_s": {
                                        "sw_power_cap": 0.0,
                                        "sw_thermal": 0.0,
                                        "hw_thermal": 0.0,
                                        "hw_power_brake": 0.0,
                                    },
                                    "busy": {"sm_clock_mean_mhz": 2640.0, "sm_clock_min_mhz": 2610.0},
                                    "temperature_c": {"max": 66.0, "mean": 63.0},
                                    "tlimit_margin_c": {"min": 20.0, "mean": 22.0},
                                    "power_w": {"mean": 300.0},
                                    "power_limit_w": {"mean": 450.0},
                                    "interval": {
                                        "covered_s": 20.0,
                                        "reason_covered_s": 20.0,
                                        "throttle_s": {
                                            "sw_power_cap": 0.0,
                                            "sw_thermal": 0.0,
                                            "hw_thermal": 0.0,
                                            "hw_power_brake": 0.0,
                                            "any": 0.0,
                                        },
                                    },
                                }
                            ],
                        },
                    },
                )
            else:
                self._send_json(404, {"error": "unknown route"})

        def do_POST(self):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.chat_calls += 1
            if state.fail_on_chat_call is not None and state.chat_calls == state.fail_on_chat_call:
                self._send_json(500, {"error": "injected mid-stage failure"})
                return

            key = json.dumps(body["messages"], sort_keys=True)
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
            prompt_tokens = max(16, len(key) // 4)
            is_repeat = key in state.seen_prompts
            if is_repeat:
                hit_tokens = prompt_tokens
                state.hc_hits += 1
                state.hc_restores += 1
                state.hc_restore_bytes += 64 * 1024 * 1024
                state.hc_restore_ns += 2_000_000
            else:
                hit_tokens = 0
                state.seen_prompts[key] = prompt_tokens
                if "g3-target" in key or "g3-evict-filler" in key:
                    state.hc_stores += 1
                    state.hc_store_bytes += 64 * 1024 * 1024
                    state.hc_store_ns += 2_500_000

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"reasoning_content": f"reason-{digest[:8]}"}}]},
                {"choices": [{"delta": {"content": f"answer-{digest[8:20]}"}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 12,
                        "prompt_cache_hit_tokens": hit_tokens,
                    },
                },
            ]
            for ev in events:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_end_to_end_mocked_qualification_generates_report_and_sha256sums(tmp_path: Path):
    mod = load_module()
    secret_api_key = "sk-secret-never-leak-407"
    state = _MockDaemonState(expected_api_key=secret_api_key)
    srv, base_url = _start_mock_server(state)
    port = srv.server_address[1]
    cfg = write_sample_config(tmp_path, port=port, spark_count=2)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "e2e-out"

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        recorded_cmds.append(cmd_list)
        joined = " ".join(cmd_list)
        if cmd_list[0].endswith("run.sh"):
            if "ENGRAM_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "ENGRAM_PLACEMENT must be auto, local or spark\n")
            if "HOST_CACHE_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "HOST_CACHE_PLACEMENT must be auto, local or spark\n")
            if "ENGRAM_WARM=on" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on\n"
                )
            if "SPARK_COUNT=0" in joined and "ENGRAM_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark requires at least one Spark rank\n"
                )
            if "SPARK_COUNT=0" in joined and "HOST_CACHE_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer\n"
                )
            if "--dry-run" in cmd_list:
                return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")
            # Live arm launch: switch mock daemon memory mode cleanly.
            if "ENGRAM_PLACEMENT=spark" in joined:
                state.reset_for_arm("engram-spark", memory_404=False)
            elif "HOST_CACHE_PLACEMENT=spark" in joined:
                state.reset_for_arm("kv-spark", memory_404=False)
            else:
                # Exercise 404 -> /v1/stats fallback on baseline local arm.
                state.reset_for_arm("local", memory_404=True)
            return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
        if cmd_list[0].endswith("stop.sh"):
            return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
        if cmd_list[0] == "nvidia-smi":
            if "--query-gpu=" in joined:
                return subprocess.CompletedProcess(
                    cmd_list,
                    0,
                    "0, GPU-1111-2222, RTX PRO 6000, 0000:11:00.0, Enabled, 450.0, P0\n",
                    "",
                )
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if cmd_list[0] == "docker" or (cmd_list[0] == "ssh" and "docker ps" in joined):
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    try:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-m2d-e2e",
                "--stages",
                "all",
                "--engram-fill",
                "sparknest",
                "--nonce-seed",
                "e2e-seed-407",
                "--g2-prompts",
                "2",
                "--g3-prefix-chars",
                "600",
                "--g3-eviction-fillers",
                "2",
                "--base-url",
                base_url,
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_qual_plan(args, session_id="e2e-sess-1", env={}, repo_root=fake_repo)
        # Default G4 missing-peer checks use --dry-run (avoid starting a real coordinator just to assert refusal).
        assert all(not chk.live_launch and "--dry-run" in chk.command for chk in plan.g4_checks)
        results = mod.run_qualification(plan, api_key=secret_api_key, repo_root=fake_repo, run_subprocess=fake_run)
    finally:
        srv.shutdown()
        srv.server_close()

    assert results["overall_verdict"] == "PASS"
    assert results["stages"]["g2-engram"]["verdict"] == "PASS"
    assert results["stages"]["g3-hostcache"]["verdict"] == "PASS"
    assert results["stages"]["g4-hygiene"]["verdict"] == "PASS"

    expected_files = [
        "manifest.json",
        "g2-engram.json",
        "g3-hostcache.json",
        "g4-hygiene.json",
        "results.json",
        "REPORT.md",
        "SHA256SUMS",
    ]
    for name in expected_files:
        assert (out_dir / name).is_file(), f"missing artifact {name}"

    # Verify every SHA256SUMS line matches actual file bytes.
    sums_lines = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums_lines) == len(expected_files) - 1
    for line in sums_lines:
        digest, fname = line.split("  ", 1)
        assert hashlib.sha256((out_dir / fname).read_bytes()).hexdigest() == digest

    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "agy-m2d-e2e" in report_text
    assert "GPU-1111-2222" in report_text
    assert "spark / local" in report_text
    assert "e2e-seed-407" in report_text
    assert "`PASS`" in report_text

    # API key MUST NEVER leak into any output artifact.
    for artifact in out_dir.iterdir():
        if artifact.is_file():
            assert secret_api_key not in artifact.read_text(encoding="utf-8", errors="replace")

    # Verify stop.sh ran for every arm and every live G4 fail-closed check.
    stop_calls = [c for c in recorded_cmds if c and c[0].endswith("stop.sh")]
    assert len(stop_calls) >= 6


def test_guaranteed_teardown_and_sealed_artifacts_on_mid_stage_exception(tmp_path: Path):
    """I1: Mid-stage HTTP failure must run teardown, record FAIL error, and STILL write sealed artifacts."""
    mod = load_module()
    state = _MockDaemonState(expected_api_key="")
    state.fail_on_chat_call = 2  # Warmup succeeds (call 1), first timed prompt crashes with HTTP 500 (call 2).
    srv, base_url = _start_mock_server(state)
    cfg = write_sample_config(tmp_path, port=srv.server_address[1], spark_count=2)
    out_dir = tmp_path / "fail-teardown-out"

    # Seed stale prior report to prove invalidate_prior_artifacts + fresh sealed artifacts replace it.
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("stale report\n", encoding="utf-8")

    stopped_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0].endswith("stop.sh") or (cmd_list[0] == "docker" and "rm" in cmd_list) or (
            cmd_list[0] == "ssh" and "docker rm -f" in cmd_list[-1]
        ):
            stopped_cmds.append(cmd_list)
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    try:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-m2d-crash",
                "--stages",
                "g2-engram",
                "--nonce-seed",
                "crash-seed-407",
                "--instance",
                "qual407",
                "--base-url",
                base_url,
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_qual_plan(args, session_id="crash-sess", env={})
        tracker = mod.TeardownTracker(run_subprocess=fake_run)
        results = mod.run_qualification(plan, teardown_tracker=tracker, run_subprocess=fake_run)
    finally:
        srv.shutdown()
        srv.server_close()

    # Stage exception caught and recorded as FAIL with exact exception type/message/traceback.
    assert results["overall_verdict"] == "FAIL"
    g2 = results["stages"]["g2-engram"]
    assert g2["verdict"] == "FAIL"
    assert g2["error"]["type"] == "HTTPError"
    assert "500" in g2["error"]["message"]
    assert "HTTPError" in g2["error"]["traceback_tail"]

    # Sealed artifacts MUST all exist and validate against SHA256SUMS (never a bare manifest.json).
    expected = ["manifest.json", "g2-engram.json", "results.json", "REPORT.md", "SHA256SUMS"]
    for name in expected:
        assert (out_dir / name).is_file(), f"missing sealed artifact {name}"
    sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums) == len(expected) - 1
    for line in sums:
        digest, fname = line.split("  ", 1)
        assert hashlib.sha256((out_dir / fname).read_bytes()).hexdigest() == digest
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "stale report" not in report_text
    assert "`FAIL`" in report_text
    assert "HTTPError" in report_text

    # Guaranteed teardown fired in finally: stop.sh + explicit coordinator & Spark docker rm -f.
    assert any(c[0].endswith("stop.sh") for c in stopped_cmds)
    assert any(c == ["docker", "rm", "-f", "cuteafd-coordinator-qual407"] for c in stopped_cmds)
    assert any(c[0] == "ssh" and "cuteafd-spark-expert-spark-0-19441" in c[-1] for c in stopped_cmds)
    assert any(c[0] == "ssh" and "cuteafd-spark-expert-spark-1-19441" in c[-1] for c in stopped_cmds)
    assert len(tracker.events) >= 4
    assert all(ev["ok"] for ev in tracker.events)


def test_launch_timeout_and_g4_timeout_record_fail_and_seal_artifacts(tmp_path: Path):
    """I1: subprocess.TimeoutExpired in _launch_arm and G4 live checks must tear down, record FAIL, and seal."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=2)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "timeout-out"
    stop_seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        joined = " ".join(cmd_list)
        if cmd_list[0].endswith("run.sh"):
            if "ENGRAM_PLACEMENT=local" in joined:
                raise subprocess.TimeoutExpired(cmd_list, timeout=120, output="booting...", stderr="hung on rdma")
            if "SPARK_COUNT=0" in joined and "ENGRAM_PLACEMENT=spark" in joined:
                raise subprocess.TimeoutExpired(cmd_list, timeout=120, output="", stderr="coordinator hung")
            if "ENGRAM_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "ENGRAM_PLACEMENT must be auto, local or spark\n")
            if "HOST_CACHE_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "HOST_CACHE_PLACEMENT must be auto, local or spark\n")
            if "ENGRAM_WARM=on" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on\n"
                )
            if "SPARK_COUNT=0" in joined and "HOST_CACHE_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer\n"
                )
        if cmd_list[0].endswith("stop.sh"):
            stop_seen.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-timeout",
            "--stages",
            "g2-engram,g4-hygiene",
            "--live-fail-closed",
            "--nonce-seed",
            "timeout-seed-407",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="timeout-sess", env={}, repo_root=fake_repo)
    results = mod.run_qualification(plan, repo_root=fake_repo, run_subprocess=fake_run)

    assert results["overall_verdict"] == "FAIL"
    assert results["stages"]["g2-engram"]["verdict"] == "FAIL"
    assert "launch timed out" in results["stages"]["g2-engram"]["error"]["message"]
    assert "hung on rdma" in results["stages"]["g2-engram"]["error"]["message"]

    # G4 still ran despite G2 timing out, recorded TimeoutExpired on the hung check, and ran stop.sh teardown!
    g4 = results["stages"]["g4-hygiene"]
    assert g4["verdict"] == "FAIL"
    timed_chk = next(c for c in g4["fail_closed_checks"] if c["case_id"] == "engram_spark_missing_peers")
    assert timed_chk["passed"] is False
    assert timed_chk["timed_out"] is True
    assert "TimeoutExpired" in timed_chk["error"]
    assert len(stop_seen) >= 3
    for fname in ("manifest.json", "g2-engram.json", "g4-hygiene.json", "results.json", "REPORT.md", "SHA256SUMS"):
        assert (out_dir / fname).is_file()


def test_thermal_404_marks_g2_and_g3_arms_confounded_without_crashing(tmp_path: Path):
    """I2: /v1/thermal 404/URLError/JSON errors must mark arms CONFOUNDED rather than aborting G2/G3."""
    mod = load_module()
    state = _MockDaemonState(expected_api_key="")
    state.thermal_status = 404
    srv, base_url = _start_mock_server(state)
    cfg = write_sample_config(tmp_path, port=srv.server_address[1], spark_count=2)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "thermal-404-out"

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        joined = " ".join(cmd_list)
        if cmd_list[0].endswith("run.sh"):
            if "ENGRAM_PLACEMENT=spark" in joined:
                state.reset_for_arm("engram-spark")
            elif "HOST_CACHE_PLACEMENT=spark" in joined:
                state.reset_for_arm("kv-spark")
            else:
                state.reset_for_arm("local")
            return subprocess.CompletedProcess(cmd_list, 0, "started\n", "")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    try:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-thermal-404",
                "--stages",
                "g2-engram,g3-hostcache",
                "--nonce-seed",
                "thermal-seed-407",
                "--g2-prompts",
                "2",
                "--g3-prefix-chars",
                "600",
                "--g3-eviction-fillers",
                "2",
                "--base-url",
                base_url,
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_qual_plan(args, session_id="thermal-404-sess", env={}, repo_root=fake_repo)
        results = mod.run_qualification(plan, repo_root=fake_repo, run_subprocess=fake_run)

        # Also verify safe_get_thermal directly against JSONDecodeError and URLError.
        state.thermal_status = 200
        state.thermal_bad_json = True
        client = mod.ServeHttpClient(base_url)
        payload, err = mod.safe_get_thermal(client)
        assert payload is None and err is not None and "JSONDecodeError" in err
    finally:
        srv.shutdown()
        srv.server_close()

    dead_client = mod.ServeHttpClient("http://127.0.0.1:1")
    payload2, err2 = mod.safe_get_thermal(dead_client)
    assert payload2 is None and err2 is not None

    assert results["overall_verdict"] == "CONFOUNDED"
    assert results["stages"]["g2-engram"]["verdict"] == "CONFOUNDED"
    assert results["stages"]["g3-hostcache"]["verdict"] == "CONFOUNDED"
    for stage_key in ("g2-engram", "g3-hostcache"):
        for rec in results["stages"][stage_key]["arms"].values():
            assert rec["thermal"]["confounded"] is True
            assert "thermal_payload_missing" in rec["thermal"]["reasons"]
            assert any("HTTPError" in r for r in rec["thermal"]["reasons"])
    assert (out_dir / "SHA256SUMS").is_file()
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "`CONFOUNDED`" in report_text
    assert "HTTPError" in report_text


def test_g4_exact_refusal_matching_rejects_unknown_keys_and_generic_errors():
    """I3 & I4: G4 refusal evaluator must reject unknown/unused keys, usage text, and generic substrings."""
    mod = load_module()

    # Unknown/unused key errors MUST NEVER pass vacuously.
    for bogus in (
        "unknown configuration key: HOST_CACHE_PLACEMENT",
        "unknown key: HOST_CACHE_PLACEMENT",
        "unsupported key HOST_CACHE_PLACEMENT",
        "unused configuration key: HOST_CACHE_PLACEMENT",
        "usage: run.sh --set HOST_CACHE_PLACEMENT must be auto, local or spark",
        "docker: Error response from daemon: connection refused",
        "refused: requires Spark peers",
        "HOST_CACHE_PLACEMENT failed to fit",
    ):
        res_invalid = mod.evaluate_fail_closed_output(1, bogus, mod.EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT)
        assert res_invalid["passed"] is False, f"should reject {bogus!r}"
        res_peers = mod.evaluate_fail_closed_output(1, bogus, mod.EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS)
        assert res_peers["passed"] is False, f"should reject {bogus!r}"

    # Zero exit code MUST fail even when refusal text is printed.
    assert (
        mod.evaluate_fail_closed_output(
            0,
            "HOST_CACHE_PLACEMENT must be auto, local or spark",
            mod.EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT,
        )["passed"]
        is False
    )

    # Exact launcher/planner/daemon refusal messages MUST pass (both bash launcher and Rust FromStr paths).
    valid_cases = [
        ("ENGRAM_PLACEMENT must be auto, local or spark", mod.EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT),
        (
            "invalid ENGRAM_PLACEMENT `invalid_mode`: must be auto, local, or spark",
            mod.EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT,
        ),
        ("HOST_CACHE_PLACEMENT must be auto, local or spark", mod.EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT),
        (
            "invalid HOST_CACHE_PLACEMENT `invalid_mode`: must be auto, local, or spark",
            mod.EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT,
        ),
        ("ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on", mod.EXACT_REFUSAL_ENGRAM_WARM_CONFLICT),
        ("ENGRAM_PLACEMENT=spark requires at least one Spark rank", mod.EXACT_REFUSAL_ENGRAM_MISSING_PEERS),
        ("planner requested more Spark ranks than configured: 6 > 0", mod.EXACT_REFUSAL_ENGRAM_MISSING_PEERS),
        ("mandatory V4.1 expert prefix does not fit", mod.EXACT_REFUSAL_ENGRAM_MISSING_PEERS),
        ("HOST_CACHE_PLACEMENT=spark requires at least one Spark peer", mod.EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS),
        (
            "HOST_CACHE_PLACEMENT=spark requires Spark peers and a committed Spark remote-arena/kv grant",
            mod.EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS,
        ),
        (
            "HOST_CACHE_PLACEMENT=spark requires a Spark RemoteArena plan across live Spark peers",
            mod.EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS,
        ),
        (
            "V4.1 remote layers, Remote Engram, and HOST_CACHE_PLACEMENT=spark require Spark peers",
            mod.EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS,
        ),
    ]
    for msg, patterns in valid_cases:
        out = mod.evaluate_fail_closed_output(1, msg, patterns)
        assert out["passed"] is True, f"expected exact refusal to pass: {msg!r}"
        assert out["forbidden_error_matched"] is None

    # Compound Rust FromStr patterns must reject cross-key, partial, and reversed-order fragments.
    assert (
        mod.evaluate_fail_closed_output(
            1,
            "invalid HOST_CACHE_PLACEMENT `invalid_mode`: must be auto, local, or spark",
            mod.EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT,
        )["passed"]
        is False
    )
    assert (
        mod.evaluate_fail_closed_output(
            1,
            "invalid ENGRAM_PLACEMENT `invalid_mode`: must be auto, local, or spark",
            mod.EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT,
        )["passed"]
        is False
    )
    assert (
        mod.evaluate_fail_closed_output(
            1,
            "`: must be auto, local, or spark` invalid ENGRAM_PLACEMENT `bogus`",
            mod.EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT,
        )["passed"]
        is False
    )
    assert (
        mod.evaluate_fail_closed_output(
            1,
            "invalid ENGRAM_PLACEMENT `bogus` (truncated without allowed values)",
            mod.EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT,
        )["passed"]
        is False
    )


def test_check_host_cache_placement_support_live_and_bash_fixtures(tmp_path: Path):
    """I1: Real bash probe succeeds live against #473 release-common.sh and fails closed on missing key/function."""
    mod = load_module()

    # Live check against this rebased worktree (origin/dev with #473).
    live_ok, live_detail = mod.check_host_cache_placement_support(ROOT)
    assert live_ok is True, f"expected live repo release-common.sh to support HOST_CACHE_PLACEMENT: {live_detail}"
    assert live_detail == "ok"

    # Fixture lacking HOST_CACHE_PLACEMENT (even with comment trap) must return False.
    no_key_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=False)
    ok_no_key, detail_no_key = mod.check_host_cache_placement_support(no_key_repo)
    assert ok_no_key is False
    assert "#473" in detail_no_key

    # Fixture lacking release_known_key() completely must return False.
    no_fn_repo = tmp_path / "repo-no-fn"
    (no_fn_repo / "scripts" / "lib").mkdir(parents=True, exist_ok=True)
    (no_fn_repo / "scripts" / "lib" / "release-common.sh").write_text(
        "#!/usr/bin/env bash\n# HOST_CACHE_PLACEMENT without release_known_key\nother_helper() { return 0; }\n",
        encoding="utf-8",
    )
    ok_no_fn, detail_no_fn = mod.check_host_cache_placement_support(no_fn_repo)
    assert ok_no_fn is False
    assert "#473" in detail_no_fn

    # Fixture with indented closing brace (non-column-0) proves real bash evaluation beats fragile regexes.
    indented_repo = tmp_path / "repo-indented"
    (indented_repo / "scripts" / "lib").mkdir(parents=True, exist_ok=True)
    (indented_repo / "scripts" / "lib" / "release-common.sh").write_text(
        "#!/usr/bin/env bash\n"
        "  release_known_key() {\n"
        '    case "$1" in\n'
        "      HOST_CACHE_PLACEMENT) return 0 ;; # real key\n"
        "      *) return 1 ;;\n"
        "    esac\n"
        "  }\n",
        encoding="utf-8",
    )
    ok_indented, detail_indented = mod.check_host_cache_placement_support(indented_repo)
    assert ok_indented is True, detail_indented
    assert detail_indented == "ok"


def test_refusal_patterns_exist_verbatim_in_live_repo_sources():
    """I2: Assert every G4 refusal pattern exists verbatim in the live launcher and Rust daemon/core sources."""
    mod = load_module()

    run_family_src = (ROOT / "scripts/launch/run-family.sh").read_text(encoding="utf-8")
    release_common_src = (ROOT / "scripts/lib/release-common.sh").read_text(encoding="utf-8")
    remote_arena_rs = (ROOT / "rust/crates/cuteafd-core/src/remote_arena.rs").read_text(encoding="utf-8")
    loader_v41_admission_rs = (
        ROOT / "rust/crates/cuteafd-loader/src/placement/families/deepseek_v41/admission.rs"
    ).read_text(encoding="utf-8")
    daemon_v41_admission_rs = (
        ROOT / "rust/crates/cuteafd-daemon/src/families/deepseek_v41/v41_native_serve/admission.rs"
    ).read_text(encoding="utf-8")
    host_copy_rs = (ROOT / "rust/crates/cuteafd-daemon/src/shared/prefix/host_copy.rs").read_text(encoding="utf-8")

    # Direct checks against scripts/launch/run-family.sh and rust/crates/cuteafd-core/src/remote_arena.rs.
    assert "ENGRAM_PLACEMENT must be auto, local or spark" in run_family_src
    assert "HOST_CACHE_PLACEMENT must be auto, local or spark" in run_family_src
    assert "HOST_CACHE_PLACEMENT must be auto, local or spark" in release_common_src
    assert "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on" in run_family_src
    assert 'invalid ENGRAM_PLACEMENT `{other}`: must be auto, local, or spark' in remote_arena_rs
    assert 'invalid HOST_CACHE_PLACEMENT `{other}`: must be auto, local, or spark' in remote_arena_rs

    # Every single pattern (and every fragment of every compound pattern) across all 5 refusal tuples must
    # appear verbatim in the live shipped sources so the harness can never drift from emitted messages.
    shipped_corpus = "\n".join(
        [
            run_family_src,
            release_common_src,
            remote_arena_rs,
            loader_v41_admission_rs,
            daemon_v41_admission_rs,
            host_copy_rs,
        ]
    )
    all_groups = (
        mod.EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT,
        mod.EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT,
        mod.EXACT_REFUSAL_ENGRAM_WARM_CONFLICT,
        mod.EXACT_REFUSAL_ENGRAM_MISSING_PEERS,
        mod.EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS,
    )
    for group in all_groups:
        assert group, "refusal pattern group must not be empty"
        for pat in group:
            fragments = (pat,) if isinstance(pat, str) else tuple(pat)
            assert fragments
            for frag in fragments:
                assert frag in shipped_corpus, f"refusal fragment not found verbatim in live sources: {frag!r}"


def test_host_cache_placement_preflight_fails_closed_predating_473(tmp_path: Path):
    """I3: Checkout predating #473 (missing HOST_CACHE_PLACEMENT in release_known_key) must fail closed."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=2)
    pre_473_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=False)
    out_dir = tmp_path / "pre-473-out"

    supported, detail = mod.check_host_cache_placement_support(pre_473_repo)
    assert supported is False
    assert "#473" in detail

    invoked_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        invoked_cmds.append(cmd_list)
        joined = " ".join(cmd_list)
        if cmd_list[0].endswith("run.sh"):
            if "ENGRAM_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "ENGRAM_PLACEMENT must be auto, local or spark\n")
            if "ENGRAM_WARM=on" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on\n"
                )
            if "SPARK_COUNT=0" in joined and "ENGRAM_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark requires at least one Spark rank\n"
                )
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-pre473",
            "--stages",
            "g3-hostcache,g4-hygiene",
            "--nonce-seed",
            "pre473-seed",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="pre473-sess", env={}, repo_root=pre_473_repo)
    results = mod.run_qualification(plan, repo_root=pre_473_repo, run_subprocess=fake_run)

    assert results["overall_verdict"] == "FAIL"
    # G3 failed closed in preflight without launching any arm.
    assert results["stages"]["g3-hostcache"]["verdict"] == "FAIL"
    assert "#473" in results["stages"]["g3-hostcache"]["error"]["message"]
    assert not any("HOST_CACHE_PLACEMENT=" in " ".join(c) for c in invoked_cmds)

    # G4 failed closed on both HOST_CACHE_PLACEMENT checks with #473 diagnostic while ENGRAM checks still passed.
    g4 = results["stages"]["g4-hygiene"]
    assert g4["verdict"] == "FAIL"
    by_id = {c["case_id"]: c for c in g4["fail_closed_checks"]}
    assert by_id["invalid_engram_placement"]["passed"] is True
    assert by_id["engram_spark_with_warm_on"]["passed"] is True
    assert by_id["engram_spark_missing_peers"]["passed"] is True
    for hc_case in ("invalid_host_cache_placement", "host_cache_spark_missing_peers"):
        assert by_id[hc_case]["passed"] is False
        assert "#473" in by_id[hc_case]["preflight_error"]
    assert (out_dir / "SHA256SUMS").is_file()

    # Verify CLI main() returns non-zero exit code (1) while writing sealed artifacts on stage failure.
    out_dir_cli = tmp_path / "pre-473-cli"
    orig_gpu_inv = mod.query_gpu_inventory
    mod.query_gpu_inventory = lambda **kwargs: []
    try:
        rc = mod.main(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-pre473-cli",
                "--stages",
                "g3-hostcache",
                "--nonce-seed",
                "pre473-cli-seed",
                "--allow-unleased",
                "--output-dir",
                str(out_dir_cli),
            ],
            repo_root=pre_473_repo,
        )
    finally:
        mod.query_gpu_inventory = orig_gpu_inv

    assert rc == 1
    for fname in ("manifest.json", "g3-hostcache.json", "results.json", "REPORT.md", "SHA256SUMS"):
        assert (out_dir_cli / fname).is_file()
    cli_res = json.loads((out_dir_cli / "results.json").read_text(encoding="utf-8"))
    assert cli_res["overall_verdict"] == "FAIL"
    assert "#473" in cli_res["stages"]["g3-hostcache"]["error"]["message"]


def test_g4_in_loop_teardown_failure_fails_hygiene_verdict(tmp_path: Path):
    """I5: A failing in-loop stop.sh during live G4 checks must flip teardown_ok=False and G4 verdict=FAIL."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=2)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "g4-td-fail"
    stop_count = 0

    def fake_run(cmd, **kwargs):
        nonlocal stop_count
        cmd_list = [str(x) for x in cmd]
        joined = " ".join(cmd_list)
        if cmd_list[0].endswith("run.sh"):
            if "ENGRAM_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "ENGRAM_PLACEMENT must be auto, local or spark\n")
            if "HOST_CACHE_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "HOST_CACHE_PLACEMENT must be auto, local or spark\n")
            if "ENGRAM_WARM=on" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on\n"
                )
            if "SPARK_COUNT=0" in joined and "ENGRAM_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark requires at least one Spark rank\n"
                )
            if "SPARK_COUNT=0" in joined and "HOST_CACHE_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer\n"
                )
        if cmd_list[0].endswith("stop.sh"):
            stop_count += 1
            if stop_count == 1:
                return subprocess.CompletedProcess(cmd_list, 1, "", "stop.sh failed: lingering coordinator\n")
            return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-td-fail",
            "--stages",
            "g4-hygiene",
            "--live-fail-closed",
            "--nonce-seed",
            "td-seed-407",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="td-fail-sess", env={}, repo_root=fake_repo)
    results = mod.run_qualification(plan, repo_root=fake_repo, run_subprocess=fake_run)

    g4 = results["stages"]["g4-hygiene"]
    assert all(c["passed"] for c in g4["fail_closed_checks"])
    assert g4["post_run_idle"]["clean"] is True
    assert g4["teardown_ok"] is False
    assert len(g4["teardown_events"]) == 2
    assert any(not ev["ok"] and "lingering coordinator" in ev.get("stderr_tail", "") for ev in g4["teardown_events"])
    assert g4["verdict"] == "FAIL"
    assert results["overall_verdict"] == "FAIL"
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "**Teardown Hygiene:** `FAIL`" in report_text
    assert "lingering coordinator" in report_text


def test_g4_executes_container_probes_when_spark_image_set(tmp_path: Path):
    """N1: G4 must execute planned --spark-image container probes and run guaranteed docker rm -f cleanup."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=2)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "g4-probes-out"

    probe_cmds_seen: list[list[str]] = []
    cleanup_cmds_seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        joined = " ".join(cmd_list)
        if cmd_list[0].endswith("run.sh"):
            if "ENGRAM_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "ENGRAM_PLACEMENT must be auto, local or spark\n")
            if "HOST_CACHE_PLACEMENT=invalid_mode" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "HOST_CACHE_PLACEMENT must be auto, local or spark\n")
            if "ENGRAM_WARM=on" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on\n"
                )
            if "SPARK_COUNT=0" in joined and "ENGRAM_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "ENGRAM_PLACEMENT=spark requires at least one Spark rank\n"
                )
            if "SPARK_COUNT=0" in joined and "HOST_CACHE_PLACEMENT=spark" in joined:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer\n"
                )
        if cmd_list[0] == "ssh" and "docker run" in cmd_list[-1]:
            probe_cmds_seen.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "cuteafd 0.1.0\n", "")
        if cmd_list[0] == "ssh" and "docker rm -f" in cmd_list[-1]:
            cleanup_cmds_seen.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-probes",
            "--stages",
            "g4-hygiene",
            "--spark-image",
            "cuteafd-spark-expert-dev",
            "--nonce-seed",
            "probe-seed-407",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="probe-sess", env={}, repo_root=fake_repo)
    results = mod.run_qualification(plan, repo_root=fake_repo, run_subprocess=fake_run)

    g4 = results["stages"]["g4-hygiene"]
    assert g4["verdict"] == "PASS"
    assert len(probe_cmds_seen) == 2
    assert len(cleanup_cmds_seen) == 2
    assert all("--gpus all" in c[-1] and "--device=/dev/infiniband" in c[-1] for c in probe_cmds_seen)
    assert len(g4["container_probes"]) == 2
    assert all(p["passed"] and p["returncode"] == 0 and "cuteafd 0.1.0" in p["stdout"] for p in g4["container_probes"])
    assert g4["teardown_ok"] is True
    assert len(g4["teardown_events"]) == 2
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "### G4 Containerized Spark Probes" in report_text
    assert "`spark-0`" in report_text and "`spark-1`" in report_text

    # Also verify a failing or timed-out container probe flips G4 verdict to FAIL while still running docker rm -f cleanup.
    fail_cleanups: list[list[str]] = []

    def fake_run_probe_fail(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "docker run" in cmd_list[-1]:
            if "spark-1" in cmd_list:
                raise subprocess.TimeoutExpired(cmd_list, timeout=330, output="", stderr="probe timed out")
            return subprocess.CompletedProcess(cmd_list, 125, "", "gpu driver error\n")
        if cmd_list[0] == "ssh" and "docker rm -f" in cmd_list[-1]:
            fail_cleanups.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        return fake_run(cmd, **kwargs)

    out_dir_fail = tmp_path / "g4-probes-fail"
    args_fail = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-probes",
            "--stages",
            "g4-hygiene",
            "--spark-image",
            "cuteafd-spark-expert-dev",
            "--nonce-seed",
            "probe-seed-407",
            "--output-dir",
            str(out_dir_fail),
        ]
    )
    plan_fail = mod.build_qual_plan(args_fail, session_id="probe-fail-sess", env={}, repo_root=fake_repo)
    res_fail = mod.run_qualification(plan_fail, repo_root=fake_repo, run_subprocess=fake_run_probe_fail)
    g4_fail = res_fail["stages"]["g4-hygiene"]
    assert g4_fail["verdict"] == "FAIL"
    assert res_fail["overall_verdict"] == "FAIL"
    assert len(fail_cleanups) == 2
    by_host = {p["host"]: p for p in g4_fail["container_probes"]}
    assert by_host["spark-0"]["passed"] is False and by_host["spark-0"]["returncode"] == 125
    assert by_host["spark-1"]["passed"] is False and by_host["spark-1"]["timed_out"] is True


def test_keyboard_interrupt_and_sigterm_mid_stage_tears_down_and_seals_artifacts(tmp_path: Path):
    """I3: KeyboardInterrupt (including SIGTERM handler in main) must tear down, record teardown_events, break, and seal."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=2)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "sigint-sealed-out"
    stopped_cmds: list[list[str]] = []
    stages_started: list[str] = []

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0].endswith("stop.sh") or (cmd_list[0] == "docker" and "rm" in cmd_list) or (
            cmd_list[0] == "ssh" and "docker rm -f" in cmd_list[-1]
        ):
            stopped_cmds.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "stopped\n", "")
        if cmd_list[0].endswith("run.sh"):
            # Simulate SIGTERM/KeyboardInterrupt mid-launch after stop commands are registered.
            stages_started.append("g2-run")
            raise KeyboardInterrupt("received signal 15")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-sigterm",
            "--stages",
            "g2-engram,g3-hostcache,g4-hygiene",
            "--nonce-seed",
            "sigterm-seed-407",
            "--instance",
            "qualsigterm",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sigterm-sess", env={}, repo_root=fake_repo)
    tracker = mod.TeardownTracker(run_subprocess=fake_run)
    results = mod.run_qualification(plan, teardown_tracker=tracker, repo_root=fake_repo, run_subprocess=fake_run)

    # Interrupted mid-G2: FAIL verdict, remaining stages skipped cleanly, teardown executed and recorded.
    assert results["overall_verdict"] == "FAIL"
    assert results["interrupted"] is True
    assert list(results["stages"].keys()) == ["g2-engram"]
    g2 = results["stages"]["g2-engram"]
    assert g2["verdict"] == "FAIL"
    assert g2["error"]["type"] == "KeyboardInterrupt"
    assert "received signal 15" in g2["error"]["message"]
    assert g2["teardown_ok"] is True
    assert len(g2["teardown_events"]) >= 4
    assert any(c[0].endswith("stop.sh") for c in stopped_cmds)
    assert any(c == ["docker", "rm", "-f", "cuteafd-coordinator-qualsigterm"] for c in stopped_cmds)

    # Sealed artifacts MUST all exist and validate against SHA256SUMS.
    expected_files = ["manifest.json", "g2-engram.json", "results.json", "REPORT.md", "SHA256SUMS"]
    for name in expected_files:
        assert (out_dir / name).is_file(), f"missing sealed artifact {name}"
    sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums) == len(expected_files) - 1
    for line in sums:
        digest, fname = line.split("  ", 1)
        assert hashlib.sha256((out_dir / fname).read_bytes()).hexdigest() == digest
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "`FAIL`" in report_text
    assert "KeyboardInterrupt" in report_text
    assert "**Stage Exception Teardown:** `PASS`" in report_text

    # Also verify real SIGTERM delivered through main()'s signal handler seals artifacts and returns exit code 1.
    out_dir_sigterm = tmp_path / "main-sigterm-out"
    orig_g2 = mod.run_g2_engram_stage
    orig_gpu_inv = mod.query_gpu_inventory
    sigterm_stops: list[list[str]] = []

    def fake_stage_sigterm(p, client, trk, **kwargs):
        trk.register_stop("stop:sigterm-test", ["true"])
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("SIGTERM should have interrupted stage")

    def fake_run_sigterm(cmd, **kwargs):
        sigterm_stops.append([str(x) for x in cmd])
        return subprocess.CompletedProcess([str(x) for x in cmd], 0, "", "")

    orig_run_qual = mod.run_qualification

    def wrapped_run_qual(p, **kwargs):
        kwargs["run_subprocess"] = fake_run_sigterm
        return orig_run_qual(p, **kwargs)

    mod.run_g2_engram_stage = fake_stage_sigterm
    mod.query_gpu_inventory = lambda **kwargs: []
    mod.run_qualification = wrapped_run_qual
    try:
        rc = mod.main(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-sigterm-cli",
                "--stages",
                "g2-engram,g4-hygiene",
                "--nonce-seed",
                "sigterm-cli-seed",
                "--allow-unleased",
                "--output-dir",
                str(out_dir_sigterm),
            ],
            repo_root=fake_repo,
        )
    finally:
        mod.run_g2_engram_stage = orig_g2
        mod.query_gpu_inventory = orig_gpu_inv
        mod.run_qualification = orig_run_qual

    assert rc == 1
    assert sigterm_stops == [["true"]]
    for name in ("manifest.json", "g2-engram.json", "results.json", "REPORT.md", "SHA256SUMS"):
        assert (out_dir_sigterm / name).is_file()
    sigterm_res = json.loads((out_dir_sigterm / "results.json").read_text(encoding="utf-8"))
    assert sigterm_res["overall_verdict"] == "FAIL"
    assert sigterm_res["interrupted"] is True
    assert list(sigterm_res["stages"].keys()) == ["g2-engram"]
    assert sigterm_res["stages"]["g2-engram"]["error"]["type"] == "KeyboardInterrupt"
    assert sigterm_res["stages"]["g2-engram"]["teardown_ok"] is True
    assert len(sigterm_res["stages"]["g2-engram"]["teardown_events"]) == 1


def test_stage_exception_failed_teardown_recorded_and_surfaced_in_report(tmp_path: Path):
    """N1: A failed teardown_all() after a stage exception sets teardown_ok=False and surfaces in REPORT.md."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=2)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "stage-exc-td-fail-out"

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0].endswith("run.sh"):
            raise RuntimeError("synthetic mid-stage launch boom")
        if cmd_list[0].endswith("stop.sh"):
            return subprocess.CompletedProcess(cmd_list, 1, "", "stop.sh failed: stuck coordinator container\n")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-td-exc",
            "--stages",
            "g2-engram",
            "--nonce-seed",
            "td-exc-seed-407",
            "--instance",
            "qualtdexc",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="td-exc-sess", env={}, repo_root=fake_repo)
    results = mod.run_qualification(plan, repo_root=fake_repo, run_subprocess=fake_run)

    assert results["overall_verdict"] == "FAIL"
    g2 = results["stages"]["g2-engram"]
    assert g2["verdict"] == "FAIL"
    assert g2["error"]["type"] == "RuntimeError"
    assert g2["teardown_ok"] is False
    assert len(g2["teardown_events"]) >= 4
    assert any(
        not ev["ok"] and "stuck coordinator container" in ev.get("stderr_tail", "") for ev in g2["teardown_events"]
    )
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "**Stage Exception Teardown:** `FAIL`" in report_text
    assert "stuck coordinator container" in report_text
    assert (out_dir / "SHA256SUMS").is_file()

    # Also cover a direct outer-except teardown failure where no inner finally ran before raising.
    out_dir_outer = tmp_path / "stage-exc-outer-td-fail-out"
    orig_g2 = mod.run_g2_engram_stage

    def fake_stage_direct_raise(p, client, trk, **kwargs):
        trk.register_stop("stop:outer-fail", ["stop-outer"])
        raise RuntimeError("outer crash before inner teardown")

    def fake_run_outer(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list == ["stop-outer"]:
            return subprocess.CompletedProcess(cmd_list, 2, "", "outer teardown failed: busy device\n")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    mod.run_g2_engram_stage = fake_stage_direct_raise
    try:
        plan_outer = mod.build_qual_plan(
            mod.build_parser().parse_args(
                [
                    "--config",
                    str(cfg),
                    "--wip",
                    "agy-td-outer",
                    "--stages",
                    "g2-engram",
                    "--nonce-seed",
                    "td-outer-seed-407",
                    "--output-dir",
                    str(out_dir_outer),
                ]
            ),
            session_id="td-outer-sess",
            env={},
            repo_root=fake_repo,
        )
        res_outer = mod.run_qualification(plan_outer, repo_root=fake_repo, run_subprocess=fake_run_outer)
    finally:
        mod.run_g2_engram_stage = orig_g2

    g2_outer = res_outer["stages"]["g2-engram"]
    assert g2_outer["verdict"] == "FAIL"
    assert g2_outer["teardown_ok"] is False
    assert len(g2_outer["teardown_events"]) == 1
    assert "busy device" in g2_outer["teardown_events"][0].get("stderr_tail", "")
    outer_report = (out_dir_outer / "REPORT.md").read_text(encoding="utf-8")
    assert "**Stage Exception Teardown:** `FAIL`" in outer_report
    assert "busy device" in outer_report
    assert (out_dir_outer / "SHA256SUMS").is_file()


def test_harness_has_no_private_hostnames_or_legacy_cache_paths():
    """Committed harness and tests must avoid internal hostnames, private IPs, and legacy cache paths."""
    legacy_cache_needle = "".join((".ca", "che/cu", "teafd"))
    forbidden = ("raptor", "ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "10.55.", "/home/", legacy_cache_needle)
    for path in (SCRIPT, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        # Exclude this assertion line itself when scanning the test file.
        if path == Path(__file__):
            text = "\n".join(line for line in text.splitlines() if "forbidden = (" not in line)
        found = [tok for tok in forbidden if tok in text]
        assert not found, f"{path.name} contains forbidden private/legacy tokens: {found}"
