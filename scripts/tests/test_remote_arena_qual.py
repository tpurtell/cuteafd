"""Fast mocked unit & end-to-end tests for scripts/bench/remote-arena-qual.py (G2-G6 harness)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import http.server
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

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
            "--mount-hf-home",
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
        "g2-p0-spark-mount",
    ]
    assert [a.arm_id for a in plan.g2_arms[3:]] == [
        "g2-p1-spark-sparknest",
        "g2-p1-spark-mount",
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
    assert rdma_arm.launch_env["CUTEAFD_SPARKNEST_RUN_DIR"] == "/nonexistent/remote-arena-local-mount"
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
    assert "MAX_CONTEXT_TOKENS=32768" in g3_spark.launch_command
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

    assert clean["gpus"][0]["busy_sm_clock_mean_mhz"] == 2650.0
    assert clean["gpus"][0]["interval_sm_clock_mean_mhz"] is None

    # Clock fields from one short low-utilization device window in #1543.
    no_busy = json.loads(json.dumps(clean_payload))
    gpu = no_busy["window"]["gpus"][0]
    gpu["busy"] = {"fraction": 0.0, "sm_clock_mean_mhz": None, "sm_clock_min_mhz": None}
    gpu["sm_clock_mhz"] = {"min": 2782.0, "mean": 2786.0}
    gpu["interval"]["sm_clock_mean_mhz"] = 2785.1
    row = mod.evaluate_thermal_window(no_busy)["gpus"][0]
    assert row["busy_fraction"] == 0.0
    assert row["busy_sm_clock_mean_mhz"] is None and row["busy_sm_clock_min_mhz"] is None
    assert (row["sm_clock_min_mhz"], row["sm_clock_mean_mhz"]) == (2782.0, 2786.0)
    assert row["interval_sm_clock_mean_mhz"] == 2785.1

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

    # Item #821: V4.1 native serve exports `prefix` instead of `prefix_cache`; verify both
    # clean page conservation and leak detection under the V4.1 `prefix` key.
    v41_before = {
        "host_cache": before["host_cache"],
        "prefix": {"pages": 100, "pages_free": 100, "pages_retained": 0},
    }
    v41_after = {
        "host_cache": after["host_cache"],
        "prefix": {"pages": 100, "pages_free": 80, "pages_retained": 20},
    }
    v41_ok = mod.compute_hostcache_metrics(v41_before, v41_after)
    assert v41_ok["ok"] is True
    assert v41_ok["pages_conserved"] is True

    v41_leaked = json.loads(json.dumps(v41_after))
    v41_leaked["prefix"]["pages_free"] = 78
    v41_bad = mod.compute_hostcache_metrics(v41_before, v41_leaked)
    assert v41_bad["ok"] is False
    assert v41_bad["pages_conserved"] is False
    assert any("pages leaked" in v for v in v41_bad["violations"])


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
        ROOT / "rust/crates/cuteafd-loader-deepseek/src/placement/families/deepseek_v41/admission.rs"
    ).read_text(encoding="utf-8")
    daemon_v41_admission_rs = (
        ROOT / "rust/crates/cuteafd-family-deepseek-v41/src/families/deepseek_v41/v41_native_serve/admission.rs"
    ).read_text(encoding="utf-8")
    host_copy_rs = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/prefix/host_copy.rs").read_text(encoding="utf-8")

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


def _extract_set_pairs(cmd: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(cmd):
        if cmd[i] == "--set":
            assert i + 1 < len(cmd), f"dangling --set in {cmd}"
            k, v = cmd[i + 1].split("=", 1)
            pairs.append((k, v))
            i += 2
        else:
            i += 1
    return pairs


def test_hosts_and_peer_ips_forwarding_and_fail_closed_validation(tmp_path: Path):
    """R3 I1: --hosts and --peer-ips must forward exact SPARK_* --set flags into run.sh and fail closed on invalid overrides."""
    mod = load_module()
    cfg = write_sample_config(tmp_path, spark_count=6)
    cfg_values = mod.parse_config_file(cfg)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)

    # 1. Explicit --hosts + --peer-ips shrinking 6 -> 2 new hosts emits SPARK_COUNT, SPARK_0..1_{HOST,LANE_A}, and clears stale slots 2..5.
    topo_override = mod.extract_topology(
        cfg,
        cfg_values,
        hosts_override="spark-a,spark-b",
        peer_ips_override="192.0.2.20,192.0.2.21",
    )
    assert topo_override.spark_hosts == ["spark-a", "spark-b"]
    assert topo_override.spark_lane_a == {"spark-a": "192.0.2.20", "spark-b": "192.0.2.21"}
    assert topo_override.spark_count == 2

    launch_cmd, _stop_cmd, _env, fb_cleanups = mod._make_launch_and_stop(
        repo_root=fake_repo,
        config_path=str(cfg),
        wip_slot="agy-hosts",
        topology=topo_override,
        set_pairs=[("ENGRAM_PLACEMENT", "spark"), ("ENGRAM_WARM", "off")],
        extra_env={},
        ready_timeout_s=60.0,
        explicit_instance_or_hosts=True,
    )
    emitted = dict(_extract_set_pairs(launch_cmd))
    assert emitted["SPARK_COUNT"] == "2"
    assert emitted["SPARK_0_HOST"] == "spark-a"
    assert emitted["SPARK_0_LANE_A"] == "192.0.2.20"
    assert emitted["SPARK_1_HOST"] == "spark-b"
    assert emitted["SPARK_1_LANE_A"] == "192.0.2.21"
    for stale_idx in range(2, 6):
        assert emitted[f"SPARK_{stale_idx}_HOST"] == ""
        assert emitted[f"SPARK_{stale_idx}_LANE_A"] == ""
    assert any("cuteafd-spark-expert-spark-a-19441" in c[-1] for c in fb_cleanups)
    assert any("cuteafd-spark-expert-spark-b-19441" in c[-1] for c in fb_cleanups)
    assert not any("spark-0" in c[-1] for c in fb_cleanups)

    # 2. Verify live scripts/lib/release-common.sh (`release_load_config`) accepts the exact emitted --set flags
    #    and resolves the exact overridden hosts, Lane-A IPs, expert peers, and available rank count.
    merged_cfg = tmp_path / "merged-hosts-override.config"
    merged_lines = [cfg.read_text(encoding="utf-8").rstrip("\n"), "# run.sh --set"]
    for key, val in topo_override.spark_override_set_pairs:
        merged_lines.append(f"{key}={val}")
    merged_cfg.write_text("\n".join(merged_lines) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [
            "bash",
            "-c",
            (
                'set -euo pipefail; source "$1"; release_load_config "$2" launch; '
                'printf "%s|%s|%s|%s|%s\\n" "$SPARK_COUNT" "$RELEASE_AVAILABLE_SPARKS" '
                '"$(release_hosts_csv)" "$(release_lane_a_csv)" "$(release_expert_hosts_csv)"'
            ),
            "_",
            str(ROOT / "scripts/lib/release-common.sh"),
            str(merged_cfg),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"release_load_config rejected forwarded Spark overrides: {proc.stderr}"
    assert proc.stdout.strip() == (
        "2|2|spark-a,spark-b|192.0.2.20,192.0.2.21|spark-0=192.0.2.20:19441,spark-1=192.0.2.21:19441"
    )

    # 3. Reordering/subsetting hosts already in config (with SPARK_HOSTS and LANE_B present) remaps LANE_A/LANE_B and clears SPARK_HOSTS.
    cfg_with_lane_b = tmp_path / "lane-b.config"
    cfg_with_lane_b.write_text(
        "\n".join(
            [
                "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170",
                "RTX_GPUS=2",
                "COORDINATOR_GPUS=0,1",
                "SPARK_HOSTS=spark-0,spark-1,spark-2",
                "SPARK_0_HOST=spark-0",
                "SPARK_0_LANE_A=192.0.2.1",
                "SPARK_0_LANE_B=198.51.100.1",
                "SPARK_1_HOST=spark-1",
                "SPARK_1_LANE_A=192.0.2.2",
                "SPARK_1_LANE_B=198.51.100.2",
                "SPARK_2_HOST=spark-2",
                "SPARK_2_LANE_A=192.0.2.3",
                "SPARK_2_LANE_B=198.51.100.3",
                "ADDR=127.0.0.1:8000",
                "EXPERT_PORT=19441",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    topo_reorder = mod.extract_topology(
        cfg_with_lane_b,
        mod.parse_config_file(cfg_with_lane_b),
        hosts_override="spark-2,spark-0",
    )
    reorder_cmd, _, _, _ = mod._make_launch_and_stop(
        repo_root=fake_repo,
        config_path=str(cfg_with_lane_b),
        wip_slot="agy-reorder",
        topology=topo_reorder,
        set_pairs=[],
        extra_env={},
        ready_timeout_s=60.0,
        explicit_instance_or_hosts=True,
    )
    reorder_map = dict(_extract_set_pairs(reorder_cmd))
    assert reorder_map["SPARK_HOSTS"] == ""
    assert reorder_map["SPARK_COUNT"] == "2"
    assert reorder_map["SPARK_0_HOST"] == "spark-2"
    assert reorder_map["SPARK_0_LANE_A"] == "192.0.2.3"
    assert reorder_map["SPARK_0_LANE_B"] == "198.51.100.3"
    assert reorder_map["SPARK_1_HOST"] == "spark-0"
    assert reorder_map["SPARK_1_LANE_A"] == "192.0.2.1"
    assert reorder_map["SPARK_1_LANE_B"] == "198.51.100.1"
    assert reorder_map["SPARK_2_HOST"] == ""
    assert reorder_map["SPARK_2_LANE_A"] == ""
    assert reorder_map["SPARK_2_LANE_B"] == ""

    # 4. --peer-ips alone (without --hosts) overrides Lane-A while preserving known LANE_B mappings.
    topo_ips_only = mod.extract_topology(
        cfg_with_lane_b,
        mod.parse_config_file(cfg_with_lane_b),
        peer_ips_override="192.0.2.81,192.0.2.82,192.0.2.83",
    )
    ips_cmd, _, _, _ = mod._make_launch_and_stop(
        repo_root=fake_repo,
        config_path=str(cfg_with_lane_b),
        wip_slot="agy-ips",
        topology=topo_ips_only,
        set_pairs=[],
        extra_env={},
        ready_timeout_s=60.0,
    )
    ips_map = dict(_extract_set_pairs(ips_cmd))
    assert ips_map["SPARK_HOSTS"] == ""
    assert ips_map["SPARK_COUNT"] == "3"
    assert ips_map["SPARK_0_LANE_A"] == "192.0.2.81"
    assert ips_map["SPARK_1_LANE_A"] == "192.0.2.82"
    assert ips_map["SPARK_2_LANE_A"] == "192.0.2.83"
    assert ips_map["SPARK_0_LANE_B"] == "198.51.100.1"
    assert ips_map["SPARK_1_LANE_B"] == "198.51.100.2"
    assert ips_map["SPARK_2_LANE_B"] == "198.51.100.3"

    # 4b. --hosts + --peer-ips selecting unmapped hosts clears all configured LANE_B slots (all-or-none invariant).
    topo_unmapped_lane_b = mod.extract_topology(
        cfg_with_lane_b,
        mod.parse_config_file(cfg_with_lane_b),
        hosts_override="spark-new-0,spark-new-1",
        peer_ips_override="192.0.2.91,192.0.2.92",
    )
    unmapped_cmd, _, _, _ = mod._make_launch_and_stop(
        repo_root=fake_repo,
        config_path=str(cfg_with_lane_b),
        wip_slot="agy-unmapped",
        topology=topo_unmapped_lane_b,
        set_pairs=[],
        extra_env={},
        ready_timeout_s=60.0,
        explicit_instance_or_hosts=True,
    )
    unmapped_map = dict(_extract_set_pairs(unmapped_cmd))
    assert unmapped_map["SPARK_COUNT"] == "2"
    assert unmapped_map["SPARK_0_LANE_A"] == "192.0.2.91"
    assert unmapped_map["SPARK_1_LANE_A"] == "192.0.2.92"
    assert unmapped_map["SPARK_0_LANE_B"] == ""
    assert unmapped_map["SPARK_1_LANE_B"] == ""
    assert unmapped_map["SPARK_2_LANE_B"] == ""

    # 5. build_qual_plan propagates forwarded Spark overrides to G2, G3, G4, and container probes.
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-plan-hosts",
            "--stages",
            "all",
            "--hosts",
            "spark-a,spark-b",
            "--peer-ips",
            "192.0.2.20,192.0.2.21",
            "--spark-image",
            "cuteafd-spark-expert-dev",
            "--nonce-seed",
            "hosts-seed-407",
            "--output-dir",
            str(tmp_path / "hosts-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="hosts-sess", env={}, repo_root=fake_repo)
    assert list(plan.container_probe_commands.keys()) == ["spark-a", "spark-b"]
    for arm in [*plan.g2_arms, *plan.g3_arms]:
        arm_sets = dict(_extract_set_pairs(arm.launch_command))
        assert arm_sets["SPARK_COUNT"] == "2"
        assert arm_sets["SPARK_0_HOST"] == "spark-a"
        assert arm_sets["SPARK_0_LANE_A"] == "192.0.2.20"
        assert arm_sets["SPARK_1_HOST"] == "spark-b"
        assert arm_sets["SPARK_1_LANE_A"] == "192.0.2.21"
    # G4 missing-peer checks still enforce SPARK_COUNT=0 while carrying the overridden host slots.
    g4_missing = [c for c in plan.g4_checks if c.case_id.endswith("_missing_peers")]
    assert len(g4_missing) == 2
    for chk in g4_missing:
        chk_sets = dict(_extract_set_pairs(chk.command))
        assert chk_sets["SPARK_COUNT"] == "0"
        assert chk_sets["SPARK_0_HOST"] == "spark-a"

    # 6. Fail-closed rejections for mismatched counts, unmapped hosts, >8 slots, invalid IPs/hosts, duplicates.
    with pytest.raises(ValueError, match="--peer-ips count"):
        mod.extract_topology(cfg, cfg_values, hosts_override="spark-a,spark-b", peer_ips_override="192.0.2.20")
    with pytest.raises(ValueError, match="--peer-ips count"):
        mod.extract_topology(cfg, cfg_values, peer_ips_override="192.0.2.20,192.0.2.21")
    with pytest.raises(ValueError, match="without a configured SPARK_<n>_LANE_A"):
        mod.extract_topology(cfg, cfg_values, hosts_override="spark-unmapped-0,spark-unmapped-1")
    nine_hosts = ",".join(f"spark-x{i}" for i in range(9))
    nine_ips = ",".join(f"192.0.2.{i + 1}" for i in range(9))
    with pytest.raises(ValueError, match="maximum of 8 slots"):
        mod.extract_topology(cfg, cfg_values, hosts_override=nine_hosts, peer_ips_override=nine_ips)
    with pytest.raises(ValueError, match="invalid IPv4"):
        mod.extract_topology(cfg, cfg_values, hosts_override="spark-a,spark-b", peer_ips_override="192.0.2.20,not-an-ip")
    with pytest.raises(ValueError, match="invalid IPv4"):
        mod.extract_topology(cfg, cfg_values, hosts_override="spark-a,spark-b", peer_ips_override="192.0.2.20,999.0.2.1")
    with pytest.raises(ValueError, match="duplicate IPv4"):
        mod.extract_topology(cfg, cfg_values, hosts_override="spark-a,spark-b", peer_ips_override="192.0.2.20,192.0.2.20")
    with pytest.raises(ValueError, match="duplicate Spark host"):
        mod.extract_topology(cfg, cfg_values, hosts_override="spark-a,spark-a", peer_ips_override="192.0.2.20,192.0.2.21")
    with pytest.raises(ValueError, match="non-empty comma-separated"):
        mod.extract_topology(cfg, cfg_values, hosts_override="spark-a,")
    with pytest.raises(ValueError, match="invalid Spark host"):
        mod.extract_topology(cfg, cfg_values, hosts_override="bad host", peer_ips_override="192.0.2.20")

    # Direct _make_launch_and_stop guard against unmappable slot key or count mismatch.
    bad_key_topo = mod.ClusterTopology(
        **{
            **asdict(topo_override),
            "spark_override_set_pairs": [("SPARK_8_HOST", "spark-8")],
        }
    )
    with pytest.raises(ValueError, match="unmappable Spark override key"):
        mod._make_launch_and_stop(
            repo_root=fake_repo,
            config_path=str(cfg),
            wip_slot="agy-bad",
            topology=bad_key_topo,
            set_pairs=[],
            extra_env={},
            ready_timeout_s=60.0,
        )
    bad_count_topo = mod.ClusterTopology(**{**asdict(topo_override), "spark_count": 3})
    with pytest.raises(ValueError, match="inconsistent Spark override topology"):
        mod._make_launch_and_stop(
            repo_root=fake_repo,
            config_path=str(cfg),
            wip_slot="agy-bad",
            topology=bad_count_topo,
            set_pairs=[],
            extra_env={},
            ready_timeout_s=60.0,
        )


def test_rtx_gpus_auto_requires_explicit_coordinator_gpus(tmp_path: Path, capsys):
    """R3 I2: RTX_GPUS=auto without explicit COORDINATOR_GPUS must fail closed rather than under-locking to [0]."""
    mod = load_module()

    # Direct parser checks.
    with pytest.raises(ValueError, match="RTX_GPUS=auto without explicit COORDINATOR_GPUS"):
        mod.parse_coordinator_gpus("", "auto")
    with pytest.raises(ValueError, match="RTX_GPUS=auto without explicit COORDINATOR_GPUS"):
        mod.parse_coordinator_gpus("   ", "")
    assert mod.parse_coordinator_gpus("0", "auto") == [0]
    assert mod.parse_coordinator_gpus("0,1", "auto") == [0, 1]
    assert mod.parse_coordinator_gpus("1,0", "auto") == [1, 0]
    assert mod.parse_coordinator_gpus("", "1") == [0]
    assert mod.parse_coordinator_gpus("", "2") == [0, 1]
    with pytest.raises(ValueError, match="invalid RTX_GPUS"):
        mod.parse_coordinator_gpus("", "0")
    with pytest.raises(ValueError, match="invalid RTX_GPUS"):
        mod.parse_coordinator_gpus("", "bogus")
    with pytest.raises(ValueError, match="duplicate GPU ordinal"):
        mod.parse_coordinator_gpus("0,0", "auto")
    with pytest.raises(ValueError, match="RTX_GPUS=2"):
        mod.parse_coordinator_gpus("0", "2")

    # Config with RTX_GPUS=auto and empty COORDINATOR_GPUS fails closed in extract_topology, build_qual_plan, and main().
    auto_cfg = tmp_path / "auto-no-coord.config"
    auto_cfg.write_text(
        "\n".join(
            [
                "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170",
                "RTX_GPUS=auto",
                "COORDINATOR_GPUS=",
                "SPARK_COUNT=2",
                "SPARK_0_HOST=spark-0",
                "SPARK_0_LANE_A=192.0.2.1",
                "SPARK_1_HOST=spark-1",
                "SPARK_1_LANE_A=192.0.2.2",
                "ADDR=127.0.0.1:8000",
                "EXPERT_PORT=19441",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="COORDINATOR_GPUS"):
        mod.extract_topology(auto_cfg, mod.parse_config_file(auto_cfg))

    rc = mod.main(
        [
            "--config",
            str(auto_cfg),
            "--wip",
            "agy-auto-fail",
            "--nonce-seed",
            "auto-seed",
            "--output-dir",
            str(tmp_path / "auto-out"),
            "--dry-run",
        ]
    )
    assert rc == 2
    assert "RTX_GPUS=auto" in capsys.readouterr().err

    # Config with RTX_GPUS=auto AND explicit COORDINATOR_GPUS=0,1 succeeds and derives locks covering both GPUs.
    auto_explicit_cfg = tmp_path / "auto-explicit-coord.config"
    auto_explicit_cfg.write_text(
        auto_cfg.read_text(encoding="utf-8").replace("COORDINATOR_GPUS=", "COORDINATOR_GPUS=0,1"),
        encoding="utf-8",
    )
    args_ok = mod.build_parser().parse_args(
        [
            "--config",
            str(auto_explicit_cfg),
            "--wip",
            "agy-auto-ok",
            "--stages",
            "g2-engram",
            "--nonce-seed",
            "auto-seed-ok",
            "--output-dir",
            str(tmp_path / "auto-ok-out"),
        ]
    )
    plan_ok = mod.build_qual_plan(args_ok, session_id="auto-ok-sess", env={})
    assert plan_ok.topology.rtx_gpus == "auto"
    assert plan_ok.topology.coordinator_gpus == [0, 1]
    assert plan_ok.required_locks == ["sparks", "gpu0", "gpu1"]

    # Also verify single-GPU explicit COORDINATOR_GPUS=0 under RTX_GPUS=auto locks only gpu0 + sparks.
    auto_single_cfg = tmp_path / "auto-single-coord.config"
    auto_single_cfg.write_text(
        auto_cfg.read_text(encoding="utf-8").replace("COORDINATOR_GPUS=", "COORDINATOR_GPUS=0"),
        encoding="utf-8",
    )
    topo_single = mod.extract_topology(auto_single_cfg, mod.parse_config_file(auto_single_cfg))
    assert topo_single.coordinator_gpus == [0]
    assert mod.compute_required_locks(topo_single) == ["sparks", "gpu0"]

    # Confirm no shipped example config relies on implicit RTX_GPUS=auto without explicit numeric RTX_GPUS.
    for ex_cfg in sorted((ROOT / "examples/configs").glob("*.config")):
        vals = mod.parse_config_file(ex_cfg)
        assert vals.get("RTX_GPUS") not in (None, "", "auto"), f"{ex_cfg.name} sets implicit RTX_GPUS=auto"


def test_lease_command_preserves_every_non_dry_run_parser_option(tmp_path: Path):
    """R3 I3: Automated parser-completeness round-trip test verifying lease_command preserves every non-dry-run option."""
    mod = load_module()
    parser = mod.build_parser()
    cfg = write_sample_config(tmp_path, spark_count=6)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)

    # Map EVERY non-excluded parser option (except mutually exclusive --dry-run-fail-closed, tested in pass 2)
    # to a non-default CLI representation. Any newly added parser option missing from this table fails the test.
    non_default_flags: dict[str, list[str]] = {
        "config": ["--config", str(cfg)],
        "wip": ["--wip", "agy-roundtrip-407"],
        "stages": ["--stages", "g2-engram,g3-hostcache,g4-hygiene"],
        "engram_fill": ["--engram-fill", "both"],
        "engram_encoding": ["--engram-encoding", "strided-ple"],
        "wip_cargo_features": ["--wip-cargo-features", "jemalloc"],
        "candidate_auto": ["--candidate-auto"],
        "g2_max_kl_delta": ["--g2-max-kl-delta", "0.001"],
        "g3_perf_mode": ["--g3-perf-mode", "ab-8k"],
        "g3_8k_pairs": ["--g3-8k-pairs", "15"],
        "g3_32k_aa_launches": ["--g3-32k-aa-launches", "7"],
        "g3_32k_pairs": ["--g3-32k-pairs", "13"],
        "g3_pair_order": ["--g3-pair-order", "alternating"],
        "g3_decode_concurrencies": ["--g3-decode-concurrencies", "1,4,8"],
        "g3_stop_bar_ratio": ["--g3-stop-bar-ratio", "0.97"],
        "g4_max_read_us_per_rank": ["--g4-max-read-us-per-rank", "40.0"],
        "g4_max_spark_cpu_delta_pct": ["--g4-max-spark-cpu-delta-pct", "1.5"],
        "g4_max_tpot_p99_regression_pct": ["--g4-max-tpot-p99-regression-pct", "3.5"],
        "g5_subtests": ["--g5-subtests", "memory-refusal"],
        "g5_target_spark": ["--g5-target-spark", "spark-a"],
        "g5_max_drain_ms": ["--g5-max-drain-ms", "400.0"],
        "g5_max_inflight_drain_ms": ["--g5-max-inflight-drain-ms", "8000.0"],
        "g5a_fault_mode": ["--g5a-fault-mode", "dedicated_engram_failover"],
        "g5_occupy_gib": ["--g5-occupy-gib", "72.0"],
        "g5_occupy_safety_floor_gib": ["--g5-occupy-safety-floor-gib", "20.0"],
        "g5_occupy_ttl_s": ["--g5-occupy-ttl-s", "420"],
        "g6_census_tolerance_mib": ["--g6-census-tolerance-mib", "8.0"],
        "mount_hf_home": ["--mount-hf-home", str(tmp_path / "hf-mirror")],
        "nonce_seed": ["--nonce-seed", "roundtrip-seed-407"],
        "repeats": ["--repeats", "3"],
        "no_interleave": ["--no-interleave"],
        "max_tokens": ["--max-tokens", "96"],
        "g2_prompts": ["--g2-prompts", "6"],
        "host_cache_bytes": ["--host-cache-bytes", "8GiB"],
        "g3_prefix_chars": ["--g3-prefix-chars", "16384"],
        "g3_eviction_fillers": ["--g3-eviction-fillers", "6"],
        "g3_pool_tokens": ["--g3-pool-tokens", "65536"],
        "g3_prefix_entries": ["--g3-prefix-entries", "12"],
        "base_url": ["--base-url", "http://127.0.0.1:9100"],
        "memory_endpoint": ["--memory-endpoint", "/v1/custom-memory"],
        "api_key_file": ["--api-key-file", str(tmp_path / "api.key")],
        "console_secret_file": ["--console-secret-file", str(tmp_path / "console.secret")],
        "model_id": ["--model-id", "org/custom-v41-model"],
        "model_revision": ["--model-revision", "a" * 40],
        "instance": ["--instance", "qual-rt-407"],
        "hosts": ["--hosts", "spark-a,spark-b"],
        "peer_ips": ["--peer-ips", "192.0.2.10,192.0.2.11"],
        "locks": ["--locks", "sparks,gpu0,gpu1"],
        "rdma_device": ["--rdma-device", "mlx5_1"],
        "rdma_port": ["--rdma-port", "2"],
        "gid_index": ["--gid-index", "3"],
        "spark_rdma_device": ["--spark-rdma-device", "rocep1s0f1"],
        "spark_rdma_port": ["--spark-rdma-port", "2"],
        "spark_gid_index": ["--spark-gid-index", "4"],
        "verbs_host_device_map": ["--verbs-host-device-map", "192.0.2.10=rocep1s0f1,192.0.2.11=rocep1s0f1"],
        "spark_image": ["--spark-image", "cuteafd-spark-expert-dev"],
        "ready_timeout_s": ["--ready-timeout-s", "450.5"],
        "request_timeout_s": ["--request-timeout-s", "120.5"],
        "max_throttle_fraction": ["--max-throttle-fraction", "0.05"],
        "strict_zero_power_cap": ["--strict-zero-power-cap"],
        "max_host_load_ratio": ["--max-host-load-ratio", "0.75"],
        "memory_leak_tolerance_bytes": ["--memory-leak-tolerance-bytes", "4096"],
        "live_fail_closed": ["--live-fail-closed"],
        "output_dir": ["--output-dir", str(tmp_path / "rt-out")],
    }
    mutually_exclusive_alt = {"dry_run_fail_closed"}

    all_parser_dests = {
        action.dest
        for action in parser._actions
        if not isinstance(action, argparse._HelpAction)
    }
    expected_covered = all_parser_dests - set(mod.LEASE_COMMAND_EXCLUDED_DESTS) - mutually_exclusive_alt
    assert set(non_default_flags) == expected_covered, (
        "parser actions drifted from lease_command completeness test: "
        f"missing={sorted(expected_covered - set(non_default_flags))}, "
        f"extra={sorted(set(non_default_flags) - expected_covered)}"
    )

    # Pass 1: all non-default options + excluded flags (--dry-run, --allow-unleased) which MUST be stripped.
    full_argv: list[str] = []
    for tokens in non_default_flags.values():
        full_argv.extend(tokens)
    full_argv.extend(["--dry-run", "--allow-unleased"])
    args = parser.parse_args(full_argv)

    # Confirm every tested option is genuinely non-default before round-trip.
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction) or action.dest not in non_default_flags:
            continue
        assert getattr(args, action.dest) != action.default, (
            f"test value for --{action.dest} equals default {action.default!r}; use a non-default value"
        )

    plan = mod.build_qual_plan(args, session_id="rt-sess-1", env={}, repo_root=fake_repo)
    assert plan.lease_command[:7] == [
        "peerswarm",
        "resource",
        "exec",
        "--locks",
        "sparks,gpu0,gpu1",
        "--max-run",
        "3600",
    ]
    sep_idx = plan.lease_command.index("--")
    self_cmd = plan.lease_command[sep_idx + 1 :]
    assert self_cmd[:2] == ["python3", "scripts/bench/remote-arena-qual.py"]
    assert "--dry-run" not in self_cmd
    assert "--allow-unleased" not in self_cmd

    reparsed = parser.parse_args(self_cmd[2:])
    assert reparsed.dry_run is False
    assert reparsed.allow_unleased is False
    for dest in expected_covered:
        orig_val = getattr(args, dest)
        rt_val = getattr(reparsed, dest)
        if dest == "config":
            assert Path(rt_val) == Path(orig_val).resolve()
        else:
            assert rt_val == orig_val, f"option {dest!r} did not round-trip: {rt_val!r} != {orig_val!r}"

    plan_rt = mod.build_qual_plan(reparsed, session_id="rt-sess-1", env={}, repo_root=fake_repo)
    assert asdict(plan_rt) == asdict(plan)

    # Pass 2: verify --dry-run-fail-closed, falsy non-default values (0 / 0.0 / ""), and env-sourced nonce_seed round-trip.
    pass2_args = parser.parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-rt-pass2",
            "--dry-run-fail-closed",
            "--gid-index",
            "0",
            "--spark-gid-index",
            "0",
            "--max-throttle-fraction",
            "0.0",
            "--instance",
            "",
            "--output-dir",
            str(tmp_path / "rt-out-2"),
            "--dry-run",
        ]
    )
    plan2 = mod.build_qual_plan(
        pass2_args,
        session_id="rt-sess-2",
        env={"CUTEAFD_BENCH_NONCE_SEED": "env-seed-407"},
        repo_root=fake_repo,
    )
    self_cmd2 = plan2.lease_command[plan2.lease_command.index("--") + 1 :]
    reparsed2 = parser.parse_args(self_cmd2[2:])
    assert reparsed2.dry_run_fail_closed is True
    assert reparsed2.live_fail_closed is False
    assert reparsed2.gid_index == 0
    assert reparsed2.spark_gid_index == 0
    assert reparsed2.max_throttle_fraction == 0.0
    assert reparsed2.instance == ""
    assert reparsed2.nonce_seed == "env-seed-407"
    assert reparsed2.dry_run is False


def test_g4_missing_peer_checks_force_vision_off_and_launcher_refuses_spark_count_zero_with_vision_spark(
    tmp_path: Path,
):
    """Fix #407 G4: harness passes VISION=off on SPARK_COUNT=0 checks AND real launcher refuses even with VISION=spark."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path)
    cfg = write_sample_config(tmp_path)
    cfg.write_text(cfg.read_text(encoding="utf-8") + "VISION=spark\n", encoding="utf-8")
    parser = mod.build_parser()
    args = parser.parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-g4-vision",
            "--stages",
            "g4-hygiene",
            "--nonce-seed",
            "seed-g4-vision",
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    plan = mod.build_qual_plan(args, session_id="g4-vision-1", env={}, repo_root=fake_repo)
    by_id = {c.case_id: c for c in plan.g4_checks}
    for case_id in ("engram_spark_missing_peers", "host_cache_spark_missing_peers"):
        cmd = by_id[case_id].command
        pairs = [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "--set"]
        assert "SPARK_COUNT=0" in pairs, f"{case_id}: missing SPARK_COUNT=0 in {pairs}"
        assert "VISION=off" in pairs, f"{case_id}: missing VISION=off in {pairs}"

    # Exercise real `scripts/launch/run-family.sh` (`launch_deepseek_v41`) directly through bash
    # with a config containing `VISION=spark` + `SPARK_0_HOST` + `SPARK_COUNT=0` (and WITHOUT
    # VISION=off) to prove launcher validation itself fails closed with the exact placement refusal!
    real_repo = SCRIPT.resolve().parents[2]
    fake_cfg = tmp_path / "real-v41-vision.config"
    fake_cfg.write_text(
        "\n".join(
            [
                "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "MODEL_REVISION=8108c1f477ea07125394e8be834696f6f9b13cfe",
                "VISION=spark",
                "RTX_GPUS=1",
                "SPARK_COUNT=2",
                "SPARK_0_HOST=spark-a",
                "SPARK_1_HOST=spark-b",
                "SPARK_0_LANE_A=198.51.100.1",
                "SPARK_1_LANE_A=198.51.100.2",
                "COORDINATOR_DOCKER_DEV=cuteafd-coordinator-dev",
                "COORDINATOR_DOCKER_INFERENCE=ghcr.io/example/cuteafd-coordinator:v4.1.2",
                "SPARK_EXPERT_DOCKER_DEV=cuteafd-spark-expert-dev",
                "SPARK_EXPERT_DOCKER_INFERENCE=ghcr.io/example/cuteafd-spark-expert:v4.1.2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for case_id, extra_sets, patterns in [
        (
            "engram_spark_missing_peers",
            ["--set", "SPARK_COUNT=0", "--set", "ENGRAM_PLACEMENT=spark", "--set", "ENGRAM_WARM=off"],
            mod.EXACT_REFUSAL_ENGRAM_MISSING_PEERS,
        ),
        (
            "host_cache_spark_missing_peers",
            ["--set", "SPARK_COUNT=0", "--set", "HOST_CACHE_PLACEMENT=spark", "--set", "HOST_CACHE_BYTES=4GiB"],
            mod.EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS,
        ),
    ]:
        proc = subprocess.run(
            [
                "bash",
                str(real_repo / "run.sh"),
                "--config",
                str(fake_cfg),
                "--dry-run",
                *extra_sets,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        assert proc.returncode == 2, f"{case_id}: expected rc=2, got {proc.returncode}: {combined}"
        ev = mod.evaluate_fail_closed_output(proc.returncode, combined, patterns)
        assert ev["passed"] is True, f"{case_id}: fail-closed check failed ({ev}): {combined}"
        assert ev["matched_pattern"] is not None


# ---------------------------------------------------------------------------
# 6. Item #570 PR 1c: RFC #425 G2-G6 Qualification Harness Extensions
# ---------------------------------------------------------------------------


def _write_topology_config(
    tmp_path: Path,
    *,
    name: str,
    rtx_gpus: int,
    spark_count: int,
    port: int = 8000,
) -> Path:
    coord_gpus = ",".join(str(i) for i in range(rtx_gpus))
    lines = [
        "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170",
        f"RTX_GPUS={rtx_gpus}",
        f"COORDINATOR_GPUS={coord_gpus}",
        f"SPARK_COUNT={spark_count}",
        f"ADDR=127.0.0.1:{port}",
        "EXPERT_PORT=19441",
        "HOST_CACHE_BYTES=4GiB",
    ]
    for i in range(spark_count):
        lines.append(f"SPARK_{i}_HOST=spark-{i}")
        lines.append(f"SPARK_{i}_LANE_A=192.0.2.{i + 1}")
    cfg = tmp_path / name
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def _make_bench_report(
    *,
    fidelity_pass: bool = True,
    kl: float = 0.0123,
    top1: float = 0.965,
    prefill_pass: bool | None = True,
    prefill_kl: float | None = 0.0110,
    spec_pass: bool = True,
    spec_passed: int = 10,
    spec_total: int = 10,
    cache_exact_status: str = "pass",
    engram_placement: str = "spark",
    preloaded_bytes: int = 0,
    mapped_reason: str = "engram-on-spark",
) -> dict[str, Any]:
    fid_result: dict[str, Any] = {
        "verdict": {"pass": fidelity_pass, "reasons": [] if fidelity_pass else ["kl_above_bar"]},
        "decode": {"score": {"kl": kl, "top1": top1}},
    }
    if prefill_pass is not None:
        fid_result["prefill_verdict"] = {"pass": prefill_pass, "reasons": [] if prefill_pass else ["prefill_kl_above_bar"]}
    if prefill_kl is not None:
        fid_result["prefill"] = {"score": {"kl": prefill_kl, "top1": 0.97}}
    return {
        "finished": True,
        "server": {
            "configuration": {
                "settings": [
                    {"name": "engram-placement", "value": engram_placement, "source": "resolved"},
                ],
                "mapped_placement": {
                    "preloaded_bytes": preloaded_bytes,
                    "reason": mapped_reason,
                },
            }
        },
        "baseline": {
            "quality": {
                "status": "pass" if (fidelity_pass and cache_exact_status == "pass") else "fail",
                "checks": [
                    {"id": "cache_exact", "status": cache_exact_status},
                ],
            }
        },
        "panels": [
            {"id": "fidelity", "passes": [{"result": fid_result}]},
            {
                "id": "spec_lossless_set",
                "passes": [{"result": {"pass": spec_pass, "passed": spec_passed, "total": spec_total}}],
            },
        ],
    }


def _make_clean_thermal() -> dict[str, Any]:
    return {
        "available": True,
        "confounded": False,
        "reasons": [],
        "seconds": 20.0,
        "gpus": [{"index": 0, "max_temperature_c": 65.0, "power_cap_s": 0.0}],
    }


def test_g2_g6_cli_parsing_and_dry_run_plan_matrix(tmp_path: Path, capsys):
    """PR 1c: CLI parsing and --dry-run plan generation for G2-G6 across 1x/2x RTX + 4x Spark, FP8/StridedPLE, SparkNestPush/SparkLocalMount."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)

    # Stage aliases and individual G2-G6 stage parsing.
    assert mod.parse_stages("all") == ["g2-engram", "g3-hostcache", "g4-hygiene"]
    assert mod.parse_stages("g2-g6") == [
        "g2-fidelity",
        "g3-perf",
        "g4-interference",
        "g5-fault",
        "g6-accounting",
    ]
    assert mod.parse_stages("engram-qual") == mod.parse_stages("g2-g6")
    assert mod.parse_stages("full") == list(mod.VALID_STAGES)
    assert mod.parse_stages("g2-fidelity,g5-fault,g6-accounting") == [
        "g2-fidelity",
        "g5-fault",
        "g6-accounting",
    ]

    # Exact byte-for-byte per-rank EngramColumnMap sizing (matching shipped remote_arena.rs & M2e R3).
    assert mod.expected_v41_engram_bytes_per_rank(4, "fp8") == 50_690_260_992
    assert mod.expected_v41_engram_bytes_per_rank(4, "strided-ple") == 50_690_260_992
    assert mod.expected_v41_engram_bytes_per_rank(6, "fp8") == 33_793_507_328

    # Exercise all combinations: (1x RTX + 4x Spark, 2x RTX + 4x Spark) x (fp8, strided-ple) x (sparknest, mount, both).
    for rtx_gpus, expected_locks in ((1, ["sparks", "gpu0"]), (2, ["sparks", "gpu0", "gpu1"])):
        cfg = _write_topology_config(
            tmp_path, name=f"v41-{rtx_gpus}x4.config", rtx_gpus=rtx_gpus, spark_count=4
        )
        for encoding in ("fp8", "strided-ple"):
            for fill in ("sparknest", "mount", "both"):
                out_dir = tmp_path / f"dry-{rtx_gpus}x4-{encoding}-{fill}"
                rc = mod.main(
                    [
                        "--config",
                        str(cfg),
                        "--wip",
                        "agy-570-cand",
                        "--stages",
                        "g2-g6",
                        "--engram-encoding",
                        encoding,
                        "--engram-fill",
                        fill,
                        "--nonce-seed",
                        "seed-570-matrix",
                        "--output-dir",
                        str(out_dir),
                        "--dry-run",
                    ],
                    repo_root=fake_repo,
                )
                assert rc == 0
                assert not out_dir.exists()
                plan = json.loads(capsys.readouterr().out)

                assert plan["required_locks"] == expected_locks
                assert plan["topology_summary"]["label"] == f"{rtx_gpus}xRTX+4xSpark"
                assert plan["topology_summary"]["rtx_card_class"] == "unknown"
                assert plan["topology_summary"]["encoding"] == encoding
                assert plan["topology_summary"]["eligible_for_engram_auto"] is True
                assert plan["topology_summary"]["verified_engram_cell"] is False
                assert plan["topology_summary"]["emits_unqualified_work_warning"] is True
                assert plan["topology_summary"]["expected_engram_bytes_per_rank"] == 50_690_260_992
                assert plan["wip_cargo_features"] is None

                # G2 Fidelity arms: local baseline + candidate(s) with ENABLE_BENCH=on on default build.
                expected_g2_arms = 3 if fill == "both" else 2
                assert len(plan["g2_fidelity_arms"]) == expected_g2_arms
                for arm in plan["g2_fidelity_arms"]:
                    assert "ENABLE_BENCH=on" in arm["launch_command"]
                    if arm["role"] == "candidate":
                        assert "CUTEAFD_WIP_CARGO_FEATURES" not in arm["launch_env"]
                        if arm["engram_fill"] == "mount":
                            assert arm["launch_env"]["CUTEAFD_SPARKNEST_RUN_DIR"] == "/nonexistent/remote-arena-local-mount"

                # G3 Perf plan: 21 balanced ABBA pairs for 8K prefill, 9 32K A/A launches, C1/C8/C16 decode.
                g3p = plan["g3_perf_plan"]
                assert g3p["prefill_8k_pairs_count"] == 21
                assert len(g3p["prefill_8k_pairs"]) == 21
                orders_8k = [p["order"] for p in g3p["prefill_8k_pairs"]]
                assert orders_8k.count("AB") == 11 and orders_8k.count("BA") == 10
                assert len({p["nonce_seed"] for p in g3p["prefill_8k_pairs"]}) == 21
                for p in g3p["prefill_8k_pairs"]:
                    assert p["arms"][0]["nonce_seed"] == p["arms"][1]["nonce_seed"] == p["nonce_seed"]
                assert g3p["aa_32k_launch_count"] == 9
                assert g3p["decode_concurrencies"] == [1, 8, 16]
                assert g3p["stop_bar_ratio"] == 0.95

                # G4 Interference budgets, matched local baseline arm & SSH /proc/stat probes.
                g4i = plan["g4_interference_plan"]
                assert g4i["comparison_mode"] == "matched_burst_spark_vs_local"
                assert g4i["baseline_arm"]["role"] == "baseline"
                assert g4i["baseline_arm"]["engram_placement"] == "local"
                assert g4i["baseline_arm"]["nonce_seed"] == g4i["arm"]["nonce_seed"]
                assert g4i["baseline_arm"]["launch_env"] == g4i["arm"]["launch_env"]
                assert "ENGRAM_PLACEMENT=local" in g4i["baseline_arm"]["launch_command"]
                assert g4i["budgets"]["max_decode_read_us_per_rank"] == 50.0
                assert g4i["budgets"]["max_spark_cpu_delta_pct"] == 2.0
                assert sorted(g4i["spark_cpu_probe_commands"].keys()) == [
                    "spark-0",
                    "spark-1",
                    "spark-2",
                    "spark-3",
                ]

                # G5 Fault: G5(a) kill + G5(b) real memory refusal on default build & ZERO synthetic hooks.
                g5 = plan["g5_fault_plan"]
                assert g5["g5a_mid_burst_kill"]["max_drain_ms"] == 500.0
                assert g5["g5a_mid_burst_kill"]["target_spark_host"] == "spark-3"
                g5b = g5["g5b_real_memory_refusal"]
                assert g5b["synthetic_refusal_hooks_allowed"] is False
                assert g5b["wip_cargo_features"] is None
                assert g5b["wip_build_env"] == {}
                assert "ENGRAM_PLACEMENT=auto" in g5b["arm"]["launch_command"]
                assert "CUTEAFD_WIP_CARGO_FEATURES" not in g5b["arm"]["launch_env"]
                assert g5b["occupier"]["host"] == "spark-3"
                assert "timeout" in g5b["occupier"]["launch_command"][-1]
                assert "SIGTERM" in g5b["occupier"]["launch_command"][-1]
                assert "kill -TERM" in g5b["occupier"]["cleanup_command"][-1]
                assert sorted(g5b["sibling_spark_hosts"]) == ["spark-0", "spark-1", "spark-2"]

                # G6 Accounting plan: active Spark + post-restart local + exact 4-Spark per-rank census bytes.
                g6 = plan["g6_accounting_plan"]
                assert g6["expected_engram_bytes_per_rank"] == 50_690_260_992
                assert g6["census_tolerance_bytes"] == 16 * 1024 * 1024

    # Fail-closed CLI rejections: forbidden synthetic refusal hook feature `dev-fault-hooks` in G5(b)!
    cfg_1x4 = _write_topology_config(tmp_path, name="v41-bad-hook.config", rtx_gpus=1, spark_count=4)
    bad_hook_args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg_1x4),
            "--wip",
            "agy-570",
            "--stages",
            "g5-fault",
            "--wip-cargo-features",
            "dev-fault-hooks",
            "--nonce-seed",
            "seed-bad-hook",
            "--output-dir",
            str(tmp_path / "bad-hook"),
        ]
    )
    with pytest.raises(ValueError, match="forbidden synthetic refusal hook"):
        mod.build_qual_plan(bad_hook_args, session_id="s-bad-hook", env={}, repo_root=fake_repo)

    # Reject unknown target Spark host, unsafe low safety floor, and invalid Cargo feature spelling.
    with pytest.raises(ValueError, match="invalid --wip-cargo-features"):
        mod.validate_wip_cargo_features("arbitrary-feature")
    with pytest.raises(ValueError, match="--g5-occupy-safety-floor-gib"):
        mod.build_spark_memory_occupier_commands(host="spark-0", session_id="s1", safety_floor_gib=2.0)
    with pytest.raises(ValueError, match="--g5-occupy-ttl-s"):
        mod.build_spark_memory_occupier_commands(host="spark-0", session_id="s1", ttl_s=99999)


def test_g2_fidelity_exactness_and_fail_closed_checks():
    """PR 1c G2: Standard-tier fidelity verdict (KL == 0 vs local), spec_lossless_set, cache_exact, other_bytes == 0."""
    mod = load_module()
    base_rep = _make_bench_report(kl=0.0142, engram_placement="local")
    cand_rep = _make_bench_report(kl=0.0142, engram_placement="spark")
    exact_greedy = {"prompts_matched": True, "text_exact": True, "confounded": False}
    clean_mem = mod.audit_memory_ledger(
        make_reconciliation_payload(spark_count=4, first_request_rtx_other_bytes=0),
        expected_spark_ranks=4,
        require_owners=("remote-arena/engram", "remote-arena/registration"),
    )

    ok = mod.evaluate_g2_fidelity_comparison(
        base_rep,
        cand_rep,
        greedy_comparison=exact_greedy,
        baseline_memory=clean_mem,
        candidate_memory=clean_mem,
        max_kl_delta=0.0,
    )
    assert ok["ok"] is True
    assert ok["verdict"] == "PASS"
    assert ok["kl_delta"] == 0.0
    assert ok["spec_lossless_set"]["pass"] is True
    assert ok["cache_exact"]["pass"] is True

    # Nonzero KL delta fails closed under KL == 0 expectation.
    drifted = _make_bench_report(kl=0.0143, engram_placement="spark")
    res_kl = mod.evaluate_g2_fidelity_comparison(base_rep, drifted, max_kl_delta=0.0)
    assert res_kl["ok"] is False
    assert res_kl["verdict"] == "FAIL"
    assert any("KL delta" in v for v in res_kl["violations"])

    # spec_lossless_set failure (9/10) fails closed.
    bad_spec = _make_bench_report(kl=0.0142, spec_pass=False, spec_passed=9, spec_total=10)
    res_spec = mod.evaluate_g2_fidelity_comparison(base_rep, bad_spec)
    assert res_spec["ok"] is False
    assert any("spec_lossless_set" in v for v in res_spec["violations"])

    # cache_exact failure fails closed.
    bad_cache = _make_bench_report(kl=0.0142, cache_exact_status="fail")
    res_cache = mod.evaluate_g2_fidelity_comparison(base_rep, bad_cache)
    assert res_cache["ok"] is False
    assert any("cache_exact" in v for v in res_cache["violations"])

    # Nonzero other_bytes fails closed.
    dirty_mem = mod.audit_memory_ledger(make_reconciliation_payload(spark_count=4, rtx_other_bytes=4096))
    res_mem = mod.evaluate_g2_fidelity_comparison(base_rep, cand_rep, candidate_memory=dirty_mem)
    assert res_mem["ok"] is False
    assert any("candidate memory ledger failed" in v for v in res_mem["violations"])


def test_g3_21_pair_log_diff_statistics_and_not_settled_classification():
    """PR 1c G3: 21-pair balanced log-diff stats: >=0.95x PASS, <0.95x FAIL, unclear CI -> 'not settled', text mismatch -> CONFOUNDED refusal."""
    mod = load_module()
    orders_21 = mod.build_balanced_pair_order(21, mode="abba")
    assert len(orders_21) == 21
    assert orders_21.count("AB") == 11 and orders_21.count("BA") == 10

    def _make_pairs(ratios: list[float], **overrides: Any) -> list[dict[str, Any]]:
        pairs: list[dict[str, Any]] = []
        for idx, ratio in enumerate(ratios):
            entry: dict[str, Any] = {
                "pair_index": idx,
                "order": orders_21[idx % len(orders_21)],
                "nonce_seed": f"seed-p{idx}",
                "baseline_value": 100.0,
                "candidate_value": 100.0 * ratio,
                "prompts_matched": True,
                "text_exact": True,
                "thermal_confounded": False,
                "confound_reasons": [],
                "baseline_graph_captures_delta": 0,
                "candidate_graph_captures_delta": 0,
            }
            entry.update(overrides)
            pairs.append(entry)
        return pairs

    # 1. >= 0.95x PASS: 21 pairs tightly clustered around 1.01x -> CI well above 0.95x.
    pass_ratios = [1.01 + (((i % 5) - 2) * 0.004) for i in range(21)]
    res_pass = mod.analyze_paired_log_diff(_make_pairs(pass_ratios), stop_bar_ratio=0.95, higher_is_better=True)
    assert res_pass["verdict"] == "PASS"
    assert res_pass["settled"] is True
    assert res_pass["confounded"] is False
    assert res_pass["pair_count"] == 21
    assert res_pass["order_balanced"] is True
    assert res_pass["order_counts"] == {"AB": 11, "BA": 10}
    assert res_pass["mean_log_diff"] > 0.0
    assert res_pass["ci_95_ratio"][0] >= 0.95
    assert 1.00 <= res_pass["paired_median_ratio"] <= 1.02

    # 2. < 0.95x FAIL: 21 pairs tightly clustered around 0.90x -> entire CI strictly below 0.95x.
    fail_ratios = [0.90 + (((i % 5) - 2) * 0.004) for i in range(21)]
    res_fail = mod.analyze_paired_log_diff(_make_pairs(fail_ratios), stop_bar_ratio=0.95, higher_is_better=True)
    assert res_fail["verdict"] == "FAIL"
    assert res_fail["settled"] is True
    assert res_fail["ci_95_ratio"][1] < 0.95
    assert res_fail["mean_log_diff"] < 0.0

    # 3. Unclear CI straddling 0.95x -> explicitly "not settled" (NEVER false PASS even if point estimate > 0.95!).
    noisy_ratios = [0.96 + (0.08 if i % 2 == 0 else -0.08) for i in range(21)]
    res_unclear = mod.analyze_paired_log_diff(_make_pairs(noisy_ratios), stop_bar_ratio=0.95, higher_is_better=True)
    assert res_unclear["verdict"] == "not settled"
    assert res_unclear["classification"] == "not settled"
    assert res_unclear["settled"] is False
    assert res_unclear["reason"] == "confidence_interval_straddles_stop_bar"
    assert res_unclear["ci_95_ratio"][0] < 0.95 <= res_unclear["ci_95_ratio"][1]

    # 4. Mismatched output text -> CONFOUNDED refusal even when speed looks faster!
    text_bad_pairs = _make_pairs(pass_ratios)
    text_bad_pairs[7]["text_exact"] = False
    res_text = mod.analyze_paired_log_diff(text_bad_pairs, stop_bar_ratio=0.95, higher_is_better=True)
    assert res_text["verdict"] == "CONFOUNDED"
    assert res_text["settled"] is False
    assert res_text["confounded"] is True
    assert res_text["reason"] == "generated_text_mismatch_not_like_for_like"

    # 5. Thermal-confounded pair -> "not settled" (confounded=True), never PASS!
    th_bad_pairs = _make_pairs(pass_ratios)
    th_bad_pairs[3]["thermal_confounded"] = True
    th_bad_pairs[3]["confound_reasons"] = ["candidate:gpu0:throttle_fraction(0.250>=0.100)"]
    res_th = mod.analyze_paired_log_diff(th_bad_pairs, stop_bar_ratio=0.95, higher_is_better=True)
    assert res_th["verdict"] == "not settled"
    assert res_th["settled"] is False
    assert res_th["confounded"] is True

    # 6. Nonzero steady-state CUDA graph captures -> FAIL!
    gc_bad_pairs = _make_pairs(pass_ratios)
    gc_bad_pairs[2]["candidate_graph_captures_delta"] = 1
    res_gc = mod.analyze_paired_log_diff(gc_bad_pairs, stop_bar_ratio=0.95, higher_is_better=True)
    assert res_gc["verdict"] == "FAIL"
    assert res_gc["reason"] == "nonzero_steady_state_graph_captures"

    # 7. Lower-is-better (TTFT latency) mode: 1.01x latency <= 1/0.95 (1.0526x) -> PASS; 1.12x -> FAIL.
    assert mod.analyze_paired_log_diff(_make_pairs([1.01] * 21), stop_bar_ratio=0.95, higher_is_better=False)["verdict"] == "PASS"
    assert mod.analyze_paired_log_diff(_make_pairs([1.12] * 21), stop_bar_ratio=0.95, higher_is_better=False)["verdict"] == "FAIL"


def test_g3_aa_power_analysis_matches_2026_11_30_oracle():
    """PR 1c G3: Verify pure-stdlib noncentral-t A/A power sizing reproduces 2026-11-30 8K A/A (9 / 14 / 21 pairs) and handles odd df."""
    mod = load_module()
    # Exact 2026-11-30 measured launch-median log-SDs (df=8): 3.1003%, 4.0915% (80% UB), 5.3047% (95% UB) -> 9, 14, 21 pairs.
    assert mod.aa_pairs_needed(0.031003341469918784) == 9
    assert mod.aa_pairs_needed(0.04091458561317582) == 14
    assert mod.aa_pairs_needed(0.0530472092756728) == 21

    # End-to-end 32K A/A launch matrix (including odd df: 8 launches -> df=7).
    matrix_8x4 = [
        [6.10 + 0.04 * l_idx + 0.01 * p_idx for p_idx in range(4)]
        for l_idx in range(8)
    ]
    aa = mod.compute_aa_power_analysis(matrix_8x4)
    assert aa["launches"] == 8
    assert aa["prompts_per_launch"] == 4
    assert aa["launch_effect_detected"] is True
    assert isinstance(aa["recommended_pairs_95pct_upper"], int)
    assert aa["recommended_pairs_95pct_upper"] >= aa["pairs_for_target_exact"]["as_measured"] >= 3


def test_g4_interference_thresholds_and_proc_stat_parsing():
    """PR 1c G4: Enforce <= 50 us/rank decode READ latency, < 2% Spark CPU delta, <= 5% TPOT p99 regression, and thermal checks."""
    mod = load_module()

    # /proc/stat CPU parsing & delta computation.
    before = mod.parse_proc_stat_cpu("cpu  1000 0 200 8800 0 0 0 0 0 0\ncpu0 500 0 100 4400 0 0 0 0 0 0\n")
    after = mod.parse_proc_stat_cpu("cpu  1015 0 205 9780 0 0 0 0 0 0\n")
    # delta busy = 20, delta total = 1000 -> 2.0%
    assert mod.compute_cpu_utilization_pct(before, after) == 2.0

    # mapped_tables decode read latency fallback extraction.
    st_b = {"mapped_tables": [{"cumulative": {"decode_steps": 100, "decode_stall_ns": 1_000_000}}]}
    st_a = {"mapped_tables": [{"cumulative": {"decode_steps": 200, "decode_stall_ns": 11_000_000}}]}
    # delta = 10_000_000 ns / 100 steps = 100 us/step / 4 ranks = 25.0 us/rank
    lat = mod.extract_decode_engram_read_latency_us_per_rank(st_b, st_a, spark_ranks=4)
    assert lat["us_per_rank"] == 25.0

    clean_mem = {"ok": True, "other_bytes_total": 0}
    burst_lp = {
        "mode": "burst",
        "decode_concurrency": 1,
        "decode_prompt_count": 4,
        "prefill_burst_count": 2,
        "prefill_target_tokens": 8192,
        "max_tokens": 64,
    }
    quiet = {
        "decode_read_latency_us_per_rank": 18.0,
        "spark_cpu_pct": {"spark-0": 1.0, "spark-1": 1.1, "spark-2": 0.9, "spark-3": 1.0},
        "moe_tpot_p99_ms": 10.0,
        "memory": clean_mem,
        "thermal": _make_clean_thermal(),
    }
    matched_decode_outputs = [
        {"id": "p0", "prompt_sha256": "h0", "content": "exact-answer-0", "reasoning_content": ""},
        {"id": "p1", "prompt_sha256": "h1", "content": "exact-answer-1", "reasoning_content": ""},
    ]
    local_burst = {
        "load_profile": burst_lp,
        "concurrency": 3,
        "moe_tpot_p99_ms": 20.0,
        "decode_outputs": matched_decode_outputs,
        "memory": clean_mem,
        "thermal": _make_clean_thermal(),
    }
    burst_ok = {
        "load_profile": burst_lp,
        "concurrency": 3,
        "decode_read_latency_us_per_rank": 50.0,  # exact <= 50 us/rank boundary passes
        "spark_cpu_pct": {"spark-0": 2.9, "spark-1": 2.5, "spark-2": 2.8, "spark-3": 2.99},  # max delta 1.99% < 2.0%
        "moe_tpot_p99_ms": 21.0,  # exact +5.0% boundary vs matched local_burst (20.0 ms) passes
        "decode_outputs": [dict(r) for r in matched_decode_outputs],
        "memory": clean_mem,
        "thermal": _make_clean_thermal(),
    }
    res_ok = mod.evaluate_g4_interference(quiet, burst_ok, baseline_burst_metrics=local_burst)
    assert res_ok["ok"] is True
    assert res_ok["verdict"] == "PASS"
    assert res_ok["matched_load_verified"] is True
    assert res_ok["burst_prompt_parity_ok"] is True
    assert res_ok["max_observed_spark_cpu_delta_pct"] == 1.99
    assert res_ok["moe_tpot_p99_regression_pct"] == 5.0
    assert res_ok["baseline_moe_tpot_p99_ms"] == 20.0
    assert res_ok["candidate_moe_tpot_p99_ms"] == 21.0

    # Fail closed: missing burst_prompt_parity AND decode_outputs MUST fail closed!
    res_no_parity = mod.evaluate_g4_interference(
        quiet,
        {k: v for k, v in burst_ok.items() if k != "decode_outputs"},
        baseline_burst_metrics={k: v for k, v in local_burst.items() if k != "decode_outputs"},
    )
    assert res_no_parity["verdict"] == "FAIL"
    assert res_no_parity["matched_load_verified"] is False
    assert res_no_parity["burst_prompt_parity_ok"] is False
    assert "missing G4 burst prompt/output parity evidence (fail closed)" in res_no_parity["violations"]

    # Fail closed: omitting baseline_burst_metrics MUST NOT fall back to quiet-vs-burst comparison!
    res_no_base = mod.evaluate_g4_interference(quiet, burst_ok)
    assert res_no_base["verdict"] == "FAIL"
    assert res_no_base["matched_load_verified"] is False
    assert any("missing matched-load local baseline burst metrics" in v for v in res_no_base["violations"])

    # Fail: decode READ > 50 us/rank (50.1 us/rank).
    burst_slow_read = {**burst_ok, "decode_read_latency_us_per_rank": 50.1}
    res_slow = mod.evaluate_g4_interference(quiet, burst_slow_read, baseline_burst_metrics=local_burst)
    assert res_slow["verdict"] == "FAIL"
    assert any("50.100 us/rank" in v for v in res_slow["violations"])

    # Fail: Spark CPU delta == 2.0% violates strict `< 2%` budget!
    burst_high_cpu = {
        **burst_ok,
        "spark_cpu_pct": {**burst_ok["spark_cpu_pct"], "spark-2": 2.9},  # 2.9 - 0.9 = 2.0%
    }
    res_cpu = mod.evaluate_g4_interference(quiet, burst_high_cpu, baseline_burst_metrics=local_burst)
    assert res_cpu["verdict"] == "FAIL"
    assert any("spark-2: Spark CPU delta 2.000%" in v for v in res_cpu["violations"])

    # Fail: MoE TPOT p99 regression > 5% vs matched local burst (21.1 vs 20.0 = +5.5%).
    burst_tpot = {**burst_ok, "moe_tpot_p99_ms": 21.1}
    res_tpot = mod.evaluate_g4_interference(quiet, burst_tpot, baseline_burst_metrics=local_burst)
    assert res_tpot["verdict"] == "FAIL"
    assert any("MoE TPOT p99 regression" in v for v in res_tpot["violations"])

    # Confounded: throttled thermal window marks CONFOUNDED when budgets pass.
    burst_th = {**burst_ok, "thermal": {"available": True, "confounded": True, "reasons": ["gpu0:thermal_slowdown(1.000s)"]}}
    res_th = mod.evaluate_g4_interference(quiet, burst_th, baseline_burst_metrics=local_burst)
    assert res_th["verdict"] == "CONFOUNDED"
    assert res_th["thermal_confounded"] is True


def test_g5a_mid_burst_kill_evaluation():
    """PR 1c G5(a): Mid-burst Spark kill verifies #408 drain <= 500 ms, local MappedTable failover, zero hung requests."""
    mod = load_module()
    log_sample = (
        "2026-12-10T01:00:00Z WARN Spark RemoteArena Engram read failed mid-burst; "
        "failing over explicitly to local MappedTable drain_ms=142.5\n"
        "2026-12-10T01:00:00Z ERROR RemoteArena terminal failure: peer rank 3 disconnected\n"
    )
    parsed = mod.parse_g5a_coordinator_logs(log_sample)
    assert parsed["local_failover_observed"] is True
    assert parsed["terminal_health_recorded"] is True
    assert parsed["log_drain_ms"] == 142.5

    good = {
        "fault_mode": mod.G5A_MODE_DEDICATED_ENGRAM,
        "kill_executed": True,
        "drain_ms": parsed["log_drain_ms"],
        "hung_requests": 0,
        "local_failover_observed": parsed["local_failover_observed"],
        "terminal_health_recorded": parsed["terminal_health_recorded"],
        "inflight_exact_ok": True,
    }
    assert mod.evaluate_g5a_mid_burst_kill(good)["verdict"] == "PASS"

    # Fail when drain > 500 ms, hung requests > 0, or local failover missing.
    assert mod.evaluate_g5a_mid_burst_kill({**good, "drain_ms": 500.5})["verdict"] == "FAIL"
    assert mod.evaluate_g5a_mid_burst_kill({**good, "hung_requests": 1})["verdict"] == "FAIL"
    assert mod.evaluate_g5a_mid_burst_kill({**good, "local_failover_observed": False})["verdict"] == "FAIL"
    assert mod.evaluate_g5a_mid_burst_kill({**good, "terminal_health_recorded": False})["verdict"] == "FAIL"


def test_g5b_real_memory_refusal_4_transition_verifier():
    """PR 1c G5(b) (#1712 I8 & #1715): Strict 4-transition verifier passes iff all 4 transitions hold and fails closed on every violation."""
    mod = load_module()

    def _clean_post_fallback_mem(spark_count: int = 4, *, leak_rank: int | None = None, rtx_other: int = 0) -> dict[str, Any]:
        devices: list[dict[str, Any]] = [
            {
                "device": "rtx0",
                "owners": {"device": "rtx0", "weights_bytes": 32 << 30, "workspace_bytes": 2 << 30, "kv_bytes": 48 << 30, "other_bytes": rtx_other},
            }
        ]
        for r in range(spark_count):
            allocs = (
                [{"space": "pinned", "scope": "remote-arena/engram", "bytes": 50_690_260_992}]
                if leak_rank == r
                else []
            )
            devices.append(
                {
                    "device": f"spark{r}",
                    "rank": r,
                    "owners": {"device": f"spark{r}", "weights_bytes": 60 << 30, "workspace_bytes": 512 << 20, "kv_bytes": 0, "other_bytes": 0},
                    "provenance": {"owner_ledger": {"rank": r, "runtime": {"detail": {"allocations": allocs}}}},
                }
            )
        return {"memory_reconciliation": {"schema_version": 1, "ready": {"stage": "ready", "devices": devices}}}

    good_logs = (
        "2026-12-10T02:00:01Z INFO V4.1 Spark RemoteArena admission planned "
        "engram_granted=true engram_resolved=spark engram_reason=\"auto candidate selected spark\"\n"
        "2026-12-10T02:00:15Z WARN ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark cleanup "
        "reason=rank 3 THP host arena allocation ENOMEM preloaded_bytes=0 mapped_reason=spark-engram-declined\n"
    )

    def _make_good_receipt() -> dict[str, Any]:
        return {
            "engram_placement_requested": "auto",
            "wip_cargo_features": None,
            "launch_env": {
                "CUTEAFD_BENCH_NONCE_SEED": "seed-g5b",
            },
            "occupier": {
                "host": "spark-3",
                "occupied_bytes": 80 << 30,
                "cleaned_up": True,
            },
            "coordinator_logs": good_logs,
            "memory_after_fallback": _clean_post_fallback_mem(4),
            "bench_status": {
                "settings": [
                    {"name": "engram-placement", "value": "local", "source": "resolved"},
                ]
            },
            "mapped_placement": {
                "preloaded_bytes": 0,
                "reason": "spark-engram-declined: rank 3 THP ENOMEM",
            },
            "sibling_workers_alive": {"spark-0": True, "spark-1": True, "spark-2": True},
            "serving_smoke": {"ok": True, "prompts_passed": 2, "prompts_total": 2},
        }

    # 1. PASS: all 4 transitions hold, zero synthetic hooks, real occupier cleaned up.
    res_ok = mod.verify_g5b_real_memory_refusal_receipt(
        _make_good_receipt(), expected_spark_ranks=4, target_spark_host="spark-3"
    )
    assert res_ok["ok"] is True
    assert res_ok["verdict"] == "PASS"
    assert res_ok["no_synthetic_refusal_hooks"] is True
    for tkey in (
        "t1_selected_spark_initially",
        "t2_target_spark_declined",
        "t3_siblings_released_zero_bytes",
        "t4_local_fallback_republished_and_served",
    ):
        assert res_ok["transitions"][tkey]["ok"] is True, f"{tkey} failed unexpectedly: {res_ok}"
    assert res_ok["transitions"]["t4_local_fallback_republished_and_served"]["effective_engram_placement"] == "local"
    assert res_ok["transitions"]["t4_local_fallback_republished_and_served"]["preloaded_bytes"] == 0

    # 2. FAIL CLOSED (#1715): Candidate stayed local initially (never selected Spark!).
    stayed_local = _make_good_receipt()
    stayed_local["coordinator_logs"] = (
        "2026-12-10T02:00:01Z INFO V4.1 Spark RemoteArena admission planned "
        "engram_granted=false engram_resolved=local engram_reason=\"insufficient spark leftover\"\n"
    )
    res_local = mod.verify_g5b_real_memory_refusal_receipt(stayed_local, expected_spark_ranks=4)
    assert res_local["ok"] is False
    assert res_local["verdict"] == "FAIL"
    assert res_local["transitions"]["t1_selected_spark_initially"]["ok"] is False

    # 3. FAIL CLOSED: Sibling Spark retained > 0 bytes (`remote-arena/engram` leaked!).
    leaked_sibling = _make_good_receipt()
    leaked_sibling["memory_after_fallback"] = _clean_post_fallback_mem(4, leak_rank=1)
    res_leak = mod.verify_g5b_real_memory_refusal_receipt(leaked_sibling, expected_spark_ranks=4)
    assert res_leak["ok"] is False
    assert res_leak["transitions"]["t3_siblings_released_zero_bytes"]["ok"] is False
    assert any("spark1: retained 50690260992 B" in r for r in res_leak["transitions"]["t3_siblings_released_zero_bytes"]["reasons"])

    # 4. FAIL CLOSED: Sibling Spark worker died on decline.
    dead_sibling = _make_good_receipt()
    dead_sibling["sibling_workers_alive"]["spark-2"] = False
    res_dead = mod.verify_g5b_real_memory_refusal_receipt(dead_sibling, expected_spark_ranks=4)
    assert res_dead["ok"] is False
    assert res_dead["transitions"]["t3_siblings_released_zero_bytes"]["ok"] is False

    # 5. FAIL CLOSED: `preloaded_bytes != 0` (uncharged 5.72 GiB scale preload restored on fallback!).
    bad_preload = _make_good_receipt()
    bad_preload["mapped_placement"]["preloaded_bytes"] = 6_141_803_520
    res_pre = mod.verify_g5b_real_memory_refusal_receipt(bad_preload, expected_spark_ranks=4)
    assert res_pre["ok"] is False
    assert res_pre["transitions"]["t4_local_fallback_republished_and_served"]["ok"] is False
    assert any("preloaded_bytes == 0" in r for r in res_pre["transitions"]["t4_local_fallback_republished_and_served"]["reasons"])

    # 6. FAIL CLOSED: ResolvedSettings still reported `engram-placement = spark`!
    stale_resolved = _make_good_receipt()
    stale_resolved["bench_status"]["settings"][0]["value"] = "spark"
    res_stale = mod.verify_g5b_real_memory_refusal_receipt(stale_resolved, expected_spark_ranks=4)
    assert res_stale["ok"] is False
    assert res_stale["transitions"]["t4_local_fallback_republished_and_served"]["ok"] is False
    assert any("engram-placement must be 'local'" in r for r in res_stale["transitions"]["t4_local_fallback_republished_and_served"]["reasons"])

    # 7. FAIL CLOSED: Nonzero `other_bytes` or failed serving smoke.
    bad_other = _make_good_receipt()
    bad_other["memory_after_fallback"] = _clean_post_fallback_mem(4, rtx_other=8192)
    assert mod.verify_g5b_real_memory_refusal_receipt(bad_other, expected_spark_ranks=4)["ok"] is False
    bad_smoke = _make_good_receipt()
    bad_smoke["serving_smoke"] = {"ok": False, "prompts_passed": 0, "prompts_total": 2}
    assert mod.verify_g5b_real_memory_refusal_receipt(bad_smoke, expected_spark_ranks=4)["ok"] is False

    # 8. FAIL CLOSED: Forbidden test-only synthetic refusal hook present!
    hook_rec = _make_good_receipt()
    hook_rec["launch_env"]["CUTEAFD_TEST_FORCE_ENGRAM_DECLINE"] = "1"
    res_hook = mod.verify_g5b_real_memory_refusal_receipt(hook_rec, expected_spark_ranks=4)
    assert res_hook["ok"] is False
    assert res_hook["no_synthetic_refusal_hooks"] is False

    # 9. FAIL CLOSED: Occupier cleanup not confirmed.
    no_cleanup = _make_good_receipt()
    no_cleanup["occupier"]["cleaned_up"] = False
    assert mod.verify_g5b_real_memory_refusal_receipt(no_cleanup, expected_spark_ranks=4)["ok"] is False


def test_g6_exact_memory_accounting_and_leak_detector():
    """PR 1c G6: Exact coordinator GPU/host + Spark other_bytes == 0, RemoteArenaTelemetryGuard census, zero post-shutdown retention, and leak detection."""
    mod = load_module()
    expected_4spark = mod.expected_v41_engram_bytes_per_rank(4, "fp8")
    assert expected_4spark == 50_690_260_992

    def _build_g6_payload(
        *,
        active: bool,
        spark_engram_bytes: int | None = None,
        rtx_other: int = 0,
        host_other: int = 0,
        pinned_tracked: int = 220 << 20,
        include_scratch: bool | None = None,
    ) -> dict[str, Any]:
        use_scratch = active if include_scratch is None else include_scratch
        allocs = (
            [
                {"space": "pinned", "scope": "remote-arena/engram", "bytes": spark_engram_bytes or expected_4spark},
                {"space": "pinned", "scope": "remote-arena/registration", "bytes": 4 << 20},
            ]
            if active
            else (
                [{"space": "pinned", "scope": "remote-arena/engram", "bytes": spark_engram_bytes}]
                if spark_engram_bytes
                else []
            )
        )
        base = make_reconciliation_payload(
            spark_count=4,
            rtx_other_bytes=rtx_other,
            spark_allocs=allocs,
            first_request_rtx_other_bytes=rtx_other,
            pinned_tracked=pinned_tracked,
        )
        scopes: dict[str, int] = {"v41/engram-row-cache": 161 << 20}
        if use_scratch:
            scopes["v41/engram-uncached-scratch"] = 50 << 20
        base["pinned"]["scopes"] = scopes
        base["host_admission"] = {"other_bytes": host_other, "preloaded_bytes": 0}
        return base

    active_b = _build_g6_payload(active=True)
    active_a = _build_g6_payload(active=True)
    post_local = _build_g6_payload(active=False)
    idle_ok = {"clean": True, "local_leftover_containers": [], "spark_leftover_containers": {}, "gpu_leftover_cuteafd_apps": []}

    ok_cycle = mod.evaluate_g6_accounting_cycle(
        active_b,
        active_a,
        post_local,
        expected_spark_ranks=4,
        expected_engram_bytes_per_rank=expected_4spark,
        active_mapped_placement={"preloaded_bytes": 0},
        post_mapped_placement={"preloaded_bytes": 0},
        post_run_idle=idle_ok,
    )
    assert ok_cycle["ok"] is True
    assert ok_cycle["verdict"] == "PASS"

    # Fail: nonzero host_admission other_bytes.
    bad_host = _build_g6_payload(active=True, host_other=4096)
    res_host = mod.audit_g6_memory_accounting(bad_host, mode="spark", expected_spark_ranks=4)
    assert res_host["ok"] is False
    assert any("host_admission: forbidden nonzero other_bytes=4096" in v for v in res_host["violations"])

    # Fail: census exceeds 16 MiB tolerance.
    bad_census = _build_g6_payload(active=True, spark_engram_bytes=expected_4spark + (32 << 20))
    res_census = mod.audit_g6_memory_accounting(
        bad_census,
        mode="spark",
        expected_spark_ranks=4,
        expected_engram_bytes_per_rank=expected_4spark,
    )
    assert res_census["ok"] is False
    assert any("differs from expected" in v for v in res_census["violations"])

    # Fail: pinned RAM leak across requests.
    leaked_after = _build_g6_payload(active=True, pinned_tracked=(220 << 20) + 8192)
    res_leak = mod.evaluate_g6_accounting_cycle(
        active_b,
        leaked_after,
        post_local,
        expected_spark_ranks=4,
        expected_engram_bytes_per_rank=expected_4spark,
        leak_tolerance_bytes=0,
    )
    assert res_leak["ok"] is False
    assert any("pinned host tracked bytes grew" in v for v in res_leak["violations"])

    # Fail: retained Engram bytes on Sparks after shutdown/fallback.
    retained_post = _build_g6_payload(active=False, spark_engram_bytes=2 << 20)
    res_ret = mod.evaluate_g6_accounting_cycle(
        active_b,
        active_a,
        retained_post,
        expected_spark_ranks=4,
        expected_engram_bytes_per_rank=expected_4spark,
    )
    assert res_ret["ok"] is False
    assert any("leaked 2097152 B" in v for v in res_ret["violations"])

    # Fail: retained coordinator uncached scratch after fallback.
    scratch_post = _build_g6_payload(active=False, include_scratch=True)
    res_scratch = mod.audit_g6_memory_accounting(scratch_post, mode="local_fallback", expected_spark_ranks=4)
    assert res_scratch["ok"] is False
    assert any("v41/engram-uncached-scratch" in v for v in res_scratch["violations"])


def test_e2e_not_settled_verdict_never_exits_zero(tmp_path: Path):
    """PR 1c: A G3 'not settled' verdict propagates to overall_verdict='not settled' and non-zero CLI exit code."""
    mod = load_module()
    cfg = _write_topology_config(tmp_path, name="v41-ns.config", rtx_gpus=1, spark_count=4)
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    out_dir = tmp_path / "ns-out"

    orig_g3 = mod.run_g3_perf_stage
    orig_gpu_inv = mod.query_gpu_inventory

    def fake_g3_not_settled(plan, client, tracker, **kwargs):
        return {
            "stage": "g3-perf",
            "verdict": "not settled",
            "topology": plan.topology_summary,
            "stop_bar_ratio": 0.95,
            "cells": {
                "prefill_8k": {
                    "cell": "prefill_8k",
                    "statistics": {
                        "verdict": "not settled",
                        "settled": False,
                        "pair_count": 21,
                        "order_counts": {"AB": 11, "BA": 10},
                        "mean_log_diff": -0.02,
                        "geom_mean_ratio": 0.9802,
                        "paired_median_ratio": 0.9810,
                        "ci_95_ratio": [0.9210, 1.0432],
                    },
                }
            },
        }

    mod.run_g3_perf_stage = fake_g3_not_settled
    mod.query_gpu_inventory = lambda **kwargs: []
    try:
        rc = mod.main(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-ns",
                "--stages",
                "g3-perf",
                "--nonce-seed",
                "seed-ns-570",
                "--allow-unleased",
                "--output-dir",
                str(out_dir),
            ],
            repo_root=fake_repo,
        )
    finally:
        mod.run_g3_perf_stage = orig_g3
        mod.query_gpu_inventory = orig_gpu_inv

    assert rc == 1
    res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert res["overall_verdict"] == "not settled"
    report = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "`not settled`" in report
    assert (out_dir / "SHA256SUMS").is_file()


def test_e2e_mocked_g2_fidelity_g5_fault_and_g6_accounting_with_occupier_cleanup(tmp_path: Path):
    """PR 1c E2E: Exercises mocked HTTP + subprocess + occupier Popen for g2-fidelity, g5-fault (a+b), g6-accounting, plus cleanup on failure."""
    import io

    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)

    # Extend a lightweight local HTTP server supporting /health, /v1/models, /v1/stats, /v1/memory,
    # /v1/thermal, /v1/bench/status, /v1/bench/runs, and /v1/chat/completions.
    srv_state: dict[str, Any] = {
        "mode": "local",
        "engram_placement": "local",
        "preloaded_bytes": 0,
        "health_code": 200,
        "run_counter": 0,
    }

    def _mem_payload() -> dict[str, Any]:
        active = srv_state["mode"] == "spark"
        allocs = (
            [
                {"space": "pinned", "scope": "remote-arena/engram", "bytes": 50_690_260_992},
                {"space": "pinned", "scope": "remote-arena/registration", "bytes": 4 << 20},
            ]
            if active
            else []
        )
        base = make_reconciliation_payload(
            spark_count=4,
            rtx_other_bytes=0,
            spark_allocs=allocs,
            first_request_rtx_other_bytes=0,
            pinned_tracked=220 << 20,
        )
        scopes: dict[str, int] = {"v41/engram-row-cache": 161 << 20}
        if active:
            scopes["v41/engram-uncached-scratch"] = 50 << 20
        base["pinned"]["scopes"] = scopes
        base["host_admission"] = {"other_bytes": 0, "preloaded_bytes": srv_state["preloaded_bytes"]}
        return base

    class BenchMockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(srv_state["health_code"], {"status": "ok" if srv_state["health_code"] == 200 else "terminal"})
            elif path == "/v1/models":
                self._send_json(200, {"data": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}]})
            elif path == "/v1/memory":
                self._send_json(200, _mem_payload())
            elif path == "/v1/stats":
                payload = _mem_payload()
                payload["graph_captures"] = 0
                self._send_json(200, payload)
            elif path == "/v1/bench/status":
                self._send_json(
                    200,
                    {
                        "active": None,
                        "settings": [
                            {"name": "engram-placement", "value": srv_state["engram_placement"], "source": "resolved"}
                        ],
                    },
                )
            elif path.startswith("/v1/bench/runs/"):
                self._send_json(
                    200,
                    _make_bench_report(
                        kl=0.0142,
                        engram_placement=srv_state["engram_placement"],
                        preloaded_bytes=srv_state["preloaded_bytes"],
                        mapped_reason="spark-engram-declined: rank 3 THP ENOMEM"
                        if srv_state["mode"] == "fallback"
                        else "ok",
                    ),
                )
            elif path == "/v1/thermal":
                self._send_json(
                    200,
                    {
                        "now_s": 100.0,
                        "available": True,
                        "window": {
                            "from_s": 80.0,
                            "to_s": 100.0,
                            "seconds": 20.0,
                            "governor_name": "gpu-powerd",
                            "gpus": [
                                {
                                    "index": 0,
                                    "uuid": "GPU-570-TEST",
                                    "pci_bus_id": "0000:11:00.0",
                                    "samples": 20,
                                    "covered_s": 20.0,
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
                                    "temperature_c": {"max": 62.0},
                                }
                            ],
                        },
                    },
                )
            else:
                self._send_json(404, {"error": "unknown"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if path == "/v1/bench/runs":
                srv_state["run_counter"] += 1
                self._send_json(202, {"id": f"run-{srv_state['run_counter']}"})
                return
            key = json.dumps(body["messages"], sort_keys=True)
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
            self._send_json(
                200,
                {
                    "choices": [
                        {
                            "message": {"content": f"reply-{digest[:12]}", "reasoning_content": ""},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 12, "prompt_cache_hit_tokens": 0},
                    "ttft_s": 0.05,
                    "decode_s": 0.10,
                },
            )

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server(("127.0.0.1", 0), BenchMockHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    cfg = _write_topology_config(
        tmp_path, name="v41-e2e-570.config", rtx_gpus=1, spark_count=4, port=srv.server_address[1]
    )

    occupier_cleanups: list[list[str]] = []
    occupier_terminated = {"called": False}

    class FakeOccupierProc:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.stdout = io.StringIO(
                json.dumps(
                    {
                        "status": "occupied",
                        "pid": 42424,
                        "occupied_bytes": 80 << 30,
                        "mem_available_before_bytes": 115 << 30,
                        "mem_available_after_bytes": 35 << 30,
                    }
                )
                + "\n"
            )

        def terminate(self):
            occupier_terminated["called"] = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            occupier_terminated["called"] = True

    def fake_run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        joined = " ".join(cmd_list)
        if cmd_list[0].endswith("run.sh"):
            srv_state["health_code"] = 200
            if "ENGRAM_PLACEMENT=auto" in joined:
                srv_state["mode"] = "fallback"
                srv_state["engram_placement"] = "local"
                srv_state["preloaded_bytes"] = 0
            elif "ENGRAM_PLACEMENT=spark" in joined:
                srv_state["mode"] = "spark"
                srv_state["engram_placement"] = "spark"
                srv_state["preloaded_bytes"] = 0
            else:
                srv_state["mode"] = "local"
                srv_state["engram_placement"] = "local"
                srv_state["preloaded_bytes"] = 0
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                "== starting native Spark experts ==\n== starting native RTX coordinator ==\nstarted\n",
                "",
            )
        if cmd_list[0] == "ssh" and "docker kill " in cmd_list[-1]:
            srv_state["health_code"] = 503
            return subprocess.CompletedProcess(cmd_list, 0, "killed\n", "")
        if cmd_list[0] == "ssh" and "cuteafd-qual-memocc-" in cmd_list[-1]:
            occupier_cleanups.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if cmd_list[0] == "ssh" and "docker inspect" in cmd_list[-1]:
            return subprocess.CompletedProcess(cmd_list, 0, "true\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            if srv_state["mode"] == "fallback":
                return subprocess.CompletedProcess(
                    cmd_list,
                    0,
                    (
                        "INFO V4.1 Spark RemoteArena admission planned engram_granted=true engram_resolved=spark\n"
                        "WARN ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark cleanup "
                        "reason=rank 3 THP host arena ENOMEM preloaded_bytes=0 mapped_reason=spark-engram-declined\n"
                    ),
                    "",
                )
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                (
                    "WARN Spark RemoteArena Engram read failed mid-burst; failing over explicitly to local MappedTable drain_ms=95.2\n"
                    "ERROR RemoteArena terminal failure: rank 3 closed\n"
                ),
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    out_dir = tmp_path / "e2e-570-out"
    try:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-e2e",
                "--stages",
                "g2-fidelity,g5-fault,g6-accounting",
                "--engram-encoding",
                "strided-ple",
                "--nonce-seed",
                "e2e-seed-570",
                "--g2-prompts",
                "2",
                "--base-url",
                base_url,
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_qual_plan(args, session_id="e2e-570-sess", env={}, repo_root=fake_repo)
        results = mod.run_qualification(
            plan,
            repo_root=fake_repo,
            run_subprocess=fake_run,
            popen_factory=FakeOccupierProc,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert results["overall_verdict"] == "PASS"
    assert results["stages"]["g2-fidelity"]["verdict"] == "PASS"
    assert results["stages"]["g5-fault"]["verdict"] == "PASS"
    assert results["stages"]["g6-accounting"]["verdict"] == "PASS"
    assert occupier_terminated["called"] is True
    assert len(occupier_cleanups) == 1

    for fname in ("manifest.json", "g2-fidelity.json", "g5-fault.json", "g6-accounting.json", "results.json", "REPORT.md", "SHA256SUMS"):
        assert (out_dir / fname).is_file(), f"missing {fname}"
    report = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "G2 — Exactness & Standard-Tier Fidelity (`PASS`)" in report
    assert "G5 — Fault Injection & Real Memory-Occupancy Refusal (`PASS`)" in report
    assert "G6 — Exact Memory Accounting & Leak Check (`PASS`)" in report
    assert "`t1_selected_spark_initially`: `PASS`" in report
    assert "`t4_local_fallback_republished_and_served`: `PASS`" in report


def test_r3_f1_g5a_tracks_non_timeout_failures_and_bounded_hangs(tmp_path: Path):
    """OCR #1730 R3 Finding #1: G5(a) must never swallow non-timeout exceptions and must enforce a bounded deadline."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f1.config", rtx_gpus=1, spark_count=4)

    # Unit-level: evaluate_g5a_mid_burst_kill fails closed on failed_requests or hung_requests.
    base_good = {
        "fault_mode": mod.G5A_MODE_DEDICATED_ENGRAM,
        "kill_executed": True,
        "drain_ms": 80.0,
        "hung_requests": 0,
        "failed_requests": [],
        "local_failover_observed": True,
        "terminal_health_recorded": True,
        "inflight_exact_ok": True,
    }
    assert mod.evaluate_g5a_mid_burst_kill(base_good)["verdict"] == "PASS"
    res_failed = mod.evaluate_g5a_mid_burst_kill(
        {**base_good, "failed_requests": ["p0: HTTPError: HTTP Error 500: Internal Server Error"]}
    )
    assert res_failed["verdict"] == "FAIL"
    assert any("expected zero failed requests" in v for v in res_failed["violations"])
    res_bad_type = mod.evaluate_g5a_mid_burst_kill({**base_good, "failed_requests": "not-a-list"})
    assert res_bad_type["verdict"] == "FAIL"
    assert any("invalid failed_requests payload" in v for v in res_bad_type["violations"])

    def _make_g5a_plan(out_name: str, req_timeout_s: float = 0.25):
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-f1",
                "--stages",
                "g5-fault",
                "--g5-subtests",
                "kill",
                "--g2-prompts",
                "2",
                "--request-timeout-s",
                str(req_timeout_s),
                "--nonce-seed",
                "seed-f1",
                "--output-dir",
                str(tmp_path / out_name),
            ]
        )
        return mod.build_qual_plan(args, session_id=f"sess-{out_name}", env={}, repo_root=fake_repo)

    def _fake_subproc(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                (
                    "WARN Spark RemoteArena Engram read failed mid-burst; failing over explicitly to local MappedTable drain_ms=55.0\n"
                    "ERROR RemoteArena terminal failure: peer disconnected\n"
                ),
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    # Subcase A: non-timeout exceptions (HTTP 500 / ConnectionResetError) are recorded in failed_requests and fail closed.
    class FailingBurstClient:
        def __init__(self) -> None:
            self._calls = 0
            self._lock = threading.Lock()

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            with self._lock:
                self._calls += 1
                n = self._calls
            if n == 1:
                return {"content": "baseline-ok", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.02, "completion_tokens": 4}
            if n == 2:
                raise ConnectionResetError("connection reset by peer")
            raise urllib.error.HTTPError("http://127.0.0.1/v1/chat/completions", 503, "Service Unavailable", {}, None)

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            return 503, "terminal"

    plan_err = _make_g5a_plan("f1-errors", req_timeout_s=2.0)
    tracker_err = mod.TeardownTracker(run_subprocess=_fake_subproc)
    res_err = mod.run_g5_fault_stage(plan_err, FailingBurstClient(), tracker_err, run_subprocess=_fake_subproc)
    sub_err = res_err["subtests"]["g5a_mid_burst_kill"]
    assert res_err["verdict"] == "FAIL"
    assert sub_err["receipt"]["hung_requests"] == 0
    assert len(sub_err["receipt"]["failed_requests"]) == 2
    assert any("ConnectionResetError" in f for f in sub_err["receipt"]["failed_requests"])
    assert any("HTTPError" in f for f in sub_err["receipt"]["failed_requests"])
    assert sub_err["evaluation"]["verdict"] == "FAIL"

    # Subcase B: blocked hung request + socket.timeout both count in hung_requests within bounded deadline (no pool hang!).
    release_hung = threading.Event()

    class HangingBurstClient:
        def __init__(self) -> None:
            self._calls = 0
            self._lock = threading.Lock()

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            with self._lock:
                self._calls += 1
                n = self._calls
            if n == 1:
                return {"content": "baseline-ok", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.02, "completion_tokens": 4}
            if n == 2:
                raise urllib.error.URLError(socket.timeout("timed out"))
            # Block far longer than plan.request_timeout_s to verify bounded deadline returns without blocking on pool exit.
            release_hung.wait(timeout=15.0)
            return {"content": "too-late", "reasoning_content": "", "ttft_s": 10.0, "decode_s": 1.0, "completion_tokens": 4}

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            return 503, "terminal"

    plan_hang = _make_g5a_plan("f1-hang", req_timeout_s=0.08)
    tracker_hang = mod.TeardownTracker(run_subprocess=_fake_subproc)
    t0 = time.monotonic()
    try:
        res_hang = mod.run_g5_fault_stage(plan_hang, HangingBurstClient(), tracker_hang, run_subprocess=_fake_subproc)
    finally:
        release_hung.set()
    elapsed = time.monotonic() - t0
    sub_hang = res_hang["subtests"]["g5a_mid_burst_kill"]
    assert elapsed < 3.0, f"G5(a) hung past bounded deadline ({elapsed:.2f}s)"
    assert res_hang["verdict"] == "FAIL"
    assert sub_hang["receipt"]["hung_requests"] == 2
    assert sub_hang["receipt"]["failed_requests"] == []
    assert sub_hang["evaluation"]["verdict"] == "FAIL"


def test_r3_f2_g5a_terminal_health_rejects_none_and_requires_explicit_signal(tmp_path: Path):
    """OCR #1730 R3 Finding #2: health_code=None is NOT unhealthy terminal proof; explicit terminal_health_recorded is required."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f2.config", rtx_gpus=1, spark_count=4)

    # Unit-level: terminal_health_recorded=False MUST FAIL even if health_post_kill_unhealthy=True or status=None/503.
    base = {
        "fault_mode": mod.G5A_MODE_DEDICATED_ENGRAM,
        "kill_executed": True,
        "drain_ms": 60.0,
        "hung_requests": 0,
        "failed_requests": [],
        "local_failover_observed": True,
        "terminal_health_recorded": False,
        "inflight_exact_ok": True,
    }
    res_none = mod.evaluate_g5a_mid_burst_kill(
        {**base, "health_post_kill_status": None, "health_post_kill_unhealthy": True}
    )
    assert res_none["verdict"] == "FAIL"
    assert res_none["terminal_health_recorded"] is False
    assert res_none["health_post_kill_unhealthy"] is False

    res_503_no_log = mod.evaluate_g5a_mid_burst_kill(
        {**base, "health_post_kill_status": 503, "health_post_kill_unhealthy": True}
    )
    assert res_503_no_log["verdict"] == "FAIL"
    assert res_503_no_log["terminal_health_recorded"] is False
    assert res_503_no_log["health_post_kill_unhealthy"] is True

    # Stage-level: connection failure (health_code=None) without terminal log line sets health_post_kill_unhealthy=False and FAILS.
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-f2",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "kill",
            "--g2-prompts",
            "2",
            "--nonce-seed",
            "seed-f2",
            "--output-dir",
            str(tmp_path / "f2-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-f2", env={}, repo_root=fake_repo)

    class HealthNoneClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            return {"content": "same", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 2}

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            return None, "URLError: [Errno 111] Connection refused"

    def _logs_without_terminal(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                "WARN Spark RemoteArena Engram read failed mid-burst; failing over explicitly to local MappedTable drain_ms=42.0\n",
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker = mod.TeardownTracker(run_subprocess=_logs_without_terminal)
    res = mod.run_g5_fault_stage(plan, HealthNoneClient(), tracker, run_subprocess=_logs_without_terminal)
    sub = res["subtests"]["g5a_mid_burst_kill"]
    assert sub["receipt"]["health_post_kill_status"] is None
    assert sub["receipt"]["health_post_kill_unhealthy"] is False
    assert sub["receipt"]["terminal_health_recorded"] is False
    assert sub["evaluation"]["verdict"] == "FAIL"
    assert res["verdict"] == "FAIL"


def test_r3_f3_g5b_occupier_readiness_timeout_and_stderr_file_redirect(tmp_path: Path):
    """OCR #1730 R3 Finding #3: G5(b) occupier readiness read uses a bounded timeout and redirects stderr to a file (not PIPE)."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f3.config", rtx_gpus=1, spark_count=4)

    # Unit check on _read_line_with_timeout.
    import io

    line, timed_out = mod._read_line_with_timeout(io.StringIO('{"status":"occupied"}\n'), 1.0)
    assert timed_out is False and line == '{"status":"occupied"}\n'

    block_ev = threading.Event()

    class BlockingStdout:
        def readline(self) -> str:
            block_ev.wait(timeout=15.0)
            return ""

        def close(self) -> None:
            block_ev.set()

    t0 = time.monotonic()
    line2, timed_out2 = mod._read_line_with_timeout(BlockingStdout(), 0.05)
    block_ev.set()
    assert timed_out2 is True and line2 is None
    assert (time.monotonic() - t0) < 2.0

    # Stage check on run_g5_fault_stage (G5b): stalled occupier times out cleanly, kills process, runs remote cleanup, redirects stderr to file.
    out_dir = tmp_path / "f3-out"
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-f3",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "memory-refusal",
            "--nonce-seed",
            "seed-f3",
            "--output-dir",
            str(out_dir),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-f3", env={}, repo_root=fake_repo)

    stall_ev = threading.Event()
    launch_release = threading.Event()
    observed: dict[str, Any] = {
        "killed": False,
        "stderr_is_pipe": None,
        "stderr_name": None,
        "launch_called": False,
        "launch_terminated": False,
        "cleanup_called": False,
    }

    class FakeStreamingLaunchProc:
        def __init__(self, cmd, **kwargs):
            observed["launch_called"] = True
            observed["launch_start_new_session"] = kwargs.get("start_new_session")
            bdir = Path((kwargs.get("env") or {})[mod.G5B_POST_PROBE_BARRIER_ENV])
            observed["barrier_dir"] = bdir
            (bdir / "ready").write_text("1234\n", encoding="utf-8")
            self.returncode: int | None = None

            class _LaunchStream:
                def __init__(self_s):
                    self_s._lines = [
                        mod.G5B_POST_PROBE_BARRIER_MARKER + "\n",
                    ]
                    self_s._idx = 0

                def __iter__(self_s):
                    return self_s

                def __next__(self_s) -> str:
                    if self_s._idx < len(self_s._lines):
                        ln = self_s._lines[self_s._idx]
                        self_s._idx += 1
                        return ln
                    launch_release.wait(timeout=15.0)
                    raise StopIteration

                def close(self_s) -> None:
                    launch_release.set()

            self.stdout = _LaunchStream()

        def poll(self):
            return self.returncode

        def terminate(self):
            observed["launch_terminated"] = True
            self.returncode = -15
            launch_release.set()

        def kill(self):
            observed["launch_terminated"] = True
            self.returncode = -9
            launch_release.set()

        def wait(self, timeout=None):
            launch_release.wait(timeout=timeout)
            return 0 if self.returncode is None else self.returncode

    class StalledOccupierProc:
        def __init__(self, cmd, **kwargs):
            stderr_arg = kwargs.get("stderr")
            observed["stderr_is_pipe"] = stderr_arg == subprocess.PIPE
            observed["stderr_name"] = getattr(stderr_arg, "name", None)
            if hasattr(stderr_arg, "write"):
                stderr_arg.write("simulated ssh warning on stderr\n")
                stderr_arg.flush()

            class _StalledStream:
                def readline(self_s) -> str:
                    stall_ev.wait(timeout=15.0)
                    return ""

                def close(self_s) -> None:
                    stall_ev.set()

            self.stdout = _StalledStream()

        def terminate(self):
            stall_ev.set()

        def kill(self):
            observed["killed"] = True
            stall_ev.set()

        def wait(self, timeout=None):
            return -9

    def _fake_subproc(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "cuteafd-qual-memocc-" in cmd_list[-1]:
            observed["cleanup_called"] = True
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    class UnusedClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            raise AssertionError("server readiness should not be awaited when occupier readiness timed out")

    tracker = mod.TeardownTracker(run_subprocess=_fake_subproc)
    t_start = time.monotonic()
    try:
        res = mod.run_g5_fault_stage(
            plan,
            UnusedClient(),
            tracker,
            run_subprocess=_fake_subproc,
            popen_factory=StalledOccupierProc,
            launch_popen_factory=FakeStreamingLaunchProc,
            occupier_ready_timeout_s=0.05,
        )
    finally:
        stall_ev.set()
        launch_release.set()
    elapsed = time.monotonic() - t_start

    assert elapsed < 3.0, f"G5(b) occupier readiness blocked past timeout ({elapsed:.2f}s)"
    assert observed["stderr_is_pipe"] is False
    assert observed["stderr_name"] == str(out_dir / "g5b-occupier-stderr.log")
    assert observed["launch_called"] is True
    assert observed["launch_start_new_session"] is True
    assert observed["launch_terminated"] is True
    assert not observed["barrier_dir"].exists()
    assert observed["killed"] is True
    assert observed["cleanup_called"] is True
    sub = res["subtests"]["g5b_real_memory_refusal"]
    assert sub["receipt"]["occupier"]["launched_after_probe"] is True
    assert sub["receipt"]["occupier"]["barrier_engaged"] is True
    assert sub["receipt"]["occupier"]["barrier_acknowledged"] is False
    assert sub["receipt"]["occupier"]["ready_timed_out"] is True
    assert sub["receipt"]["occupier"]["cleaned_up"] is True
    assert "simulated ssh warning" in sub["receipt"]["occupier"].get("stderr_tail", "")
    assert sub["evaluation"]["verdict"] == "FAIL"
    assert any("readiness timed out" in v for v in sub["evaluation"]["violations"])
    assert res["verdict"] == "FAIL"


def test_r3_f4_g5b_occupier_uses_private_mktemp_dir_and_validates_process_before_kill():
    """OCR #1730 R3 Finding #4: G5(b) occupier uses a private mode-0700 mktemp dir with O_EXCL and verifies UID + cmdline marker before kill."""
    mod = load_module()
    launch1, cleanup1, pid1 = mod.build_spark_memory_occupier_commands(
        host="spark-3", session_id="shared-sess", occupy_gib=0.001, safety_floor_gib=8.0, ttl_s=15
    )
    launch2, cleanup2, pid2 = mod.build_spark_memory_occupier_commands(
        host="spark-3", session_id="shared-sess", occupy_gib=0.001, safety_floor_gib=8.0, ttl_s=15
    )
    # Unguessable per-run private directory template (never fixed predictable /tmp/<sess>.pid).
    assert pid1 != pid2
    assert ".XXXXXX/occupier.pid" in pid1
    assert pid1 != "/tmp/cuteafd-qual-memocc-shared-sess.pid"
    assert "mktemp -d" in launch1[-1]
    assert "chmod 700" in launch1[-1]
    assert "O_EXCL" in launch1[-1] and "O_NOFOLLOW" in launch1[-1]
    assert "[ ! -L " in cleanup1[-1]
    assert "stat -c '%u'" in cleanup1[-1]
    assert "/proc/$pid/cmdline" in cleanup1[-1]
    assert "grep -Fq" in cleanup1[-1]

    # Live local execution of the generated remote shell snippet (without SSH) verifying 0700 dir, 0600 files,
    # safe cleanup termination, and refusal to kill an unrelated process whose PID was placed in occupier.pid.
    proc = subprocess.Popen(
        ["bash", "-c", launch1[-1]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    run_dir: Path | None = None
    try:
        ready_line, timed_out = mod._read_line_with_timeout(proc.stdout, 10.0)
        assert timed_out is False, f"local occupier helper timed out: stderr={proc.stderr.read() if proc.stderr else ''}"
        info = json.loads((ready_line or "").strip())
        assert info["status"] == "occupied"
        run_dir = Path(info["run_dir"])
        pid_path = Path(info["pid_file"])
        state_path = run_dir / "state.json"
        marker = info["marker"]
        assert run_dir.is_dir() and not run_dir.is_symlink()
        assert stat.S_IMODE(os.lstat(run_dir).st_mode) == 0o700
        assert os.lstat(run_dir).st_uid == os.getuid()
        assert stat.S_IMODE(os.lstat(pid_path).st_mode) == 0o600
        assert stat.S_IMODE(os.lstat(state_path).st_mode) == 0o600

        # Cleanup script terminates the genuine occupier and removes the private directory.
        rc_clean = subprocess.run(["bash", "-c", cleanup1[-1]], capture_output=True, text=True, timeout=15, check=False)
        assert rc_clean.returncode == 0
        proc.wait(timeout=10)
        assert not run_dir.exists()

        # Negative test: spoofed PID pointing to an unrelated process (without marker in /proc/$pid/cmdline) is NOT killed!
        unrelated = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        spoof_dir = Path(f"/tmp/{marker}.spoof")
        try:
            spoof_dir.mkdir(mode=0o700, exist_ok=True)
            (spoof_dir / "occupier.pid").write_text(f"{unrelated.pid}\n", encoding="utf-8")
            rc_spoof = subprocess.run(["bash", "-c", cleanup1[-1]], capture_output=True, text=True, timeout=15, check=False)
            assert rc_spoof.returncode == 0
            assert unrelated.poll() is None, "cleanup script must NOT kill unrelated process missing per-run marker!"
            assert not spoof_dir.exists()
        finally:
            unrelated.terminate()
            try:
                unrelated.wait(timeout=5)
            except Exception:
                unrelated.kill()
            if spoof_dir.exists():
                for child in spoof_dir.iterdir():
                    child.unlink(missing_ok=True)
                spoof_dir.rmdir()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if run_dir is not None and run_dir.exists():
            subprocess.run(["bash", "-c", cleanup1[-1]], capture_output=True, text=True, timeout=10, check=False)


def test_r3_f5_engram_encoding_maps_explicitly_to_verified_row_bytes():
    """OCR #1730 R3 Finding #5: encoding maps explicitly to verified Rust row bytes (fp8/strided-ple=264, nvfp4=144)."""
    mod = load_module()
    assert mod.ENGRAM_FP8_ROW_BYTES == 264
    assert mod.ENGRAM_NVFP4_ROW_BYTES == 144
    assert mod.ENGRAM_ENCODING_ROW_BYTES == {"fp8": 264, "strided-ple": 264, "nvfp4": 144}

    # Both fp8 (paired 256+8) and strided-ple (fp8_row_interleaved_v1 U8[264]) produce exact 264 B/row LPT census.
    assert mod.expected_v41_engram_bytes_per_rank(4, "fp8") == 50_690_260_992
    assert mod.expected_v41_engram_bytes_per_rank(4, "strided-ple") == 50_690_260_992
    assert mod.expected_v41_engram_bytes_per_rank(6, "fp8") == 33_793_507_328
    assert mod.expected_v41_engram_bytes_per_rank(6, "strided-ple") == 33_793_507_328

    # nvfp4 (128 weight + 16 scale = 144 B/row) maps distinctly to its smaller 2 MiB-aligned LPT census.
    nv4_4 = mod.expected_v41_engram_bytes_per_rank(4, "nvfp4")
    nv4_6 = mod.expected_v41_engram_bytes_per_rank(6, "nvfp4")
    assert nv4_4 == 27_648_851_968
    assert nv4_6 == 18_433_966_080
    assert nv4_4 % mod.REMOTE_ARENA_THP_BYTES == 0
    assert nv4_6 % mod.REMOTE_ARENA_THP_BYTES == 0
    assert nv4_4 < mod.expected_v41_engram_bytes_per_rank(4, "fp8")

    # Unknown encoding fails closed.
    with pytest.raises(ValueError, match="unsupported Engram encoding"):
        mod.expected_v41_engram_bytes_per_rank(4, "int8")


def test_r3_f6_g2_fidelity_folds_thermal_confounded_into_verdict(tmp_path: Path):
    """OCR #1730 R3 Finding #6: thermally confounded G2 window must report CONFOUNDED (never PASS), and FAIL overrides CONFOUNDED."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f6.config", rtx_gpus=1, spark_count=4)

    def _run_g2_case(*, cand_kl: float, sw_thermal_s: float, out_name: str) -> dict[str, Any]:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-f6",
                "--stages",
                "g2-fidelity",
                "--engram-fill",
                "sparknest",
                "--g2-prompts",
                "1",
                "--nonce-seed",
                "seed-f6",
                "--output-dir",
                str(tmp_path / out_name),
            ]
        )
        plan = mod.build_qual_plan(args, session_id=f"sess-{out_name}", env={}, repo_root=fake_repo)
        state = {"is_spark": False}

        def _fake_subproc(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0].endswith("run.sh"):
                state["is_spark"] = "ENGRAM_PLACEMENT=spark" in " ".join(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

        class FakeG2Client:
            def wait_ready(self, timeout_s: float = 10.0) -> None:
                return None

            def get_model_id(self) -> str:
                return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

            def get_memory_snapshot(self) -> dict[str, Any]:
                allocs = (
                    [
                        {"space": "pinned", "scope": "remote-arena/engram", "bytes": 50_690_260_992},
                        {"space": "pinned", "scope": "remote-arena/registration", "bytes": 4 << 20},
                    ]
                    if state["is_spark"]
                    else []
                )
                return make_reconciliation_payload(spark_count=4, rtx_other_bytes=0, spark_allocs=allocs, pinned_tracked=200 << 20)

            def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
                return {"content": "exact-reply", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 2}

            def run_bench_panels(self, panels: Any, *, baseline: bool = True, timeout_s: float = 60.0) -> dict[str, Any]:
                return _make_bench_report(
                    kl=cand_kl if state["is_spark"] else 0.0142,
                    engram_placement="spark" if state["is_spark"] else "local",
                )

            def get_thermal(self, *, from_s: float | None = None, to_s: float | None = None) -> dict[str, Any]:
                th_s = sw_thermal_s if (from_s is not None and state["is_spark"]) else 0.0
                return {
                    "now_s": 200.0,
                    "available": True,
                    "window": {
                        "from_s": 180.0,
                        "to_s": 200.0,
                        "seconds": 20.0,
                        "governor_name": "gpu-powerd",
                        "gpus": [
                            {
                                "index": 0,
                                "uuid": "GPU-F6",
                                "pci_bus_id": "0000:11:00.0",
                                "samples": 20,
                                "covered_s": 20.0,
                                "interval": {
                                    "covered_s": 20.0,
                                    "reason_covered_s": 20.0,
                                    "throttle_s": {
                                        "sw_power_cap": 0.0,
                                        "sw_thermal": th_s,
                                        "hw_thermal": 0.0,
                                        "hw_power_brake": 0.0,
                                        "any": th_s,
                                    },
                                },
                                "temperature_c": {"max": 85.0 if th_s > 0 else 60.0},
                            }
                        ],
                    },
                }

        tracker = mod.TeardownTracker(run_subprocess=_fake_subproc)
        return mod.run_g2_fidelity_stage(plan, FakeG2Client(), tracker, run_subprocess=_fake_subproc)

    # Case 1: Fidelity + memory PASS, but thermal confounded -> CONFOUNDED (never PASS!).
    res_conf = _run_g2_case(cand_kl=0.0142, sw_thermal_s=5.0, out_name="f6-conf")
    assert res_conf["comparisons"][0]["thermal_confounded"] is True
    assert res_conf["comparisons"][0]["verdict"] == "CONFOUNDED"
    assert res_conf["verdict"] == "CONFOUNDED"

    # Case 2: Fidelity FAILS (KL drift) AND thermal confounded -> FAIL takes precedence over CONFOUNDED.
    res_fail = _run_g2_case(cand_kl=0.0200, sw_thermal_s=5.0, out_name="f6-fail")
    assert res_fail["comparisons"][0]["thermal_confounded"] is True
    assert res_fail["comparisons"][0]["verdict"] == "FAIL"
    assert res_fail["verdict"] == "FAIL"


def test_r3_f7_missing_graph_captures_fails_closed_in_g3(tmp_path: Path):
    """OCR #1730 R3 Finding #7: _stats_graph_captures returns None on missing/invalid telemetry so G3 fails closed."""
    mod = load_module()
    assert mod._stats_graph_captures(None) is None
    assert mod._stats_graph_captures({}) is None
    assert mod._stats_graph_captures({"graph_captures": None}) is None
    assert mod._stats_graph_captures({"graph_captures": -1}) is None
    assert mod._stats_graph_captures({"graph_captures": True}) is None
    assert mod._stats_graph_captures({"graph_captures": "0"}) is None
    assert mod._stats_graph_captures({"graph_captures": 0}) == 0
    assert mod._stats_graph_captures({"graph_captures": 3}) == 3
    assert mod._graph_captures_delta(None, 0) is None
    assert mod._graph_captures_delta(0, None) is None
    assert mod._graph_captures_delta(4, 2) == -2
    assert mod._graph_captures_delta(2, 2) == 0

    # analyze_paired_log_diff fails closed on None, omitted key, or negative graph_captures_delta.
    base_pairs = [
        {
            "pair_index": idx,
            "order": "AB" if idx % 2 == 0 else "BA",
            "baseline_value": 100.0,
            "candidate_value": 101.0,
            "prompts_matched": True,
            "text_exact": True,
            "thermal_confounded": False,
            "confound_reasons": [],
            "baseline_graph_captures_delta": 0,
            "candidate_graph_captures_delta": 0,
        }
        for idx in range(4)
    ]
    none_pairs = [dict(p) for p in base_pairs]
    none_pairs[1]["candidate_graph_captures_delta"] = None
    res_none = mod.analyze_paired_log_diff(none_pairs, stop_bar_ratio=0.95, higher_is_better=True)
    assert res_none["verdict"] == "FAIL"
    assert res_none["reason"] == "missing_or_invalid_graph_captures"
    assert any("candidate_graph_captures_delta_invalid(None)" in v for v in res_none["graph_capture_violations"])

    omitted_pairs = [dict(p) for p in base_pairs]
    del omitted_pairs[2]["baseline_graph_captures_delta"]
    res_omitted = mod.analyze_paired_log_diff(omitted_pairs, stop_bar_ratio=0.95, higher_is_better=True)
    assert res_omitted["verdict"] == "FAIL"
    assert res_omitted["reason"] == "missing_or_invalid_graph_captures"

    # Stage-level check on run_g3_perf_stage (both prefill_8k and decode_c1): missing graph_captures in /v1/stats fails closed.
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f7.config", rtx_gpus=1, spark_count=4)
    for g3_mode, extra_flags, expected_cell in (
        ("ab-8k", ["--g3-8k-pairs", "3"], "prefill_8k"),
        ("decode", ["--g3-decode-concurrencies", "1", "--repeats", "3"], "decode_c1"),
    ):
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-f7",
                "--stages",
                "g3-perf",
                "--g3-perf-mode",
                g3_mode,
                *extra_flags,
                "--g2-prompts",
                "1",
                "--nonce-seed",
                "seed-f7",
                "--output-dir",
                str(tmp_path / f"f7-out-{g3_mode}"),
            ]
        )
        plan = mod.build_qual_plan(args, session_id=f"sess-f7-{g3_mode}", env={}, repo_root=fake_repo)

        class MissingGraphCapturesClient:
            def wait_ready(self, timeout_s: float = 10.0) -> None:
                return None

            def get_model_id(self) -> str:
                return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

            def get_stats(self) -> dict[str, Any]:
                return {}  # Missing graph_captures!

            def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
                return {
                    "content": "same-out",
                    "reasoning_content": "",
                    "ttft_s": 0.1,
                    "decode_s": 0.05,
                    "prompt_tokens": 8192,
                    "completion_tokens": 4,
                }

            def get_thermal(self, *, from_s: float | None = None, to_s: float | None = None) -> dict[str, Any]:
                return {
                    "now_s": 100.0,
                    "available": True,
                    "window": {
                        "from_s": 80.0,
                        "to_s": 100.0,
                        "seconds": 20.0,
                        "governor_name": "gpu-powerd",
                        "gpus": [
                            {
                                "index": 0,
                                "uuid": "GPU-F7",
                                "pci_bus_id": "0000:11:00.0",
                                "samples": 20,
                                "covered_s": 20.0,
                                "interval": {
                                    "covered_s": 20.0,
                                    "reason_covered_s": 20.0,
                                    "throttle_s": {"sw_power_cap": 0.0, "sw_thermal": 0.0, "hw_thermal": 0.0, "hw_power_brake": 0.0, "any": 0.0},
                                },
                                "temperature_c": {"max": 60.0},
                            }
                        ],
                    },
                }

        def _ok_subproc(cmd, **kwargs):
            return subprocess.CompletedProcess([str(x) for x in cmd], 0, "ok\n", "")

        tracker = mod.TeardownTracker(run_subprocess=_ok_subproc)
        res_g3 = mod.run_g3_perf_stage(plan, MissingGraphCapturesClient(), tracker, run_subprocess=_ok_subproc)
        cell = res_g3["cells"][expected_cell]
        assert all(p["baseline_graph_captures_delta"] is None for p in cell["pairs"])
        assert all(p["candidate_graph_captures_delta"] is None for p in cell["pairs"])
        assert cell["statistics"]["verdict"] == "FAIL"
        assert cell["statistics"]["reason"] == "missing_or_invalid_graph_captures"
        assert res_g3["verdict"] == "FAIL"


def test_r3_f8_g6_duplicate_or_missing_engram_owner_fails_closed():
    """OCR #1730 R3 Finding #8: audit_g6_memory_accounting must fail closed whenever len(hits) != 1 for remote-arena/engram."""
    mod = load_module()
    expected_4spark = mod.expected_v41_engram_bytes_per_rank(4, "fp8")
    assert expected_4spark == 50_690_260_992

    # Duplicate remote-arena/engram entries on every Spark rank (even if split in half to equal expected sum!).
    dup_allocs = [
        {"space": "pinned", "scope": "remote-arena/engram", "bytes": expected_4spark // 2},
        {"space": "pinned", "scope": "remote-arena/engram", "bytes": expected_4spark // 2},
        {"space": "pinned", "scope": "remote-arena/registration", "bytes": 4 << 20},
    ]
    dup_payload = make_reconciliation_payload(
        spark_count=4,
        rtx_other_bytes=0,
        spark_allocs=dup_allocs,
        first_request_rtx_other_bytes=0,
        pinned_tracked=220 << 20,
    )
    dup_payload["pinned"]["scopes"] = {
        "v41/engram-row-cache": 161 << 20,
        "v41/engram-uncached-scratch": 50 << 20,
    }
    dup_payload["host_admission"] = {"other_bytes": 0, "preloaded_bytes": 0}

    res_dup = mod.audit_g6_memory_accounting(
        dup_payload,
        mode="spark",
        expected_spark_ranks=4,
        expected_engram_bytes_per_rank=expected_4spark,
    )
    assert res_dup["ok"] is False
    assert res_dup["verdict"] == "FAIL"
    assert any(
        "expected exactly one `remote-arena/engram` entry for exact census, got 2" in v
        for v in res_dup["violations"]
    )

    # Missing remote-arena/engram entry (len(hits) == 0) also explicitly triggers exact-census fail-closed violation.
    missing_allocs = [{"space": "pinned", "scope": "remote-arena/registration", "bytes": 4 << 20}]
    miss_payload = make_reconciliation_payload(
        spark_count=4,
        rtx_other_bytes=0,
        spark_allocs=missing_allocs,
        first_request_rtx_other_bytes=0,
        pinned_tracked=220 << 20,
    )
    miss_payload["pinned"]["scopes"] = {
        "v41/engram-row-cache": 161 << 20,
        "v41/engram-uncached-scratch": 50 << 20,
    }
    miss_payload["host_admission"] = {"other_bytes": 0, "preloaded_bytes": 0}

    res_miss = mod.audit_g6_memory_accounting(
        miss_payload,
        mode="spark",
        expected_spark_ranks=4,
        expected_engram_bytes_per_rank=expected_4spark,
    )
    assert res_miss["ok"] is False
    assert res_miss["verdict"] == "FAIL"
    assert any(
        "expected exactly one `remote-arena/engram` entry for exact census, got 0" in v
        for v in res_miss["violations"]
    )


def test_r4_occupier_readiness_timeout_scaling_and_template_label(tmp_path):
    """OCR #1732 R4: readiness timeout scales with occupy_gib, page-touch uses C-speed slice, and plan labels pid_file_template."""
    mod = load_module()
    assert mod.g5_occupier_ready_timeout_s(0.0) == pytest.approx(mod.G5_OCCUPIER_READY_TIMEOUT_S)
    assert mod.g5_occupier_ready_timeout_s(80.0) == pytest.approx(220.0)
    assert set(mod.VALID_ENGRAM_ENCODINGS).issubset(mod.ENGRAM_ENCODING_ROW_BYTES)

    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-r4.config", rtx_gpus=1, spark_count=4)
    args = mod.build_parser().parse_args(
        [
            "--config", str(cfg),
            "--wip", "agy-570-r4",
            "--stages", "g5-fault",
            "--g5-occupy-gib", "80",
            "--nonce-seed", "seed-r4",
            "--output-dir", str(tmp_path / "r4-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-r4", env={}, repo_root=fake_repo)
    occ = plan.g5_fault_plan["g5b_real_memory_refusal"]["occupier"]
    assert occ["ready_timeout_s"] == pytest.approx(220.0)
    assert "pid_file_template" in occ and "pid_file" not in occ
    assert "XXXXXX/occupier.pid" in occ["pid_file_template"]
    assert "mv[::4096]" in " ".join(occ["launch_command"])


def test_blocker1_console_cookie_auth_for_bench_runs_and_default_secret(tmp_path: Path):
    """Blocker 1 (#570): ServeHttpClient unlocks 303 console cookie, sends Cookie on POST /v1/bench/runs, retries expiry, and fails closed cleanly."""
    import urllib.parse

    mod = load_module()

    # 1. Default console secret path resolution order: CLI > env > config > persistent default under $HOME
    #    ONLY for the known local managed loopback deployment (fails closed when target origin is unknown/remote).
    fake_home = tmp_path / "fake-user-home"
    default_secret = mod.default_console_secret_file(env={"HOME": str(fake_home)})
    assert default_secret == fake_home / ".cache/cuteafd/console/secret"
    assert mod.resolve_console_secret_file(None, None, env={"HOME": str(fake_home)}) is None
    assert (
        mod.resolve_console_secret_file(
            None,
            None,
            env={"HOME": str(fake_home)},
            base_url="http://127.0.0.1:8000",
            managed_base_url="http://127.0.0.1:8000",
        )
        == str(default_secret)
    )
    assert mod.resolve_console_secret_file(None, str(tmp_path / "cfg.sec"), env={"HOME": str(fake_home)}) is None
    assert mod.resolve_console_secret_file(
        None,
        str(tmp_path / "cfg.sec"),
        env={"HOME": str(fake_home)},
        base_url="http://127.0.0.1:8000",
        managed_base_url="http://127.0.0.1:8000",
    ) == str(tmp_path / "cfg.sec")
    assert mod.resolve_console_secret_file(
        None,
        str(tmp_path / "cfg.sec"),
        env={"HOME": str(fake_home), "CONSOLE_SECRET_FILE": str(tmp_path / "env.sec")},
        base_url="http://127.0.0.1:8000",
        managed_base_url="http://127.0.0.1:8000",
    ) == str(tmp_path / "env.sec")
    assert mod.resolve_console_secret_file(
        str(tmp_path / "cli.sec"),
        str(tmp_path / "cfg.sec"),
        env={"HOME": str(fake_home), "CUTEAFD_CONSOLE_SECRET_FILE": str(tmp_path / "env.sec")},
        base_url="http://127.0.0.1:8000",
        managed_base_url="http://127.0.0.1:8000",
    ) == str(tmp_path / "cli.sec")

    # Config CONSOLE_SECRET_FILE is extracted into ClusterTopology.
    cfg = _write_topology_config(tmp_path, name="v41-console.config", rtx_gpus=1, spark_count=4)
    cfg.write_text(
        cfg.read_text(encoding="utf-8") + f"CONSOLE_SECRET_FILE={tmp_path / 'from-cfg.sec'}\n",
        encoding="utf-8",
    )
    topo = mod.extract_topology(cfg, mod.parse_config_file(cfg))
    assert topo.console_secret_file == str(tmp_path / "from-cfg.sec")

    # 2. Live local HTTP server enforcing Rust ConsoleGate (303 See Other + Set-Cookie) + cuteafd-bench 403 console_locked.
    secret_hex = "a1b2c3d4" * 8  # 64-char hex token
    secret_file = tmp_path / "console.secret"
    secret_file.write_text(secret_hex + "\n", encoding="utf-8")
    bearer_key = "test-api-bearer-secret"

    state: dict[str, Any] = {
        "valid_token": secret_hex,
        "valid_cookie": "cuteafd_console=v1.1700000000.sig0",
        "cookie_gen": 0,
        "expected_api_key": "",
        "unlock_calls": 0,
        "root_redirect_fetches": 0,
        "bench_post_cookies": [],
        "bench_get_cookies": [],
        "console_mem_cookies": [],
    }

    class ConsoleLockedHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _is_authorized(self) -> bool:
            if state["expected_api_key"] and self.headers.get("Authorization") == f"Bearer {state['expected_api_key']}":
                return True
            cookie_hdr = self.headers.get("Cookie") or ""
            return state["valid_cookie"] in cookie_hdr

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path == "/":
                state["root_redirect_fetches"] += 1
                self._send_json(200, {"page": "home"})
                return
            if path == "/console/unlock":
                state["unlock_calls"] += 1
                qs = urllib.parse.parse_qs(parsed.query)
                tok = (qs.get("token") or [""])[0]
                if tok == state["valid_token"]:
                    state["cookie_gen"] += 1
                    state["valid_cookie"] = f"cuteafd_console=v1.170000000{state['cookie_gen']}.sig{state['cookie_gen']}"
                    self.send_response(303)
                    self.send_header("Location", "/")
                    self.send_header(
                        "Set-Cookie",
                        f"{state['valid_cookie']}; HttpOnly; SameSite=Lax; Path=/; Max-Age=31536000",
                    )
                    self.end_headers()
                else:
                    self._send_json(401, {"error": {"type": "console_locked"}})
                return
            if path == "/v1/bench/status":
                self._send_json(200, {"active": None, "settings": [{"name": "engram-placement", "value": "spark"}]})
                return
            if path.startswith("/v1/bench/runs/"):
                state["bench_get_cookies"].append(self.headers.get("Cookie"))
                self._send_json(200, _make_bench_report(kl=0.0142, engram_placement="spark"))
                return
            if path in ("/v1/memory", "/v1/stats"):
                # Force fallback to /console/memory.
                self._send_json(404 if path == "/v1/memory" else 200, {})
                return
            if path == "/console/memory":
                cookie_hdr = self.headers.get("Cookie") or ""
                state["console_mem_cookies"].append(cookie_hdr)
                if state["valid_cookie"] not in cookie_hdr:
                    self._send_json(401, {"error": {"type": "console_locked"}})
                    return
                self._send_json(200, {"schema_version": 1, "stats": make_reconciliation_payload(spark_count=4)})
                return
            self._send_json(404, {"error": "unknown"})

        def do_POST(self):
            path = urllib.parse.urlsplit(self.path).path
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            if path == "/v1/bench/runs":
                state["bench_post_cookies"].append(self.headers.get("Cookie"))
                if not self._is_authorized():
                    self._send_json(
                        403,
                        {
                            "error": {
                                "message": "benchmark controls need the admin console link",
                                "type": "console_locked",
                            }
                        },
                    )
                    return
                self._send_json(202, {"id": "run-cookie-1"})
                return
            self._send_json(404, {"error": "unknown"})

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server(("127.0.0.1", 0), ConsoleLockedHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # Case A: Keyless server (api_key="") unlocks 303 cookie WITHOUT following redirect and sends Cookie on POST /v1/bench/runs!
        client = mod.ServeHttpClient(base_url, api_key="", console_secret_file=str(secret_file))
        report = client.run_bench_panels(["configuration", "fidelity"], baseline=True, timeout_s=10.0)
        assert report["finished"] is True
        assert state["unlock_calls"] == 1
        assert state["root_redirect_fetches"] == 0, "unlock must NOT follow 303 redirect to /"
        assert state["bench_post_cookies"][-1] == state["valid_cookie"]
        assert state["bench_get_cookies"][-1] == state["valid_cookie"]

        # Case B: Stale cached cookie (after server restart/rotation) triggers 403 -> single refresh -> retry PASS!
        client._console_cookie = "cuteafd_console=v1.0.stale_expired"
        report2 = client.run_bench_panels(["configuration"], baseline=False, timeout_s=10.0)
        assert report2["finished"] is True
        assert state["unlock_calls"] == 2
        assert state["bench_post_cookies"][-2] == "cuteafd_console=v1.0.stale_expired"
        assert state["bench_post_cookies"][-1] == state["valid_cookie"]

        # Case C: /console/memory fallback also authenticates with cookie and retries once on stale 401!
        client._console_cookie = "cuteafd_console=v1.0.stale_mem"
        mem_snap = client.get_memory_snapshot()
        assert "stats" in mem_snap and "memory_reconciliation" in mem_snap["stats"]
        assert state["console_mem_cookies"][-2] == "cuteafd_console=v1.0.stale_mem"
        assert state["console_mem_cookies"][-1] == state["valid_cookie"]

        # Case D: Missing or wrong console secret file FAILS CLOSED with a clear diagnostic (and NEVER leaks the token!).
        bad_secret = tmp_path / "wrong.secret"
        bad_token = "f0e1d2c3" * 8
        bad_secret.write_text(bad_token + "\n", encoding="utf-8")
        bad_client = mod.ServeHttpClient(base_url, api_key="", console_secret_file=str(bad_secret))
        with pytest.raises(RuntimeError, match="HTTP 403") as exc_info:
            bad_client.run_bench_panels(["configuration"], baseline=False, timeout_s=10.0)
        msg = str(exc_info.value)
        assert "console_locked" in msg
        assert "HTTP 401 from /console/unlock" in msg
        assert bad_token not in msg, "diagnostic must NEVER expose the secret token!"

        missing_client = mod.ServeHttpClient(base_url, api_key="", console_secret_file=str(tmp_path / "no-such-secret"))
        with pytest.raises(RuntimeError, match="console secret file not found"):
            missing_client.run_bench_panels(["configuration"], baseline=False, timeout_s=10.0)

        # Case E: Bearer API key works directly without hitting /console/unlock.
        state["expected_api_key"] = bearer_key
        unlocks_before = state["unlock_calls"]
        keyed_client = mod.ServeHttpClient(base_url, api_key=bearer_key, console_secret_file="")
        rep_keyed = keyed_client.run_bench_panels(["configuration"], baseline=False, timeout_s=10.0)
        assert rep_keyed["finished"] is True
        assert state["unlock_calls"] == unlocks_before
    finally:
        srv.shutdown()
        srv.server_close()


def test_blocker2_g5b_post_probe_occupier_sequencing_and_unconditional_cleanup(tmp_path: Path):
    """Blocker 2 (#570): G5(b) launches occupier strictly AFTER spark-memory-probe.py, preserves all 4 transitions, and cleans up unconditionally."""
    import io

    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-b2.config", rtx_gpus=1, spark_count=4)
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-b2",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "memory-refusal",
            "--nonce-seed",
            "seed-b2",
            "--output-dir",
            str(tmp_path / "b2-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-b2", env={}, repo_root=fake_repo)
    g5b_occ_cfg = plan.g5_fault_plan["g5b_real_memory_refusal"]["occupier"]
    assert g5b_occ_cfg["trigger_mode"] == "post_probe_barrier_two_phase"
    assert g5b_occ_cfg["barrier_env"] == mod.G5B_POST_PROBE_BARRIER_ENV
    assert g5b_occ_cfg["barrier_marker"] == mod.G5B_POST_PROBE_BARRIER_MARKER
    assert g5b_occ_cfg["worker_container"] == "cuteafd-spark-expert-spark-3-19441"

    # Verify post-probe barrier and launch triggers exist verbatim in run-family.sh AFTER
    # release_spark_memory_samples (which invokes spark-memory-probe.py in release-common.sh),
    # with the barrier strictly BEFORE `== starting native Spark experts ==`, and every Phase 2
    # worker expert-load marker exists verbatim in Rust Spark worker sources!
    live_repo = SCRIPT.parents[2]
    run_family_src = (live_repo / "scripts" / "launch" / "run-family.sh").read_text(encoding="utf-8")
    release_common_src = (live_repo / "scripts" / "lib" / "release-common.sh").read_text(encoding="utf-8")
    assert "spark-memory-probe.py" in release_common_src
    probe_pos = run_family_src.find("release_spark_memory_samples")
    assert probe_pos != -1
    barrier_pos = run_family_src.find(mod.G5B_POST_PROBE_BARRIER_MARKER, probe_pos)
    experts_pos = run_family_src.find("== starting native Spark experts ==", probe_pos)
    assert probe_pos < barrier_pos < experts_pos, "post-probe barrier must sit strictly between probe and worker start"
    for trig in mod.G5B_POST_PROBE_LAUNCH_TRIGGERS:
        trig_pos = run_family_src.find(trig, probe_pos)
        assert trig_pos > probe_pos, f"post-probe trigger {trig!r} missing after release_spark_memory_samples in run-family.sh"
    experts_dir = live_repo / "rust" / "crates" / "cuteafd-daemon-shared" / "src" / "shared" / "experts"
    experts_corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(experts_dir.rglob("*.rs")))
    for wmk in mod.G5B_WORKER_EXPERT_LOAD_MARKERS:
        assert wmk in experts_corpus, f"Phase 2 worker marker {wmk!r} missing from Rust Spark worker sources"

    # Verify the two-phase remote Python helper executes cleanly locally with tiny footprint & cleans up on signal!
    tiny_launch, tiny_cleanup, _ = mod.build_spark_memory_occupier_commands(
        host="spark-3",
        session_id="two-phase-local",
        occupy_gib=0.001,
        safety_floor_gib=8.0,
        ttl_s=15,
        worker_container="cuteafd-spark-expert-spark-3-19441",
        pre_stage_headroom_gib=8.0,
    )
    assert "Spark native push rank joined" in tiny_launch[-1]
    assert "Spark native planes push rank joining load group" in tiny_launch[-1]
    assert "post_expert_topup" in tiny_launch[-1]
    assert "mv[::4096]" in tiny_launch[-1]
    local_proc = subprocess.Popen(
        ["bash", "-c", tiny_launch[-1]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    local_run_dir: Path | None = None
    try:
        first_ln, timed_out = mod._read_line_with_timeout(local_proc.stdout, 10.0)
        assert timed_out is False, f"two-phase helper timed out: {local_proc.stderr.read() if local_proc.stderr else ''}"
        first_info = json.loads((first_ln or "").strip())
        assert first_info["status"] == "occupied"
        assert first_info["occupied_bytes"] > 0
        assert first_info["worker_container"] == "cuteafd-spark-expert-spark-3-19441"
        local_run_dir = Path(first_info["run_dir"])
        rc_clean = subprocess.run(["bash", "-c", tiny_cleanup[-1]], capture_output=True, text=True, timeout=15, check=False)
        assert rc_clean.returncode == 0
        local_proc.wait(timeout=10)
        assert not local_run_dir.exists()
    finally:
        if local_proc.poll() is None:
            local_proc.kill()
            local_proc.wait(timeout=5)
        if local_run_dir is not None and local_run_dir.exists():
            subprocess.run(["bash", "-c", tiny_cleanup[-1]], capture_output=True, text=True, timeout=10, check=False)

    # 1. End-to-end streaming ordering proof: probe runs while occupier is NOT yet started -> trigger fires ->
    #    occupier starts & emits Phase 1 + Phase 2 JSON updates -> launch finishes -> all 4 transitions PASS -> cleanup runs!
    events: list[str] = []
    occ_started = threading.Event()
    occ_phase2_emitted = threading.Event()
    cleanup_calls: list[list[str]] = []
    occ_terminated = {"called": False}

    class OrderedLaunchProc:
        def __init__(self, cmd, **kwargs):
            self.returncode: int | None = None
            bdir = Path((kwargs.get("env") or {})[mod.G5B_POST_PROBE_BARRIER_ENV])

            def _gen_lines():
                # Simulate spark-memory-probe.py completing BEFORE occupier is ever spawned!
                assert not occ_started.is_set(), "occupier MUST NOT start before spark-memory-probe.py finishes!"
                events.append("spark_memory_probe_idle")
                yield "probed idle spark memory\n"
                events.append("barrier_ready")
                (bdir / "ready").write_text("999\n", encoding="utf-8")
                yield mod.G5B_POST_PROBE_BARRIER_MARKER + "\n"
                # Block on the launcher acknowledgment barrier until occupier Phase 1 finishes!
                ack_path = bdir / "ack"
                deadline = time.monotonic() + 5.0
                while not ack_path.is_file() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert ack_path.is_file(), "harness did not acknowledge post-probe barrier!"
                assert ack_path.read_text(encoding="utf-8").strip() == "ok"
                assert occ_started.is_set(), "barrier acknowledged before occupier started!"
                events.append("barrier_acked_workers_starting")
                yield "== starting native Spark experts ==\n"
                occ_phase2_emitted.wait(timeout=5.0)
                yield "== starting native RTX coordinator ==\n"
                events.append("launch_ready")
                self.returncode = 0

            self.stdout = _gen_lines()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    class TwoPhaseOccupierProc:
        def __init__(self, cmd, **kwargs):
            assert "spark_memory_probe_idle" in events, "occupier started before spark-memory-probe.py!"
            assert "barrier_ready" in events, "occupier started before post-probe barrier!"
            assert "barrier_acked_workers_starting" not in events, "workers started before occupier!"
            events.append("occupier_launched")
            occ_started.set()
            phase1 = json.dumps(
                {
                    "status": "occupied",
                    "phase": "pre_stage",
                    "two_phase": True,
                    "pid": 51515,
                    "occupied_bytes": 44 << 30,
                    "phase1_occupied_bytes": 44 << 30,
                    "mem_available_before_bytes": 118 << 30,
                    "mem_available_after_bytes": 74 << 30,
                }
            )
            phase2 = json.dumps(
                {
                    "status": "occupied",
                    "phase": "post_expert_topup",
                    "two_phase": True,
                    "pid": 51515,
                    "occupied_bytes": 66 << 30,
                    "phase1_occupied_bytes": 44 << 30,
                    "phase2_trigger": "log:Spark native planes push rank joining load group",
                    "mem_available_before_bytes": 118 << 30,
                    "mem_available_after_bytes": 16 << 30,
                }
            )

            class _TwoPhaseStream:
                def __init__(self_s):
                    self_s._lines = [phase1 + "\n", phase2 + "\n"]
                    self_s._idx = 0

                def readline(self_s) -> str:
                    if self_s._idx >= len(self_s._lines):
                        return ""
                    ln = self_s._lines[self_s._idx]
                    self_s._idx += 1
                    if self_s._idx == 2:
                        events.append("occupier_phase2")
                        occ_phase2_emitted.set()
                    return ln

                def __iter__(self_s):
                    return self_s

                def __next__(self_s) -> str:
                    ln = self_s.readline()
                    if not ln:
                        raise StopIteration
                    return ln

                def close(self_s) -> None:
                    occ_phase2_emitted.set()

            self.stdout = _TwoPhaseStream()

        def terminate(self):
            occ_terminated["called"] = True

        def kill(self):
            occ_terminated["called"] = True

        def wait(self, timeout=None):
            return 0

    def _fake_subproc(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "cuteafd-qual-memocc-" in cmd_list[-1]:
            cleanup_calls.append(cmd_list)
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if cmd_list[0] == "ssh" and "docker inspect" in cmd_list[-1]:
            return subprocess.CompletedProcess(cmd_list, 0, "true\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                (
                    "INFO V4.1 Spark RemoteArena admission planned engram_granted=true engram_resolved=spark\n"
                    "WARN ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark cleanup "
                    "reason=rank 3 THP host arena InsufficientHeadroom preloaded_bytes=0 mapped_reason=spark-engram-declined\n"
                ),
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    class FallbackClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def get_memory_snapshot(self) -> dict[str, Any]:
            return make_reconciliation_payload(spark_count=4, rtx_other_bytes=0, spark_allocs=[])

        def get_bench_status(self) -> dict[str, Any]:
            return {"settings": [{"name": "engram-placement", "value": "local", "source": "resolved"}]}

        def run_bench_panels(self, panels: Any, *, baseline: bool = False, timeout_s: float = 60.0) -> dict[str, Any]:
            return _make_bench_report(
                engram_placement="local",
                preloaded_bytes=0,
                mapped_reason="spark-engram-declined: InsufficientHeadroom",
            )

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            return {"content": "smoke-ok", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 2}

    tracker = mod.TeardownTracker(run_subprocess=_fake_subproc)
    res = mod.run_g5_fault_stage(
        plan,
        FallbackClient(),
        tracker,
        run_subprocess=_fake_subproc,
        popen_factory=TwoPhaseOccupierProc,
        launch_popen_factory=OrderedLaunchProc,
    )
    assert res["verdict"] == "PASS"
    sub = res["subtests"]["g5b_real_memory_refusal"]
    assert sub["evaluation"]["verdict"] == "PASS"
    for tkey in (
        "t1_selected_spark_initially",
        "t2_target_spark_declined",
        "t3_siblings_released_zero_bytes",
        "t4_local_fallback_republished_and_served",
    ):
        assert sub["evaluation"]["transitions"][tkey]["ok"] is True
    assert (
        events.index("spark_memory_probe_idle")
        < events.index("barrier_ready")
        < events.index("occupier_launched")
        < events.index("barrier_acked_workers_starting")
    )
    assert sub["receipt"]["occupier"]["launched_after_probe"] is True
    assert sub["receipt"]["occupier"]["barrier_engaged"] is True
    assert sub["receipt"]["occupier"]["barrier_acknowledged"] is True
    assert sub["receipt"]["occupier"]["trigger_line"] == mod.G5B_POST_PROBE_BARRIER_MARKER
    assert sub["receipt"]["occupier"]["occupied_bytes"] == (66 << 30)
    assert sub["receipt"]["occupier"]["cleaned_up"] is True
    assert occ_terminated["called"] is True
    assert len(cleanup_calls) == 1

    # 2. Unconditional cleanup on post-occupier launch failure (exception propagates, occupier terminated & remote cleanup runs).
    cleanup_calls_err: list[list[str]] = []
    occ_term_err = {"called": False}

    class FailingAfterTriggerLaunchProc:
        def __init__(self, cmd, **kwargs):
            bdir = Path((kwargs.get("env") or {})[mod.G5B_POST_PROBE_BARRIER_ENV])
            (bdir / "ready").write_text("1001\n", encoding="utf-8")
            self.stdout = io.StringIO(mod.G5B_POST_PROBE_BARRIER_MARKER + "\nboom error\n")
            self.returncode = 1

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return 1

        def terminate(self):
            return None

        def kill(self):
            return None

    class SimpleOccProc:
        def __init__(self, cmd, **kwargs):
            self.stdout = io.StringIO(json.dumps({"status": "occupied", "occupied_bytes": 44 << 30}) + "\n")

        def terminate(self):
            occ_term_err["called"] = True

        def kill(self):
            occ_term_err["called"] = True

        def wait(self, timeout=None):
            return 0

    def _err_subproc(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "cuteafd-qual-memocc-" in cmd_list[-1]:
            cleanup_calls_err.append(cmd_list)
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    tracker_err = mod.TeardownTracker(run_subprocess=_err_subproc)
    with pytest.raises(RuntimeError, match="launch failed"):
        mod.run_g5_fault_stage(
            plan,
            FallbackClient(),
            tracker_err,
            run_subprocess=_err_subproc,
            popen_factory=SimpleOccProc,
            launch_popen_factory=FailingAfterTriggerLaunchProc,
        )
    assert occ_term_err["called"] is True
    assert len(cleanup_calls_err) == 1

    # 3. Fail closed if launcher exits 0 without ever emitting a post-probe trigger line (occupier never started).
    occ_should_not_run = {"called": False}

    class MissingTriggerLaunchProc:
        def __init__(self, cmd, **kwargs):
            self.stdout = io.StringIO("unexpected silent output\n")
            self.returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            return None

        def kill(self):
            return None

    def _forbid_occ(cmd, **kwargs):
        occ_should_not_run["called"] = True
        raise AssertionError("occupier should not spawn when no post-probe trigger was emitted")

    tracker_missing = mod.TeardownTracker(run_subprocess=_err_subproc)
    res_missing = mod.run_g5_fault_stage(
        plan,
        FallbackClient(),
        tracker_missing,
        run_subprocess=_err_subproc,
        popen_factory=_forbid_occ,
        launch_popen_factory=MissingTriggerLaunchProc,
    )
    assert occ_should_not_run["called"] is False
    assert res_missing["verdict"] == "FAIL"
    assert res_missing["subtests"]["g5b_real_memory_refusal"]["evaluation"]["verdict"] == "FAIL"


def test_blocker3_g3_perf_mode_comma_separated_parsing_dedup_and_rejection(tmp_path: Path, capsys):
    """Blocker 3 (#570): --g3-perf-mode accepts comma-separated subsets, deduplicates cleanly, rejects invalid tokens, and round-trips lease_command."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-b3.config", rtx_gpus=1, spark_count=4)

    # 1. Pure parser: single modes, comma-separated subsets, deduplication, and 'all' expansion.
    assert mod.parse_g3_perf_modes("ab-8k") == ["ab-8k"]
    assert mod.parse_g3_perf_modes("aa-32k") == ["aa-32k"]
    assert mod.parse_g3_perf_modes("ab-32k") == ["ab-32k"]
    assert mod.parse_g3_perf_modes("decode") == ["decode"]
    assert mod.parse_g3_perf_modes("all") == ["ab-8k", "aa-32k", "ab-32k", "decode"]
    assert mod.parse_g3_perf_modes("ab-8k,aa-32k,decode") == ["ab-8k", "aa-32k", "decode"]
    assert mod.parse_g3_perf_modes("aa-32k, decode") == ["aa-32k", "decode"]
    assert mod.parse_g3_perf_modes("ab-8k,decode,ab-8k,decode") == ["ab-8k", "decode"]
    assert mod.parse_g3_perf_modes("decode,all,ab-8k") == ["decode", "ab-8k", "aa-32k", "ab-32k"]

    # 2. Invalid / empty / malformed tokens fail closed with ValueError.
    for bad in ("", "   ", ",ab-8k", "ab-8k,", "ab-8k,,decode", "bogus", "ab-8k,ab-64k", "ab-16k"):
        with pytest.raises(ValueError, match="g3-perf-mode"):
            mod.parse_g3_perf_modes(bad)

    # 3. build_qual_plan builds ONLY the requested subset of G3 cells (bounded lease splitting).
    parser = mod.build_parser()
    args_sub1 = parser.parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-b3",
            "--stages",
            "g3-perf",
            "--g3-perf-mode",
            "ab-8k,aa-32k,decode",
            "--g3-8k-pairs",
            "5",
            "--g3-32k-aa-launches",
            "4",
            "--nonce-seed",
            "seed-b3-sub1",
            "--output-dir",
            str(tmp_path / "b3-sub1"),
        ]
    )
    plan1 = mod.build_qual_plan(args_sub1, session_id="sess-b3-1", env={}, repo_root=fake_repo)
    g3p1 = plan1.g3_perf_plan
    assert g3p1["mode"] == "ab-8k,aa-32k,decode"
    assert g3p1["modes"] == ["ab-8k", "aa-32k", "decode"]
    assert len(g3p1["prefill_8k_pairs"]) == 5
    assert len(g3p1["aa_32k_launches"]) == 4
    assert g3p1["prefill_32k_pairs"] == []
    assert len(g3p1["decode_pairs"]) == 3

    # Verify lease_command preserves comma-separated --g3-perf-mode identically.
    sep = plan1.lease_command.index("--")
    reparsed1 = parser.parse_args(plan1.lease_command[sep + 3 :])
    assert reparsed1.g3_perf_mode == "ab-8k,aa-32k,decode"

    # Subset 2: aa-32k,decode skips both 8k and 32k A/B cells cleanly.
    args_sub2 = parser.parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-b3",
            "--stages",
            "g3-perf",
            "--g3-perf-mode",
            "aa-32k,decode,aa-32k",
            "--g3-32k-aa-launches",
            "3",
            "--nonce-seed",
            "seed-b3-sub2",
            "--output-dir",
            str(tmp_path / "b3-sub2"),
        ]
    )
    plan2 = mod.build_qual_plan(args_sub2, session_id="sess-b3-2", env={}, repo_root=fake_repo)
    g3p2 = plan2.g3_perf_plan
    assert g3p2["mode"] == "aa-32k,decode"
    assert g3p2["modes"] == ["aa-32k", "decode"]
    assert g3p2["prefill_8k_pairs"] == []
    assert g3p2["prefill_32k_pairs"] == []
    assert len(g3p2["aa_32k_launches"]) == 3
    assert len(g3p2["decode_pairs"]) == 3

    # 4. CLI main() rejects invalid comma-separated token cleanly with exit code 2.
    rc_bad = mod.main(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-b3",
            "--stages",
            "g3-perf",
            "--g3-perf-mode",
            "ab-8k,unknown-cell",
            "--nonce-seed",
            "seed-b3-bad",
            "--output-dir",
            str(tmp_path / "b3-bad"),
            "--dry-run",
        ],
        repo_root=fake_repo,
    )
    assert rc_bad == 2
    assert "unknown --g3-perf-mode token" in capsys.readouterr().err


def test_ocr1761_f1_post_probe_barrier_blocks_workers_until_occupier_prestage_and_rejects_bypass(tmp_path: Path):
    """OCR #1761 Finding #1: run-family.sh post-probe acknowledgment barrier deterministically blocks worker startup until occupier Phase 1 finishes, and bypasses fail closed."""
    mod = load_module()
    live_repo = SCRIPT.parents[2]
    run_family_src = (live_repo / "scripts" / "launch" / "run-family.sh").read_text(encoding="utf-8")

    # Extract the exact post-probe barrier block shipped in scripts/launch/run-family.sh.
    barrier_start = run_family_src.index('if [[ -n "${CUTEAFD_TEST_POST_PROBE_BARRIER_DIR:-}" ]]; then')
    experts_echo = run_family_src.index('echo "== starting native Spark experts =="', barrier_start)
    barrier_block = run_family_src[barrier_start:experts_echo]
    assert mod.G5B_POST_PROBE_BARRIER_MARKER in barrier_block

    # 1A. Real bash launcher executing the exact run-family.sh barrier block + slow occupier:
    #     workers CANNOT start until occupier Phase 1 completes and harness writes `ack=ok`.
    event_log = tmp_path / "barrier-events.log"
    fake_launcher = tmp_path / "fake-v41-launch.sh"
    fake_launcher.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'release_die() { echo "die: $*" >&2; exit 2; }',
                "deadline=$((SECONDS + 30))",
                f'echo "probe_done" >> {shlex.quote(str(event_log))}',
                'echo "probed idle spark memory"',
                barrier_block,
                f'echo "worker_started" >> {shlex.quote(str(event_log))}',
                'echo "== starting native Spark experts =="',
                'echo "== starting native RTX coordinator =="',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_launcher.chmod(0o755)

    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f1-barrier.config", rtx_gpus=1, spark_count=4)
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-f1",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "memory-refusal",
            "--nonce-seed",
            "seed-f1",
            "--output-dir",
            str(tmp_path / "f1-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-f1", env={}, repo_root=fake_repo)
    plan.g5_fault_plan["g5b_real_memory_refusal"]["arm"]["launch_command"] = [str(fake_launcher)]

    observed_barrier_dirs: list[Path] = []

    def _real_popen_capturing_barrier(cmd, **kwargs):
        bdir_val = (kwargs.get("env") or {}).get(mod.G5B_POST_PROBE_BARRIER_ENV)
        assert bdir_val, "expected CUTEAFD_TEST_POST_PROBE_BARRIER_DIR in launch env"
        observed_barrier_dirs.append(Path(bdir_val))
        return subprocess.Popen(cmd, **kwargs)

    class DelayedPhase1Occupier:
        def __init__(self, cmd, **kwargs):
            # Sleep meaningfully so any unsynchronized launcher would have already started workers!
            def _slow_stream():
                time.sleep(0.25)
                with open(event_log, "a", encoding="utf-8") as fh:
                    fh.write("occupier_phase1_done\n")
                yield json.dumps(
                    {
                        "status": "occupied",
                        "phase": "pre_stage",
                        "two_phase": True,
                        "pid": 61616,
                        "occupied_bytes": 44 << 30,
                        "phase1_occupied_bytes": 44 << 30,
                    }
                ) + "\n"

            self.stdout = _slow_stream()

        def terminate(self):
            return None

        def kill(self):
            return None

        def wait(self, timeout=None):
            return 0

    def _subproc(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "docker inspect" in cmd_list[-1]:
            return subprocess.CompletedProcess(cmd_list, 0, "true\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                (
                    "INFO V4.1 Spark RemoteArena admission planned engram_granted=true engram_resolved=spark\n"
                    "WARN ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark cleanup "
                    "reason=rank 3 THP host arena InsufficientHeadroom preloaded_bytes=0 mapped_reason=spark-engram-declined\n"
                ),
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    class OkClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def get_memory_snapshot(self) -> dict[str, Any]:
            return make_reconciliation_payload(spark_count=4, rtx_other_bytes=0, spark_allocs=[])

        def get_bench_status(self) -> dict[str, Any]:
            return {"settings": [{"name": "engram-placement", "value": "local", "source": "resolved"}]}

        def run_bench_panels(self, panels: Any, *, baseline: bool = False, timeout_s: float = 60.0) -> dict[str, Any]:
            return _make_bench_report(
                engram_placement="local",
                preloaded_bytes=0,
                mapped_reason="spark-engram-declined: InsufficientHeadroom",
            )

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            return {"content": "smoke-ok", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 2}

    tracker = mod.TeardownTracker(run_subprocess=_subproc)
    res = mod.run_g5_fault_stage(
        plan,
        OkClient(),
        tracker,
        run_subprocess=_subproc,
        popen_factory=DelayedPhase1Occupier,
        launch_popen_factory=_real_popen_capturing_barrier,
    )
    assert res["verdict"] == "PASS"
    sub = res["subtests"]["g5b_real_memory_refusal"]
    assert sub["receipt"]["occupier"]["barrier_engaged"] is True
    assert sub["receipt"]["occupier"]["barrier_acknowledged"] is True
    lines = [ln.strip() for ln in event_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines == ["probe_done", "occupier_phase1_done", "worker_started"], f"unexpected barrier ordering: {lines}"
    assert observed_barrier_dirs and not observed_barrier_dirs[0].exists(), "barrier dir must be cleaned up"

    # 1B. Launcher that emits worker startup WITHOUT engaging the barrier fails closed immediately!
    bypass_launcher = tmp_path / "bypass-launch.sh"
    bypass_launcher.write_text('#!/usr/bin/env bash\necho "== starting native Spark experts =="\nsleep 10\n', encoding="utf-8")
    bypass_launcher.chmod(0o755)
    plan.g5_fault_plan["g5b_real_memory_refusal"]["arm"]["launch_command"] = [str(bypass_launcher)]
    occ_spawned = {"called": False}

    def _forbid_occ(cmd, **kwargs):
        occ_spawned["called"] = True
        raise AssertionError("occupier must not spawn after barrier bypass")

    tracker_bp = mod.TeardownTracker(run_subprocess=_subproc)
    with pytest.raises(RuntimeError, match="bypassed post-probe barrier"):
        mod.run_g5_fault_stage(
            plan,
            OkClient(),
            tracker_bp,
            run_subprocess=_subproc,
            popen_factory=_forbid_occ,
            launch_popen_factory=subprocess.Popen,
        )
    assert occ_spawned["called"] is False

    # 1C. Real run-family.sh barrier snippet rejects abort ack, non-0700 directory, and symlinked directory.
    abort_dir = tmp_path / "abort-bdir"
    abort_dir.mkdir(mode=0o700)
    os.chmod(abort_dir, 0o700)
    (abort_dir / "ack").write_text("abort\n", encoding="utf-8")
    abort_res = subprocess.run(
        [str(fake_launcher)],
        env={**minimal_env(), mod.G5B_POST_PROBE_BARRIER_ENV: str(abort_dir)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert abort_res.returncode != 0
    assert "aborted by caller" in abort_res.stderr
    assert "== starting native Spark experts ==" not in abort_res.stdout

    wide_dir = tmp_path / "wide-bdir"
    wide_dir.mkdir()
    os.chmod(wide_dir, 0o755)
    wide_res = subprocess.run(
        [str(fake_launcher)],
        env={**minimal_env(), mod.G5B_POST_PROBE_BARRIER_ENV: str(wide_dir)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert wide_res.returncode != 0
    assert "mode 0700" in wide_res.stderr

    link_dir = tmp_path / "link-bdir"
    link_dir.symlink_to(abort_dir)
    link_res = subprocess.run(
        [str(fake_launcher)],
        env={**minimal_env(), mod.G5B_POST_PROBE_BARRIER_ENV: str(link_dir)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert link_res.returncode != 0
    assert "non-symlink directory" in link_res.stderr


def test_ocr1761_f2_console_secret_origin_scoping_and_no_bearer_to_console_fallback(tmp_path: Path):
    """OCR #1761 Finding #2: local console secret is never auto-discovered for remote/overridden origins, and Bearer 401/403 never falls back to /console/unlock."""
    import urllib.parse

    mod = load_module()
    fake_home = tmp_path / "home-f2"
    default_secret = mod.default_console_secret_file(env={"HOME": str(fake_home)})
    default_secret.parent.mkdir(parents=True, exist_ok=True)
    local_secret_tok = "11223344" * 8
    default_secret.write_text(local_secret_tok + "\n", encoding="utf-8")
    cfg_secret = tmp_path / "cfg-local.secret"
    cfg_secret.write_text("55667788" * 8 + "\n", encoding="utf-8")

    # 2A. Origin checks & resolve_console_secret_file scoping.
    assert mod.is_loopback_base_url("http://127.0.0.1:8000") is True
    assert mod.is_loopback_base_url("http://localhost:8000") is True
    assert mod.is_loopback_base_url("http://[::1]:8000") is True
    assert mod.is_loopback_base_url("https://remote.example:8000") is False
    assert mod.is_loopback_base_url("http://192.0.2.10:8000") is False

    # Local managed loopback deployment auto-discovers default persistent console secret.
    assert (
        mod.resolve_console_secret_file(
            None,
            None,
            env={"HOME": str(fake_home)},
            base_url="http://127.0.0.1:8000",
            managed_base_url="http://127.0.0.1:8000",
            base_url_overridden=False,
        )
        == str(default_secret)
    )
    # Unknown, remote, or overridden origins MUST return None (even if config had CONSOLE_SECRET_FILE).
    assert mod.resolve_console_secret_file(None, None, env={"HOME": str(fake_home)}) is None
    assert (
        mod.resolve_console_secret_file(
            None,
            None,
            env={"HOME": str(fake_home)},
            base_url="https://remote.example:8000",
            managed_base_url="http://127.0.0.1:8000",
            base_url_overridden=True,
        )
        is None
    )
    assert (
        mod.resolve_console_secret_file(
            None,
            str(cfg_secret),
            env={"HOME": str(fake_home)},
            base_url="http://127.0.0.1:9999",
            managed_base_url="http://127.0.0.1:8000",
            base_url_overridden=True,
        )
        is None
    )
    # Non-loopback ADDR in config also refuses BOTH default AND config-based secret discovery
    # (even when base_url_overridden=False and CONSOLE_SECRET_FILE is set in config)!
    assert (
        mod.resolve_console_secret_file(
            None,
            None,
            env={"HOME": str(fake_home)},
            base_url="http://192.0.2.10:8000",
            managed_base_url="http://192.0.2.10:8000",
            base_url_overridden=False,
        )
        is None
    )
    assert (
        mod.resolve_console_secret_file(
            None,
            str(cfg_secret),
            env={"HOME": str(fake_home)},
            base_url="http://192.0.2.10:8000",
            managed_base_url="http://192.0.2.10:8000",
            base_url_overridden=False,
        )
        is None
    )
    assert (
        mod.resolve_console_secret_file(
            None,
            str(cfg_secret),
            env={"HOME": str(fake_home)},
            base_url="https://remote.example:8000",
            managed_base_url="https://remote.example:8000",
            base_url_overridden=False,
        )
        is None
    )
    # Local managed loopback deployment DOES honor config CONSOLE_SECRET_FILE (overriding default).
    assert (
        mod.resolve_console_secret_file(
            None,
            str(cfg_secret),
            env={"HOME": str(fake_home)},
            base_url="http://127.0.0.1:8000",
            managed_base_url="http://127.0.0.1:8000",
            base_url_overridden=False,
        )
        == str(cfg_secret)
    )
    # Explicit CLI --console-secret-file or env CONSOLE_SECRET_FILE / CUTEAFD_CONSOLE_SECRET_FILE
    # IS honored for remote or overridden origins.
    explicit_cli = tmp_path / "explicit-remote.secret"
    explicit_env = tmp_path / "explicit-remote-env.secret"
    assert (
        mod.resolve_console_secret_file(
            str(explicit_cli),
            str(cfg_secret),
            env={"HOME": str(fake_home)},
            base_url="https://remote.example:8000",
            managed_base_url="http://127.0.0.1:8000",
            base_url_overridden=True,
        )
        == str(explicit_cli)
    )
    assert (
        mod.resolve_console_secret_file(
            None,
            str(cfg_secret),
            env={"HOME": str(fake_home), "CUTEAFD_CONSOLE_SECRET_FILE": str(explicit_env)},
            base_url="http://192.0.2.10:8000",
            managed_base_url="http://192.0.2.10:8000",
            base_url_overridden=False,
        )
        == str(explicit_env)
    )
    assert (
        mod.resolve_console_secret_file(
            None,
            str(cfg_secret),
            env={"HOME": str(fake_home), "CONSOLE_SECRET_FILE": str(explicit_env)},
            base_url="http://192.0.2.10:8000",
            managed_base_url="http://192.0.2.10:8000",
            base_url_overridden=False,
        )
        == str(explicit_env)
    )

    # End-to-end remote ADDR config with CONSOLE_SECRET_FILE set: extract_topology + resolve_console_secret_file
    # MUST fail closed unless explicit CLI/env credentials are passed.
    remote_cfg = _write_topology_config(tmp_path, name="v41-f2-remote.config", rtx_gpus=1, spark_count=4, port=8000)
    remote_cfg.write_text(
        remote_cfg.read_text(encoding="utf-8").replace("ADDR=127.0.0.1:8000", "ADDR=192.0.2.10:8000")
        + f"CONSOLE_SECRET_FILE={cfg_secret}\n",
        encoding="utf-8",
    )
    topo_remote_cfg = mod.extract_topology(remote_cfg, mod.parse_config_file(remote_cfg))
    assert topo_remote_cfg.base_url == "http://192.0.2.10:8000"
    assert topo_remote_cfg.base_url_overridden is False
    assert topo_remote_cfg.console_secret_file == str(cfg_secret)
    resolved_remote_cfg_none = mod.resolve_console_secret_file(
        None,
        topo_remote_cfg.console_secret_file,
        env={"HOME": str(fake_home)},
        base_url=topo_remote_cfg.base_url,
        managed_base_url=mod.normalize_base_url(topo_remote_cfg.addr),
        base_url_overridden=topo_remote_cfg.base_url_overridden,
    )
    assert resolved_remote_cfg_none is None
    client_remote_cfg = mod.ServeHttpClient(
        topo_remote_cfg.base_url,
        api_key="",
        console_secret_file=resolved_remote_cfg_none,
        base_url_overridden=topo_remote_cfg.base_url_overridden,
    )
    assert client_remote_cfg._unlock_console_cookie() is None
    assert "auto-discovery disabled" in (client_remote_cfg._last_console_unlock_error or "")
    assert (
        mod.resolve_console_secret_file(
            str(explicit_cli),
            topo_remote_cfg.console_secret_file,
            env={"HOME": str(fake_home)},
            base_url=topo_remote_cfg.base_url,
            managed_base_url=mod.normalize_base_url(topo_remote_cfg.addr),
            base_url_overridden=topo_remote_cfg.base_url_overridden,
        )
        == str(explicit_cli)
    )

    # extract_topology sets base_url_overridden strictly when --base-url differs from managed ADDR origin.
    cfg = _write_topology_config(tmp_path, name="v41-f2.config", rtx_gpus=1, spark_count=4, port=8000)
    topo_local = mod.extract_topology(cfg, mod.parse_config_file(cfg))
    assert topo_local.base_url_overridden is False
    topo_same = mod.extract_topology(cfg, mod.parse_config_file(cfg), base_url_override="http://127.0.0.1:8000")
    assert topo_same.base_url_overridden is False
    topo_diff_port = mod.extract_topology(cfg, mod.parse_config_file(cfg), base_url_override="http://127.0.0.1:9999")
    assert topo_diff_port.base_url_overridden is True
    topo_remote = mod.extract_topology(cfg, mod.parse_config_file(cfg), base_url_override="https://other.example:8000")
    assert topo_remote.base_url_overridden is True

    # ServeHttpClient never secretly auto-discovers default_console_secret_file when console_secret_file=None.
    direct_client = mod.ServeHttpClient("http://127.0.0.1:8000")
    assert direct_client.console_secret_file is None

    # 2B. Live server proving ZERO /console/unlock leakage on overridden origin or Bearer 401/403!
    observed: dict[str, Any] = {
        "unlock_requests": [],
        "poll_mode_403": False,
    }

    class GuardedServerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/console/unlock":
                observed["unlock_requests"].append(self.path)
                self._send_json(200, {"leaked": True})
                return
            if parsed.path.startswith("/v1/bench/runs/"):
                self._send_json(403, {"error": {"type": "bearer_poll_rejected"}})
                return
            if parsed.path == "/v1/memory":
                self._send_json(401, {"error": {"type": "invalid_bearer"}})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            parsed = urllib.parse.urlsplit(self.path)
            _ = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
            if parsed.path == "/v1/bench/runs":
                if observed["poll_mode_403"]:
                    self._send_json(202, {"id": "run-bearer-poll"})
                    return
                code = 401 if self.headers.get("Authorization") else 403
                self._send_json(code, {"error": {"type": "unauthorized"}})
                return
            self._send_json(404, {"error": "not_found"})

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server(("127.0.0.1", 0), GuardedServerHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    overridden_url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # Overridden base_url without explicit console_secret_file fails closed without hitting /console/unlock.
        resolved_none = mod.resolve_console_secret_file(
            None,
            str(cfg_secret),
            env={"HOME": str(fake_home)},
            base_url=overridden_url,
            managed_base_url="http://127.0.0.1:8000",
            base_url_overridden=True,
        )
        assert resolved_none is None
        client_overridden = mod.ServeHttpClient(
            overridden_url,
            api_key="",
            console_secret_file=resolved_none,
            base_url_overridden=True,
        )
        with pytest.raises(RuntimeError, match="auto-discovery disabled"):
            client_overridden.run_bench_panels(["configuration"], baseline=False, timeout_s=5.0)
        assert observed["unlock_requests"] == [], "overridden origin must NEVER send local console secret!"

        # Bearer 401 on POST /v1/bench/runs MUST NOT fall back to /console/unlock even if console_secret_file is set!
        client_bearer = mod.ServeHttpClient(
            overridden_url,
            api_key="wrong-bearer-token",
            console_secret_file=str(default_secret),
        )
        with pytest.raises(RuntimeError, match="HTTP 401"):
            client_bearer.run_bench_panels(["configuration"], baseline=False, timeout_s=5.0)
        assert observed["unlock_requests"] == [], "Bearer 401 on POST must NEVER leak console secret to /console/unlock!"

        # Bearer 403 on GET /v1/bench/runs/<id> MUST NOT fall back to /console/unlock!
        observed["poll_mode_403"] = True
        with pytest.raises(RuntimeError, match="HTTP 403"):
            client_bearer.run_bench_panels(["configuration"], baseline=False, timeout_s=5.0)
        assert observed["unlock_requests"] == [], "Bearer 403 on GET poll must NEVER leak console secret to /console/unlock!"

        # Bearer 401 on GET /v1/memory MUST NOT fall back to /console/unlock!
        with pytest.raises(RuntimeError, match="HTTP 401"):
            client_bearer.get_memory_snapshot()
        assert observed["unlock_requests"] == [], "Bearer 401 on /v1/memory must NEVER leak console secret to /console/unlock!"
    finally:
        srv.shutdown()
        srv.server_close()


def test_ocr1761_f3_two_phase_occupier_preserves_pre_stage_headroom_at_and_below_cutoff(tmp_path: Path):
    """OCR #1761 Finding #3: with worker_container set, MemAvailable <= 78 GiB never drops to safety_floor pre-admission; < 74 GiB aborts cleanly with 0 allocated."""
    mod = load_module()
    launch_cmd, cleanup_cmd, _ = mod.build_spark_memory_occupier_commands(
        host="spark-3",
        session_id="f3-headroom",
        occupy_gib=80.0,
        safety_floor_gib=16.0,
        ttl_s=15,
        worker_container="cuteafd-spark-expert-spark-3-19441",
        pre_stage_headroom_gib=74.0,
    )
    # Extract the inline Python source passed to `python3 -c <helper_py>` inside remote_launch.
    shell_tokens = shlex.split(launch_cmd[-1])
    c_idx = shell_tokens.index("-c")
    helper_py = shell_tokens[c_idx + 1]

    # 3A. Run exact generated helper logic across synthetic starting MemAvailable values
    #     (70, 74, race-drop-to-74, 75, 76, 78, 118 GiB) with a mock mmap/meminfo shim so zero real GiB
    #     are allocated while exercising every line of the generated helper.
    def _run_synthetic_phase1(
        start_gib: float, *, tag: str | None = None, post_initial_avail_gib: float | None = None
    ) -> tuple[dict[str, Any], int]:
        label = tag or f"{int(start_gib)}"
        sim_dir = tmp_path / f"occ-sim-{label}"
        sim_dir.mkdir(mode=0o700, exist_ok=True)
        os.chmod(sim_dir, 0o700)
        runner = tmp_path / f"sim-runner-{label}.py"
        post_init_bytes = int(post_initial_avail_gib * (1 << 30)) if post_initial_avail_gib is not None else None
        # Intercept mmap + /proc/meminfo + Phase 2 wait so the helper completes Phase 1 deterministically and stops.
        runner.write_text(
            "\n".join(
                [
                    "import json, mmap, os, pathlib, signal, sys",
                    f"avail = [{int(start_gib * (1 << 30))}]",
                    f"post_init = {post_init_bytes!r}",
                    "meminfo_reads = [0]",
                    "alloc_calls = [0]",
                    "class _FakeMmap:",
                    "    def __init__(self, _fd, sz, flags=0):",
                    "        self._sz = sz",
                    "        alloc_calls[0] += 1",
                    "        avail[0] = max(0, avail[0] - sz)",
                    "    def close(self): pass",
                    "class _FakeMv:",
                    "    def __init__(self, m): self._m = m",
                    "    def __setitem__(self, k, v): pass",
                    "    def release(self): pass",
                    "mmap.mmap = _FakeMmap",
                    "import builtins",
                    "_orig_mv = builtins.memoryview",
                    "builtins.memoryview = lambda obj: _FakeMv(obj) if isinstance(obj, _FakeMmap) else _orig_mv(obj)",
                    "_orig_read_text = pathlib.Path.read_text",
                    "def _patched_read_text(self, *a, **kw):",
                    "    if str(self) == '/proc/meminfo':",
                    "        meminfo_reads[0] += 1",
                    "        if post_init is not None and meminfo_reads[0] >= 2:",
                    "            avail[0] = post_init",
                    "        return f'MemAvailable:   {avail[0] // 1024} kB\\n'",
                    "    return _orig_read_text(self, *a, **kw)",
                    "pathlib.Path.read_text = _patched_read_text",
                    "# Stop cleanly right after Phase 1 readiness line is printed.",
                    "_orig_print = builtins.print",
                    "def _stopping_print(*a, **kw):",
                    "    _orig_print(*a, **kw)",
                    "    os.kill(os.getpid(), signal.SIGTERM)",
                    "builtins.print = _stopping_print",
                    f"code = {helper_py!r}",
                    "exec(compile(code, '<occupier-helper>', 'exec'), {'__name__': '__main__'})",
                    "_orig_print(json.dumps({'_alloc_calls': alloc_calls[0]}), flush=True)",
                ]
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(runner)],
            env={**minimal_env(), "CUTEAFD_MEMOCC_DIR": str(sim_dir)},
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"sim failed for {start_gib} GiB: stderr={proc.stderr}"
        out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(out_lines) >= 2, f"unexpected output: {proc.stdout!r}"
        return json.loads(out_lines[0]), int(json.loads(out_lines[-1])["_alloc_calls"])

    # Below 74 GiB: MUST abort cleanly with 0 bytes allocated (never drop down to 16 GiB!).
    info_70, calls_70 = _run_synthetic_phase1(70.0)
    assert info_70["status"] == "aborted"
    assert info_70["phase"] == "aborted_insufficient_starting_headroom"
    assert info_70["occupied_bytes"] == 0
    assert info_70["phase1_occupied_bytes"] == 0
    assert calls_70 == 0
    assert "insufficient starting MemAvailable" in info_70["error"]

    # Exactly 74 GiB (before == pre_stage_floor): MUST abort fail-closed (never emit status='occupied' with 0 bytes!).
    info_74, calls_74 = _run_synthetic_phase1(74.0)
    assert info_74["status"] == "aborted"
    assert info_74["phase"] == "aborted_insufficient_starting_headroom"
    assert info_74["occupied_bytes"] == 0
    assert info_74["phase1_occupied_bytes"] == 0
    assert info_74["mem_available_after_bytes"] == (74 << 30)
    assert calls_74 == 0
    assert "insufficient starting MemAvailable" in info_74["error"]

    # Concurrent dip race: starts at 75 GiB (> 74 GiB), but drops to 74 GiB before _fault_until allocates
    # any chunk -> Phase 1 occupies 0 bytes -> MUST abort fail-closed instead of emitting status='occupied'!
    info_zero_p1, calls_zero_p1 = _run_synthetic_phase1(75.0, tag="75-zero-p1", post_initial_avail_gib=74.0)
    assert info_zero_p1["status"] == "aborted"
    assert info_zero_p1["phase"] == "aborted_insufficient_starting_headroom"
    assert info_zero_p1["occupied_bytes"] == 0
    assert info_zero_p1["phase1_occupied_bytes"] == 0
    assert calls_zero_p1 == 0
    assert "Phase 1 occupied 0 bytes" in info_zero_p1["error"]

    # 75..78 GiB and 118 GiB (> pre_stage_floor): MUST allocate > 0 bytes down to 74 GiB and stay two-phase!
    for start_gib, expected_p1_gib in ((75.0, 1), (76.0, 2), (78.0, 4), (118.0, 44)):
        info_mid, calls_mid = _run_synthetic_phase1(start_gib)
        assert info_mid["status"] == "occupied", (start_gib, info_mid)
        assert info_mid["phase"] == "pre_stage", (start_gib, info_mid)
        assert info_mid["two_phase"] is True, (start_gib, info_mid)
        assert info_mid["occupied_bytes"] == (expected_p1_gib << 30), (start_gib, info_mid)
        assert info_mid["phase1_occupied_bytes"] == (expected_p1_gib << 30), (start_gib, info_mid)
        assert info_mid["mem_available_after_bytes"] == (74 << 30), (start_gib, info_mid)
        assert calls_mid > 0, (start_gib, calls_mid)

    # 3B. Live OS execution of generated helper (no mocks!) verifying abort < pre_stage_headroom and capped Phase 1 inside [headroom, headroom + 4 GiB].
    meminfo_lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    avail_kb = next(int(ln.split()[1]) for ln in meminfo_lines if ln.startswith("MemAvailable:"))
    avail_gib = avail_kb / (1024.0 * 1024.0)

    abort_launch, abort_cleanup, _ = mod.build_spark_memory_occupier_commands(
        host="spark-3",
        session_id="f3-live-abort",
        occupy_gib=2.0,
        safety_floor_gib=8.0,
        ttl_s=15,
        worker_container="cuteafd-spark-expert-spark-3-19441",
        pre_stage_headroom_gib=avail_gib + 10.0,
    )
    abort_proc = subprocess.run(["bash", "-c", abort_launch[-1]], capture_output=True, text=True, timeout=15, check=False)
    assert abort_proc.returncode == 0, abort_proc.stderr
    abort_info = json.loads(abort_proc.stdout.strip().splitlines()[0])
    assert abort_info["status"] == "aborted"
    assert abort_info["phase"] == "aborted_insufficient_starting_headroom"
    assert abort_info["occupied_bytes"] == 0
    assert not Path(abort_info["run_dir"]).exists()

    if avail_gib > 10.0:
        # Target 24 MiB above pre_stage_headroom (strictly inside the old +4 GiB bug window!).
        tight_headroom = round(avail_gib - 0.024, 3)
        tight_launch, tight_cleanup, _ = mod.build_spark_memory_occupier_commands(
            host="spark-3",
            session_id="f3-live-tight",
            occupy_gib=2.0,
            safety_floor_gib=8.0,
            ttl_s=15,
            worker_container="cuteafd-spark-expert-spark-3-19441",
            pre_stage_headroom_gib=tight_headroom,
        )
        tight_proc = subprocess.Popen(
            ["bash", "-c", tight_launch[-1]],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        tight_run_dir: Path | None = None
        try:
            ln, timed_out = mod._read_line_with_timeout(tight_proc.stdout, 10.0)
            assert not timed_out, tight_proc.stderr.read() if tight_proc.stderr else ""
            tight_info = json.loads((ln or "").strip())
            tight_run_dir = Path(tight_info["run_dir"])
            if tight_info["status"] == "occupied":
                # Derive exact expected phase/two_phase from the helper's own observed MemAvailable so
                # concurrent host RAM freeing between /proc/meminfo read and helper startup cannot flake.
                observed_before = int(tight_info["mem_available_before_bytes"])
                observed_headroom_delta = max(0, observed_before - int(tight_info["pre_stage_headroom_bytes"]))
                observed_full_target = min(
                    int(tight_info["requested_bytes"]),
                    max(0, observed_before - int(tight_info["safety_floor_bytes"])),
                )
                observed_phase1_occupied = int(tight_info["phase1_occupied_bytes"])
                if observed_phase1_occupied < observed_full_target:
                    assert tight_info["phase"] == "pre_stage", tight_info
                    assert tight_info["two_phase"] is True, tight_info
                else:
                    assert tight_info["phase"] == "complete", tight_info
                    assert tight_info["two_phase"] is False, tight_info
                assert 0 < observed_phase1_occupied <= min(
                    int(tight_info["requested_bytes"]),
                    observed_headroom_delta,
                ) + (64 << 20), (
                    f"Phase 1 consumed way past pre_stage_headroom: {tight_info}"
                )
            else:
                # If host MemAvailable dipped 24 MiB concurrently, aborting with 0 allocated is also strictly safe!
                assert tight_info["status"] == "aborted"
                assert tight_info["occupied_bytes"] == 0
        finally:
            subprocess.run(["bash", "-c", tight_cleanup[-1]], capture_output=True, text=True, timeout=15, check=False)
            if tight_proc.poll() is None:
                tight_proc.kill()
            tight_proc.wait(timeout=5)
            assert tight_run_dir is None or not tight_run_dir.exists()

    # 3C. Harness integration: aborted occupier writes `abort` to barrier, stops launcher, skips /health, and FAILS cleanly.
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f3-abort.config", rtx_gpus=1, spark_count=4)
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-f3",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "memory-refusal",
            "--nonce-seed",
            "seed-f3",
            "--output-dir",
            str(tmp_path / "f3-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-f3-abort", env={}, repo_root=fake_repo)
    ack_seen: dict[str, str | None] = {"value": None}
    launch_stopped = {"called": False}

    class BarrierWaitingLaunch:
        def __init__(self, cmd, **kwargs):
            bdir = Path((kwargs.get("env") or {})[mod.G5B_POST_PROBE_BARRIER_ENV])
            (bdir / "ready").write_text("42\n", encoding="utf-8")
            self._bdir = bdir
            self._ev = threading.Event()
            self.returncode: int | None = None

            def _lines():
                yield mod.G5B_POST_PROBE_BARRIER_MARKER + "\n"
                self._ev.wait(timeout=5.0)

            self.stdout = _lines()

        def poll(self):
            return self.returncode

        def terminate(self):
            launch_stopped["called"] = True
            ack_f = self._bdir / "ack"
            if ack_f.is_file():
                ack_seen["value"] = ack_f.read_text(encoding="utf-8").strip()
            self.returncode = -15
            self._ev.set()

        def kill(self):
            self.terminate()

        def wait(self, timeout=None):
            self._ev.wait(timeout=timeout)
            return -15

    class AbortingOccupier:
        def __init__(self, cmd, **kwargs):
            self.stdout = io.StringIO(
                json.dumps(
                    {
                        "status": "aborted",
                        "phase": "aborted_insufficient_starting_headroom",
                        "error": "insufficient starting MemAvailable (70.00 GiB < required pre_stage_headroom 74.00 GiB)",
                        "occupied_bytes": 0,
                    }
                )
                + "\n"
            )

        def terminate(self):
            return None

        def kill(self):
            return None

        def wait(self, timeout=None):
            return 0

    class MustNotWaitReadyClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            raise AssertionError("must not await server /health after occupier aborted on insufficient headroom")

    def _ok_subproc(cmd, **kwargs):
        return subprocess.CompletedProcess([str(x) for x in cmd], 0, "", "")

    res_abort = mod.run_g5_fault_stage(
        plan,
        MustNotWaitReadyClient(),
        mod.TeardownTracker(run_subprocess=_ok_subproc),
        run_subprocess=_ok_subproc,
        popen_factory=AbortingOccupier,
        launch_popen_factory=BarrierWaitingLaunch,
    )
    assert launch_stopped["called"] is True
    assert ack_seen["value"] == "abort"
    assert res_abort["verdict"] == "FAIL"
    sub_ab = res_abort["subtests"]["g5b_real_memory_refusal"]
    assert sub_ab["evaluation"]["verdict"] == "FAIL"
    assert any("aborted before pre-stage" in v for v in sub_ab["evaluation"]["violations"])

    # 3D. Launcher-side fail-closed guard: even if an occupier emits status='occupied' with occupied_bytes == 0,
    #     run_g5_fault_stage MUST NOT write ack=ok, MUST write ack=abort, stop the launcher, and FAIL with violation!
    ack_seen["value"] = None
    launch_stopped["called"] = False

    class ZeroByteOccupiedOccupier:
        def __init__(self, cmd, **kwargs):
            self.stdout = io.StringIO(
                json.dumps(
                    {
                        "status": "occupied",
                        "phase": "pre_stage",
                        "two_phase": True,
                        "occupied_bytes": 0,
                        "phase1_occupied_bytes": 0,
                    }
                )
                + "\n"
            )

        def terminate(self):
            return None

        def kill(self):
            return None

        def wait(self, timeout=None):
            return 0

    res_zero = mod.run_g5_fault_stage(
        plan,
        MustNotWaitReadyClient(),
        mod.TeardownTracker(run_subprocess=_ok_subproc),
        run_subprocess=_ok_subproc,
        popen_factory=ZeroByteOccupiedOccupier,
        launch_popen_factory=BarrierWaitingLaunch,
    )
    assert launch_stopped["called"] is True
    assert ack_seen["value"] == "abort"
    assert res_zero["verdict"] == "FAIL"
    sub_zero = res_zero["subtests"]["g5b_real_memory_refusal"]
    assert sub_zero["receipt"]["occupier"]["barrier_acknowledged"] is False
    assert sub_zero["receipt"]["occupier"]["aborted"] is True
    assert "positive Phase 1 occupied_bytes" in str(sub_zero["receipt"]["occupier"].get("error") or "")
    assert sub_zero["evaluation"]["verdict"] == "FAIL"
    assert any("positive Phase 1 occupied_bytes" in v or "occupy > 0 bytes" in v for v in sub_zero["evaluation"]["violations"])


def test_ocr1761_f4_timeout_kills_launcher_process_group_and_tears_down_without_stdout_close_deadlock(tmp_path: Path):
    """OCR #1761 Finding #4: launch timeout kills the entire launcher process group (including grandchildren holding stdout) and runs teardown without deadlocking on stdout.close()."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-f4.config", rtx_gpus=1, spark_count=4)

    def _make_plan(out_name: str):
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-f4",
                "--stages",
                "g5-fault",
                "--g5-subtests",
                "memory-refusal",
                "--nonce-seed",
                "seed-f4",
                "--output-dir",
                str(tmp_path / out_name),
            ]
        )
        return mod.build_qual_plan(args, session_id=f"sess-{out_name}", env={}, repo_root=fake_repo)

    class ImmediateOccupier:
        def __init__(self, cmd, **kwargs):
            self.stdout = io.StringIO(json.dumps({"status": "occupied", "occupied_bytes": 44 << 30}) + "\n")

        def terminate(self):
            return None

        def kill(self):
            return None

        def wait(self, timeout=None):
            return 0

    class UnusedClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            raise AssertionError("should have timed out before wait_ready")

    # 4A. Real subprocess launcher with a background grandchild holding stdout write fd open in the same process group.
    gc_pid_file = tmp_path / "grandchild.pid"
    hanging_launcher = tmp_path / "hanging-with-grandchild.sh"
    hanging_launcher.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'bdir="${CUTEAFD_TEST_POST_PROBE_BARRIER_DIR:?missing}"',
                'echo "$$" > "$bdir/ready"',
                f'echo {shlex.quote(mod.G5B_POST_PROBE_BARRIER_MARKER)}',
                'while [[ ! -f "$bdir/ack" ]]; do sleep 0.02; done',
                "sleep 60 &",
                f'echo "$!" > {shlex.quote(str(gc_pid_file))}',
                "sleep 60",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hanging_launcher.chmod(0o755)

    plan_a = _make_plan("f4a-out")
    plan_a.g5_fault_plan["g5b_real_memory_refusal"]["arm"]["launch_command"] = [str(hanging_launcher)]
    teardown_labels_a: list[str] = []

    def _subproc_a(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "cuteafd-qual-memocc-" in cmd_list[-1]:
            teardown_labels_a.append("occupier_cleanup")
        elif cmd_list[0].endswith("stop.sh"):
            teardown_labels_a.append("stop_sh")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="launch timed out"):
        mod.run_g5_fault_stage(
            plan_a,
            UnusedClient(),
            mod.TeardownTracker(run_subprocess=_subproc_a),
            run_subprocess=_subproc_a,
            popen_factory=ImmediateOccupier,
            launch_popen_factory=subprocess.Popen,
            launch_timeout_override_s=0.4,
        )
    elapsed_a = time.monotonic() - t0
    assert elapsed_a < 5.0, f"timeout teardown hung ({elapsed_a:.2f}s)"
    assert "occupier_cleanup" in teardown_labels_a
    assert "stop_sh" in teardown_labels_a
    assert gc_pid_file.is_file()
    gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
    # Grandchild in the launcher's process group MUST have been killed!
    deadline = time.monotonic() + 2.0
    gc_dead = False
    while time.monotonic() < deadline:
        try:
            os.kill(gc_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            gc_dead = True
            break
    if not gc_dead:
        try:
            os.kill(gc_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert gc_dead, f"background grandchild PID {gc_pid} survived launcher timeout!"

    # 4B. Even if a descendant escapes into a separate session via `setsid` while still holding stdout write fd open,
    #     cancellable select reader exits promptly and teardown completes without deadlocking!
    escaped_pid_file = tmp_path / "escaped.pid"
    escaped_launcher = tmp_path / "hanging-with-escaped-grandchild.sh"
    escaped_launcher.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'bdir="${CUTEAFD_TEST_POST_PROBE_BARRIER_DIR:?missing}"',
                'echo "$$" > "$bdir/ready"',
                f'echo {shlex.quote(mod.G5B_POST_PROBE_BARRIER_MARKER)}',
                'while [[ ! -f "$bdir/ack" ]]; do sleep 0.02; done',
                "setsid sleep 15 </dev/null &",
                f'echo "$!" > {shlex.quote(str(escaped_pid_file))}',
                "sleep 60",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    escaped_launcher.chmod(0o755)

    plan_b = _make_plan("f4b-out")
    plan_b.g5_fault_plan["g5b_real_memory_refusal"]["arm"]["launch_command"] = [str(escaped_launcher)]
    teardown_labels_b: list[str] = []

    def _subproc_b(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "cuteafd-qual-memocc-" in cmd_list[-1]:
            teardown_labels_b.append("occupier_cleanup")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    try:
        t1 = time.monotonic()
        with pytest.raises(RuntimeError, match="launch timed out"):
            mod.run_g5_fault_stage(
                plan_b,
                UnusedClient(),
                mod.TeardownTracker(run_subprocess=_subproc_b),
                run_subprocess=_subproc_b,
                popen_factory=ImmediateOccupier,
                launch_popen_factory=subprocess.Popen,
                launch_timeout_override_s=0.35,
            )
        elapsed_b = time.monotonic() - t1
        assert elapsed_b < 5.0, f"escaped-grandchild timeout teardown hung ({elapsed_b:.2f}s)"
        assert "occupier_cleanup" in teardown_labels_b
    finally:
        if escaped_pid_file.is_file():
            try:
                esc_pid = int(escaped_pid_file.read_text(encoding="utf-8").strip())
                os.kill(esc_pid, signal.SIGKILL)
            except Exception:
                pass

    # 4C. Non-fd mock stream whose readline() stays blocked after timeout:
    #     teardown_all() runs BEFORE reader join, and stdout.close() is NOT called while reader is still alive!
    unblock_mock = threading.Event()
    order_c: list[str] = []
    close_called_while_blocked = {"value": False}

    class BlockedNonFdLaunchProc:
        def __init__(self, cmd, **kwargs):
            bdir = Path((kwargs.get("env") or {})[mod.G5B_POST_PROBE_BARRIER_ENV])
            (bdir / "ready").write_text("77\n", encoding="utf-8")
            self.returncode: int | None = None

            class _LockedStream:
                def __init__(self_s):
                    self_s._first = True

                def readline(self_s) -> str:
                    if self_s._first:
                        self_s._first = False
                        return mod.G5B_POST_PROBE_BARRIER_MARKER + "\n"
                    unblock_mock.wait(timeout=15.0)
                    return ""

                def close(self_s) -> None:
                    if not unblock_mock.is_set():
                        close_called_while_blocked["value"] = True
                    order_c.append("stdout_close")

            self.stdout = _LockedStream()

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout or 0.1)
            return self.returncode

    def _subproc_c(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "cuteafd-qual-memocc-" in cmd_list[-1]:
            order_c.append("occupier_cleanup")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    plan_c = _make_plan("f4c-out")
    try:
        with pytest.raises(RuntimeError, match="launch timed out"):
            mod.run_g5_fault_stage(
                plan_c,
                UnusedClient(),
                mod.TeardownTracker(run_subprocess=_subproc_c),
                run_subprocess=_subproc_c,
                popen_factory=ImmediateOccupier,
                launch_popen_factory=BlockedNonFdLaunchProc,
                launch_timeout_override_s=0.1,
            )
    finally:
        unblock_mock.set()
    assert "occupier_cleanup" in order_c
    assert close_called_while_blocked["value"] is False, "must never call blocking stdout.close() while reader is still alive!"


def test_ocr1762_f1_normal_launcher_and_occupier_exit_still_clean_up_pgid_descendants(tmp_path: Path):
    """OCR #1762 Finding #1: even after the launcher or occupier leader exits 0 and is reaped, cleanup retains the dedicated PGID and kills surviving process-group descendants."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-1762-f1.config", rtx_gpus=1, spark_count=4)
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-1762-f1",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "memory-refusal",
            "--nonce-seed",
            "seed-1762-f1",
            "--output-dir",
            str(tmp_path / "f1-out"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-1762-f1", env={}, repo_root=fake_repo)

    # Real bash launcher that engages the post-probe barrier, spawns BOTH a normal child AND a
    # SIGTERM-ignoring child in its dedicated process group (with fds closed so stdout EOFs cleanly),
    # and then exits 0 normally (so launch_proc.wait() reaps the leader before wait_ready() runs!).
    launch_child_pid_file = tmp_path / "launch-surviving-child.pid"
    launch_stubborn_pid_file = tmp_path / "launch-stubborn-child.pid"
    normal_exit_launcher = tmp_path / "normal-exit-with-child.sh"
    normal_exit_launcher.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'bdir="${CUTEAFD_TEST_POST_PROBE_BARRIER_DIR:?missing}"',
                'echo "$$" > "$bdir/ready"',
                f'echo {shlex.quote(mod.G5B_POST_PROBE_BARRIER_MARKER)}',
                'while [[ ! -f "$bdir/ack" ]]; do sleep 0.02; done',
                "sleep 60 </dev/null >/dev/null 2>&1 &",
                f'echo "$!" > {shlex.quote(str(launch_child_pid_file))}',
                "bash -c 'trap \"\" TERM; sleep 60' </dev/null >/dev/null 2>&1 &",
                f'echo "$!" > {shlex.quote(str(launch_stubborn_pid_file))}',
                "exit 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    normal_exit_launcher.chmod(0o755)
    plan.g5_fault_plan["g5b_real_memory_refusal"]["arm"]["launch_command"] = [str(normal_exit_launcher)]

    # Real bash occupier wrapper that emits valid Phase 1 JSON (> 0 bytes), spawns a surviving child
    # in its own dedicated process group (occ_pgid), and exits 0 immediately!
    occ_child_pid_file = tmp_path / "occ-surviving-child.pid"
    early_exit_occ = tmp_path / "early-exit-occ-with-child.sh"
    occ_payload = json.dumps(
        {"status": "occupied", "phase": "pre_stage", "two_phase": True, "occupied_bytes": 44 << 30, "phase1_occupied_bytes": 44 << 30}
    )
    early_exit_occ.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                "sleep 60 </dev/null >/dev/null 2>&1 &",
                f'echo "$!" > {shlex.quote(str(occ_child_pid_file))}',
                f"printf '%s\\n' {shlex.quote(occ_payload)}",
                "exit 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    early_exit_occ.chmod(0o755)
    plan.g5_fault_plan["g5b_real_memory_refusal"]["occupier"]["launch_command"] = [str(early_exit_occ)]

    children_alive_during_wait_ready: dict[str, bool] = {}

    class InspectingClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            # Verify both launcher children survived the launcher leader's normal exit 0!
            for label, pfile in (
                ("launch_child", launch_child_pid_file),
                ("launch_stubborn", launch_stubborn_pid_file),
                ("occ_child", occ_child_pid_file),
            ):
                pid = int(pfile.read_text(encoding="utf-8").strip())
                try:
                    os.kill(pid, 0)
                    children_alive_during_wait_ready[label] = True
                except ProcessLookupError:
                    children_alive_during_wait_ready[label] = False

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1"

        def get_memory_snapshot(self) -> dict[str, Any]:
            return {"devices": []}

        def get_bench_status(self) -> dict[str, Any]:
            return {}

        def run_bench_panels(self, panels, *, baseline: bool = False, timeout_s: float = 30.0) -> dict[str, Any]:
            return {}

        def chat_completion_greedy(self, **kwargs) -> dict[str, Any]:
            return {"content": "ok"}

    def _ok_subproc(cmd, **kwargs):
        return subprocess.CompletedProcess([str(x) for x in cmd], 0, "", "")

    def _assert_pid_dead(pid: int, label: str) -> None:
        deadline = time.monotonic() + 2.0
        dead = False
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                dead = True
                break
        if not dead:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        assert dead, f"surviving {label} PID {pid} was NOT killed after leader exited 0!"

    try:
        mod.run_g5_fault_stage(
            plan,
            InspectingClient(),
            mod.TeardownTracker(run_subprocess=_ok_subproc),
            run_subprocess=_ok_subproc,
            popen_factory=subprocess.Popen,
            launch_popen_factory=subprocess.Popen,
        )
        assert children_alive_during_wait_ready == {
            "launch_child": False,
            "launch_stubborn": False,
            "occ_child": True,
        }, (
            "launcher PGID descendants must be terminated BEFORE launch_proc is reaped (before wait_ready), "
            "while occupier PGID descendants stay alive until finally!"
        )
        for label, pfile in (
            ("launch_child", launch_child_pid_file),
            ("launch_stubborn", launch_stubborn_pid_file),
            ("occ_child", occ_child_pid_file),
        ):
            assert pfile.is_file(), f"missing {label} pid file"
            _assert_pid_dead(int(pfile.read_text(encoding="utf-8").strip()), label)

        # Also verify _stop_process_group NEVER signals a PGID once proc has already been reaped
        # (prevents signaling an unrelated process group if the OS recycles the old PGID).
        reaped_proc = subprocess.Popen(["/bin/true"], start_new_session=True)
        reaped_pgid = reaped_proc.pid
        assert reaped_proc.wait(timeout=5.0) == 0
        killpg_calls: list[tuple[int, int]] = []
        orig_killpg = mod.os.killpg
        try:
            def _spy_killpg(pgid_arg: int, sig_arg: int) -> None:
                killpg_calls.append((pgid_arg, sig_arg))
                return orig_killpg(pgid_arg, sig_arg)

            mod.os.killpg = _spy_killpg  # type: ignore[assignment]
            mod._stop_process_group(reaped_proc, pgid=reaped_pgid, term_timeout_s=1.0, kill_timeout_s=1.0)
            mod._stop_process_group(reaped_proc, pgid=reaped_pgid, force_kill=True)
        finally:
            mod.os.killpg = orig_killpg  # type: ignore[assignment]
        assert killpg_calls == [], f"_stop_process_group must never signal an already-reaped PGID: {killpg_calls}"

        # Verify waitid(WNOWAIT) fallback retries EINTR/InterruptedError instead of abandoning pinned cleanup.
        eintr_proc = subprocess.Popen(["/bin/true"], start_new_session=True)
        orig_pidfd = getattr(mod.os, "pidfd_open", None)
        orig_waitid = getattr(mod.os, "waitid", None)
        waitid_attempts = {"n": 0}
        try:
            if callable(orig_waitid):
                mod.os.pidfd_open = None  # type: ignore[assignment]
                def _eintr_then_real_waitid(idtype: int, pid_arg: int, options: int):
                    waitid_attempts["n"] += 1
                    if waitid_attempts["n"] == 1:
                        raise InterruptedError(mod.errno.EINTR, "interrupted")
                    if waitid_attempts["n"] == 2:
                        raise OSError(mod.errno.EINTR, "interrupted-oserror")
                    return orig_waitid(idtype, pid_arg, options)
                mod.os.waitid = _eintr_then_real_waitid  # type: ignore[assignment]
                assert mod._wait_pid_exit_without_reap(eintr_proc, 5.0) is True
                assert waitid_attempts["n"] >= 3
                assert eintr_proc.returncode is None, "waitid WNOWAIT must leave leader unreaped!"
        finally:
            if orig_pidfd is not None:
                mod.os.pidfd_open = orig_pidfd  # type: ignore[assignment]
            if orig_waitid is not None:
                mod.os.waitid = orig_waitid  # type: ignore[assignment]
            eintr_proc.wait(timeout=5.0)
    finally:
        for pfile in (launch_child_pid_file, launch_stubborn_pid_file, occ_child_pid_file):
            if pfile.is_file():
                try:
                    os.kill(int(pfile.read_text(encoding="utf-8").strip()), signal.SIGKILL)
                except Exception:
                    pass

    # Guardrail: _stop_process_group MUST refuse to signal our own process group even if passed os.getpgrp().
    class _DoneProc:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    mod._stop_process_group(_DoneProc(), pgid=os.getpgrp(), force_kill=True)
    mod._stop_process_group(_DoneProc(), pgid=os.getpgrp(), force_kill=False)


def test_fix1_g2_cache_exact_v41_swa_info_and_exact_family_fail_closed():
    """Bug 1 (#570 Run A): V4.1 SWA bounded-replay cache_exact info (exact whole restores, continuation uncovered) passes without weakening exact families."""
    mod = load_module()

    def _make_v41_cache_check(
        *,
        status: str = "info",
        prompt_tokens: int = 10181,
        prompt_restored: int = 10181,
        prompt_rows_compared: int = 2,
        turn_tokens: int = 9773,
        turn_restored: int = 9773,
        turn_rows_compared: int = 2,
        turn_prompt_rows_compared: int = 24,
        continuation_covered: Any = False,
        cvc_kl: float = 0.00014487026380371933,
        cvc_top1: Any = 1,
        cvc_warm_argmax: Any = 455,
        cvc_cold_argmax: Any = 455,
        summary: str | None = None,
    ) -> dict[str, Any]:
        if summary is None:
            summary = (
                f"prompt end: {prompt_restored} restored, {prompt_rows_compared} rows byte-identical · "
                f"turn end: {turn_restored} restored, {turn_rows_compared} rows byte-identical · "
                "cold recompute identical · short fresh continuation path not covered"
            )
        return {
            "id": "cache_exact",
            "status": status,
            "summary": summary,
            "metrics": {
                "prompt_tokens": prompt_tokens,
                "prompt_restored": prompt_restored,
                "prompt_rows_compared": prompt_rows_compared,
                "turn_tokens": turn_tokens,
                "turn_restored": turn_restored,
                "turn_rows_compared": turn_rows_compared,
                "turn_prompt_rows_compared": turn_prompt_rows_compared,
                "continuation_covered": continuation_covered,
                "continuation_seed_final_units": None,
                "continuation_final_units": None,
                "continuation_vs_cold": {
                    "byte_identical": False,
                    "kl": cvc_kl,
                    "top1": cvc_top1,
                    "warm_argmax": cvc_warm_argmax,
                    "cold_argmax": cvc_cold_argmax,
                },
            },
        }

    def _report_with_cache(family: str | None, cache_chk: dict[str, Any] | None, *, kl: float = 0.0852762112) -> dict[str, Any]:
        rep = _make_bench_report(kl=kl, prefill_kl=0.0840464670, cache_exact_status="pass")
        if family is not None:
            rep["server"]["family"] = family
        rep["baseline"]["quality"]["checks"] = [cache_chk] if cache_chk is not None else []
        rep["baseline"]["quality"]["status"] = "pass"
        return rep

    # 1. Positive: real Run A DeepSeek V4.1 shape (`status="info"`, exact prompt+turn restores, continuation uncovered).
    v41_local = _report_with_cache("deepseek_v41", _make_v41_cache_check())
    v41_spark = _report_with_cache("deepseek_v41", _make_v41_cache_check())
    ce = mod.extract_cache_exact_summary(v41_spark)
    assert ce["present"] is True
    assert ce["pass"] is True
    assert ce["status"] == "info"
    assert ce["exact_whole_restores"] is True
    assert ce["approximate_replay_family"] is True

    ev_pass = mod.evaluate_g2_fidelity_comparison(v41_local, v41_spark, max_kl_delta=0.0)
    assert ev_pass["ok"] is True
    assert ev_pass["verdict"] == "PASS"
    assert ev_pass["cache_exact"]["pass"] is True

    # Also accepts `cold recompute differs (prefill not bit-reproducible; not a cache defect)` from baseline.rs:716.
    v41_cold_diff = _report_with_cache(
        "deepseek_v41",
        _make_v41_cache_check(
            summary=(
                "prompt end: 10181 restored, 2 rows byte-identical · "
                "turn end: 9773 restored, 2 rows byte-identical · "
                "cold recompute differs (prefill not bit-reproducible; not a cache defect) · "
                "short fresh continuation path not covered"
            )
        ),
    )
    assert mod.extract_cache_exact_summary(v41_cold_diff)["pass"] is True

    # 2. Negative: exact families MUST NEVER pass with status="info" (zero weakening of exact families!).
    for exact_family in ("qwen4", "glm5", "hy4", "step5", None):
        exact_rep = _report_with_cache(exact_family, _make_v41_cache_check())
        exact_ce = mod.extract_cache_exact_summary(exact_rep)
        assert exact_ce["present"] is True
        assert exact_ce["pass"] is False
        assert exact_ce["status"] == "info"
        assert exact_ce["reason"] == "info_status_disallowed_for_exact_family"
        ev_exact = mod.evaluate_g2_fidelity_comparison(exact_rep, exact_rep, max_kl_delta=0.0)
        assert ev_exact["verdict"] == "FAIL"
        assert any("cache_exact" in v for v in ev_exact["violations"])

    # 3. Negative: genuine cache_exact failures on deepseek_v41 STILL FAIL closed!
    bad_v41_cases = [
        ("explicit_fail", _make_v41_cache_check(status="fail")),
        ("skipped", _make_v41_cache_check(status="skipped")),
        ("unsupported", _make_v41_cache_check(status="unsupported")),
        ("bare_info_no_metrics", {"id": "cache_exact", "status": "info"}),
        ("partial_prompt_restore", _make_v41_cache_check(prompt_restored=9000)),
        ("partial_turn_restore", _make_v41_cache_check(turn_restored=8000)),
        ("insufficient_prompt_rows", _make_v41_cache_check(prompt_rows_compared=1)),
        ("insufficient_turn_rows", _make_v41_cache_check(turn_rows_compared=1)),
        ("insufficient_turn_prompt_rows", _make_v41_cache_check(turn_prompt_rows_compared=1)),
        ("continuation_covered_true_info", _make_v41_cache_check(continuation_covered=True)),
        (
            "summary_rows_differ",
            _make_v41_cache_check(
                summary=(
                    "prompt end: 10181 restored, rows DIFFER at [10181] · "
                    "turn end: 9773 restored, 2 rows byte-identical · short fresh continuation path not covered"
                )
            ),
        ),
        (
            "summary_turn_prompt_no_whole_restore",
            _make_v41_cache_check(
                summary=(
                    "prompt end: 10181 restored, 2 rows byte-identical · "
                    "turn end: 9773 restored, 2 rows byte-identical · "
                    "turn's prompt: no whole restore (0/9750) · short fresh continuation path not covered"
                )
            ),
        ),
        ("cvc_argmax_mismatch", _make_v41_cache_check(cvc_top1=0, cvc_warm_argmax=455, cvc_cold_argmax=999)),
        (
            "cvc_missing_key",
            (lambda c: (c["metrics"].pop("continuation_vs_cold"), c)[1])(_make_v41_cache_check()),
        ),
        (
            "cvc_none",
            (lambda c: (c["metrics"].__setitem__("continuation_vs_cold", None), c)[1])(_make_v41_cache_check()),
        ),
        (
            "cvc_empty_dict",
            (lambda c: (c["metrics"].__setitem__("continuation_vs_cold", {}), c)[1])(_make_v41_cache_check()),
        ),
    ]
    for label, chk in bad_v41_cases:
        bad_rep = _report_with_cache("deepseek_v41", chk)
        res = mod.extract_cache_exact_summary(bad_rep)
        assert res["present"] is True, label
        assert res["pass"] is False, f"{label} must fail closed: {res}"
        if label in ("cvc_missing_key", "cvc_none"):
            assert res["reason"] == "continuation_vs_cold_missing", f"{label}: {res}"
        if chk["status"] in ("skipped", "unsupported", "fail", "info"):
            assert res["status"] == chk["status"], f"{label} must report truthful status"
        ev_bad = mod.evaluate_g2_fidelity_comparison(v41_local, bad_rep, max_kl_delta=0.0)
        assert ev_bad["verdict"] == "FAIL", f"{label} must fail G2 evaluation"

    # Missing check still reports status="missing" and fails.
    missing_rep = _report_with_cache("deepseek_v41", None)
    assert mod.extract_cache_exact_summary(missing_rep)["status"] == "missing"
    assert mod.evaluate_g2_fidelity_comparison(v41_local, missing_rep)["verdict"] == "FAIL"

    # Regression: baseline pass -> candidate info fails closed.
    v41_pass_base = _report_with_cache("deepseek_v41", _make_v41_cache_check(status="pass"))
    ev_reg = mod.evaluate_g2_fidelity_comparison(v41_pass_base, v41_spark, max_kl_delta=0.0)
    assert ev_reg["verdict"] == "FAIL"
    assert any("regressed from baseline status='pass'" in v for v in ev_reg["violations"])

    # Continuation KL drift between local and spark fails closed under max_kl_delta=0.0.
    v41_cvc_drift = _report_with_cache("deepseek_v41", _make_v41_cache_check(cvc_kl=0.00050))
    ev_drift = mod.evaluate_g2_fidelity_comparison(v41_local, v41_cvc_drift, max_kl_delta=0.0)
    assert ev_drift["verdict"] == "FAIL"
    assert any("continuation_vs_cold KL delta" in v for v in ev_drift["violations"])


def test_fix2_g4_matched_load_spark_vs_local_and_fail_closed(tmp_path: Path):
    """Bug 2 (#570 Run A): G4 compares spark vs local at the SAME matched burst load, rejects unmatched loads, and preserves thermal gating."""
    mod = load_module()
    clean_mem = {"ok": True, "other_bytes_total": 0}
    burst_lp = {
        "mode": "burst",
        "decode_concurrency": 1,
        "decode_prompt_count": 4,
        "prefill_burst_count": 2,
        "prefill_target_tokens": 8192,
        "max_tokens": 64,
    }
    quiet_lp = {**burst_lp, "mode": "quiet", "prefill_burst_count": 0, "prefill_target_tokens": 0}
    hashes_dec = ["h1", "h2", "h3", "h4"]
    hashes_pre = ["p1", "p2"]

    spark_quiet = {
        "load_profile": quiet_lp,
        "concurrency": 1,
        "decode_read_latency_us_per_rank": 2.3,
        "spark_cpu_pct": {"spark-0": 5.6, "spark-1": 5.7, "spark-2": 5.7, "spark-3": 5.6},
        "moe_tpot_p99_ms": 11.3,  # C1 quiet decode is ~2x faster than concurrent 2x8K burst!
        "memory": clean_mem,
        "thermal": _make_clean_thermal(),
    }
    base_dec_out = [
        {"id": "p0", "prompt_sha256": "h1", "content": "exact-answer", "reasoning_content": ""},
        {"id": "p1", "prompt_sha256": "h2", "content": "second-answer", "reasoning_content": ""},
    ]
    local_burst = {
        "load_profile": burst_lp,
        "concurrency": 3,
        "prompt_sha256s": hashes_dec,
        "prefill_prompt_sha256s": hashes_pre,
        "moe_tpot_p99_ms": 23.0,
        "decode_outputs": base_dec_out,
        "memory": clean_mem,
        "thermal": _make_clean_thermal(),
    }
    spark_burst = {
        "load_profile": burst_lp,
        "concurrency": 3,
        "prompt_sha256s": hashes_dec,
        "prefill_prompt_sha256s": hashes_pre,
        "decode_read_latency_us_per_rank": 3.013,
        "spark_cpu_pct": {"spark-0": 5.75, "spark-1": 5.8, "spark-2": 5.75, "spark-3": 5.76},
        "moe_tpot_p99_ms": 23.5,  # +2.17% vs matched local_burst (+108% vs quiet!) -> PASS!
        "decode_outputs": [dict(r) for r in base_dec_out],
        "memory": clean_mem,
        "thermal": _make_clean_thermal(),
    }

    ok = mod.evaluate_g4_interference(spark_quiet, spark_burst, baseline_burst_metrics=local_burst)
    assert ok["verdict"] == "PASS"
    assert ok["matched_load_verified"] is True
    assert ok["burst_prompt_parity_ok"] is True
    assert ok["moe_tpot_p99_regression_pct"] == round(100.0 * (23.5 - 23.0) / 23.0, 4)

    # Negative: missing burst_prompt_parity AND absent decode_outputs MUST fail closed (never fail open!).
    missing_parity = mod.evaluate_g4_interference(
        spark_quiet,
        {k: v for k, v in spark_burst.items() if k != "decode_outputs"},
        baseline_burst_metrics={k: v for k, v in local_burst.items() if k != "decode_outputs"},
    )
    assert missing_parity["verdict"] == "FAIL"
    assert missing_parity["matched_load_verified"] is False
    assert missing_parity["burst_prompt_parity_ok"] is False
    assert "missing G4 burst prompt/output parity evidence (fail closed)" in missing_parity["violations"]

    # Negative: unmatched load_profile (quiet baseline vs burst candidate) fails closed.
    unmatched_lp = mod.evaluate_g4_interference(
        spark_quiet, spark_burst, baseline_burst_metrics={**local_burst, "load_profile": quiet_lp}
    )
    assert unmatched_lp["verdict"] == "FAIL"
    assert unmatched_lp["matched_load_verified"] is False
    assert any("unmatched G4 load_profile" in v for v in unmatched_lp["violations"])

    # Negative: comparing two quiet windows fails closed.
    both_quiet = mod.evaluate_g4_interference(
        spark_quiet,
        {**spark_burst, "load_profile": quiet_lp},
        baseline_burst_metrics={**local_burst, "load_profile": quiet_lp},
    )
    assert both_quiet["verdict"] == "FAIL"
    assert any("invalid G4 burst load_profile" in v for v in both_quiet["violations"])

    # Negative: unmatched concurrency (e.g. C1 baseline vs C16 burst) fails closed.
    unmatched_c = mod.evaluate_g4_interference(
        spark_quiet,
        {**spark_burst, "concurrency": 16},
        baseline_burst_metrics={**local_burst, "concurrency": 1},
    )
    assert unmatched_c["verdict"] == "FAIL"
    assert any("unmatched G4 concurrency" in v for v in unmatched_c["violations"])

    # Negative: unmatched prompt hashes fail closed.
    unmatched_p = mod.evaluate_g4_interference(
        spark_quiet,
        spark_burst,
        baseline_burst_metrics={**local_burst, "prompt_sha256s": ["other"]},
    )
    assert unmatched_p["verdict"] == "FAIL"
    assert any("unmatched G4 prompt_sha256s" in v for v in unmatched_p["violations"])

    # Negative: missing moe_tpot_p99_ms fails closed (never silently skips TPOT check!).
    missing_tpot = mod.evaluate_g4_interference(
        spark_quiet, {**spark_burst, "moe_tpot_p99_ms": None}, baseline_burst_metrics=local_burst
    )
    assert missing_tpot["verdict"] == "FAIL"
    assert any("missing or non-positive matched-load MoE TPOT p99" in v for v in missing_tpot["violations"])

    # Negative: genuine spark TPOT p99 regression (+6.5% vs matched local burst) fails closed.
    regressed = mod.evaluate_g4_interference(
        spark_quiet, {**spark_burst, "moe_tpot_p99_ms": 24.5}, baseline_burst_metrics=local_burst
    )
    assert regressed["verdict"] == "FAIL"
    assert any("MoE TPOT p99 regression" in v for v in regressed["violations"])

    # Negative: baseline_burst thermal confound marks CONFOUNDED (never false PASS!).
    th_base = mod.evaluate_g4_interference(
        spark_quiet,
        spark_burst,
        baseline_burst_metrics={
            **local_burst,
            "thermal": {"available": True, "confounded": True, "reasons": ["gpu0:throttle_fraction(0.250>=0.100)"]},
        },
    )
    assert th_base["verdict"] == "CONFOUNDED"
    assert th_base["thermal_confounded"] is True
    assert any(r.startswith("baseline_burst:") for r in th_base["thermal_confound_reasons"])

    # Negative: nonzero other_bytes on baseline_burst fails closed.
    dirty_base = mod.evaluate_g4_interference(
        spark_quiet,
        spark_burst,
        baseline_burst_metrics={**local_burst, "memory": {"ok": False, "other_bytes_total": 4096}},
    )
    assert dirty_base["verdict"] == "FAIL"
    assert any("baseline_burst: memory audit failed" in v for v in dirty_base["violations"])

    # Matched burst_prompt_parity passes cleanly; prompt mismatch or greedy output divergence FAILS closed!
    parity_exact = mod.compare_greedy_outputs(base_dec_out, [dict(r) for r in base_dec_out])
    ev_parity_ok = mod.evaluate_g4_interference(
        spark_quiet,
        {k: v for k, v in spark_burst.items() if k != "decode_outputs"},
        baseline_burst_metrics={k: v for k, v in local_burst.items() if k != "decode_outputs"},
        burst_prompt_parity=parity_exact,
    )
    assert ev_parity_ok["verdict"] == "PASS"
    assert ev_parity_ok["burst_prompt_parity_ok"] is True

    parity_prompt_mismatch = mod.compare_greedy_outputs(
        base_dec_out,
        [{**base_dec_out[0], "prompt_sha256": "different-hash"}, dict(base_dec_out[1])],
    )
    assert parity_prompt_mismatch["prompts_matched"] is False
    ev_pm = mod.evaluate_g4_interference(
        spark_quiet,
        spark_burst,
        baseline_burst_metrics=local_burst,
        burst_prompt_parity=parity_prompt_mismatch,
    )
    assert ev_pm["verdict"] == "FAIL"
    assert ev_pm["matched_load_verified"] is False
    assert ev_pm["burst_prompt_parity_ok"] is False
    assert any("burst prompt parity failed" in v for v in ev_pm["violations"])

    parity_output_diverge = mod.compare_greedy_outputs(
        base_dec_out,
        [{**base_dec_out[0], "content": "diverged-spark-answer"}, dict(base_dec_out[1])],
    )
    assert parity_output_diverge["prompts_matched"] is True
    assert parity_output_diverge["text_exact"] is False
    ev_od = mod.evaluate_g4_interference(
        spark_quiet,
        spark_burst,
        baseline_burst_metrics=local_burst,
        burst_prompt_parity=parity_output_diverge,
    )
    assert ev_od["verdict"] == "FAIL"
    assert ev_od["matched_load_verified"] is False
    assert ev_od["burst_prompt_parity_ok"] is False
    assert any("greedy output texts diverged" in v for v in ev_od["violations"])

    # Even without explicit burst_prompt_parity arg, diverging decode_outputs on burst arms fails closed.
    ev_od_implicit = mod.evaluate_g4_interference(
        spark_quiet,
        {**spark_burst, "decode_outputs": [{**base_dec_out[0], "content": "diverged"}, dict(base_dec_out[1])]},
        baseline_burst_metrics={**local_burst, "decode_outputs": base_dec_out},
    )
    assert ev_od_implicit["verdict"] == "FAIL"
    assert ev_od_implicit["burst_prompt_parity_ok"] is False
    assert any("greedy output texts diverged" in v for v in ev_od_implicit["violations"])

    # Stage-level run_g4_interference_stage: launches BOTH local baseline & spark arms at matched burst load.
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-g4-stage.config", rtx_gpus=1, spark_count=4)

    def _run_g4_stage(
        *,
        spark_burst_decode_s: float,
        base_throttle_s: float = 0.0,
        spark_burst_reply: str = "matched-reply",
        tag: str = "ok",
    ) -> dict[str, Any]:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-g4",
                "--stages",
                "g4-interference",
                "--g2-prompts",
                "4",
                "--nonce-seed",
                "seed-g4-stage",
                "--output-dir",
                str(tmp_path / f"g4-out-{tag}"),
            ]
        )
        plan = mod.build_qual_plan(args, session_id=f"sess-g4-{tag}", env={}, repo_root=fake_repo)
        burst_prompts_expected = {
            p["prompt"]
            for p in mod.build_g2_prompts(f"{plan.g4_interference_plan['arm']['nonce_seed']}-burst", 4)
        }
        launched_modes: list[str] = []
        state = {"mode": "local", "cpu_tick": 0, "stats_calls": 0}

        def _fake_subproc(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if any(x.endswith("run.sh") for x in cmd_list):
                if "ENGRAM_PLACEMENT=local" in cmd_list:
                    state["mode"] = "local"
                else:
                    state["mode"] = "spark"
                launched_modes.append(state["mode"])
            if cmd_list[0] == "ssh" and "head -n 1 /proc/stat" in cmd_list[-1]:
                state["cpu_tick"] += 1
                busy = 1000 + state["cpu_tick"] * 10
                idle = 9000 + state["cpu_tick"] * 990
                return subprocess.CompletedProcess(cmd_list, 0, f"cpu  {busy} 0 0 {idle} 0 0 0 0 0 0\n", "")
            return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

        class FakeG4Client:
            def wait_ready(self, timeout_s: float = 10.0) -> None:
                return None

            def get_model_id(self) -> str:
                return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

            def get_memory_snapshot(self) -> dict[str, Any]:
                return make_reconciliation_payload(spark_count=4, first_request_rtx_other_bytes=0)

            def get_stats(self) -> dict[str, Any]:
                state["stats_calls"] += 1
                n = state["stats_calls"]
                return {"mapped_tables": [{"cumulative": {"decode_steps": n * 100, "decode_stall_ns": n * 1_200_000}}]}

            def get_thermal(
                self,
                *,
                from_s: float | None = None,
                to_s: float | None = None,
                timeout: float = 10.0,
            ) -> dict[str, Any]:
                th_s = base_throttle_s if (from_s is not None and state["mode"] == "local") else 0.0
                return {
                    "now_s": 100.0,
                    "available": True,
                    "window": {
                        "from_s": 90.0,
                        "to_s": 100.0,
                        "seconds": 10.0,
                        "governor_name": "gpu-powerd",
                        "gpus": [
                            {
                                "index": 0,
                                "uuid": "GPU-G4",
                                "pci_bus_id": "0000:11:00.0",
                                "samples": 10,
                                "covered_s": 10.0,
                                "interval": {
                                    "covered_s": 10.0,
                                    "reason_covered_s": 10.0,
                                    "throttle_s": {
                                        "sw_power_cap": th_s,
                                        "sw_thermal": 0.0,
                                        "hw_thermal": 0.0,
                                        "hw_power_brake": 0.0,
                                        "any": th_s,
                                    },
                                },
                                "temperature_c": {"max": 58.0},
                            }
                        ],
                    },
                }

            def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
                content_in = str(messages[0]["content"])
                if "[warmup:" in content_in:
                    return {"content": "OK", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 2}
                if max_tokens == 4:
                    return {"content": "prefill", "reasoning_content": "", "ttft_s": 0.2, "decode_s": 0.02, "completion_tokens": 4}
                # Quiet decode = 11 ms/tok; burst decode = 23 ms/tok on local, spark_burst_decode_s on spark.
                is_burst = content_in in burst_prompts_expected
                if not is_burst:
                    per_tok_s = 0.011
                elif state["mode"] == "local":
                    per_tok_s = 0.023
                else:
                    per_tok_s = spark_burst_decode_s
                ct = 11
                reply_text = spark_burst_reply if (is_burst and state["mode"] == "spark") else "matched-reply"
                return {
                    "content": reply_text,
                    "reasoning_content": "",
                    "ttft_s": 0.02,
                    "decode_s": per_tok_s * (ct - 1),
                    "completion_tokens": ct,
                }

        tracker = mod.TeardownTracker(run_subprocess=_fake_subproc)
        res = mod.run_g4_interference_stage(plan, FakeG4Client(), tracker, run_subprocess=_fake_subproc)
        res["_launched_modes"] = launched_modes
        return res

    # Matched burst passes even when burst TPOT (23.4 ms) is >2x quiet TPOT (11 ms).
    st_ok = _run_g4_stage(spark_burst_decode_s=0.0234, tag="pass")
    assert st_ok["_launched_modes"] == ["local", "spark"]
    assert st_ok["verdict"] == "PASS"
    assert st_ok["baseline_burst"]["load_profile"] == st_ok["burst"]["load_profile"]
    assert st_ok["baseline_burst"]["prompt_sha256s"] == st_ok["burst"]["prompt_sha256s"]
    assert st_ok["evaluation"]["burst_prompt_parity_ok"] is True
    assert st_ok["evaluation"]["moe_tpot_p99_regression_pct"] == round(100.0 * (23.4 - 23.0) / 23.0, 4)

    # Diverging greedy burst outputs between local and spark arms FAILS closed even with fast TPOT!
    st_diverge = _run_g4_stage(spark_burst_decode_s=0.0231, spark_burst_reply="diverged-spark-reply", tag="diverge")
    assert st_diverge["verdict"] == "FAIL"
    assert st_diverge["burst_prompt_parity"]["prompts_matched"] is True
    assert st_diverge["burst_prompt_parity"]["text_exact"] is False
    assert st_diverge["evaluation"]["burst_prompt_parity_ok"] is False
    assert any("greedy output texts diverged" in v for v in st_diverge["evaluation"]["violations"])

    # Genuine spark regression (+10.87%) vs matched local burst fails.
    st_fail = _run_g4_stage(spark_burst_decode_s=0.0255, tag="fail")
    assert st_fail["verdict"] == "FAIL"
    assert any("MoE TPOT p99 regression" in v for v in st_fail["evaluation"]["violations"])

    # Baseline thermal throttle yields CONFOUNDED (never PASS).
    st_conf = _run_g4_stage(spark_burst_decode_s=0.0234, base_throttle_s=3.5, tag="conf")
    assert st_conf["verdict"] == "CONFOUNDED"
    assert st_conf["evaluation"]["thermal_confounded"] is True


def test_g4_baseline_and_candidate_share_identical_feature_env_differing_only_in_placement(tmp_path: Path):
    """Review #1813 [IMPORTANT] #2: G4 local baseline and candidate share identical feature/non-placement env, differing ONLY in ENGRAM_PLACEMENT."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-g4-env-parity.config", rtx_gpus=1, spark_count=4)
    rdma_hf_mirror = tmp_path / "hf-rdma-mirror"

    for fill_mode in ("sparknest", "mount"):
        for candidate_auto in (False, True):
            argv = [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-g4-env",
                "--stages",
                "g4-interference",
                "--engram-fill",
                fill_mode,
                "--wip-cargo-features",
                "jemalloc",
                "--mount-hf-home",
                str(rdma_hf_mirror),
                "--nonce-seed",
                f"seed-g4-env-{fill_mode}-{candidate_auto}",
                "--output-dir",
                str(tmp_path / f"g4-env-{fill_mode}-{candidate_auto}"),
            ]
            if candidate_auto:
                argv.append("--candidate-auto")
            args = mod.build_parser().parse_args(argv)
            plan = mod.build_qual_plan(args, session_id=f"sess-g4-env-{fill_mode}", env={}, repo_root=fake_repo)
            g4_plan = plan.g4_interference_plan
            base_arm = g4_plan["baseline_arm"]
            cand_arm = g4_plan["arm"]

            # Launch envs must be byte-for-byte identical (including cargo features, nonce seed, and RDMA overrides).
            assert base_arm["launch_env"] == cand_arm["launch_env"]
            assert base_arm["launch_env"]["CUTEAFD_WIP_CARGO_FEATURES"] == "jemalloc"
            assert base_arm["launch_env"]["CUTEAFD_BENCH_NONCE_SEED"] == cand_arm["launch_env"]["CUTEAFD_BENCH_NONCE_SEED"]
            if fill_mode == "mount":
                assert base_arm["launch_env"]["CUTEAFD_SPARKNEST_RUN_DIR"] == "/nonexistent/remote-arena-local-mount"
                assert base_arm["launch_env"]["HF_HOME"] == str(rdma_hf_mirror)
            else:
                assert "CUTEAFD_SPARKNEST_RUN_DIR" not in base_arm["launch_env"]
                assert "HF_HOME" not in base_arm["launch_env"]

            # Launch commands must differ at EXACTLY ONE token: ENGRAM_PLACEMENT=local vs spark/auto.
            expected_cand_placement = "auto" if candidate_auto else "spark"
            assert len(base_arm["launch_command"]) == len(cand_arm["launch_command"])
            diffs = [
                (b, c)
                for b, c in zip(base_arm["launch_command"], cand_arm["launch_command"])
                if b != c
            ]
            assert diffs == [("ENGRAM_PLACEMENT=local", f"ENGRAM_PLACEMENT={expected_cand_placement}")]


def test_fix3_g5a_log_capture_before_teardown_health_503_body_and_internal_drain_timing(tmp_path: Path):
    """Bug 3 (#570 Run A): G5(a) captures coordinator logs BEFORE teardown, preserves /health 503 JSON body, and separates server-side drain from outer SSH/teardown wall-clock."""
    mod = load_module()

    # 1. ServeHttpClient.check_health() preserves the HTTP 503 JSON body instead of discarding exc.read().
    health_body = json.dumps({"status": "unavailable", "reason": "RemoteArena terminal failure: peer rank 3 disconnected"})

    class _Health503Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            payload = health_body.encode("utf-8")
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Health503Handler)
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    try:
        client = mod.ServeHttpClient(f"http://127.0.0.1:{srv.server_address[1]}")
        code, detail = client.check_health(timeout=5.0)
        assert code == 503
        assert detail == health_body
        parsed_h = mod.parse_g5a_health_response(code, detail)
        assert parsed_h["health_post_kill_unhealthy"] is True
        assert parsed_h["remote_arena_terminal"] is True
        assert parsed_h["terminal_health_recorded"] is True
        assert "RemoteArena terminal failure" in (parsed_h["health_reason"] or "")
    finally:
        srv.shutdown()
        srv.server_close()

    # Negative: bare 503 string, generic proxy 503, empty reason, or None MUST NOT satisfy terminal_health_recorded!
    for bad_code, bad_detail in (
        (503, "HTTP Error 503: Service Unavailable"),
        (503, ""),
        (503, json.dumps({"status": "unavailable", "reason": ""})),
        (503, json.dumps({"status": "unavailable", "reason": "generic upstream maintenance"})),
        (None, "URLError: Connection refused"),
        (200, json.dumps({"status": "ok"})),
    ):
        assert mod.parse_g5a_health_response(bad_code, bad_detail)["terminal_health_recorded"] is False

    # 2. parse_g5a_coordinator_logs: ANSI stripping, lookahead RemoteArena failover, startup-line immunity, max() drain.
    colored_and_noisy_logs = (
        "2026-12-10T10:48:00.000000Z INFO V4.1 Spark RemoteArena admission planned engram_granted=true\n"
        "2026-12-10T10:49:10.000000Z DEBUG cuteafd::timing issued_us=100 drain_us=999000\n"
        "\x1b[33m2026-12-10T10:51:20.100000Z WARN\x1b[0m token-table decode look-ahead read failed; "
        "rows load on demand error=RemoteArena work completion error on qp_num=7\n"
        "\x1b[33m2026-12-10T10:51:20.145500Z WARN\x1b[0m Spark RemoteArena Engram read failed mid-burst; "
        "failing over explicitly to local MappedTable drain_elapsed_ms=38.2\n"
        "\x1b[31m2026-12-10T10:51:20.160000Z ERROR\x1b[0m native target worker stopped reason=RemoteArena terminal failure\n"
    )
    parsed_noisy = mod.parse_g5a_coordinator_logs(colored_and_noisy_logs)
    assert parsed_noisy["local_failover_observed"] is True
    assert parsed_noisy["terminal_health_recorded"] is True
    assert parsed_noisy["log_drain_ms"] == 38.2  # ignores unrelated DEBUG drain_us=999000!
    assert parsed_noisy["log_fault_span_ms"] == 60.0  # ignores startup INFO line 3 minutes earlier!
    assert parsed_noisy["informational_fault_span_ms"] == 60.0

    # Unit-level evaluate_g5a_mid_burst_kill: explicit coordinator_log_metric passes/fails cleanly against max_drain_ms;
    # informational_fault_span_ms alone (drain_ms=None) or heuristic drain_ms_source fails closed!
    base_eval_receipt = {
        "fault_mode": mod.G5A_MODE_DEDICATED_ENGRAM,
        "kill_executed": True,
        "coordinator_logs_captured": True,
        "drain_ms": 45.0,
        "drain_ms_source": "coordinator_log_metric",
        "log_fault_span_ms": 60.0,
        "informational_fault_span_ms": 60.0,
        "hung_requests": 0,
        "failed_requests": [],
        "local_failover_observed": True,
        "terminal_health_recorded": True,
        "inflight_exact_ok": True,
    }
    ev_explicit_ok = mod.evaluate_g5a_mid_burst_kill(base_eval_receipt, max_drain_ms=500.0)
    assert ev_explicit_ok["verdict"] == "PASS"
    assert ev_explicit_ok["drain_ms"] == 45.0
    assert ev_explicit_ok["drain_ms_source"] == "coordinator_log_metric"
    assert ev_explicit_ok["informational_fault_span_ms"] == 60.0

    ev_explicit_slow = mod.evaluate_g5a_mid_burst_kill({**base_eval_receipt, "drain_ms": 500.5}, max_drain_ms=500.0)
    assert ev_explicit_slow["verdict"] == "FAIL"
    assert any("exceeds budget <= 500.000 ms" in v for v in ev_explicit_slow["violations"])

    ev_info_only = mod.evaluate_g5a_mid_burst_kill(
        {**base_eval_receipt, "drain_ms": None, "drain_ms_source": "missing"}, max_drain_ms=500.0
    )
    assert ev_info_only["verdict"] == "FAIL"
    assert ev_info_only["drain_ms"] is None
    assert ev_info_only["informational_fault_span_ms"] == 60.0
    assert any("missing #408 server-side drain_ms" in v for v in ev_info_only["violations"])

    ev_heuristic_src = mod.evaluate_g5a_mid_burst_kill(
        {**base_eval_receipt, "drain_ms_source": "coordinator_log_fault_span"}, max_drain_ms=500.0
    )
    assert ev_heuristic_src["verdict"] == "FAIL"
    assert any("disallowed heuristic drain_ms_source" in v for v in ev_heuristic_src["violations"])

    # Worst-case max() drain across multiple fault lines: slow second layer (620 ms) MUST NOT be hidden by fast first layer!
    multi_layer_slow = (
        "2026-12-10T10:51:20.100000Z WARN Spark RemoteArena Engram read failed mid-burst; failing over explicitly to local MappedTable drain_ms=40.0\n"
        "2026-12-10T10:51:20.720000Z WARN Spark RemoteArena Engram read failed mid-burst; failing over explicitly to local MappedTable drain_ms=620.0\n"
    )
    assert mod.parse_g5a_coordinator_logs(multi_layer_slow)["log_drain_ms"] == 620.0

    # Non-RemoteArena lookahead warning does NOT satisfy local_failover_observed; coarse whole-second timestamps do NOT fabricate 0 ms span!
    coarse_unrelated = (
        "2026-12-10T10:51:20Z WARN token-table decode look-ahead read failed; rows load on demand error=io eagain\n"
        "2026-12-10T10:51:20Z ERROR RemoteArena terminal failure: peer lost\n"
    )
    parsed_coarse = mod.parse_g5a_coordinator_logs(coarse_unrelated)
    assert parsed_coarse["local_failover_observed"] is False
    assert parsed_coarse["log_drain_ms"] is None
    assert parsed_coarse["log_fault_span_ms"] is None

    # 3. Stage-level G5(a): log capture BEFORE stop/teardown, container fallback discovery, /health 503 terminal proof,
    #    outer kill wall-clock separated from server-side drain, and fail-closed on empty logs / missing drain / slow drain!
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-g5a-fix3.config", rtx_gpus=1, spark_count=4)

    def _make_plan(tag: str, *, instance: str | None = "inst-g5a") -> Any:
        argv = [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-g5a",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "kill",
            "--g2-prompts",
            "2",
            "--nonce-seed",
            f"seed-g5a-{tag}",
            "--output-dir",
            str(tmp_path / f"g5a-{tag}"),
        ]
        if instance is not None:
            argv += ["--instance", instance]
        args = mod.build_parser().parse_args(argv)
        return mod.build_qual_plan(args, session_id=f"sess-g5a-{tag}", env={}, repo_root=fake_repo)

    class _OkG5aClient:
        def __init__(self, health_tuple: tuple[int | None, str]) -> None:
            self._health = health_tuple

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            return {"content": "exact-reply", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 4}

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            return self._health

    # Subcase A: configured container fails rc=1, fallback discovers `cuteafd-coordinator-wip-<instance>` BEFORE teardown,
    # `/health` 503 JSON provides terminal health proof, and explicit server-side #408 drain_ms (45 ms) passes even if kill_command takes >500ms!
    plan_a = _make_plan("discover-before-teardown")
    events_a: list[str] = []
    wip_container = f"cuteafd-coordinator-wip-{plan_a.topology.instance}"

    def _subproc_a(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if any(x.endswith("stop.sh") for x in cmd_list):
            events_a.append("stop")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if cmd_list[0] == "ssh" and "docker kill" in cmd_list[-1]:
            events_a.append("kill")
            return subprocess.CompletedProcess(cmd_list, 0, "killed\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            target = cmd_list[2]
            events_a.append(f"logs:{target}")
            if target == wip_container:
                return subprocess.CompletedProcess(
                    cmd_list,
                    0,
                    (
                        "2026-12-10T10:51:20.100000Z WARN token-table decode look-ahead read failed; "
                        "rows load on demand error=RemoteArena peer reset\n"
                        "2026-12-10T10:51:20.145000Z WARN Spark RemoteArena Engram read failed mid-burst; "
                        "failing over explicitly to local MappedTable drain_ms=45.0\n"
                    ),
                    "",
                )
            return subprocess.CompletedProcess(cmd_list, 1, "", f"Error response from daemon: No such container: {target}\n")
        if cmd_list[:2] == ["docker", "ps"]:
            events_a.append("ps")
            return subprocess.CompletedProcess(cmd_list, 0, f"cuteafd-coordinator-other\n{wip_container}\n", "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker_a = mod.TeardownTracker(run_subprocess=_subproc_a)
    res_a = mod.run_g5_fault_stage(plan_a, _OkG5aClient((503, health_body)), tracker_a, run_subprocess=_subproc_a)
    sub_a = res_a["subtests"]["g5a_mid_burst_kill"]
    assert res_a["verdict"] == "PASS"
    assert sub_a["evaluation"]["verdict"] == "PASS"
    assert sub_a["receipt"]["coordinator_container"] == wip_container
    assert sub_a["receipt"]["coordinator_logs_captured"] is True
    assert sub_a["receipt"]["drain_ms"] == 45.0
    assert sub_a["receipt"]["drain_ms_source"] == "coordinator_log_metric"
    assert sub_a["receipt"]["log_fault_span_ms"] == 45.0
    assert sub_a["receipt"]["informational_fault_span_ms"] == 45.0
    assert sub_a["receipt"]["terminal_health_recorded"] is True
    assert sub_a["receipt"]["terminal_health_source"] == "health_503_reason"
    assert isinstance(sub_a["receipt"]["kill_command_wall_ms"], float)
    assert isinstance(sub_a["receipt"]["teardown_wall_ms"], float)
    assert Path(sub_a["receipt"]["coordinator_logs_path"]).is_file()
    # Verify logs were captured strictly BEFORE final teardown stop!
    last_log_idx = max(i for i, e in enumerate(events_a) if e.startswith("logs:"))
    last_stop_idx = max(i for i, e in enumerate(events_a) if e == "stop")
    assert last_log_idx < last_stop_idx, f"docker logs must execute BEFORE teardown stop: {events_a}"

    # Subcase B (negative): empty coordinator logs (or only an unrelated container in docker ps) FAILS CLOSED!
    plan_empty = _make_plan("empty-logs")

    def _subproc_empty(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd_list, 1, "", "No such container\n")
        if cmd_list[:2] == ["docker", "ps"]:
            # Only an unrelated instance exists — MUST NOT be read!
            return subprocess.CompletedProcess(cmd_list, 0, "cuteafd-coordinator-unrelated-peer\n", "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker_empty = mod.TeardownTracker(run_subprocess=_subproc_empty)
    res_empty = mod.run_g5_fault_stage(plan_empty, _OkG5aClient((503, health_body)), tracker_empty, run_subprocess=_subproc_empty)
    sub_empty = res_empty["subtests"]["g5a_mid_burst_kill"]
    assert res_empty["verdict"] == "FAIL"
    assert sub_empty["receipt"]["coordinator_logs_captured"] is False
    assert any("coordinator logs capture failed or empty" in v for v in sub_empty["evaluation"]["violations"])

    # Subcase B2 (negative): when instance is empty and multiple coordinator containers exist, ambiguity guardrail refuses to guess!
    plan_ambig = _make_plan("ambiguous-containers", instance=None)

    def _subproc_ambig(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd_list, 1, "", "No such container\n")
        if cmd_list[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(
                cmd_list, 0, "cuteafd-coordinator-peer-a\ncuteafd-coordinator-peer-b\n", ""
            )
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker_ambig = mod.TeardownTracker(run_subprocess=_subproc_ambig)
    res_ambig = mod.run_g5_fault_stage(
        plan_ambig, _OkG5aClient((503, health_body)), tracker_ambig, run_subprocess=_subproc_ambig
    )
    assert res_ambig["verdict"] == "FAIL"
    assert res_ambig["subtests"]["g5a_mid_burst_kill"]["receipt"]["coordinator_logs_captured"] is False

    # Subcase B3 (negative, Review #1813 [IMPORTANT] #1): when instance is empty and ONLY ONE
    # `cuteafd-coordinator-<other>` container exists on a shared host, refuse to guess it and FAIL CLOSED!
    plan_sole_other = _make_plan("sole-other-container-empty-instance", instance=None)
    sole_other_logs_targets: list[str] = []

    def _subproc_sole_other(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            sole_other_logs_targets.append(cmd_list[2])
            return subprocess.CompletedProcess(cmd_list, 1, "", f"No such container: {cmd_list[2]}\n")
        if cmd_list[:2] == ["docker", "ps"]:
            # Sole running coordinator belongs to another peer/instance — MUST NOT be guessed!
            return subprocess.CompletedProcess(cmd_list, 0, "cuteafd-coordinator-other-peer\n", "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    direct_cap = mod._capture_g5a_coordinator_logs(
        plan_sole_other.g5_fault_plan["g5a_mid_burst_kill"],
        instance="",
        output_dir=tmp_path / "g5a-sole-other-direct",
        run_subprocess=_subproc_sole_other,
    )
    assert direct_cap["captured"] is False
    assert "cuteafd-coordinator-other-peer" not in sole_other_logs_targets

    sole_other_logs_targets.clear()
    tracker_sole_other = mod.TeardownTracker(run_subprocess=_subproc_sole_other)
    res_sole_other = mod.run_g5_fault_stage(
        plan_sole_other, _OkG5aClient((503, health_body)), tracker_sole_other, run_subprocess=_subproc_sole_other
    )
    sub_sole_other = res_sole_other["subtests"]["g5a_mid_burst_kill"]
    assert res_sole_other["verdict"] == "FAIL"
    assert sub_sole_other["receipt"]["coordinator_logs_captured"] is False
    assert "cuteafd-coordinator-other-peer" not in sole_other_logs_targets
    assert any("coordinator logs capture failed or empty" in v for v in sub_sole_other["evaluation"]["violations"])

    # Subcase C (negative): single fault log line with NO drain_ms metric -> drain_ms is None (NEVER fabricates 0 ms or SSH wall time) -> FAILS CLOSED!
    plan_nodrain = _make_plan("no-drain-metric")

    def _subproc_nodrain(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                "2026-12-10T10:51:20.100000Z WARN Spark RemoteArena Engram read failed mid-burst; failing over explicitly to local MappedTable\n",
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker_nd = mod.TeardownTracker(run_subprocess=_subproc_nodrain)
    res_nd = mod.run_g5_fault_stage(plan_nodrain, _OkG5aClient((503, health_body)), tracker_nd, run_subprocess=_subproc_nodrain)
    sub_nd = res_nd["subtests"]["g5a_mid_burst_kill"]
    assert res_nd["verdict"] == "FAIL"
    assert sub_nd["receipt"]["drain_ms"] is None
    assert sub_nd["receipt"]["drain_ms_source"] == "missing"
    assert any("missing #408 server-side drain_ms" in v for v in sub_nd["evaluation"]["violations"])

    # Subcase C2 (negative): broad fault-line timestamps (45 ms apart) WITHOUT an explicit server-side #408 drain_ms
    # metric record `log_fault_span_ms` / `informational_fault_span_ms` strictly as informational and leave gated
    # `drain_ms = None` (failing closed rather than falsely passing on broad heuristic fault spans!).
    plan_span_only = _make_plan("fault-span-only-no-metric")

    def _subproc_span_only(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                (
                    "2026-12-10T10:51:20.100000Z WARN token-table decode look-ahead read failed; "
                    "rows load on demand error=RemoteArena peer reset\n"
                    "2026-12-10T10:51:20.145000Z WARN Spark RemoteArena Engram read failed mid-burst; "
                    "failing over explicitly to local MappedTable\n"
                ),
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker_so = mod.TeardownTracker(run_subprocess=_subproc_span_only)
    res_so = mod.run_g5_fault_stage(
        plan_span_only, _OkG5aClient((503, health_body)), tracker_so, run_subprocess=_subproc_span_only
    )
    sub_so = res_so["subtests"]["g5a_mid_burst_kill"]
    assert res_so["verdict"] == "FAIL"
    assert sub_so["evaluation"]["verdict"] == "FAIL"
    assert sub_so["receipt"]["drain_ms"] is None
    assert sub_so["receipt"]["drain_ms_source"] == "missing"
    assert sub_so["receipt"]["log_fault_span_ms"] == 45.0
    assert sub_so["receipt"]["informational_fault_span_ms"] == 45.0
    assert sub_so["evaluation"]["informational_fault_span_ms"] == 45.0
    assert any("missing #408 server-side drain_ms" in v for v in sub_so["evaluation"]["violations"])

    # Subcase D (negative): slow explicit server-side #408 drain_ms (610 ms > 500 ms budget) STILL FAILS CLOSED!
    plan_slow = _make_plan("slow-drain-metric")

    def _subproc_slow(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                (
                    "2026-12-10T10:51:20.100000Z WARN token-table decode look-ahead read failed; "
                    "rows load on demand error=RemoteArena peer reset\n"
                    "2026-12-10T10:51:20.710000Z WARN Spark RemoteArena Engram read failed mid-burst; "
                    "failing over explicitly to local MappedTable drain_ms=610.0\n"
                ),
                "",
            )
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker_slow = mod.TeardownTracker(run_subprocess=_subproc_slow)
    res_slow = mod.run_g5_fault_stage(plan_slow, _OkG5aClient((503, health_body)), tracker_slow, run_subprocess=_subproc_slow)
    sub_slow = res_slow["subtests"]["g5a_mid_burst_kill"]
    assert res_slow["verdict"] == "FAIL"
    assert sub_slow["receipt"]["drain_ms"] == 610.0
    assert sub_slow["receipt"]["drain_ms_source"] == "coordinator_log_metric"
    assert sub_slow["receipt"]["informational_fault_span_ms"] == 610.0
    assert any("exceeds budget <= 500.000 ms" in v for v in sub_slow["evaluation"]["violations"])


def test_g5a_parses_exact_fail_and_drain_tracing_output_end_to_end(tmp_path: Path):
    """Item #570: Exact `tracing_subscriber::fmt()` output from `RemoteArenaEngine::fail_and_drain`
    parses cleanly as `coordinator_log_metric` with exact float `drain_ms` and `terminal_health_recorded=True`."""
    mod = load_module()

    # Exact plain `tracing_subscriber::fmt().with_ansi(false)` output from `RemoteArenaEngine::fail_and_drain`.
    exact_plain_line = (
        "2026-12-10T15:55:22.436030Z ERROR cuteafd_transport::remote_arena::engine: "
        "RemoteArena terminal failure drain complete drain_ms=12.345 quiescent=true "
        "failed_drain_qps=0 unflushed_markers=0 reason=peer rank died mid-burst\n"
    )
    parsed_plain = mod.parse_g5a_coordinator_logs(exact_plain_line)
    assert parsed_plain["log_drain_ms"] == 12.345
    assert parsed_plain["terminal_health_recorded"] is True
    assert parsed_plain["fault_log_lines_count"] == 1
    assert parsed_plain["local_failover_observed"] is False

    # Exact ANSI `tracing_subscriber::fmt().with_ansi(true)` output (unproven-quiescence timeout path).
    exact_ansi_line = (
        "\x1b[2m2026-12-10T15:55:22.456219Z\x1b[0m \x1b[31mERROR\x1b[0m "
        "\x1b[2mcuteafd_transport::remote_arena::engine\x1b[0m\x1b[2m:\x1b[0m "
        "RemoteArena terminal failure drain complete "
        "\x1b[3mdrain_ms\x1b[0m\x1b[2m=\x1b[0m20.032 "
        "\x1b[3mquiescent\x1b[0m\x1b[2m=\x1b[0mfalse "
        "\x1b[3mfailed_drain_qps\x1b[0m\x1b[2m=\x1b[0m0 "
        "\x1b[3munflushed_markers\x1b[0m\x1b[2m=\x1b[0m1 "
        "\x1b[3mreason\x1b[0m\x1b[2m=\x1b[0msimulated unresponsive HCA "
        "[drain: drain timeout with 1 unflushed markers and 0 residual WRs]\n"
    )
    parsed_ansi = mod.parse_g5a_coordinator_logs(exact_ansi_line)
    assert parsed_ansi["log_drain_ms"] == 20.032
    assert parsed_ansi["terminal_health_recorded"] is True
    assert parsed_ansi["fault_log_lines_count"] == 1

    # Zero-ms sub-microsecond drain formatted as `0.000` still parses as valid numeric 0.0.
    exact_zero_line = (
        "2026-12-10T15:55:22.436030Z ERROR cuteafd_transport::remote_arena::engine: "
        "RemoteArena terminal failure drain complete drain_ms=0.000 quiescent=true "
        "failed_drain_qps=0 unflushed_markers=0 reason=immediate marker flush\n"
    )
    parsed_zero = mod.parse_g5a_coordinator_logs(exact_zero_line)
    assert parsed_zero["log_drain_ms"] == 0.0
    assert parsed_zero["terminal_health_recorded"] is True

    # End-to-end `run_g5_fault_stage` using REAL `engram_staging` failover line (NO `drain_ms` on
    # failover line) paired with the exact `fail_and_drain` line -> PASS with `coordinator_log_metric`.
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-g5a-570.config", rtx_gpus=1, spark_count=4)
    args = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-drain-metric",
            "--stages",
            "g5-fault",
            "--g5-subtests",
            "kill",
            "--g2-prompts",
            "2",
            "--instance",
            "inst-570-drain",
            "--nonce-seed",
            "seed-g5a-570",
            "--output-dir",
            str(tmp_path / "g5a-570"),
        ]
    )
    plan = mod.build_qual_plan(args, session_id="sess-g5a-570", env={}, repo_root=fake_repo)
    combined_logs = (
        "2026-12-10T15:55:22.420000Z  WARN cuteafd_loader::families::deepseek_v41::engram_staging: "
        "Spark RemoteArena Engram read failed mid-burst; failing over explicitly to local MappedTable\n"
        + exact_plain_line
    )

    class _ExactClient:
        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            return {
                "content": "exact-reply",
                "reasoning_content": "",
                "ttft_s": 0.01,
                "decode_s": 0.01,
                "completion_tokens": 4,
            }

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            return (
                503,
                json.dumps(
                    {
                        "status": "unavailable",
                        "reason": "RemoteArena terminal failure: peer rank died mid-burst",
                    }
                ),
            )

    def _subproc(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd_list, 0, combined_logs, "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    tracker = mod.TeardownTracker(run_subprocess=_subproc)
    res = mod.run_g5_fault_stage(plan, _ExactClient(), tracker, run_subprocess=_subproc)
    sub = res["subtests"]["g5a_mid_burst_kill"]
    assert res["verdict"] == "PASS"
    assert sub["evaluation"]["verdict"] == "PASS"
    assert sub["receipt"]["drain_ms"] == 12.345
    assert sub["receipt"]["drain_ms_source"] == "coordinator_log_metric"
    assert sub["receipt"]["log_drain_ms"] == 12.345
    assert sub["receipt"]["terminal_health_recorded"] is True
    assert sub["receipt"]["terminal_health_source"] == "both"
    assert sub["receipt"]["local_failover_observed"] is True


def test_g5a_sustained_burst_overlaps_kill_window_and_classifies_terminal_aborts_strictly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Item #570 G5(a): Sustained Wave 0 + staggered cold-nonce Engram waves stay in flight across the
    Spark kill window, verify partial SSE prefixes strictly against the pre-kill oracle, accept ONLY
    structured CuteAFD terminal rejections after confirmed kill effect, and fail closed on divergence
    or unexpected errors."""
    import inspect

    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-g5a-sustained.config", rtx_gpus=1, spark_count=4)

    # Finding 4 (OCR #1855): run_g5_fault_stage has zero dead g5a_* timing kwargs.
    g5_params = set(inspect.signature(mod.run_g5_fault_stage).parameters)
    assert not (
        g5_params
        & {"g5a_kill_lead_s", "g5a_wave_interval_s", "g5a_max_staggered_waves", "g5a_burst_prompt_tokens"}
    )

    monkeypatch.setattr(mod, "G5A_KILL_LEAD_S", 0.02)
    monkeypatch.setattr(mod, "G5A_WAVE_INTERVAL_S", 0.04)
    monkeypatch.setattr(mod, "G5A_MAX_STAGGERED_WAVES", 6)
    monkeypatch.setattr(mod, "G5A_BURST_PROMPT_TOKENS", 256)

    # 1. ServeHttpClient.chat_completion_greedy preserves partial content/reasoning on SSE stream errors.
    class _PartialSseErrorHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            body = (
                'data: {"choices":[{"delta":{"reasoning_content":"step 1; "}}]}\n\n'
                'data: {"choices":[{"delta":{"reasoning_content":"step 2"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"ans="}}]}\n\n'
                'data: {"error":{"message":"serve loop stopped: expert wire unavailable until restart: '
                'RemoteArena terminal failure: rank 3 lost","type":"native_v41_error"}}\n\n'
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PartialSseErrorHandler)
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    try:
        http_client = mod.ServeHttpClient(f"http://127.0.0.1:{srv.server_address[1]}")
        with pytest.raises(mod.SseStreamError) as exc_info:
            http_client.chat_completion_greedy(
                model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=32,
            )
        assert exc_info.value.partial_reasoning == "step 1; step 2"
        assert exc_info.value.partial_content == "ans="
        assert isinstance(exc_info.value, RuntimeError)
        bucket, _ = mod._classify_g5a_request_exception(exc_info.value, kill_effect_confirmed=True)
        assert bucket == "terminal_aborted"
        # Pre-kill terminal SSE error MUST still fail closed!
        bucket_pre, _ = mod._classify_g5a_request_exception(exc_info.value, kill_effect_confirmed=False)
        assert bucket_pre == "failed"
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Strict exception classification: non-terminal SSE, HTTP 500, bare/generic 503, and socket reset fail closed.
    http503_terminal = urllib.error.HTTPError(
        "http://127.0.0.1/v1/chat/completions",
        503,
        "Service Unavailable",
        {},
        io.BytesIO(json.dumps({"status": "unavailable", "reason": "RemoteArena terminal failure: peer lost"}).encode()),
    )
    assert mod._classify_g5a_request_exception(http503_terminal, kill_effect_confirmed=True)[0] == "terminal_aborted"
    assert mod._classify_g5a_request_exception(http503_terminal, kill_effect_confirmed=False)[0] == "failed"

    for bad_exc in (
        mod.SseStreamError({"message": "CUDA out of memory", "type": "native_v41_error"}),
        urllib.error.HTTPError("http://127.0.0.1/v1/chat/completions", 503, "Service Unavailable", {}, None),
        urllib.error.HTTPError(
            "http://127.0.0.1/v1/chat/completions",
            503,
            "Service Unavailable",
            {},
            io.BytesIO(json.dumps({"status": "unavailable", "reason": "generic proxy maintenance"}).encode()),
        ),
        urllib.error.HTTPError(
            "http://127.0.0.1/v1/chat/completions",
            500,
            "Internal Server Error",
            {},
            io.BytesIO(json.dumps({"error": {"message": "RemoteArena terminal failure"}}).encode()),
        ),
        ConnectionResetError("connection reset by peer"),
    ):
        assert mod._classify_g5a_request_exception(bad_exc, kill_effect_confirmed=True)[0] == "failed"
    assert mod._classify_g5a_request_exception(socket.timeout("timed out"), kill_effect_confirmed=True)[0] == "hung"

    # 3. Stage-level sustained mid-burst overlap across a slow remote kill window.
    def _make_plan(tag: str) -> Any:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-g5a-sustained",
                "--stages",
                "g5-fault",
                "--g5-subtests",
                "kill",
                "--g2-prompts",
                "4",
                "--max-tokens",
                "64",
                "--instance",
                f"inst-g5a-{tag}",
                "--nonce-seed",
                f"seed-g5a-{tag}",
                "--output-dir",
                str(tmp_path / f"g5a-{tag}"),
            ]
        )
        return mod.build_qual_plan(args, session_id=f"sess-{tag}", env={}, repo_root=fake_repo)

    health_503_body = json.dumps(
        {"status": "unavailable", "reason": "RemoteArena terminal failure: peer rank 3 disconnected"}
    )
    ok_logs = (
        "2026-12-10T22:10:00.100000Z  WARN cuteafd_loader::formats::mapped_table::lookahead: "
        "token-table look-ahead stopped for a request; its rows load on demand "
        "error=RemoteArena work completion error on qp_num=12 wr_id=0x4 status=12 vendor_err=0x81\n"
        "2026-12-10T22:10:00.114250Z ERROR cuteafd_transport::remote_arena::engine: "
        "RemoteArena terminal failure drain complete drain_ms=14.250 quiescent=true "
        "failed_drain_qps=0 unflushed_markers=0 reason=peer rank 3 died mid-burst\n"
    )

    def _run_overlap_scenario(
        tag: str,
        *,
        partial_reasoning: str,
        partial_content: str,
        ref_completes: bool = False,
        cold_completes: bool = True,
    ) -> dict[str, Any]:
        plan = _make_plan(tag)
        killed_ev = threading.Event()
        seen_prompts: list[tuple[int, int]] = []
        seen_lock = threading.Lock()
        ref_prompt_text = mod.build_g2_prompts(plan.g5_fault_plan["g5a_mid_burst_kill"]["arm"]["nonce_seed"], 4)[0][
            "prompt"
        ]

        class _SustainedClient:
            def __init__(self) -> None:
                self._calls = 0
                self._cold_completed = False

            def wait_ready(self, timeout_s: float = 10.0) -> None:
                return None

            def get_model_id(self) -> str:
                return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

            def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
                text = str(messages[0]["content"])
                with seen_lock:
                    self._calls += 1
                    call_no = self._calls
                    seen_prompts.append((len(text), int(max_tokens)))
                if call_no == 1:
                    return {
                        "content": "final answer 42",
                        "reasoning_content": "step 1; step 2",
                        "ttft_s": 0.01,
                        "decode_s": 0.02,
                        "completion_tokens": 16,
                    }
                # Wait until the remote Spark kill lands mid-burst (or bounded fallback).
                killed_ev.wait(timeout=2.0)
                if text == ref_prompt_text:
                    if ref_completes:
                        return {
                            "content": "final answer 42",
                            "reasoning_content": "step 1; step 2",
                            "ttft_s": 0.01,
                            "decode_s": 0.02,
                            "completion_tokens": 16,
                        }
                    # Wave 0 reference prompt receives clean terminal SSE abort after streaming prefix.
                    raise mod.SseStreamError(
                        {
                            "message": "serve loop stopped: expert wire unavailable until restart: "
                            "RemoteArena terminal failure: peer rank 3 disconnected",
                            "type": "native_v41_error",
                        },
                        partial_content=partial_content,
                        partial_reasoning=partial_reasoning,
                    )
                if cold_completes:
                    with seen_lock:
                        if not self._cold_completed:
                            self._cold_completed = True
                            return {
                                "content": "cold failover completed",
                                "reasoning_content": "",
                                "ttft_s": 0.02,
                                "decode_s": 0.03,
                                "completion_tokens": 24,
                            }
                if call_no % 2 == 0:
                    raise urllib.error.HTTPError(
                        "http://127.0.0.1/v1/chat/completions",
                        503,
                        "Service Unavailable",
                        {},
                        io.BytesIO(health_503_body.encode("utf-8")),
                    )
                raise mod.SseStreamError(
                    {
                        "message": "serve loop stopped: RemoteArena terminal failure: peer rank 3 disconnected",
                        "type": "native_v41_error",
                    }
                )

            def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
                if killed_ev.is_set():
                    return 503, health_503_body
                return 200, json.dumps({"status": "ok"})

        def _slow_kill_subproc(cmd, **kwargs):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0] == "ssh" and "docker kill" in cmd_list[-1]:
                # Simulate multi-wave overlap while remote SSH kill is in flight.
                time.sleep(0.14)
                killed_ev.set()
                time.sleep(0.02)
                return subprocess.CompletedProcess(cmd_list, 0, "killed\n", "")
            if cmd_list[:2] == ["docker", "logs"]:
                return subprocess.CompletedProcess(cmd_list, 0, ok_logs, "")
            return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

        tracker = mod.TeardownTracker(run_subprocess=_slow_kill_subproc)
        res = mod.run_g5_fault_stage(
            plan,
            _SustainedClient(),
            tracker,
            run_subprocess=_slow_kill_subproc,
        )
        return {"result": res, "seen_prompts": seen_prompts}

    # Subcase A1: 1 Wave 0 request completes cleanly + exact partial prefix on reference prompt +
    # staggered post-kill terminal aborts -> PASS.
    ok_run = _run_overlap_scenario("ok-prefix", partial_reasoning="step 1; step 2", partial_content="final ")
    sub_ok = ok_run["result"]["subtests"]["g5a_mid_burst_kill"]
    assert ok_run["result"]["verdict"] == "PASS"
    assert sub_ok["evaluation"]["verdict"] == "PASS"
    assert sub_ok["receipt"]["inflight_at_kill_start"] == 4
    assert sub_ok["receipt"]["ref_inflight_at_kill_start"] is True
    assert sub_ok["receipt"]["waves_submitted"] >= 2
    assert sub_ok["receipt"]["burst_max_tokens"] == mod.G5A_BURST_MIN_MAX_TOKENS
    assert sub_ok["receipt"]["completed_requests"] == 1
    assert sub_ok["receipt"]["hung_requests"] == 0
    assert sub_ok["receipt"]["failed_requests"] == []
    assert len(sub_ok["receipt"]["terminal_aborted_requests"]) >= 3
    assert sub_ok["receipt"]["inflight_exact_ok"] is True
    assert sub_ok["receipt"]["inflight_exact_mode"] == "partial_prefix_exact"
    assert sub_ok["receipt"]["drain_ms"] == 14.25
    assert sub_ok["receipt"]["drain_ms_source"] == "coordinator_log_metric"
    # Cold-nonce multi-block Engram prompts (much longer than short ~75-tok prompt) were sent in burst.
    assert any(plen >= 1000 and mt == mod.G5A_BURST_MIN_MAX_TOKENS for plen, mt in ok_run["seen_prompts"][1:])

    # Subcase A2: reference prompt completes cleanly (`full_exact`) while cold/staggered waves abort post-kill -> PASS.
    full_run = _run_overlap_scenario(
        "ok-ref-full",
        partial_reasoning="",
        partial_content="",
        ref_completes=True,
        cold_completes=False,
    )
    sub_full = full_run["result"]["subtests"]["g5a_mid_burst_kill"]
    assert full_run["result"]["verdict"] == "PASS"
    assert sub_full["receipt"]["completed_requests"] == 1
    assert sub_full["receipt"]["inflight_exact_ok"] is True
    assert sub_full["receipt"]["inflight_exact_mode"] == "full_exact"
    assert len(sub_full["receipt"]["terminal_aborted_requests"]) >= 3

    # Subcase B (negative): 1-char divergence in partial streamed output MUST fail closed!
    bad_run = _run_overlap_scenario("bad-prefix", partial_reasoning="step 1; step 2", partial_content="final X")
    sub_bad = bad_run["result"]["subtests"]["g5a_mid_burst_kill"]
    assert bad_run["result"]["verdict"] == "FAIL"
    assert sub_bad["receipt"]["inflight_exact_ok"] is False
    assert any("diverged from exact local oracle" in v for v in sub_bad["evaluation"]["violations"])

    # Subcase C (negative): truncated reasoning once content already started MUST fail closed!
    trunc_run = _run_overlap_scenario("trunc-reasoning", partial_reasoning="step 1", partial_content="final ")
    sub_trunc = trunc_run["result"]["subtests"]["g5a_mid_burst_kill"]
    assert trunc_run["result"]["verdict"] == "FAIL"
    assert sub_trunc["receipt"]["inflight_exact_ok"] is False


def test_ocr1855_g5a_fail_closed_zero_completions_and_pre_kill_ssh_latency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """OCR #1855 Findings 1-3:
    - F1: Pre-kill errors arriving during SSH kill latency (while `/health` is still 200 OK) MUST be
      classified into `failed_requests` (NEVER `terminal_aborted`) and FAIL CLOSED even if the kill
      later succeeds and post-kill `/health` turns 503; post-kill errors without `terminal_health_recorded`
      also downgrade to `failed_requests` and fail closed.
    - F2: Single unified classification path buckets pre-kill vs post-kill errors in the same burst via
      per-request `kill_effect_at_outcome` with zero branching skew.
    - F3: `completed_requests == 0` with all `terminal_aborted_requests` MUST FAIL CLOSED both in
      `evaluate_g5a_mid_burst_kill` and end-to-end in `run_g5_fault_stage`.
    """
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-ocr1855.config", rtx_gpus=1, spark_count=4)

    monkeypatch.setattr(mod, "G5A_KILL_LEAD_S", 0.02)
    monkeypatch.setattr(mod, "G5A_WAVE_INTERVAL_S", 0.04)
    monkeypatch.setattr(mod, "G5A_MAX_STAGGERED_WAVES", 4)
    monkeypatch.setattr(mod, "G5A_BURST_PROMPT_TOKENS", 256)

    # 1. Unit-level F3: completed_requests == 0 with non-empty terminal_aborted_requests MUST FAIL CLOSED.
    zero_completed_receipt = {
        "fault_mode": mod.G5A_MODE_DEDICATED_ENGRAM,
        "kill_executed": True,
        "coordinator_logs_captured": True,
        "drain_ms": 14.25,
        "drain_ms_source": "coordinator_log_metric",
        "hung_requests": 0,
        "failed_requests": [],
        "terminal_aborted_requests": [
            "g5a_w0_cold_0: HTTP 503 terminal: RemoteArena terminal failure: peer rank 3 disconnected",
        ],
        "completed_requests": 0,
        "local_failover_observed": True,
        "terminal_health_recorded": True,
        "inflight_exact_ok": True,
    }
    ev_zero = mod.evaluate_g5a_mid_burst_kill(zero_completed_receipt, max_drain_ms=500.0)
    assert ev_zero["verdict"] == "FAIL"
    assert any(
        "no mid-burst requests completed; terminal aborts alone do not satisfy G5(a)" in v
        for v in ev_zero["violations"]
    )

    # 2. Unit-level F1 cross-check: terminal_aborted_requests without terminal_health_recorded MUST FAIL CLOSED.
    ev_no_term_health = mod.evaluate_g5a_mid_burst_kill(
        {
            **zero_completed_receipt,
            "completed_requests": 1,
            "terminal_health_recorded": False,
        },
        max_drain_ms=500.0,
    )
    assert ev_no_term_health["verdict"] == "FAIL"
    assert any(
        "terminal_aborted_requests recorded without confirmed process-terminal coordinator health" in v
        for v in ev_no_term_health["violations"]
    )

    def _make_plan(tag: str, *, fault_mode: str = "dedicated_engram_failover") -> Any:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-ocr1855",
                "--stages",
                "g5-fault",
                "--g5-subtests",
                "kill",
                "--g5a-fault-mode",
                fault_mode,
                "--g2-prompts",
                "4",
                "--max-tokens",
                "64",
                "--instance",
                f"inst-ocr1855-{tag}",
                "--nonce-seed",
                f"seed-ocr1855-{tag}",
                "--output-dir",
                str(tmp_path / f"ocr1855-{tag}"),
            ]
        )
        return mod.build_qual_plan(args, session_id=f"sess-ocr1855-{tag}", env={}, repo_root=fake_repo)

    health_503_body = json.dumps(
        {"status": "unavailable", "reason": "RemoteArena terminal failure: peer rank 3 disconnected"}
    )
    ok_logs = (
        "2026-12-10T22:10:00.100000Z  WARN cuteafd_loader::formats::mapped_table::lookahead: "
        "token-table look-ahead stopped for a request; its rows load on demand "
        "error=RemoteArena work completion error on qp_num=12 wr_id=0x4 status=12 vendor_err=0x81\n"
        "2026-12-10T22:10:00.114250Z ERROR cuteafd_transport::remote_arena::engine: "
        "RemoteArena terminal failure drain complete drain_ms=14.250 quiescent=true "
        "failed_drain_qps=0 unflushed_markers=0 reason=peer rank 3 died mid-burst\n"
    )

    # 3. Stage-level F3: every mid-burst request terminates cleanly post-kill (0 completed) -> MUST FAIL CLOSED!
    plan_zero = _make_plan("all-aborted-zero-completed")
    killed_zero = threading.Event()

    class _AllAbortedClient:
        def __init__(self) -> None:
            self._calls = 0
            self._lock = threading.Lock()

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            with self._lock:
                self._calls += 1
                n = self._calls
            if n == 1:
                return {"content": "baseline", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 8}
            killed_zero.wait(timeout=2.0)
            raise urllib.error.HTTPError(
                "http://127.0.0.1/v1/chat/completions",
                503,
                "Service Unavailable",
                {},
                io.BytesIO(health_503_body.encode("utf-8")),
            )

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            if killed_zero.is_set():
                return 503, health_503_body
            return 200, json.dumps({"status": "ok"})

    def _subproc_zero(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "docker kill" in cmd_list[-1]:
            time.sleep(0.08)
            killed_zero.set()
            time.sleep(0.02)
            return subprocess.CompletedProcess(cmd_list, 0, "killed\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd_list, 0, ok_logs, "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    res_zero = mod.run_g5_fault_stage(
        plan_zero,
        _AllAbortedClient(),
        mod.TeardownTracker(run_subprocess=_subproc_zero),
        run_subprocess=_subproc_zero,
    )
    sub_zero = res_zero["subtests"]["g5a_mid_burst_kill"]
    assert res_zero["verdict"] == "FAIL"
    assert sub_zero["receipt"]["completed_requests"] == 0
    assert len(sub_zero["receipt"]["terminal_aborted_requests"]) >= 4
    assert sub_zero["receipt"]["failed_requests"] == []
    assert any(
        "no mid-burst requests completed; terminal aborts alone do not satisfy G5(a)" in v
        for v in sub_zero["evaluation"]["violations"]
    )

    # 4. Stage-level F1 + F2: terminal-looking errors arriving DURING SSH latency (after kill command
    #    starts, BEFORE remote `docker kill` lands while `/health` is still 200 OK) MUST be bucketed
    #    into `failed_requests` and FAIL CLOSED, while later post-kill errors in the same burst bucket
    #    into `terminal_aborted_requests`.
    plan_ssh = _make_plan("ssh-latency-prekill-error")
    ssh_in_flight = threading.Event()
    prekill_probes_done = threading.Event()
    killed_ssh = threading.Event()

    class _SshLatencyPrekillClient:
        def __init__(self) -> None:
            self._calls = 0
            self._prekill_errors_emitted = 0
            self._prekill_health_probes = 0
            self._lock = threading.Lock()

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            with self._lock:
                self._calls += 1
                n = self._calls
            if n == 1:
                return {"content": "baseline", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 8}
            if n in (2, 3):
                # Wait until `ssh docker kill` is actively running, while remote Spark is STILL ALIVE (/health == 200).
                ssh_in_flight.wait(timeout=2.0)
                with self._lock:
                    self._prekill_errors_emitted += 1
                    if self._prekill_errors_emitted >= 2 and self._prekill_health_probes >= 1:
                        prekill_probes_done.set()
                if n == 2:
                    raise mod.SseStreamError(
                        {
                            "message": "serve loop stopped: RemoteArena terminal failure: spurious pre-kill error",
                            "type": "native_v41_error",
                        }
                    )
                raise urllib.error.HTTPError(
                    "http://127.0.0.1/v1/chat/completions",
                    503,
                    "Service Unavailable",
                    {},
                    io.BytesIO(health_503_body.encode("utf-8")),
                )
            killed_ssh.wait(timeout=2.0)
            if n == 4:
                return {"content": "survived-post-kill", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 8}
            raise urllib.error.HTTPError(
                "http://127.0.0.1/v1/chat/completions",
                503,
                "Service Unavailable",
                {},
                io.BytesIO(health_503_body.encode("utf-8")),
            )

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            if killed_ssh.is_set():
                return 503, health_503_body
            with self._lock:
                self._prekill_health_probes += 1
                if self._prekill_errors_emitted >= 2 and self._prekill_health_probes >= 1:
                    prekill_probes_done.set()
            return 200, json.dumps({"status": "ok"})

    def _subproc_ssh(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "docker kill" in cmd_list[-1]:
            ssh_in_flight.set()
            # Keep SSH in flight until BOTH pre-kill errors have been raised and `/health` observed 200 OK.
            assert prekill_probes_done.wait(timeout=2.0)
            killed_ssh.set()
            time.sleep(0.02)
            return subprocess.CompletedProcess(cmd_list, 0, "killed\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd_list, 0, ok_logs, "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    res_ssh = mod.run_g5_fault_stage(
        plan_ssh,
        _SshLatencyPrekillClient(),
        mod.TeardownTracker(run_subprocess=_subproc_ssh),
        run_subprocess=_subproc_ssh,
    )
    sub_ssh = res_ssh["subtests"]["g5a_mid_burst_kill"]
    assert res_ssh["verdict"] == "FAIL"
    assert sub_ssh["receipt"]["completed_requests"] == 1
    assert sub_ssh["receipt"]["ref_inflight_at_kill_start"] is True
    assert len(sub_ssh["receipt"]["failed_requests"]) == 2
    assert any("spurious pre-kill error" in f for f in sub_ssh["receipt"]["failed_requests"])
    assert any("HTTPError" in f for f in sub_ssh["receipt"]["failed_requests"])
    assert len(sub_ssh["receipt"]["terminal_aborted_requests"]) >= 1
    assert any("expected zero failed requests" in v for v in sub_ssh["evaluation"]["violations"])

    # 5. Stage-level F1 cross-check: post-kill 503 terminal error WITHOUT coordinator terminal health
    #    (neither logs nor post-kill `/health` confirms terminal failure) MUST downgrade to `failed_requests`.
    plan_noth = _make_plan("postkill-no-terminal-health")
    kill_finished = threading.Event()
    no_term_logs = (
        "2026-12-10T22:10:00.100000Z WARN Spark RemoteArena Engram read failed mid-burst; "
        "failing over explicitly to local MappedTable drain_ms=14.250\n"
    )

    class _NoTerminalHealthClient:
        def __init__(self) -> None:
            self._calls = 0
            self._lock = threading.Lock()

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            with self._lock:
                self._calls += 1
                n = self._calls
            if n == 1:
                return {"content": "baseline", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 8}
            kill_finished.wait(timeout=2.0)
            if n == 2:
                return {"content": "baseline", "reasoning_content": "", "ttft_s": 0.01, "decode_s": 0.01, "completion_tokens": 8}
            raise urllib.error.HTTPError(
                "http://127.0.0.1/v1/chat/completions",
                503,
                "Service Unavailable",
                {},
                io.BytesIO(health_503_body.encode("utf-8")),
            )

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            return 200, json.dumps({"status": "ok"})

    def _subproc_noth(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "docker kill" in cmd_list[-1]:
            time.sleep(0.02)
            kill_finished.set()
            return subprocess.CompletedProcess(cmd_list, 0, "killed\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd_list, 0, no_term_logs, "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    res_noth = mod.run_g5_fault_stage(
        plan_noth,
        _NoTerminalHealthClient(),
        mod.TeardownTracker(run_subprocess=_subproc_noth),
        run_subprocess=_subproc_noth,
    )
    sub_noth = res_noth["subtests"]["g5a_mid_burst_kill"]
    assert res_noth["verdict"] == "FAIL"
    assert sub_noth["receipt"]["terminal_health_recorded"] is False
    assert sub_noth["receipt"]["terminal_aborted_requests"] == []
    assert len(sub_noth["receipt"]["failed_requests"]) >= 3
    assert any("expected zero failed requests" in v for v in sub_noth["evaluation"]["violations"])
    assert any("process-terminal health::record_failure" in v for v in sub_noth["evaluation"]["violations"])


def test_g3_decode_launch_overrides_and_full_shape_draft_warmup_isolation(tmp_path: Path):
    """Item #570 G3 decode: matched decode launches set PREFILL_PACKING=exact + DECODE_ROWS=64
    (leaving prefill 8K/32K and A/A launches on standard serving packing/rows), run full-shape
    `max_tokens` warmup plus un-prewarmed draft request counts (> 8), and keep graph_captures_delta==0 strict."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-g3-decode.config", rtx_gpus=1, spark_count=4)

    # 1. Plan-level isolation: ONLY decode pairs carry PREFILL_PACKING=exact and DECODE_ROWS=64.
    args_all = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-g3dec",
            "--stages",
            "g3-perf",
            "--g3-perf-mode",
            "all",
            "--g3-8k-pairs",
            "2",
            "--g3-32k-aa-launches",
            "3",
            "--g3-32k-pairs",
            "2",
            "--g3-decode-concurrencies",
            "1,8,16",
            "--max-tokens",
            "64",
            "--repeats",
            "3",
            "--nonce-seed",
            "seed-g3-decode",
            "--output-dir",
            str(tmp_path / "g3-plan"),
        ]
    )
    plan_all = mod.build_qual_plan(args_all, session_id="sess-g3-plan", env={}, repo_root=fake_repo)
    g3p = plan_all.g3_perf_plan
    assert g3p["decode_set_overrides"] == {"PREFILL_PACKING": "exact", "DECODE_ROWS": "64"}

    for pair in g3p["decode_pairs"]:
        for arm in pair["arms"]:
            cmd = arm["launch_command"]
            assert "PREFILL_PACKING=exact" in cmd
            assert "DECODE_ROWS=64" in cmd

    for prefill_pair in (*g3p["prefill_8k_pairs"], *g3p["prefill_32k_pairs"]):
        for arm in prefill_pair["arms"]:
            cmd = arm["launch_command"]
            assert not any(tok.startswith("PREFILL_PACKING=") for tok in cmd)
            assert not any(tok.startswith("DECODE_ROWS=") for tok in cmd)
    for aa_arm in g3p["aa_32k_launches"]:
        cmd = aa_arm["launch_command"]
        assert not any(tok.startswith("PREFILL_PACKING=") for tok in cmd)
        assert not any(tok.startswith("DECODE_ROWS=") for tok in cmd)

    # 2. Stage-level execution: full-shape `max_tokens=64` warmup + intermediate draft counts 9..=16
    #    eliminate steady-state graph captures during timed C1/C8/C16 windows without weakening the ==0 gate.
    args_dec = mod.build_parser().parse_args(
        [
            "--config",
            str(cfg),
            "--wip",
            "agy-570-g3dec",
            "--stages",
            "g3-perf",
            "--g3-perf-mode",
            "decode",
            "--g3-decode-concurrencies",
            "1,8,16",
            "--max-tokens",
            "64",
            "--repeats",
            "3",
            "--nonce-seed",
            "seed-g3-run",
            "--output-dir",
            str(tmp_path / "g3-run"),
        ]
    )
    plan_dec = mod.build_qual_plan(args_dec, session_id="sess-g3-run", env={}, repo_root=fake_repo)

    batch_log: list[tuple[int, int]] = []
    orig_batch_fn = mod._run_concurrent_decode_batch

    class _DraftCaptureSimClient:
        def __init__(self, *, inject_timed_capture: bool = False) -> None:
            self.inject_timed_capture = inject_timed_capture
            self.warmed_draft_counts: set[int] = set(range(1, 9))
            self.graph_captures = 0
            self.in_timed_window = False
            self._stats_calls = 0

        def reset_for_arm(self) -> None:
            self.warmed_draft_counts = set(range(1, 9))
            self.graph_captures = 0
            self.in_timed_window = False
            self._stats_calls = 0

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            self.reset_for_arm()

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def record_batch(self, conc: int, max_tokens: int) -> None:
            batch_log.append((conc, max_tokens))
            # Simulate V4.1 dspark_chain capturing any un-prewarmed active request count (> 8).
            if conc > 8:
                if conc not in self.warmed_draft_counts:
                    self.warmed_draft_counts.add(conc)
                    self.graph_captures += 1
                # During a timed run at C16, staggered completion tails touch counts 9..=15.
                if self.in_timed_window:
                    for tail_c in range(9, conc):
                        if tail_c not in self.warmed_draft_counts:
                            self.warmed_draft_counts.add(tail_c)
                            self.graph_captures += 1
                    if self.inject_timed_capture:
                        self.graph_captures += 1

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            digest = hashlib.sha256(str(messages[0]["content"]).encode("utf-8")).hexdigest()[:12]
            return {
                "content": f"det-{digest}",
                "reasoning_content": "",
                "ttft_s": 0.01,
                "decode_s": 0.05,
                "completion_tokens": int(max_tokens),
            }

        def get_stats(self) -> dict[str, Any]:
            self._stats_calls += 1
            # Odd get_stats() call opens the timed window; even call closes it.
            self.in_timed_window = (self._stats_calls % 2) == 1
            return {"graph_captures": self.graph_captures}

        def get_thermal(self, *, from_s: float | None = None, to_s: float | None = None) -> dict[str, Any]:
            return {
                "now_s": 50.0,
                "available": True,
                "window": {
                    "from_s": 40.0,
                    "to_s": 50.0,
                    "seconds": 10.0,
                    "governor_name": "gpu-powerd",
                    "gpus": [
                        {
                            "index": 0,
                            "uuid": "GPU-G3-DEC",
                            "pci_bus_id": "0000:11:00.0",
                            "samples": 10,
                            "covered_s": 10.0,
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
                            },
                            "temperature_c": {"max": 58.0},
                        }
                    ],
                },
            }

    clock = [1000.0]

    def _wrapped_batch(client, *, model, prompts, concurrency, max_tokens):
        client.record_batch(int(concurrency), int(max_tokens))
        out = orig_batch_fn(client, model=model, prompts=prompts, concurrency=concurrency, max_tokens=max_tokens)
        clock[0] += 0.5
        return out

    def _ok_subproc(cmd, **kwargs):
        return subprocess.CompletedProcess([str(x) for x in cmd], 0, "ok\n", "")

    orig_monotonic = mod.time.monotonic
    mod._run_concurrent_decode_batch = _wrapped_batch
    mod.time.monotonic = lambda: clock[0]
    try:
        # Clean run: every arm warms C1@64, C8@64, C16@64 + draft counts 9..=16@16 -> 0 timed captures -> PASS.
        client_ok = _DraftCaptureSimClient(inject_timed_capture=False)
        res_ok = mod.run_g3_perf_stage(
            plan_dec, client_ok, mod.TeardownTracker(run_subprocess=_ok_subproc), run_subprocess=_ok_subproc
        )
        assert res_ok["verdict"] == "PASS"
        for cell_name in ("decode_c1", "decode_c8", "decode_c16"):
            cell = res_ok["cells"][cell_name]
            assert cell["statistics"]["verdict"] == "PASS"
            assert all(p["baseline_graph_captures_delta"] == 0 for p in cell["pairs"])
            assert all(p["candidate_graph_captures_delta"] == 0 for p in cell["pairs"])
            assert all(p["text_exact"] is True for p in cell["pairs"])

        # Inspect one full arm's sequence: C1(w64,t64), C8(w64,t64), C16(w64, 9..16@16, t64) = 14 batches/arm.
        per_arm = batch_log[:14]
        assert per_arm == [
            (1, 64),
            (1, 64),
            (8, 64),
            (8, 64),
            (16, 64),
            (9, 16),
            (10, 16),
            (11, 16),
            (12, 16),
            (13, 16),
            (14, 16),
            (15, 16),
            (16, 16),
            (16, 64),
        ]

        # Negative check: nonzero timed capture still strictly FAILS CLOSED (gate unweakened!).
        client_bad = _DraftCaptureSimClient(inject_timed_capture=True)
        res_bad = mod.run_g3_perf_stage(
            plan_dec, client_bad, mod.TeardownTracker(run_subprocess=_ok_subproc), run_subprocess=_ok_subproc
        )
        assert res_bad["verdict"] == "FAIL"
        assert res_bad["cells"]["decode_c16"]["statistics"]["verdict"] == "FAIL"
        assert res_bad["cells"]["decode_c16"]["statistics"]["reason"] == "nonzero_steady_state_graph_captures"
    finally:
        mod._run_concurrent_decode_batch = orig_batch_fn
        mod.time.monotonic = orig_monotonic


def test_g3_prefill_warmup_matches_timed_max_tokens_and_avoids_captures(tmp_path: Path):
    """Bug A (#10993): `_run_prefill_cell` must warm dedicated cold prompts at `max_tokens=min(16, plan.max_tokens)`
    across adjacent 512-token width buckets before `gc_before`, leaving timed prompts cold and capturing zero
    steady-state CUDA graphs on both arms (while still failing closed if any timed capture occurs)."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg = _write_topology_config(tmp_path, name="v41-g3-prefill-warm.config", rtx_gpus=1, spark_count=4)

    for g3_mode, extra_flags, cell_name, target_tokens in (
        ("ab-8k", ["--g3-8k-pairs", "3"], "prefill_8k", 8192),
        ("ab-32k", ["--g3-32k-pairs", "3"], "prefill_32k", 32768),
    ):
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-570-g3warm",
                "--stages",
                "g3-perf",
                "--g3-perf-mode",
                g3_mode,
                *extra_flags,
                "--g2-prompts",
                "2",
                "--max-tokens",
                "64",
                "--nonce-seed",
                f"seed-g3warm-{g3_mode}",
                "--output-dir",
                str(tmp_path / f"g3warm-{g3_mode}"),
            ]
        )
        plan = mod.build_qual_plan(args, session_id=f"sess-g3warm-{g3_mode}", env={}, repo_root=fake_repo)

        class _PrefillGraphCaptureSimClient:
            def __init__(self, *, inject_timed_capture: bool = False) -> None:
                self.inject_timed_capture = inject_timed_capture
                self.calls: list[dict[str, Any]] = []
                self.warmed_buckets: set[tuple[int, int]] = set()
                self.seen_prompt_hashes: set[str] = set()
                self.timed_cache_hits = 0
                self.graph_captures = 0
                self.in_timed_window = False
                self._stats_calls = 0

            def wait_ready(self, timeout_s: float = 10.0) -> None:
                self.warmed_buckets = set()
                self.seen_prompt_hashes = set()
                self.graph_captures = 0
                self.in_timed_window = False
                self._stats_calls = 0

            def get_model_id(self) -> str:
                return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

            def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
                prompt = str(messages[0]["content"])
                phash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
                if self.in_timed_window and phash in self.seen_prompt_hashes:
                    self.timed_cache_hits += 1
                self.seen_prompt_hashes.add(phash)
                # Simulate V4.1 index_selection 512-token width bucket capture when decode runs (`max_tokens > 1`).
                approx_tokens = int(len(prompt) * 0.94 / 4)
                bucket = ((approx_tokens + 511) // 512) * 512
                self.calls.append(
                    {
                        "in_timed": self.in_timed_window,
                        "max_tokens": int(max_tokens),
                        "prompt_sha256": phash,
                        "approx_tokens": approx_tokens,
                        "bucket": bucket,
                    }
                )
                if max_tokens > 1:
                    if (bucket, 1) not in self.warmed_buckets:
                        self.warmed_buckets.add((bucket, 1))
                        self.graph_captures += 40
                    if self.in_timed_window and self.inject_timed_capture:
                        self.graph_captures += 1
                return {
                    "content": f"det-{phash}",
                    "reasoning_content": "",
                    "ttft_s": 0.5,
                    "decode_s": 0.05,
                    "total_s": 0.55,
                    "prompt_tokens": approx_tokens,
                    "completion_tokens": min(int(max_tokens), 16),
                }

            def get_stats(self) -> dict[str, Any]:
                self._stats_calls += 1
                self.in_timed_window = (self._stats_calls % 2) == 1
                return {"graph_captures": self.graph_captures}

            def get_thermal(self, *, from_s: float | None = None, to_s: float | None = None) -> dict[str, Any]:
                return {
                    "now_s": 50.0,
                    "available": True,
                    "window": {
                        "from_s": 40.0,
                        "to_s": 50.0,
                        "seconds": 10.0,
                        "governor_name": "gpu-powerd",
                        "gpus": [
                            {
                                "index": 0,
                                "uuid": "GPU-G3WARM",
                                "pci_bus_id": "0000:11:00.0",
                                "samples": 10,
                                "covered_s": 10.0,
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
                                },
                                "temperature_c": {"max": 58.0},
                            }
                        ],
                    },
                }

        def _ok_subproc(cmd, **kwargs):
            return subprocess.CompletedProcess([str(x) for x in cmd], 0, "ok\n", "")

        client_ok = _PrefillGraphCaptureSimClient(inject_timed_capture=False)
        res_ok = mod.run_g3_perf_stage(
            plan, client_ok, mod.TeardownTracker(run_subprocess=_ok_subproc), run_subprocess=_ok_subproc
        )
        assert res_ok["verdict"] == "PASS", res_ok
        cell_ok = res_ok["cells"][cell_name]
        assert cell_ok["statistics"]["verdict"] == "PASS"
        assert all(p["baseline_graph_captures_delta"] == 0 for p in cell_ok["pairs"])
        assert all(p["candidate_graph_captures_delta"] == 0 for p in cell_ok["pairs"])
        assert client_ok.timed_cache_hits == 0, "warmup must not turn timed cold-prefill prompts into prefix-cache hits"

        warmup_calls = [c for c in client_ok.calls if not c["in_timed"]]
        timed_calls = [c for c in client_ok.calls if c["in_timed"]]
        assert warmup_calls and timed_calls
        assert all(c["max_tokens"] == 16 for c in warmup_calls), f"warmup must use max_tokens=16: {warmup_calls}"
        assert all(c["max_tokens"] == 16 for c in timed_calls)
        # Adjacent 512-token width buckets (including the exact target bucket) were warmed before timing.
        assert len({c["bucket"] for c in warmup_calls[:3]}) >= 2 or target_tokens < 2048

        # Negative check: nonzero timed capture still strictly FAILS CLOSED.
        client_bad = _PrefillGraphCaptureSimClient(inject_timed_capture=True)
        res_bad = mod.run_g3_perf_stage(
            plan, client_bad, mod.TeardownTracker(run_subprocess=_ok_subproc), run_subprocess=_ok_subproc
        )
        assert res_bad["verdict"] == "FAIL"
        assert res_bad["cells"][cell_name]["statistics"]["reason"] == "nonzero_steady_state_graph_captures"


def test_g5a_coupled_moe_spark_vs_dedicated_engram_modes_and_strict_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Bug B (#11206): G5(a) cleanly distinguishes coupled MoE+Engram Spark kills (`coupled_moe_terminal_drain`)
    from dedicated Engram-only Spark faults (`dedicated_engram_failover`), enforcing strict drain_ms,
    zero hangs, zero HTTP 500s, terminal health + /health 503, exact partial/full prefix, and bounded
    post-kill in-flight drain in BOTH modes."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)
    cfg_coupled = _write_topology_config(tmp_path, name="v41-c1-coupled.config", rtx_gpus=1, spark_count=4)
    cfg_dedicated = tmp_path / "v41-dedicated-engram.config"
    cfg_dedicated.write_text(
        cfg_coupled.read_text(encoding="utf-8") + "RTX_EXPERT_LAYERS=40\n",
        encoding="utf-8",
    )

    # 1. Plan-level mode resolution (`auto` vs explicit override).
    def _build_g5a_plan(cfg_path: Path, tag: str, extra: Sequence[str] = ()) -> Any:
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg_path),
                "--wip",
                "agy-570-modes",
                "--stages",
                "g5-fault",
                "--g5-subtests",
                "kill",
                "--g2-prompts",
                "4",
                "--max-tokens",
                "64",
                "--instance",
                f"inst-modes-{tag}",
                "--nonce-seed",
                f"seed-modes-{tag}",
                "--output-dir",
                str(tmp_path / f"modes-{tag}"),
                *extra,
            ]
        )
        return mod.build_qual_plan(args, session_id=f"sess-modes-{tag}", env={}, repo_root=fake_repo)

    plan_coupled = _build_g5a_plan(cfg_coupled, "coupled-auto")
    assert plan_coupled.g5_fault_plan["g5a_mid_burst_kill"]["fault_mode"] == mod.G5A_MODE_COUPLED_MOE_SPARK

    plan_ded_auto = _build_g5a_plan(cfg_dedicated, "ded-auto")
    assert plan_ded_auto.g5_fault_plan["g5a_mid_burst_kill"]["fault_mode"] == mod.G5A_MODE_DEDICATED_ENGRAM

    plan_ded_explicit = _build_g5a_plan(
        cfg_coupled, "ded-explicit", extra=("--g5a-fault-mode", mod.G5A_MODE_DEDICATED_ENGRAM)
    )
    assert plan_ded_explicit.g5_fault_plan["g5a_mid_burst_kill"]["fault_mode"] == mod.G5A_MODE_DEDICATED_ENGRAM

    # 2. Unit-level evaluation: coupled MoE+Engram terminal-drain mode.
    coupled_good = {
        "fault_mode": mod.G5A_MODE_COUPLED_MOE_SPARK,
        "kill_executed": True,
        "coordinator_logs_captured": True,
        "drain_ms": 18.4,
        "drain_ms_source": "coordinator_log_metric",
        "post_kill_inflight_drain_ms": 2045.629,
        "hung_requests": 0,
        "failed_requests": [],
        "terminal_aborted_requests": [
            "code_cache_0: SSE terminal: serve loop stopped: Spark rank 3 disconnected",
            "g5a_w1_cold_0: HTTP 503 terminal: scheduler stopped: opening Spark rank 3 session",
        ],
        "completed_requests": 0,
        "local_failover_observed": False,
        "inflight_exact_ok": True,
        "terminal_health_recorded": True,
        "health_post_kill_status": 503,
    }
    ev_coupled = mod.evaluate_g5a_mid_burst_kill(coupled_good, max_drain_ms=500.0)
    assert ev_coupled["verdict"] == "PASS", ev_coupled
    assert ev_coupled["fault_mode"] == mod.G5A_MODE_COUPLED_MOE_SPARK

    # Coupled mode MUST reject HTTP 500s, hangs, missing/slow drain_ms, bad /health status,
    # missing/false inflight_exact_ok, missing/slow post_kill_inflight_drain_ms, missing terminal health!
    coupled_negatives = [
        ("http500", {**coupled_good, "failed_requests": ["g5a_w1_cold_0: HTTPError: HTTP Error 500"]}, "expected zero failed requests"),
        ("hung", {**coupled_good, "hung_requests": 1}, "expected zero hung requests"),
        ("missing_drain", {**coupled_good, "drain_ms": None, "drain_ms_source": "missing"}, "missing #408 server-side drain_ms"),
        ("slow_drain", {**coupled_good, "drain_ms": 501.0}, "exceeds budget"),
        ("health_200", {**coupled_good, "health_post_kill_status": 200}, "requires post-kill /health HTTP 503"),
        ("health_none", {**coupled_good, "health_post_kill_status": None}, "requires post-kill /health HTTP 503"),
        ("exact_false", {**coupled_good, "inflight_exact_ok": False}, "diverged from exact local oracle"),
        ("exact_none", {**coupled_good, "inflight_exact_ok": None}, "requires inflight_exact_ok=True"),
        ("inflight_drain_missing", {**coupled_good, "post_kill_inflight_drain_ms": None}, "missing post_kill_inflight_drain_ms"),
        ("inflight_drain_slow", {**coupled_good, "post_kill_inflight_drain_ms": 20000.0}, "post-kill in-flight drain"),
        ("no_term_health", {**coupled_good, "terminal_health_recorded": False}, "health::record_failure not observed"),
        ("zero_total", {**coupled_good, "completed_requests": 0, "terminal_aborted_requests": []}, "zero completed or cleanly terminal-aborted"),
    ]
    for label, rec, needle in coupled_negatives:
        ev = mod.evaluate_g5a_mid_burst_kill(rec, max_drain_ms=500.0)
        assert ev["verdict"] == "FAIL", f"coupled negative {label} should FAIL"
        assert any(needle in v for v in ev["violations"]), f"{label}: {ev['violations']}"

    # 3. Unit-level evaluation: dedicated Engram failover mode still strictly requires completions + local failover
    #    AND rejects HTTP 500s, hangs, and missing drain_ms!
    dedicated_good = {
        "fault_mode": mod.G5A_MODE_DEDICATED_ENGRAM,
        "kill_executed": True,
        "coordinator_logs_captured": True,
        "drain_ms": 14.25,
        "drain_ms_source": "coordinator_log_metric",
        "post_kill_inflight_drain_ms": 120.0,
        "hung_requests": 0,
        "failed_requests": [],
        "terminal_aborted_requests": [],
        "completed_requests": 4,
        "local_failover_observed": True,
        "inflight_exact_ok": True,
        "terminal_health_recorded": True,
        "health_post_kill_status": 503,
    }
    assert mod.evaluate_g5a_mid_burst_kill(dedicated_good, max_drain_ms=500.0)["verdict"] == "PASS"
    for label, rec in (
        ("zero_completed", {**dedicated_good, "completed_requests": 0}),
        ("no_local_failover", {**dedicated_good, "local_failover_observed": False}),
        ("http500", {**dedicated_good, "failed_requests": ["r0: HTTPError: HTTP Error 500"]}),
        ("hung", {**dedicated_good, "hung_requests": 1}),
        ("missing_drain", {**dedicated_good, "drain_ms": None, "drain_ms_source": "missing"}),
    ):
        assert mod.evaluate_g5a_mid_burst_kill(rec, max_drain_ms=500.0)["verdict"] == "FAIL", label

    # Missing or unrecognized fault_mode MUST fail closed (never silently fall back).
    for label, bad_mode_rec in (
        ("missing_mode", {k: v for k, v in dedicated_good.items() if k != "fault_mode"}),
        ("empty_mode", {**dedicated_good, "fault_mode": ""}),
        ("invalid_mode", {**dedicated_good, "fault_mode": "unknown_mode"}),
    ):
        ev_bad = mod.evaluate_g5a_mid_burst_kill(bad_mode_rec, max_drain_ms=500.0)
        assert ev_bad["verdict"] == "FAIL", label
        assert any("missing or invalid G5(a) fault_mode" in v for v in ev_bad["violations"]), (label, ev_bad)

    # 4. End-to-end `run_g5_fault_stage` in coupled MoE+Engram mode mirroring live Cell 1 hardware:
    #    0 completed, local_failover=False, partial_prefix_exact on reference prompt, HTTP 503 on post-kill
    #    staggered wave (ZERO HTTP 500s), RemoteArena `drain_ms=3.450` log -> PASS!
    monkeypatch.setattr(mod, "G5A_KILL_LEAD_S", 0.02)
    monkeypatch.setattr(mod, "G5A_WAVE_INTERVAL_S", 0.04)
    monkeypatch.setattr(mod, "G5A_MAX_STAGGERED_WAVES", 3)
    monkeypatch.setattr(mod, "G5A_BURST_PROMPT_TOKENS", 256)

    plan_e2e = _build_g5a_plan(cfg_coupled, "coupled-e2e")
    killed_ev = threading.Event()
    ref_prompt_text = mod.build_g2_prompts(plan_e2e.g5_fault_plan["g5a_mid_burst_kill"]["arm"]["nonce_seed"], 4)[0][
        "prompt"
    ]
    health_503_body = json.dumps(
        {"status": "unavailable", "reason": "scheduler stopped: opening Spark rank 3 session: Connection refused"}
    )
    coupled_logs = (
        "2026-12-11T19:42:50.288919Z ERROR cuteafd::shared::api: "
        "reason=scheduler stopped: opening Spark rank 3 session: Connection refused (os error 111)\n"
        "2026-12-11T19:42:50.292369Z ERROR cuteafd_transport::remote_arena::engine: "
        "RemoteArena terminal failure drain complete drain_ms=3.450 quiescent=true "
        "failed_drain_qps=0 unflushed_markers=0 reason=scheduler stopped: opening Spark rank 3 session\n"
    )

    class _CoupledCell1Client:
        def __init__(self, *, inject_http_500: bool = False) -> None:
            self._calls = 0
            self._lock = threading.Lock()
            self._inject_http_500 = inject_http_500

        def wait_ready(self, timeout_s: float = 10.0) -> None:
            return None

        def get_model_id(self) -> str:
            return "deepseek-ai/DeepSeek-V4.1-Flash-1017"

        def chat_completion_greedy(self, *, model: str, messages: Any, max_tokens: int) -> dict[str, Any]:
            text = str(messages[0]["content"])
            with self._lock:
                self._calls += 1
                call_no = self._calls
            if call_no == 1:
                return {
                    "content": "exact coupled answer",
                    "reasoning_content": "thought 1",
                    "ttft_s": 0.01,
                    "decode_s": 0.02,
                    "completion_tokens": 12,
                }
            killed_ev.wait(timeout=2.0)
            if text == ref_prompt_text:
                raise mod.SseStreamError(
                    {
                        "message": "serve loop stopped: opening Spark rank 3 session: Connection refused",
                        "type": "native_v41_error",
                    },
                    partial_content="exact ",
                    partial_reasoning="thought 1",
                )
            if self._inject_http_500 and call_no >= 5:
                raise urllib.error.HTTPError(
                    "http://127.0.0.1/v1/chat/completions",
                    500,
                    "Internal Server Error",
                    {},
                    io.BytesIO(b'{"error":{"message":"native worker ended without completion"}}'),
                )
            raise urllib.error.HTTPError(
                "http://127.0.0.1/v1/chat/completions",
                503,
                "Service Unavailable",
                {},
                io.BytesIO(health_503_body.encode("utf-8")),
            )

        def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
            if killed_ev.is_set():
                return 503, health_503_body
            return 200, json.dumps({"status": "ok"})

    def _subproc_coupled(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if cmd_list[0] == "ssh" and "docker kill" in cmd_list[-1]:
            time.sleep(0.08)
            killed_ev.set()
            time.sleep(0.02)
            return subprocess.CompletedProcess(cmd_list, 0, "killed\n", "")
        if cmd_list[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd_list, 0, coupled_logs, "")
        return subprocess.CompletedProcess(cmd_list, 0, "ok\n", "")

    res_pass = mod.run_g5_fault_stage(
        plan_e2e,
        _CoupledCell1Client(inject_http_500=False),
        mod.TeardownTracker(run_subprocess=_subproc_coupled),
        run_subprocess=_subproc_coupled,
    )
    sub_pass = res_pass["subtests"]["g5a_mid_burst_kill"]
    assert res_pass["verdict"] == "PASS", sub_pass["evaluation"]
    assert sub_pass["evaluation"]["fault_mode"] == mod.G5A_MODE_COUPLED_MOE_SPARK
    assert sub_pass["receipt"]["completed_requests"] == 0
    assert sub_pass["receipt"]["local_failover_observed"] is False
    assert sub_pass["receipt"]["failed_requests"] == []
    assert sub_pass["receipt"]["hung_requests"] == 0
    assert sub_pass["receipt"]["drain_ms"] == 3.45
    assert sub_pass["receipt"]["inflight_exact_ok"] is True
    assert sub_pass["receipt"]["health_post_kill_status"] == 503
    assert len(sub_pass["receipt"]["terminal_aborted_requests"]) >= 4

    # Coupled E2E MUST still FAIL CLOSED if any request gets HTTP 500!
    killed_ev.clear()
    res_500 = mod.run_g5_fault_stage(
        plan_e2e,
        _CoupledCell1Client(inject_http_500=True),
        mod.TeardownTracker(run_subprocess=_subproc_coupled),
        run_subprocess=_subproc_coupled,
    )
    assert res_500["verdict"] == "FAIL"
    assert len(res_500["subtests"]["g5a_mid_burst_kill"]["receipt"]["failed_requests"]) >= 1

    # Stage-level fail-closed regression: omitting `fault_mode` from `g5a_mid_burst_kill` config
    # MUST NOT invent a default mode in the receipt and MUST fail closed with a mode violation.
    plan_missing_mode = _build_g5a_plan(cfg_coupled, "coupled-missing-mode")
    plan_missing_mode.g5_fault_plan["g5a_mid_burst_kill"].pop("fault_mode", None)
    killed_ev.clear()
    res_missing = mod.run_g5_fault_stage(
        plan_missing_mode,
        _CoupledCell1Client(inject_http_500=False),
        mod.TeardownTracker(run_subprocess=_subproc_coupled),
        run_subprocess=_subproc_coupled,
    )
    sub_missing = res_missing["subtests"]["g5a_mid_burst_kill"]
    assert res_missing["verdict"] == "FAIL", sub_missing["evaluation"]
    assert sub_missing["receipt"]["fault_mode"] is None
    assert any(
        "missing or invalid G5(a) fault_mode" in v for v in sub_missing["evaluation"]["violations"]
    ), sub_missing["evaluation"]


def test_verified_auto_engram_cells_match_rust_constant(tmp_path: Path):
    """Python VERIFIED_AUTO_ENGRAM_CELLS must stay in exact lockstep with Rust admission.rs."""
    mod = load_module()
    rust_path = ROOT / "rust/crates/cuteafd-loader-deepseek/src/placement/families/deepseek_v41/admission.rs"
    rust_src = rust_path.read_text(encoding="utf-8")
    block = mod.re.search(
        r"pub\s+const\s+VERIFIED_AUTO_ENGRAM_CELLS\s*:[^=]+=\s*&\[(?P<body>[^\]]+)\];",
        rust_src,
        flags=mod.re.DOTALL,
    )
    assert block is not None, f"VERIFIED_AUTO_ENGRAM_CELLS constant not found in {rust_path}"
    body_no_comments = mod.re.sub(r"//[^\n]*|/\*.*?\*/", "", block.group("body"), flags=mod.re.DOTALL)
    entry_re = mod.re.compile(r'\(\s*(\d+)\s*,\s*(\d+)\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,?\s*\)')
    rust_cells = tuple(
        (int(m.group(1)), int(m.group(2)), m.group(3), m.group(4))
        for m in entry_re.finditer(body_no_comments)
    )
    assert rust_cells, "parsed empty VERIFIED_AUTO_ENGRAM_CELLS from Rust source"
    assert len(rust_cells) == body_no_comments.count("("), (
        f"unparsed tuple entry in VERIFIED_AUTO_ENGRAM_CELLS: parsed {len(rust_cells)}, "
        f"found {body_no_comments.count('(')} '(' openings"
    )
    leftover = entry_re.sub("", body_no_comments)
    assert mod.re.fullmatch(r"[\s,]*", leftover), (
        f"unparsed non-tuple tokens in VERIFIED_AUTO_ENGRAM_CELLS: {leftover!r}"
    )
    assert mod.VERIFIED_AUTO_ENGRAM_CELLS == rust_cells

    # Verify card-class discrimination on (1, 4): default is "unknown" (never silently "96gb"),
    # 96gb is verified, and 32gb warns [UNQUALIFIED_WORK].
    cfg = write_sample_config(tmp_path, spark_count=4)
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        .replace("RTX_GPUS=2", "RTX_GPUS=1")
        .replace("COORDINATOR_GPUS=0,1", "COORDINATOR_GPUS=0"),
        encoding="utf-8",
    )
    topo = mod.extract_topology(cfg, mod.parse_config_file(cfg))
    s_default = mod.build_topology_summary(topo, encoding="fp8")
    assert s_default["rtx_card_class"] == "unknown"
    assert s_default["verified_engram_cell"] is False
    assert s_default["emits_unqualified_work_warning"] is True
    s96 = mod.build_topology_summary(topo, encoding="fp8", rtx_card_class="96gb")
    assert s96["verified_engram_cell"] is True
    assert s96["emits_unqualified_work_warning"] is False
    s32 = mod.build_topology_summary(topo, encoding="fp8", rtx_card_class="32gb")
    assert s32["verified_engram_cell"] is False
    assert s32["emits_unqualified_work_warning"] is True


def test_rtx_card_class_detection_never_assumes_96gb(tmp_path: Path):
    """Review #2957 N3: harness detects rtx_card_class from VRAM/GPU_MEMORY_CAP or records 'unknown'."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)

    # 1. query_gpu_inventory parses memory.total (8-column) while staying compatible with 7-column mocks.
    inv_32 = mod.query_gpu_inventory(
        run_subprocess=lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "0, GPU-32, RTX 5090, 0000:11:00.0, Enabled, 575.0, P0, 32607\n", ""
        )
    )
    assert len(inv_32) == 1 and inv_32[0]["memory_total_mib"] == 32607.0
    inv_96 = mod.query_gpu_inventory(
        run_subprocess=lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "0, GPU-96, RTX PRO 6000, 0000:11:00.0, Enabled, 450.0, P0, 97887\n", ""
        )
    )
    assert len(inv_96) == 1 and inv_96[0]["memory_total_mib"] == 97887.0
    inv_7col = mod.query_gpu_inventory(
        run_subprocess=lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "0, GPU-0, RTX, 0000:11:00.0, Enabled, 450.0, P0\n", ""
        )
    )
    assert len(inv_7col) == 1 and "memory_total_mib" not in inv_7col[0]

    # 2. detect_rtx_card_class combines hardware VRAM and GPU_MEMORY_CAP (or returns "unknown").
    assert mod.detect_rtx_card_class([0], gpu_inventory=inv_96) == "96gb"
    assert mod.detect_rtx_card_class([0], gpu_inventory=inv_32) == "32gb"
    assert mod.detect_rtx_card_class([0], gpu_inventory=inv_96, gpu_memory_cap="31.8GiB") == "32gb"
    assert mod.detect_rtx_card_class([0], gpu_inventory=inv_7col) == "unknown"
    assert mod.detect_rtx_card_class([0], gpu_inventory=[]) == "unknown"
    assert mod.detect_rtx_card_class([0], gpu_memory_cap="96GiB") == "96gb"
    assert mod.detect_rtx_card_class([0], gpu_memory_cap="48GiB") == "other"

    # 3. build_qual_plan reflects GPU_MEMORY_CAP when present and "unknown" when absent.
    for suffix, extra_line, want_class, want_verified in (
        ("unset", "", "unknown", False),
        ("32g", "GPU_MEMORY_CAP=31.8GiB\n", "32gb", False),
        ("96g", "GPU_MEMORY_CAP=96GiB\n", "96gb", True),
    ):
        cfg = _write_topology_config(tmp_path, name=f"v41-1x4-{suffix}.config", rtx_gpus=1, spark_count=4)
        if extra_line:
            cfg.write_text(cfg.read_text(encoding="utf-8") + extra_line, encoding="utf-8")
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-n3",
                "--stages",
                "g2-engram",
                "--nonce-seed",
                "seed-n3",
                "--output-dir",
                str(tmp_path / f"out-{suffix}"),
            ]
        )
        plan = mod.build_qual_plan(args, session_id=f"s-{suffix}", repo_root=fake_repo)
        assert plan.topology_summary["rtx_card_class"] == want_class
        assert plan.topology_summary["verified_engram_cell"] is want_verified
        assert plan.topology_summary["emits_unqualified_work_warning"] is (not want_verified)

    # 4. run_qualification updates manifest.json topology_summary from live nvidia-smi VRAM.
    for label, smi_line, want_class, want_verified in (
        ("live-32gb", "0, GPU-32, RTX 5090, 0000:11:00.0, Enabled, 575.0, P0, 32607\n", "32gb", False),
        ("live-96gb", "0, GPU-96, RTX PRO 6000, 0000:11:00.0, Enabled, 450.0, P0, 97887\n", "96gb", True),
    ):
        cfg = _write_topology_config(tmp_path, name=f"{label}.config", rtx_gpus=1, spark_count=4)
        out_dir = tmp_path / f"qual-{label}"
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-n3-live",
                "--stages",
                "g2-engram",
                "--nonce-seed",
                "seed-n3-live",
                "--output-dir",
                str(out_dir),
            ]
        )
        plan = mod.build_qual_plan(args, session_id=f"s-{label}", repo_root=fake_repo)
        orig_g2 = mod.run_g2_engram_stage
        seen_summary: dict[str, Any] = {}

        def _fake_g2(p, client, trk, **kw):
            seen_summary.update(p.topology_summary)
            return {"stage": "g2-engram", "verdict": "PASS", "topology": p.topology_summary}

        def _fake_subproc(cmd, **kw):
            cmd_list = [str(x) for x in cmd]
            if cmd_list[0] == "nvidia-smi" and any("--query-gpu=" in x for x in cmd_list):
                return subprocess.CompletedProcess(cmd_list, 0, smi_line, "")
            return subprocess.CompletedProcess(cmd_list, 0, "", "")

        mod.run_g2_engram_stage = _fake_g2
        try:
            mod.run_qualification(plan, repo_root=fake_repo, run_subprocess=_fake_subproc)
        finally:
            mod.run_g2_engram_stage = orig_g2

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        for summary in (manifest["topology_summary"], seen_summary):
            assert summary["rtx_card_class"] == want_class
            assert summary["verified_engram_cell"] is want_verified
            assert summary["emits_unqualified_work_warning"] is (not want_verified)


def test_g3_pool_tokens_caps_max_context_tokens_cleanly(tmp_path: Path):
    """#821: --g3-pool-tokens must also cap MAX_CONTEXT_TOKENS so V4.1 admission
    (`pool.maximum_tokens() < context`) does not reject the launch, while preserving a smaller
    explicit MAX_CONTEXT_TOKENS from the base config."""
    mod = load_module()
    fake_repo = write_fake_repo_root(tmp_path, with_host_cache_placement=True)

    # Direct helper checks across unset, auto, larger, smaller, >=1M, and invalid configs.
    assert mod.g3_context_tokens({}, 65536) == 65536
    assert mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "auto"}, 65536) == 65536
    assert mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "131072"}, 65536) == 65536
    assert mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "1048576"}, 65536) == 65536
    assert mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "32768"}, 65536) == 32768
    assert mod.g3_context_tokens({}, 2097152) is None
    assert mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "auto"}, 1048576) is None
    assert mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "131072"}, 2097152) == 131072
    with pytest.raises(ValueError, match="MAX_CONTEXT_TOKENS='bogus' is not a token count"):
        mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "bogus"}, 65536)
    with pytest.raises(ValueError, match="MAX_CONTEXT_TOKENS='0' must be >= 1"):
        mod.g3_context_tokens({"MAX_CONTEXT_TOKENS": "0"}, 65536)
    with pytest.raises(ValueError, match="--g3-pool-tokens must be >= 1"):
        mod.g3_context_tokens({}, 0)

    def _plan_g3(extra_cfg_lines: list[str], extra_cli: list[str]):
        cfg = write_sample_config(tmp_path, spark_count=4)
        if extra_cfg_lines:
            cfg.write_text(
                cfg.read_text(encoding="utf-8") + "\n".join(extra_cfg_lines) + "\n",
                encoding="utf-8",
            )
        args = mod.build_parser().parse_args(
            [
                "--config",
                str(cfg),
                "--wip",
                "agy-821-g3ctx",
                "--stages",
                "g2-engram,g3-hostcache",
                "--nonce-seed",
                "seed-821-g3ctx",
                "--output-dir",
                str(tmp_path / "out"),
                *extra_cli,
            ]
        )
        return mod.build_qual_plan(args, session_id="s-g3ctx", env={}, repo_root=fake_repo)

    def _set_map(arm) -> dict[str, str]:
        cmd = arm.launch_command
        pairs = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--set"]
        return dict(p.split("=", 1) for p in pairs)

    # 1. Base config has larger MAX_CONTEXT_TOKENS=262144 -> capped to g3_pool_tokens=65536.
    plan_larger = _plan_g3(["MAX_CONTEXT_TOKENS=262144"], ["--g3-pool-tokens", "65536"])
    for arm in plan_larger.g3_arms:
        sets = _set_map(arm)
        assert sets["POOL_TOKENS"] == "65536"
        assert sets["MAX_CONTEXT_TOKENS"] == "65536"
    for arm in plan_larger.g2_arms:
        sets = _set_map(arm)
        assert "POOL_TOKENS" not in sets
        assert "MAX_CONTEXT_TOKENS" not in sets

    # 2. Base config omits MAX_CONTEXT_TOKENS (defaults to auto -> 1M) -> capped to 65536.
    plan_unset = _plan_g3([], ["--g3-pool-tokens", "65536"])
    for arm in plan_unset.g3_arms:
        sets = _set_map(arm)
        assert sets["POOL_TOKENS"] == "65536"
        assert sets["MAX_CONTEXT_TOKENS"] == "65536"

    # 3. Base config has smaller MAX_CONTEXT_TOKENS=32768 -> preserved (NOT raised to 65536).
    plan_smaller = _plan_g3(["MAX_CONTEXT_TOKENS=32768"], ["--g3-pool-tokens", "65536"])
    for arm in plan_smaller.g3_arms:
        sets = _set_map(arm)
        assert sets["POOL_TOKENS"] == "65536"
        assert sets["MAX_CONTEXT_TOKENS"] == "32768"

    # 4. Without --g3-pool-tokens, neither POOL_TOKENS nor MAX_CONTEXT_TOKENS is injected.
    plan_none = _plan_g3(["MAX_CONTEXT_TOKENS=262144"], [])
    for arm in plan_none.g3_arms:
        sets = _set_map(arm)
        assert "POOL_TOKENS" not in sets
        assert "MAX_CONTEXT_TOKENS" not in sets

    # 5. Non-positive --g3-pool-tokens is rejected cleanly.
    with pytest.raises(ValueError, match="--g3-pool-tokens must be >= 1"):
        _plan_g3([], ["--g3-pool-tokens", "0"])


def test_harness_has_no_private_hostnames_or_legacy_cache_paths():
    """Committed harness and tests must avoid internal hostnames, private IPs, and legacy cache paths outside the persistent allowlist."""
    mod = load_module()
    legacy_prefix = "".join((".ca", "che/cu", "teafd"))
    legacy_cache_re = mod.re.compile(
        mod.re.escape(legacy_prefix) + r"(?!/(?:fidelity|bench|console|instances)\b)"
    )
    forbidden = ("raptor", "ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "10.55.", "/home/")
    for path in (SCRIPT, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        # Exclude this assertion line itself when scanning the test file.
        if path == Path(__file__):
            text = "\n".join(line for line in text.splitlines() if "forbidden = (" not in line)
        found = [tok for tok in forbidden if tok in text]
        if legacy_cache_re.search(text):
            found.append("legacy_cache_root")
        assert not found, f"{path.name} contains forbidden private/legacy tokens: {found}"
