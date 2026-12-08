"""Fast mocked unit & end-to-end tests for scripts/bench/remote-arena-qual.py (G2-G4 harness)."""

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
            if "SPARK_COUNT=0" in joined:
                return subprocess.CompletedProcess(cmd_list, 1, "", "refused: requires Spark peers\n")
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
        plan = mod.build_qual_plan(args, session_id="e2e-sess-1", env={})
        results = mod.run_qualification(plan, api_key=secret_api_key, run_subprocess=fake_run)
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


def test_guaranteed_teardown_on_mid_stage_exception(tmp_path: Path):
    """Mid-stage HTTP failure must still run stop.sh and explicit instance/Spark cleanup in finally:."""
    mod = load_module()
    state = _MockDaemonState(expected_api_key="")
    state.fail_on_chat_call = 2  # Warmup succeeds (call 1), first timed prompt crashes (call 2).
    srv, base_url = _start_mock_server(state)
    cfg = write_sample_config(tmp_path, port=srv.server_address[1], spark_count=2)
    out_dir = tmp_path / "fail-teardown-out"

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
        with pytest.raises(Exception):
            mod.run_qualification(plan, teardown_tracker=tracker, run_subprocess=fake_run)
    finally:
        srv.shutdown()
        srv.server_close()

    # Guaranteed teardown fired in finally: stop.sh + explicit coordinator & Spark docker rm -f.
    assert any(c[0].endswith("stop.sh") for c in stopped_cmds)
    assert any(c == ["docker", "rm", "-f", "cuteafd-coordinator-qual407"] for c in stopped_cmds)
    assert any(c[0] == "ssh" and "cuteafd-spark-expert-spark-0-19441" in c[-1] for c in stopped_cmds)
    assert any(c[0] == "ssh" and "cuteafd-spark-expert-spark-1-19441" in c[-1] for c in stopped_cmds)
    assert len(tracker.events) >= 4
    assert all(ev["ok"] for ev in tracker.events)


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
