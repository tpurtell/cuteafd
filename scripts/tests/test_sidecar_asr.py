"""Pure-CPU verification for opt-in in-process Qwen3-ASR STT sidecar (`SIDECAR_ASR*`).

Covers:
1. `coordinator-gpus.py sidecar-admit --kind asr`: exact tied-weight + 8,192 BF16 KV
   VRAM footprint, RTX and Spark placement, automatic rank
   selection, tight-VRAM startup refusal, and cumulative `--reserved-bytes` coexistence
   when both `SIDECAR_LFM3` and `SIDECAR_ASR` are enabled together.
2. `release-common.sh` / `family-keys.sh` validation for all 6 `SIDECAR_ASR*` keys.
3. End-to-end `run-family.sh` launcher sandbox tests (off-by-default zero-args,
   opt-in `--sidecar-asr-*` forwarding, allowed on primary `lfm3`, coexisting
   `SIDECAR_LFM3` + `SIDECAR_ASR` forwarding + cumulative VRAM refusal, and V4.1 fingerprint).
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from launcher_sandbox import FAKE_GPU_UUIDS, fake_gpus, fake_nvidia_smi
from test_run_family_dispatch import LFM3_FIXTURE_CONFIG, SPLIT_CONFIGS, _family_launch_result

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = ROOT / "scripts/lib/coordinator-gpus.py"
COMMON = ROOT / "scripts/lib/release-common.sh"
FAMILY_KEYS = ROOT / "scripts/lib/family-keys.sh"
GIB = 1 << 30
MIB = 1 << 20
# Planner outputs pinned by deployment_prices_asr_only_for_requested_pool.
ASR_8K = {"pool_tokens": 8192, "native_ledger_bytes": 2_604_170_240}
ASR_4K = {"pool_tokens": 4096, "native_ledger_bytes": 2_134_407_168}


def _selector(tmp_path: Path, *args: str, gpus=None) -> subprocess.CompletedProcess[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    fake_nvidia_smi(tmp_path)
    env = {**minimal_env(), "FAKE_GPUS": json.dumps(gpus if gpus is not None else fake_gpus(2))}
    return subprocess.run(
        [sys.executable, str(SELECTOR), "--nvidia-smi", str(tmp_path / "nvidia-smi"), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def _write_deployment(path: Path, rtx_devices: list[dict], spark_expert_world: int = 0) -> Path:
    path.write_text(json.dumps({
        "spark_ranks": spark_expert_world,
        "spark_expert_world": spark_expert_world,
        "asr_sizing": ASR_8K,
        "memory_layout": {"devices": rtx_devices},
    }))
    return path


def _make_fake_asr_snapshot(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))
    return path


def _make_fake_lfm3_snapshot(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": "lfm3"}))
    return path


def _extract_serve_argv(result: subprocess.CompletedProcess[str], serve_cmd: str) -> list[str]:
    launch = next(
        (
            line for line in result.stderr.splitlines()
            if "docker run -d" in line and f" {serve_cmd} " in line
        ),
        None,
    )
    assert launch is not None, result.stderr
    return shlex.split(launch)


# --- coordinator-gpus.py sidecar-admit --kind asr ----------------------------


def test_asr_sidecar_admit_footprint_and_pool_token_scaling(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 30 * GIB},
            {"category": "kv", "bytes": 60 * GIB},
        ]},
    ])
    res_8k = _selector(
        tmp_path / "8k",
        "sidecar-admit",
        "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "auto",
        "--pool-tokens", "8192",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res_8k.returncode == 0, res_8k.stderr
    data_8k = json.loads(res_8k.stdout)
    assert data_8k["kind"] == "asr"
    assert data_8k["logical_device"] == 0
    assert data_8k["estimated_bytes"] == ASR_8K["native_ledger_bytes"]

    plan = json.loads(deployment.read_text())
    plan["asr_sizing"] = ASR_4K
    deployment.write_text(json.dumps(plan))
    res_4k = _selector(
        tmp_path / "4k",
        "sidecar-admit",
        "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "rtx:0",
        "--pool-tokens", "4096",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res_4k.returncode == 0, res_4k.stderr
    data_4k = json.loads(res_4k.stdout)
    assert data_4k["estimated_bytes"] == ASR_4K["native_ledger_bytes"]


@pytest.mark.parametrize("sizing", [None, ASR_4K, {"pool_tokens": 8192, "native_ledger_bytes": True},
                                    {"pool_tokens": 8192, "native_ledger_bytes": 0}])
def test_asr_sidecar_refuses_missing_stale_or_invalid_sizing(tmp_path: Path, sizing) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [])
    plan = json.loads(deployment.read_text())
    if sizing is None:
        del plan["asr_sizing"]
    else:
        plan["asr_sizing"] = sizing
    deployment.write_text(json.dumps(plan))
    result = _selector(tmp_path, "sidecar-admit", "--kind", "asr", "--uuids", FAKE_GPU_UUIDS[0],
                       "--deployment", str(deployment), "--configured-sparks", "1")
    assert result.returncode == 2
    assert "deployment" in result.stderr and "ASR" in result.stderr


def test_asr_sidecar_admit_spark_placement_and_reserved_coexistence(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 90 * GIB},
            {"category": "kv", "bytes": 6 * GIB},
        ]},
    ])
    # 1. Explicit spark:0 with 0 configured Sparks fails closed with clear diagnostic.
    no_spark = _selector(
        tmp_path / "no-spark",
        "sidecar-admit",
        "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "spark:0",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert no_spark.returncode == 2
    assert "SIDECAR_ASR_GPU=spark:0 requested rank 0" in no_spark.stderr

    # 2. Idle Spark configured (`--configured-sparks 1`, 0 expert Sparks): `auto` and `spark-idle`
    #    both select idle Spark rank 0 (`--sidecar-only`, 0 B RTX KV loss, exact 57.6M RPC cap).
    for policy in ("auto", "spark-idle"):
        idle = _selector(
            tmp_path / f"idle-{policy}",
            "sidecar-admit",
            "--kind", "asr",
            "--uuids", FAKE_GPU_UUIDS[0],
            "--deployment", str(deployment),
            "--sidecar-device", policy,
            "--configured-sparks", "1",
            "--gpu", "auto",
            "--pool-tokens", "8192",
            gpus=fake_gpus(1, free_mib=96 << 10),
        )
        assert idle.returncode == 0, idle.stderr
        data = json.loads(idle.stdout)
        assert data["placement"] == "spark"
        assert data["spark_rank"] == 0
        assert data["idle_spark"] is True
        assert data["sidecar_only"] is True
        assert data["truly_dedicated"] is True
        assert data["native_ledger_bytes"] == ASR_8K["native_ledger_bytes"]
        assert data["rpc_buffer_bytes"] == 57_600_000
        assert data["primary_kv_delta_bytes"] == 0

    # 3. Shared expert Sparks only (S0 has vision encoder, S1 clean):
    #    - `SIDECAR_DEVICE=spark-idle` fails closed (no idle Spark, no RTX fallback)
    #    - `SIDECAR_DEVICE=spark` picks S1 (avoids vision-bearing S0 deterministically)
    #    - `SIDECAR_ASR_GPU=spark:0` honors explicit pin and shares BLAS init (0 blas_init_bytes)
    shared_dep = tmp_path / "shared_plan.json"
    shared_dep.write_text(json.dumps({
        "spark_ranks": 2,
        "spark_expert_world": 2,
        "asr_sizing": ASR_8K,
        "spark_roles": [
            {"rank": 0, "experts": True, "engram": False, "encoder": {"kind": {"kind": "spark", "rank": 0}}},
            {"rank": 1, "experts": True, "engram": False, "encoder": None},
        ],
        "memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "items": [
                {"category": "weights", "bytes": 90 * GIB},
                {"category": "kv", "bytes": 6 * GIB},
            ]},
            {"kind": "spark", "index": 0, "worker_budget_bytes": 120 * GIB, "items": [{"category": "weights", "bytes": 60 * GIB}]},
            {"kind": "spark", "index": 1, "worker_budget_bytes": 120 * GIB, "items": [{"category": "weights", "bytes": 80 * GIB}]},
        ]},
    }))
    idle_fail = _selector(
        tmp_path / "shared-idle-fail",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(shared_dep),
        "--sidecar-device", "spark-idle", "--configured-sparks", "2", "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert idle_fail.returncode == 2
    assert "no idle/non-expert Spark" in idle_fail.stderr

    # S0 has MORE free memory (60 GiB) than S1 (40 GiB), yet S1 MUST win because
    # S0 has a media encoder and `remaining_free` is strictly a yes/no predicate, never a sort key!
    spark_pick = _selector(
        tmp_path / "shared-spark-pick",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(shared_dep),
        "--sidecar-device", "spark", "--configured-sparks", "2", "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert spark_pick.returncode == 0, spark_pick.stderr
    picked = json.loads(spark_pick.stdout)
    assert picked["placement"] == "spark"
    assert picked["spark_rank"] == 1
    assert picked["sidecar_only"] is False
    assert picked["truly_dedicated"] is False
    assert picked["process_resident_bytes"] == 0

    pin0 = _selector(
        tmp_path / "shared-pin0",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(shared_dep),
        "--sidecar-device", "auto", "--configured-sparks", "2", "--gpu", "spark:0",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert pin0.returncode == 0, pin0.stderr
    pin0_data = json.loads(pin0.stdout)
    assert pin0_data["spark_rank"] == 0
    # Shared BLAS on S0 saves SM121 cuBLAS init (158,674,944 B)!
    assert picked["blas_bytes"] - pin0_data["blas_bytes"] == 158_674_944

    assert pin0_data["deduction_bytes"] == 3_257_283_968  # GEMM only on the media rank.

    # A TTS reservation on S1 owns both library initializations.
    cohost = _selector(
        tmp_path / "shared-tts", "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(shared_dep),
        "--gpu", "spark:1", "--reserved-spark-rank", "1:3519170352:1",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert cohost.returncode == 0, cohost.stderr
    asr = json.loads(cohost.stdout)
    assert asr["blas_bytes"] == 67_508_224
    assert asr["deduction_bytes"] == 3_055_822_208

    # 4. 6 GiB RTX headroom fits ASR (~2.45 GiB) alone, but reserving 3.5 GiB for LFM3 leaves
    #    only 6 - 3.5 - 2.45 = 0.05 GiB < 512 MiB floor -> refused cleanly!
    tight = _selector(
        tmp_path / "coexist-tight",
        "sidecar-admit",
        "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "auto",
        "--pool-tokens", "8192",
        "--reserved-bytes", f"0:{int(3.5 * GIB)}",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert tight.returncode == 2
    assert "insufficient VRAM headroom for in-process Qwen3-ASR sidecar" in tight.stderr


# --- release-common.sh / family-keys.sh validation ---------------------------


def test_release_load_config_accepts_sidecar_asr_keys(tmp_path: Path) -> None:
    cfg = tmp_path / "asr.config"
    cfg.write_text(
        "MODEL_ID=LiquidAI/Test-Primary\n"
        "SIDECAR_DEVICE=spark-idle\n"
        "SIDECAR_ASR=on\n"
        "SIDECAR_ASR_POOL_TOKENS=8192\n"
        "SIDECAR_ASR_MAX_NEW_TOKENS=512\n"
        "SIDECAR_ASR_GPU=spark:2\n"
        "SIDECAR_ASR_ALIAS=qwen3-asr,whisper-1\n"
    )
    script = f'''set -euo pipefail
source "{COMMON}"
source "{FAMILY_KEYS}"
for k in SIDECAR_DEVICE SIDECAR_ASR SIDECAR_ASR_REVISION SIDECAR_ASR_POOL_TOKENS SIDECAR_ASR_MAX_NEW_TOKENS SIDECAR_ASR_GPU SIDECAR_ASR_ALIAS; do
  release_known_key "$k"
done
release_load_config "{cfg}" stop
printf 'OK:%s:%s:%s:%s:%s:%s' "$SIDECAR_DEVICE" "$SIDECAR_ASR" "$SIDECAR_ASR_POOL_TOKENS" "$SIDECAR_ASR_MAX_NEW_TOKENS" "$SIDECAR_ASR_GPU" "$SIDECAR_ASR_ALIAS"
'''
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout == "OK:spark-idle:on:8192:512:spark:2:qwen3-asr,whisper-1"


@pytest.mark.parametrize("bad_line,expected_err", [
    ("SIDECAR_DEVICE=cpu", "auto, rtx, spark, or spark-idle"),
    ("SIDECAR_ASR_POOL_TOKENS=2048", "4096..65536"),
    ("SIDECAR_ASR_POOL_TOKENS=8200", "multiple of 64"),
    ("SIDECAR_ASR_POOL_TOKENS=18446744073709551680", "4096..65536"),
    ("SIDECAR_ASR_MAX_NEW_TOKENS=0", "1..4096"),
    ("SIDECAR_ASR_MAX_NEW_TOKENS=5000", "1..4096"),
    ("SIDECAR_ASR_GPU=spark:8", "spark:0..7"),
    ("SIDECAR_ASR_GPU=rtx:2", "spark:0..7"),
    ("SIDECAR_LFM3_GPU=spark:0", "PR 2c"),
    ("SIDECAR_ASR_REVISION=badsha", "40..64 lowercase hex"),
    ("SIDECAR_ASR_ALIAS=whisper-1 bad", "whitespace"),
])
def test_release_load_config_rejects_invalid_sidecar_asr_keys(
    tmp_path: Path, bad_line: str, expected_err: str
) -> None:
    cfg = tmp_path / "bad.config"
    cfg.write_text(f"MODEL_ID=LiquidAI/Test-Primary\nSIDECAR_ASR=on\n{bad_line}\n")
    script = f'set -euo pipefail; source "{COMMON}"; release_load_config "{cfg}"'
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode != 0, f"expected failure for {bad_line}"
    assert expected_err in res.stderr, res.stderr


# --- run-family.sh sandbox integration ---------------------------------------


def test_default_off_emits_zero_sidecar_asr_flags(tmp_path: Path) -> None:
    result = _family_launch_result(
        tmp_path,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n",
        physical_gpus=(0,),
    )
    assert result.returncode == 0, result.stderr
    argv = _extract_serve_argv(result, "serve-glmf")
    assert not any(arg.startswith("--sidecar-asr") for arg in argv), argv
    assert "CUDA_MODULE_LOADING=EAGER" not in argv, argv


def test_opt_in_sidecar_asr_forwards_flags_and_coexists_with_lfm3(tmp_path: Path) -> None:
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")

    res = _family_launch_result(
        tmp_path / "both",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={lfm3_snap}\n"
            "SIDECAR_LFM3_ALIAS=lfm3\n"
            f"SIDECAR_ASR={asr_snap}\n"
            "SIDECAR_ASR_POOL_TOKENS=8256\n"
            "SIDECAR_ASR_MAX_NEW_TOKENS=1024\n"
            "SIDECAR_ASR_ALIAS=qwen3-asr,whisper-1\n"
        ),
        physical_gpus=(0,),
    )
    assert res.returncode == 0, res.stderr
    argv = _extract_serve_argv(res, "serve-glmf")
    assert argv[argv.index("--sidecar-lfm3-snapshot") + 1] == str(lfm3_snap)
    assert argv[argv.index("--sidecar-asr-snapshot") + 1] == str(asr_snap)
    assert argv[argv.index("--sidecar-asr-model-id") + 1] == "Qwen/Qwen3-ASR-0.6B"
    assert argv[argv.index("--sidecar-asr-device") + 1] == "0"
    assert argv[argv.index("--sidecar-asr-pool-tokens") + 1] == "8256"
    assert argv[argv.index("--sidecar-asr-max-new-tokens") + 1] == "1024"
    assert argv[argv.index("--sidecar-asr-alias") + 1] == "qwen3-asr,whisper-1"
    assert f"{asr_snap}:{asr_snap}:ro" in argv
    assert f"{lfm3_snap}:{lfm3_snap}:ro" in argv
    assert "CUDA_MODULE_LOADING=EAGER" in argv
    # Check summary join uses explicit `"; "` and cumulative headroom on shared GPU (no duplicate stale headroom).
    summary_line = next((l for l in res.stdout.splitlines() if "in-process sidecar(s):" in l), "")
    if summary_line:
        assert "; Qwen/Qwen3-ASR-0.6B" in summary_line
        assert "cumulative primary KV headroom left on logical GPU 0" in summary_line


def test_sidecar_asr_supports_2gpu_tp2_and_refuses_gt2_rtx(tmp_path: Path) -> None:
    """PR 2 enables 2-card TP2 Qwen3-ASR on shared GpuTurn across all multi-RTX families
    (including GLM Flash TP2, DeepSeek V4.1 TP2, and coexisting LFM3+ASR splitting across
    logical GPU 0 and GPU 1), while continuing to enforce CUDA_MODULE_LOADING=EAGER and
    failing closed on >2 coordinator RTX GPUs."""
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")

    # 1. 2-card GLM Flash TP2 + SIDECAR_ASR -> admitted cleanly with CUDA_MODULE_LOADING=EAGER.
    glmf_tp2 = _family_launch_result(
        tmp_path / "glmf-tp2",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nSIDECAR_ASR={asr_snap}\nSIDECAR_ASR_GPU=rtx:1\n",
        physical_gpus=(0, 1),
    )
    assert glmf_tp2.returncode == 0, glmf_tp2.stderr
    glmf_argv = _extract_serve_argv(glmf_tp2, "serve-glmf")
    assert glmf_argv[glmf_argv.index("--sidecar-asr-snapshot") + 1] == str(asr_snap)
    assert glmf_argv[glmf_argv.index("--sidecar-asr-device") + 1] == "1"
    assert glmf_argv[glmf_argv.index("--split-device") + 1] == "1"
    assert "CUDA_MODULE_LOADING=EAGER" in glmf_argv

    # 2. 2-card DeepSeek V4.1 TP2 + coexisting pinned ASR (rtx:0) + auto LFM3 -> splits across GPU 0 & GPU 1!
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    v41_tp2 = _family_launch_result(
        tmp_path / "v41-tp2",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        (
            "MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            + sparks
            + f"SIDECAR_LFM3={lfm3_snap}\nSIDECAR_LFM3_GPU=auto\n"
            + f"SIDECAR_ASR={asr_snap}\nSIDECAR_ASR_GPU=rtx:0\nSIDECAR_ASR_ALIAS=whisper-1\n"
        ),
        physical_gpus=(0, 1),
        gpu_free_mib=96 << 10,
        plan_rtx_bytes=90 * GIB,
        extra_args=("--wip", "sidecar"),
    )
    assert v41_tp2.returncode == 0, v41_tp2.stderr
    v41_argv = _extract_serve_argv(v41_tp2, "serve-native")
    assert v41_argv[v41_argv.index("--rtx-gpus") + 1] == "2"
    assert v41_argv[v41_argv.index("--sidecar-asr-device") + 1] == "0"
    assert v41_argv[v41_argv.index("--sidecar-lfm3-device") + 1] == "1"
    assert v41_argv[v41_argv.index("--sidecar-asr-alias") + 1] == "whisper-1"
    assert "CUDA_MODULE_LOADING=EAGER" in v41_argv

    # 3. 2-card TP2 ASR still fails closed if explicit CUDA_MODULE_LOADING=LAZY is set.
    tp2_lazy = _family_launch_result(
        tmp_path / "glmf-tp2-lazy",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nCUDA_MODULE_LOADING=LAZY\nSIDECAR_ASR={asr_snap}\n",
        physical_gpus=(0, 1),
    )
    assert tp2_lazy.returncode == 2, tp2_lazy.stderr
    assert "CUDA_MODULE_LOADING=LAZY cannot be combined with in-process sidecars" in tp2_lazy.stderr

    # 4. 2-GPU host with COORDINATOR_SPLIT=off selects 1 coordinator card -> ASR admitted cleanly.
    glmf_1gpu = _family_launch_result(
        tmp_path / "glmf-split-off",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_ASR={asr_snap}\n"
        ),
        physical_gpus=(0, 1),
    )
    assert glmf_1gpu.returncode == 0, glmf_1gpu.stderr
    argv = _extract_serve_argv(glmf_1gpu, "serve-glmf")
    assert argv[argv.index("--sidecar-asr-device") + 1] == "0"
    assert argv[argv.index("--sidecar-asr-max-new-tokens") + 1] == "4096"
    assert "CUDA_MODULE_LOADING=EAGER" in argv

    # 5. >2 coordinator RTX GPUs fail closed in coordinator-gpus.py sidecar-admit --kind asr.
    dep_3gpu = _write_deployment(tmp_path / "plan3.json", [
        {"kind": "rtx", "index": i, "items": [
            {"category": "weights", "bytes": 30 * GIB},
            {"category": "kv", "bytes": 60 * GIB},
        ]}
        for i in range(3)
    ])
    uuids_3 = ",".join(FAKE_GPU_UUIDS[:3])
    over_two = _selector(
        tmp_path / "asr-3gpu",
        "sidecar-admit",
        "--kind", "asr",
        "--uuids", uuids_3,
        "--deployment", str(dep_3gpu),
        "--gpu", "auto",
        "--pool-tokens", "8192",
        gpus=fake_gpus(3, free_mib=96 << 10),
    )
    assert over_two.returncode == 2, over_two.stderr
    assert "single-GPU (1xRTX) and 2-card TP2 (2xRTX)" in over_two.stderr


def test_sidecar_asr_is_allowed_on_primary_lfm3(tmp_path: Path) -> None:
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    res = _family_launch_result(
        tmp_path,
        LFM3_FIXTURE_CONFIG,
        "LiquidAI/LFM3-1.7B-NVFP4",
        f"SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nSIDECAR_ASR={asr_snap}\n",
        physical_gpus=(0,),
    )
    assert res.returncode == 0, res.stderr
    argv = _extract_serve_argv(res, "serve-lfm3")
    assert argv[argv.index("--sidecar-asr-snapshot") + 1] == str(asr_snap)
    assert argv[argv.index("--sidecar-asr-max-new-tokens") + 1] == "4096"
    assert "CUDA_MODULE_LOADING=EAGER" in argv


def test_sidecar_asr_refuses_explicit_cuda_module_loading_lazy(tmp_path: Path) -> None:
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    res = _family_launch_result(
        tmp_path,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "CUDA_MODULE_LOADING=LAZY\n"
            f"SIDECAR_ASR={asr_snap}\n"
        ),
        physical_gpus=(0,),
    )
    assert res.returncode == 2, res.stderr
    assert "CUDA_MODULE_LOADING=LAZY cannot be combined with in-process sidecars" in res.stderr


def test_sidecar_asr_v41_1gpu_forwards_flags_and_changes_fingerprint(tmp_path: Path) -> None:
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    base = "MODEL_REVISION=\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + sparks
    off_res = _family_launch_result(
        tmp_path / "v41-off",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        base,
        physical_gpus=(0,),
        extra_args=("--wip", "sidecar"),
    )
    assert off_res.returncode == 0, off_res.stderr
    off_argv = _extract_serve_argv(off_res, "serve-native")

    on_res = _family_launch_result(
        tmp_path / "v41-on",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        base + f"SIDECAR_ASR={asr_snap}\nSIDECAR_ASR_ALIAS=whisper-1\n",
        physical_gpus=(0,),
        extra_args=("--wip", "sidecar"),
    )
    assert on_res.returncode == 0, on_res.stderr
    on_argv = _extract_serve_argv(on_res, "serve-native")
    assert on_argv[on_argv.index("--sidecar-asr-snapshot") + 1] == str(asr_snap)
    assert on_argv[on_argv.index("--sidecar-asr-alias") + 1] == "whisper-1"
    assert "CUDA_MODULE_LOADING=EAGER" in on_argv
    off_fp = next(a for a in off_argv if "CUTEAFD_RELEASE_CONFIG_SHA256=" in a)
    on_fp = next(a for a in on_argv if "CUTEAFD_RELEASE_CONFIG_SHA256=" in a)
    assert off_fp != on_fp


def test_preflight_native_media_declares_qwen3_asr_symbols() -> None:
    preflight = ROOT / "scripts/launch/preflight-native-media.py"
    res = subprocess.run(
        [sys.executable, "-c", (
            "import importlib.util, pathlib\n"
            f"spec = importlib.util.spec_from_file_location('p', {str(preflight)!r})\n"
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            "assert 'qwen3-asr' in mod.REQUIRED\n"
            "syms = set(mod.REQUIRED['qwen3-asr'][3])\n"
            "assert 'cuteafd_qwen3_asr_audio_required' in syms\n"
            "assert 'cuteafd_qwen3_asr_decoder_required' in syms\n"
            "print('OK')\n"
        )],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"


def test_sidecar_asr_spark_v41_forwards_remote_peer_and_auth_args(tmp_path: Path) -> None:
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    base = (
        "MODEL_REVISION=\nEXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
        "SIDECAR_DEVICE=spark\n"
        f"SIDECAR_ASR={asr_snap}\n"
        "SIDECAR_ASR_GPU=spark:2\n"
        "SIDECAR_ASR_ALIAS=whisper-1\n"
        + sparks
    )
    res = _family_launch_result(
        tmp_path / "v41-spark-asr",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        base,
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
    )
    assert res.returncode == 0, res.stderr
    argv = _extract_serve_argv(res, "serve-native")
    # Coordinator gets remote CAFDSC03 peer/auth/plan-hash/deduction flags, NOT local --sidecar-asr-snapshot!
    assert "--sidecar-asr-snapshot" not in argv
    assert "--sidecar-asr-device" not in argv
    assert argv[argv.index("--sidecar-asr-peer") + 1] == "10.0.0.3:9203"
    assert argv[argv.index("--sidecar-asr-auth-file") + 1] == "/run/cuteafd/sidecar/auth.key"
    assert len(argv[argv.index("--sidecar-asr-plan-hash") + 1]) == 64
    assert argv[argv.index("--sidecar-asr-spark-rank") + 1] == "2"
    assert argv[argv.index("--sidecar-asr-max-new-tokens") + 1] == "4096"
    assert int(argv[argv.index("--sidecar-asr-deduction-bytes") + 1]) > 0
    assert argv[argv.index("--sidecar-asr-alias") + 1] == "whisper-1"
    # Coordinator does NOT run in-process ASR CUDA kernels -> no forced coordinator EAGER.
    assert "CUDA_MODULE_LOADING=EAGER" not in argv
    # Verify Spark rank 2 worker launch received --sidecar-args with 10.0.0.3:9203 and 4096 max_new_tokens!
    assert "--sidecar-args" in res.stderr
    assert "10.0.0.3:9203" in res.stderr
    assert "/run/cuteafd/sidecar/auth.key" in res.stderr


def _extract_worker_docker_argvs(result: subprocess.CompletedProcess[str]) -> list[list[str]]:
    out = []
    for line in result.stderr.splitlines():
        if line.startswith("docker run -d ") and " expertd-native " in line:
            out.append(shlex.split(line))
    return out


def _docker_mount_destinations(argv: list[str]) -> list[str]:
    dsts: list[str] = []
    for idx, arg in enumerate(argv[:-1]):
        if arg == "-v":
            spec = argv[idx + 1]
            parts = spec.split(":")
            if len(parts) >= 2:
                dsts.append(parts[1])
    return dsts


def test_sidecar_asr_auto_defers_cuda_module_loading_lazy_until_resolved(tmp_path: Path) -> None:
    """Finding #7: default `auto` + explicit `CUDA_MODULE_LOADING=LAZY` must allow idle Spark
    placement (coordinator has no in-process sidecar), while still failing closed when `auto`
    falls back to coordinator RTX."""
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    # 1. Idle Spark rank 1 configured (`SPARK_COUNT=2`, primary uses rank 0 only):
    #    `auto` selects idle Spark rank 1 -> coordinator stays `CUDA_MODULE_LOADING=LAZY` cleanly!
    sparks = "SPARK_COUNT=2\nSPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
    spark_ok = _family_launch_result(
        tmp_path / "auto-lazy-idle-spark",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "CUDA_MODULE_LOADING=LAZY\n"
            f"SIDECAR_ASR={asr_snap}\n"
            + sparks
        ),
        physical_gpus=(0,),
        preferred_ranks=1,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready\nsidecar-only worker ready"},
    )
    assert spark_ok.returncode == 0, spark_ok.stderr
    argv = _extract_serve_argv(spark_ok, "serve-glmf")
    assert argv[argv.index("--sidecar-asr-peer") + 1] == "10.0.0.2:9103"
    assert "CUDA_MODULE_LOADING=LAZY" in argv
    assert "CUDA_MODULE_LOADING=EAGER" not in argv

    # 2. Zero Sparks configured (`SPARK_COUNT=0`): `auto` falls back to coordinator RTX, so
    #    the `resolved` check MUST reject explicit `CUDA_MODULE_LOADING=LAZY` fail-closed.
    rtx_fail = _family_launch_result(
        tmp_path / "auto-lazy-rtx-fallback",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_BACKEND=local\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "CUDA_MODULE_LOADING=LAZY\n"
            f"SIDECAR_ASR={asr_snap}\n"
        ),
        physical_gpus=(0,),
    )
    assert rtx_fail.returncode == 2, rtx_fail.stderr
    assert "CUDA_MODULE_LOADING=LAZY cannot be combined with in-process sidecars" in rtx_fail.stderr


def test_sidecar_asr_port_preflight_probes_all_listeners_on_shared_and_media_ranks(tmp_path: Path) -> None:
    """Finding #8: ASR port preflight must probe ASR's listener IN ADDITION TO transport and/or
    media listeners on both V4.1 and generic launchers."""
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")

    # 1. V4.1 shared transport + ASR rank 2: BOTH port 9100 (transport) AND 9203 (ASR) must be probed!
    sparks_4 = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    v41_res = _family_launch_result(
        tmp_path / "v41-port-probe",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        (
            "MODEL_REVISION=\nEXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            "SIDECAR_DEVICE=spark\n"
            f"SIDECAR_ASR={asr_snap}\n"
            "SIDECAR_ASR_GPU=spark:2\n"
            + sparks_4
        ),
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
    )
    assert v41_res.returncode == 0, v41_res.stderr
    h2_ss_lines = [l for l in v41_res.stderr.splitlines() if "h2" in l and "ss -ltn" in l]
    assert any(":9100" in l for l in h2_ss_lines), h2_ss_lines
    assert any(":9203" in l for l in h2_ss_lines), h2_ss_lines

    # 2. Generic shared transport + ASR rank 0: BOTH port 9100 AND 9103 must be probed!
    sparks_1 = "SPARK_COUNT=1\nSPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\n"
    gen_res = _family_launch_result(
        tmp_path / "generic-port-probe",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "SIDECAR_DEVICE=spark\n"
            f"SIDECAR_ASR={asr_snap}\n"
            "SIDECAR_ASR_GPU=spark:0\n"
            + sparks_1
        ),
        physical_gpus=(0,),
    )
    assert gen_res.returncode == 0, gen_res.stderr
    h0_ss_lines = [l for l in gen_res.stderr.splitlines() if "h0" in l and "ss -ltn" in l]
    assert any(":9100" in l for l in h0_ss_lines), h0_ss_lines
    assert any(":9103" in l for l in h0_ss_lines), h0_ss_lines


def test_sidecar_asr_hub_backed_spark_mounts_have_zero_duplicate_destinations(tmp_path: Path) -> None:
    """Findings #16 & #17: Hub-backed `SIDECAR_ASR=on` on Spark must reuse primary Hub/namespace
    mounts with ZERO duplicate Docker `-v` mount destinations on both V4.1 and generic launchers."""
    asr_rev = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"

    def stage_hub_asr(base: Path) -> None:
        snap = base / "hf" / "hub" / "models--Qwen--Qwen3-ASR-0.6B" / "snapshots" / asr_rev
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))

    # 1. V4.1 Hub-backed Spark ASR (`execute_workers=True` executes the real remote worker script!)
    v41_dir = tmp_path / "v41-hub"
    stage_hub_asr(v41_dir)
    sparks_2 = "SPARK_COUNT=2\nSPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
    v41_res = _family_launch_result(
        v41_dir,
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        (
            "MODEL_REVISION=\nEXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            "SIDECAR_DEVICE=spark\n"
            "SIDECAR_ASR=on\n"
            "SIDECAR_ASR_GPU=spark:1\n"
            + sparks_2
        ),
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
        execute_workers=True,
    )
    assert v41_res.returncode == 0, v41_res.stderr
    v41_workers = [a for a in _extract_worker_docker_argvs(v41_res) if "--sidecar-listen" in a]
    assert len(v41_workers) == 1, v41_res.stderr
    v41_dsts = _docker_mount_destinations(v41_workers[0])
    assert len(v41_dsts) == len(set(v41_dsts)), f"duplicate V4.1 worker mount destinations: {v41_dsts}"
    assert "/run/cuteafd/sidecar/auth.key" in v41_dsts
    assert "CUDA_MODULE_LOADING=EAGER" not in v41_workers[0]
    assert v41_workers[0][v41_workers[0].index("--sidecar-asr-snapshot") + 1].endswith(asr_rev)

    # 2. Generic Hub-backed Spark ASR (`execute_workers=True`)
    gen_dir = tmp_path / "gen-hub"
    stage_hub_asr(gen_dir)
    sparks_1 = "SPARK_COUNT=1\nSPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\n"
    gen_res = _family_launch_result(
        gen_dir,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "SIDECAR_DEVICE=spark\n"
            "SIDECAR_ASR=on\n"
            "SIDECAR_ASR_GPU=spark:0\n"
            + sparks_1
        ),
        physical_gpus=(0,),
        execute_workers=True,
    )
    assert gen_res.returncode == 0, gen_res.stderr
    gen_workers = [a for a in _extract_worker_docker_argvs(gen_res) if "--sidecar-listen" in a]
    assert len(gen_workers) == 1, gen_res.stderr
    gen_dsts = _docker_mount_destinations(gen_workers[0])
    assert len(gen_dsts) == len(set(gen_dsts)), f"duplicate generic worker mount destinations: {gen_dsts}"
    assert "/run/cuteafd/sidecar/auth.key" in gen_dsts
    assert "CUDA_MODULE_LOADING=EAGER" not in gen_workers[0]
    assert gen_workers[0][gen_workers[0].index("--sidecar-asr-snapshot") + 1].endswith(asr_rev)


def test_sidecar_asr_remote_auth_persists_for_container_lifetime_and_cleans_on_failure_and_teardown(
    tmp_path: Path,
) -> None:
    """Finding #18 + R2 #8: remote HMAC auth staging must use a private per-launch 0700 dir
    (never port-keyed), run AFTER port preflight, KEEP bind-mount files alive after readiness
    for container restarts, clean them up immediately on failed startup traps, and clean them
    up in `release_stop_local_container` / `release_stop_remote_containers` on teardown."""
    import re

    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    sparks_1 = "SPARK_COUNT=1\nSPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\n"
    cfg = (
        "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
        "SIDECAR_DEVICE=spark\n"
        f"SIDECAR_ASR={asr_snap}\n"
        "SIDECAR_ASR_GPU=spark:0\n"
        + sparks_1
    )
    auth_tmp1 = tmp_path / "auth-tmp-1"
    auth_tmp2 = tmp_path / "auth-tmp-2"
    auth_tmp_fail = tmp_path / "auth-tmp-fail"
    for d in (auth_tmp1, auth_tmp2, auth_tmp_fail):
        d.mkdir()
    res1 = _family_launch_result(
        tmp_path / "auth-run-1",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        cfg,
        physical_gpus=(0,),
        extra_env={"TMPDIR": str(auth_tmp1)},
    )
    res2 = _family_launch_result(
        tmp_path / "auth-run-2",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        cfg,
        physical_gpus=(0,),
        extra_env={"TMPDIR": str(auth_tmp2)},
    )
    assert res1.returncode == 0, res1.stderr
    assert res2.returncode == 0, res2.stderr

    # Never use port-keyed shared path `/tmp/cuteafd-sidecar-auth-9103`!
    assert "/tmp/cuteafd-sidecar-auth-9103" not in res1.stderr
    pat = re.compile(r"/tmp/cuteafd-sidecar-auth-([0-9a-f]{32})")
    m1 = pat.search(res1.stderr)
    m2 = pat.search(res2.stderr)
    assert m1 is not None and m2 is not None, res1.stderr
    assert m1.group(1) != m2.group(1), "separate launches reused the same remote auth directory"

    remote_dir_1 = m1.group(0)
    lines1 = res1.stderr.splitlines()
    stage_idx = next(i for i, l in enumerate(lines1) if f"mkdir -m 0700 '{remote_dir_1}'" in l)
    preflight_indices = [i for i, l in enumerate(lines1) if "ss -ltn" in l]
    assert preflight_indices and stage_idx > max(preflight_indices), "auth staged before port preflight"
    # Successful readiness MUST NOT delete the host-side bind-mount directory immediately!
    cleanup_after_ok = [l for l in lines1[stage_idx + 1:] if f"rm -rf -- '{remote_dir_1}'" in l]
    assert not cleanup_after_ok, f"successful launch prematurely deleted auth dir: {cleanup_after_ok}"

    # Verify the local host-side auth key bind mount still exists on disk right after launch
    # (so container restarts keep `/run/cuteafd/sidecar/auth.key` readable), then clean up tmp.
    argv1 = _extract_serve_argv(res1, "serve-glmf")
    auth_bind = next(
        argv1[i + 1] for i, a in enumerate(argv1[:-1])
        if a == "-v" and argv1[i + 1].endswith(":/run/cuteafd/sidecar/auth.key:ro")
    )
    local_auth_file = Path(auth_bind.split(":", 1)[0])
    assert local_auth_file.is_file(), f"local auth bind mount disappeared after readiness: {local_auth_file}"

    # 2. Teardown (`release_stop_local_container` + `release_stop_remote_containers`) inspects
    #    `/run/cuteafd/sidecar/auth.key` and removes the per-launch auth directory when removing
    #    the container!
    fake_bin = tmp_path / "teardown-bin"
    fake_bin.mkdir()
    rm_log = tmp_path / "teardown.log"
    fake_remote_dir = f"/tmp/cuteafd-sidecar-auth-{'a' * 32}"
    (fake_bin / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f"echo \"docker $*\" >> {shlex.quote(str(rm_log))}\n"
        "if [[ \"$1\" == container && \"$2\" == inspect ]]; then exit 0; fi\n"
        "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then\n"
        "  case \"$3\" in\n"
        "    *'/run/cuteafd/sidecar/auth.key'*) printf '%s\\n' \"$FAKE_AUTH_SRC\" ;;\n"
        "    *'State.Running'*) printf 'false\\n' ;;\n"
        "    *) printf '' ;;\n"
        "  esac\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    (fake_bin / "docker").chmod(0o755)
    (fake_bin / "ssh").write_text(
        "#!/usr/bin/env bash\n"
        "# Execute remote teardown script locally against the stub docker (recording rm_rf).\n"
        "shift\n"
        "while [[ $# -gt 0 && \"$1\" != bash ]]; do shift; done\n"
        "exec \"$@\"\n"
    )
    (fake_bin / "ssh").chmod(0o755)
    teardown_env = {
        **minimal_env(),
        "PATH": f"{fake_bin}:{minimal_env()['PATH']}",
        "TMPDIR": str(local_auth_file.parent.parent),
        "FAKE_AUTH_SRC": str(local_auth_file),
    }
    stop_local = subprocess.run(
        [
            "bash", "-lc",
            f"source {shlex.quote(str(COMMON))} && release_stop_local_container test-coord",
        ],
        capture_output=True,
        text=True,
        env=teardown_env,
        timeout=30,
    )
    assert stop_local.returncode == 0, stop_local.stderr
    assert not local_auth_file.parent.exists(), "release_stop_local_container did not delete local auth dir"

    # 2a. R4 Finding #2: custom auth bind-mount paths outside the launcher temp root OR
    #     not matching `cuteafd-sidecar-auth-<32hex>/auth.key` MUST NEVER be deleted!
    custom_outside_dir = tmp_path / "user-secrets" / f"cuteafd-sidecar-auth-{'c' * 32}"
    custom_outside_dir.mkdir(parents=True, mode=0o700)
    custom_outside_file = custom_outside_dir / "auth.key"
    custom_outside_file.write_text("2" * 64)
    custom_bad_name_dir = local_auth_file.parent.parent / "cuteafd-sidecar-auth.custom"
    custom_bad_name_dir.mkdir(parents=True, mode=0o700)
    custom_bad_name_file = custom_bad_name_dir / "auth.key"
    custom_bad_name_file.write_text("3" * 64)
    for custom_file in (custom_outside_file, custom_bad_name_file):
        stop_custom = subprocess.run(
            [
                "bash", "-lc",
                f"source {shlex.quote(str(COMMON))} && release_rm_local_container_and_auth test-coord",
            ],
            capture_output=True,
            text=True,
            env={**teardown_env, "FAKE_AUTH_SRC": str(custom_file)},
            timeout=30,
        )
        assert stop_custom.returncode == 0, stop_custom.stderr
        assert custom_file.is_file(), f"custom auth bind-mount path was erroneously deleted: {custom_file}"

    # 2b. R3 Finding #8: if `docker rm -f` FAILS (even when caller invokes under `||`,
    #     which disables errexit!), `release_stop_local_container` MUST return nonzero AND
    #     preserve the bind-mount auth directory for the still-existing container!
    guarded_dir = local_auth_file.parent.parent / f"cuteafd-sidecar-auth-{'b' * 32}"
    guarded_dir.mkdir(mode=0o700)
    guarded_file = guarded_dir / "auth.key"
    guarded_file.write_text("1" * 64)
    (fake_bin / "docker").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == container && \"$2\" == inspect ]]; then exit 0; fi\n"
        "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then\n"
        "  case \"$3\" in\n"
        "    *'/run/cuteafd/sidecar/auth.key'*) printf '%s\\n' \"$FAKE_AUTH_SRC\" ;;\n"
        "    *'State.Running'*) printf 'false\\n' ;;\n"
        "    *) printf '' ;;\n"
        "  esac\n"
        "  exit 0\n"
        "fi\n"
        "if [[ \"$1\" == rm ]]; then exit 1; fi\n"
        "exit 0\n"
    )
    (fake_bin / "docker").chmod(0o755)
    stop_fail = subprocess.run(
        [
            "bash", "-lc",
            f"set -euo pipefail; source {shlex.quote(str(COMMON))}; rc=0; "
            "release_stop_local_container test-coord || rc=$?; echo \"RC=$rc\"",
        ],
        capture_output=True,
        text=True,
        env={**teardown_env, "FAKE_AUTH_SRC": str(guarded_file)},
        timeout=30,
    )
    assert "RC=1" in stop_fail.stdout, stop_fail.stdout + stop_fail.stderr
    assert guarded_file.is_file(), "failed docker rm -f deleted auth key of still-existing container!"

    # Restore working stub docker for remote teardown test below.
    (fake_bin / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f"echo \"docker $*\" >> {shlex.quote(str(rm_log))}\n"
        "if [[ \"$1\" == container && \"$2\" == inspect ]]; then exit 0; fi\n"
        "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then\n"
        "  case \"$3\" in\n"
        "    *'/run/cuteafd/sidecar/auth.key'*) printf '%s\\n' \"$FAKE_AUTH_SRC\" ;;\n"
        "    *'State.Running'*) printf 'false\\n' ;;\n"
        "    *) printf '' ;;\n"
        "  esac\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    (fake_bin / "docker").chmod(0o755)

    # 2c. R3 Finding #7: unmanaged generic `--restart` routes coordinator & Spark worker
    #     replacement through auth-aware teardown (inspecting `/run/cuteafd/sidecar/auth.key`)
    #     instead of raw `docker rm -f`!
    restart_res = _family_launch_result(
        tmp_path / "auth-run-restart",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        cfg,
        physical_gpus=(0,),
        restart=True,
        extra_env={"TMPDIR": str(auth_tmp1)},
    )
    assert restart_res.returncode == 0, restart_res.stderr
    assert any(
        "/run/cuteafd/sidecar/auth.key" in l and "cuteafd-coordinator" in l
        for l in restart_res.stderr.splitlines()
    ), f"unmanaged --restart did not inspect coordinator auth mount: {restart_res.stderr}"
    assert any(
        "/run/cuteafd/sidecar/auth.key" in l and "cuteafd-spark-expert-h0-9100" in l
        for l in restart_res.stderr.splitlines()
    ), f"unmanaged --restart did not clean remote Spark auth mount: {restart_res.stderr}"

    # 2d. R4 Finding #1: `release_rm_remote_container_and_auth` scopes strictly to the single
    #     requested container (never touches legacy containers) and refuses PeerSwarm-leased
    #     containers from an unmanaged shell!
    (fake_bin / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f"echo \"docker $*\" >> {shlex.quote(str(rm_log))}\n"
        "if [[ \"$1\" == container && \"$2\" == inspect ]]; then exit 0; fi\n"
        "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then\n"
        "  case \"$3\" in\n"
        "    *'io.peerswarm.ticket_seq'*) printf '99|0|h0\\n' ;;\n"
        "    *) printf '' ;;\n"
        "  esac\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    (fake_bin / "docker").chmod(0o755)
    rm_leased = subprocess.run(
        [
            "bash", "-lc",
            f"source {shlex.quote(str(COMMON))} && release_rm_remote_container_and_auth h0 cuteafd-spark-expert-h0-9100",
        ],
        capture_output=True,
        text=True,
        env=teardown_env,
        timeout=30,
    )
    assert rm_leased.returncode != 0, rm_leased.stdout + rm_leased.stderr
    assert "refusing to stop PeerSwarm-leased container" in rm_leased.stderr, rm_leased.stderr
    assert "phase0-tcp-expertd" not in rm_leased.stderr

    # 2e. R5 Finding #3 + R6 Finding #2 + R7 Review #4829: `release_rm_remote_container_and_auth`
    #     MUST fail closed (never running `docker rm -f`) when Docker daemon is unavailable from
    #     the initial `docker container inspect` (in BOTH unmanaged and managed modes), when
    #     lease-label `docker inspect -f` fails, OR when labels have unexpected format; and return
    #     0 ONLY when absence is positively confirmed!
    for managed_val in ("0", "1"):
        rm_marker = tmp_path / f"rm-called-initial-down-m{managed_val}"
        (fake_bin / "docker").write_text(
            "#!/usr/bin/env bash\n"
            f"if [[ \"$1\" == rm ]]; then touch {shlex.quote(str(rm_marker))}; exit 0; fi\n"
            "echo 'Cannot connect to Docker daemon' >&2\n"
            "exit 1\n"
        )
        (fake_bin / "docker").chmod(0o755)
        down_env = {**teardown_env, "RELEASE_MANAGED_LEASE": managed_val}
        rm_down = subprocess.run(
            [
                "bash", "-lc",
                f"source {shlex.quote(str(COMMON))} && release_rm_remote_container_and_auth h0 cuteafd-spark-expert-h0-9100",
            ],
            capture_output=True,
            text=True,
            env=down_env,
            timeout=30,
        )
        assert rm_down.returncode != 0, f"managed={managed_val}: {rm_down.stdout}{rm_down.stderr}"
        assert "failed to inspect container" in rm_down.stderr, f"managed={managed_val}: {rm_down.stderr}"
        assert not rm_marker.exists(), f"managed={managed_val}: docker rm ran when daemon unavailable!"

    for case_name, initial_body in [
        (
            "initial_no_such_object",
            "if [[ \"$1\" == container && \"$2\" == inspect ]]; then echo 'Error: No such object: cuteafd-spark-expert-h0-9100' >&2; exit 1; fi\n",
        ),
        (
            "initial_ps_omits",
            "if [[ \"$1\" == container && \"$2\" == inspect ]]; then echo 'generic inspect error' >&2; exit 1; fi\n"
            "if [[ \"$1\" == ps ]]; then printf 'other-container\\n'; exit 0; fi\n",
        ),
    ]:
        rm_marker = tmp_path / f"rm-called-{case_name}"
        (fake_bin / "docker").write_text(
            "#!/usr/bin/env bash\n"
            + initial_body
            + f"if [[ \"$1\" == rm ]]; then touch {shlex.quote(str(rm_marker))}; exit 0; fi\n"
            "exit 0\n"
        )
        (fake_bin / "docker").chmod(0o755)
        rm_ok = subprocess.run(
            [
                "bash", "-lc",
                f"source {shlex.quote(str(COMMON))} && release_rm_remote_container_and_auth h0 cuteafd-spark-expert-h0-9100",
            ],
            capture_output=True,
            text=True,
            env=teardown_env,
            timeout=30,
        )
        assert rm_ok.returncode == 0, f"{case_name}: {rm_ok.stdout}{rm_ok.stderr}"
        assert not rm_marker.exists(), f"{case_name}: docker rm ran on absent container!"

    for case_name, inspect_body, expected_err in [
        (
            "inspect_fail_still_listed",
            "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then echo 'transient error' >&2; exit 1; fi\n"
            "if [[ \"$1\" == ps ]]; then printf 'cuteafd-spark-expert-h0-9100\\n'; exit 0; fi\n",
            "failed to inspect PeerSwarm lease labels",
        ),
        (
            "both_checks_fail_daemon_down",
            "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then echo 'Cannot connect to Docker daemon' >&2; exit 1; fi\n"
            "if [[ \"$1\" == ps ]]; then echo 'Cannot connect to Docker daemon' >&2; exit 1; fi\n",
            "failed to inspect PeerSwarm lease labels",
        ),
        (
            "bad_format",
            "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then printf 'corrupt\\n'; exit 0; fi\n",
            "unexpected PeerSwarm lease label format",
        ),
    ]:
        rm_marker = tmp_path / f"rm-called-{case_name}"
        (fake_bin / "docker").write_text(
            "#!/usr/bin/env bash\n"
            "if [[ \"$1\" == container && \"$2\" == inspect ]]; then exit 0; fi\n"
            + inspect_body
            + f"if [[ \"$1\" == rm ]]; then touch {shlex.quote(str(rm_marker))}; exit 0; fi\n"
            "exit 0\n"
        )
        (fake_bin / "docker").chmod(0o755)
        rm_bad = subprocess.run(
            [
                "bash", "-lc",
                f"source {shlex.quote(str(COMMON))} && release_rm_remote_container_and_auth h0 cuteafd-spark-expert-h0-9100",
            ],
            capture_output=True,
            text=True,
            env=teardown_env,
            timeout=30,
        )
        assert rm_bad.returncode != 0, f"{case_name}: {rm_bad.stdout}{rm_bad.stderr}"
        assert expected_err in rm_bad.stderr, f"{case_name}: {rm_bad.stderr}"
        assert not rm_marker.exists(), f"{case_name}: docker rm ran despite lease-inspect failure!"

    # Positively confirmed absence (`No such object`) returns 0 cleanly without running `docker rm`.
    rm_absent_marker = tmp_path / "rm-called-absent"
    (fake_bin / "docker").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == container && \"$2\" == inspect ]]; then exit 0; fi\n"
        "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then echo 'Error: No such object: cuteafd-spark-expert-h0-9100' >&2; exit 1; fi\n"
        f"if [[ \"$1\" == rm ]]; then touch {shlex.quote(str(rm_absent_marker))}; exit 0; fi\n"
        "exit 0\n"
    )
    (fake_bin / "docker").chmod(0o755)
    rm_absent = subprocess.run(
        [
            "bash", "-lc",
            f"source {shlex.quote(str(COMMON))} && release_rm_remote_container_and_auth h0 cuteafd-spark-expert-h0-9100",
        ],
        capture_output=True,
        text=True,
        env=teardown_env,
        timeout=30,
    )
    assert rm_absent.returncode == 0, rm_absent.stdout + rm_absent.stderr
    assert not rm_absent_marker.exists()
    # Restore working stub docker for remote teardown test below.
    (fake_bin / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f"echo \"docker $*\" >> {shlex.quote(str(rm_log))}\n"
        "if [[ \"$1\" == container && \"$2\" == inspect ]]; then exit 0; fi\n"
        "if [[ \"$1\" == inspect && \"$2\" == -f ]]; then\n"
        "  case \"$3\" in\n"
        "    *'/run/cuteafd/sidecar/auth.key'*) printf '%s\\n' \"$FAKE_AUTH_SRC\" ;;\n"
        "    *'State.Running'*) printf 'false\\n' ;;\n"
        "    *) printf '' ;;\n"
        "  esac\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    (fake_bin / "docker").chmod(0o755)

    # Remote teardown cleans up `/tmp/cuteafd-sidecar-auth-<32hex>` when present!
    remote_dir_path = Path(fake_remote_dir)
    remote_dir_path.mkdir(mode=0o700, exist_ok=True)
    (remote_dir_path / "auth.key").write_text("0" * 64)
    try:
        teardown_remote_env = {
            **teardown_env,
            "FAKE_AUTH_SRC": str(remote_dir_path / "auth.key"),
        }
        stop_remote = subprocess.run(
            [
                "bash", "-lc",
                f"source {shlex.quote(str(COMMON))} && release_stop_remote_containers h0 test-worker legacy-worker",
            ],
            capture_output=True,
            text=True,
            env=teardown_remote_env,
            timeout=30,
        )
        assert stop_remote.returncode == 0, stop_remote.stderr
        assert not remote_dir_path.exists(), "release_stop_remote_containers did not delete remote auth dir"
    finally:
        if remote_dir_path.exists():
            import shutil
            shutil.rmtree(remote_dir_path, ignore_errors=True)

    # 3. Failed startup (worker launch fails AFTER auth staging) STILL runs
    #    `generic_startup_cleanup` and deletes BOTH local and staged remote auth dirs immediately!
    fail_dir = tmp_path / "auth-run-fail"
    asr_rev = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
    fail_hub_snap = fail_dir / "hf" / "hub" / "models--Qwen--Qwen3-ASR-0.6B" / "snapshots" / asr_rev
    fail_hub_snap.mkdir(parents=True, exist_ok=True)
    (fail_hub_snap / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))
    fail_cfg = (
        "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
        "SIDECAR_DEVICE=spark\n"
        "SIDECAR_ASR=on\n"
        "SIDECAR_ASR_GPU=spark:0\n"
        + sparks_1
    )
    fail_res = _family_launch_result(
        fail_dir,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        fail_cfg,
        physical_gpus=(0,),
        execute_workers=True,
        extra_env={
            "TMPDIR": str(auth_tmp_fail),
            "STUB_REMOTE_HF_HOME": str(tmp_path / "nonexistent-remote-hf"),
        },
    )
    assert fail_res.returncode != 0, fail_res.stderr
    m_fail = pat.search(fail_res.stderr)
    assert m_fail is not None, fail_res.stderr
    fail_lines = fail_res.stderr.splitlines()
    fail_stage_idx = next(
        i for i, l in enumerate(fail_lines) if f"mkdir -m 0700 '{m_fail.group(0)}'" in l
    )
    assert any(
        f"rm -rf -- '{m_fail.group(0)}'" in l for l in fail_lines[fail_stage_idx + 1:]
    ), (
        f"failed startup trap did not clean up remote auth dir {m_fail.group(0)}: {fail_res.stderr}"
    )
    assert not list((fail_dir / "launch-tmp").glob("cuteafd-sidecar-auth-*")), (
        f"failed startup trap left local auth dir behind: {list((fail_dir / 'launch-tmp').iterdir())}"
    )


def test_sidecar_asr_live_sampling_fails_closed_on_missing_spark_host(tmp_path: Path) -> None:
    """R2 Finding #6: live launch with configured Spark ranks missing `SPARK_<rank>_HOST` must
    fail closed instead of silently skipping live sampling and assuming 120 GiB nominal headroom."""
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")

    # 1. Full launcher path with incomplete `SPARK_1_HOST=` fails closed cleanly (never crashes
    #    with a bash array subscript error or silently assumes 120 GiB).
    cfg = (
        "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
        "SPARK_COUNT=2\n"
        "SPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\n"
        "SPARK_1_HOST=\nSPARK_1_LANE_A=10.0.0.2\n"
        f"SIDECAR_ASR={asr_snap}\n"
    )
    res = _family_launch_result(
        tmp_path / "missing-spark1-host",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        cfg,
        physical_gpus=(0,),
        preferred_ranks=1,
    )
    assert res.returncode != 0, res.stderr
    assert "bad array subscript" not in res.stderr, res.stderr
    assert "missing Spark host" in res.stderr, res.stderr

    # 2. Direct `shared_sidecar_args` guard when `spark_samples` is empty and `configured_sparks=2`
    #    with missing `SPARK_1_HOST` MUST fail closed citing `missing SPARK_1_HOST` (and never
    #    invoke `coordinator-gpus.py` without `--spark-memory-samples`).
    run_family = ROOT / "scripts/launch/run-family.sh"
    src_text = run_family.read_text()
    start = src_text.index("shared_sidecar_args() {")
    # Extract through the closing brace of `shared_sidecar_args` before the next top-level comment/fn.
    end = src_text.index("\nshared_module_loading_args() {", start)
    fn_file = tmp_path / "shared_sidecar_args.sh"
    fn_file.write_text(src_text[start:end] + "\n")
    deploy_json = json.dumps({
        "spark_ranks": 0,
        "spark_expert_world": 0,
        "memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "items": [{"category": "weights", "bytes": 30 * GIB}]},
        ]},
    })
    direct = subprocess.run(
        [
            "bash", "-c",
            f"""
            set -euo pipefail
            source {shlex.quote(str(COMMON))}
            source {shlex.quote(str(fn_file))}
            repo_root={shlex.quote(str(ROOT))}
            hf_home={shlex.quote(str(tmp_path))}
            dry_run=0
            dry_run_total_capacity=0
            RELEASE_RECLAIM_ARGS=()
            get() {{
              case "$1" in
                SIDECAR_DEVICE) echo auto ;;
                SIDECAR_ASR) echo {shlex.quote(str(asr_snap))} ;;
                SIDECAR_ASR_POOL_TOKENS) echo 8192 ;;
                SIDECAR_ASR_MAX_NEW_TOKENS) echo 4096 ;;
                SIDECAR_ASR_GPU) echo auto ;;
                SPARK_0_HOST) echo h0 ;;
                SPARK_1_HOST) echo "" ;;
                *) echo "${{2:-}}" ;;
              esac
            }}
            lfm3_enabled=0 lfm3_pinned=0
            lfm3_mount_args=()
            shared_sidecar_args glm5_flash {shlex.quote(deploy_json)} {shlex.quote(FAKE_GPU_UUIDS[0])} 2 9100 ""
            """,
        ],
        capture_output=True,
        text=True,
        env=minimal_env(),
        timeout=30,
    )
    assert direct.returncode != 0, direct.stdout + direct.stderr
    assert "missing SPARK_1_HOST" in direct.stderr, direct.stderr


def test_asr_sidecar_admit_uses_live_spark_memory_samples_for_idle_ranks(tmp_path: Path) -> None:
    """Finding #19 + R2 #7: ranks absent from primary layout must use live `--spark-memory-samples`
    headroom (falling back to RTX under `auto` when an idle Spark is low on memory), reject an
    explicit empty `[]` sample list fail-closed instead of inventing 120 GiB, and reserve the
    nominal 120 GiB estimate only when `--spark-memory-samples` is omitted or `--total-capacity`."""
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 30 * GIB},
            {"category": "kv", "bytes": 60 * GIB},
        ]},
    ])
    low_sample = json.dumps([{"bytes": 1 * GIB, "host": "h0"}])

    # 1. Live `auto` with 1 GiB free on idle Spark rank 0 -> falls back cleanly to RTX!
    fallback = _selector(
        tmp_path / "low-auto",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--sidecar-device", "auto", "--configured-sparks", "1", "--gpu", "auto",
        "--spark-memory-samples", low_sample,
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert fallback.returncode == 0, fallback.stderr
    fb_data = json.loads(fallback.stdout)
    assert fb_data["placement"] == "rtx"
    assert fb_data["logical_device"] == 0

    # 2. Live `spark-idle` with 1 GiB free -> fails closed citing the live 1024 MiB free headroom!
    strict_fail = _selector(
        tmp_path / "low-spark-idle",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--sidecar-device", "spark-idle", "--configured-sparks", "1", "--gpu", "auto",
        "--spark-memory-samples", low_sample,
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert strict_fail.returncode == 2
    assert "free 1024 MiB" in strict_fail.stderr

    # 3. Explicit empty `--spark-memory-samples '[]'` MUST fail closed (NOT invent 120 GiB)!
    empty_samples_fail = _selector(
        tmp_path / "empty-samples-fail",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--sidecar-device", "auto", "--configured-sparks", "1", "--gpu", "auto",
        "--spark-memory-samples", "[]",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert empty_samples_fail.returncode == 2, empty_samples_fail.stdout + empty_samples_fail.stderr
    assert "missing live headroom sample for Spark rank 0" in empty_samples_fail.stderr

    # 4. Omitted `--spark-memory-samples` (or `--total-capacity`) uses nominal 120 GiB -> selects Spark!
    omitted_offline = _selector(
        tmp_path / "omitted-nominal",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--sidecar-device", "auto", "--configured-sparks", "1", "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert omitted_offline.returncode == 0, omitted_offline.stderr
    assert json.loads(omitted_offline.stdout)["placement"] == "spark"

    offline = _selector(
        tmp_path / "offline-nominal",
        "sidecar-admit", "--kind", "asr",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--sidecar-device", "auto", "--configured-sparks", "1", "--gpu", "auto",
        "--spark-memory-samples", low_sample,
        "--total-capacity",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert offline.returncode == 0, offline.stderr
    assert json.loads(offline.stdout)["placement"] == "spark"
