"""Pure-CPU verification for opt-in in-process Qwen3-ASR STT sidecar (`SIDECAR_ASR*`).

Covers:
1. `coordinator-gpus.py sidecar-admit --kind asr`: exact tied-weight + 8,192 BF16 KV
   VRAM footprint (~2.45 GiB), RTX-only placement (refusing `spark*`), automatic rank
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
    # Tied weights (1,492.36 MiB) + 896.00 MiB BF16 KV + 115 MiB workspace = ~2,504 MiB (~2.45 GiB)
    assert int(2.35 * GIB) <= data_8k["estimated_bytes"] <= int(2.60 * GIB)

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
    # Exact BF16 KV delta = 4096 * 28 * 2 * 8 * 128 * 2 = 469,762,048 B (448.00 MiB)
    assert data_8k["estimated_bytes"] - data_4k["estimated_bytes"] == 4096 * 114_688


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
            "SIDECAR_ASR_POOL_TOKENS=8192\n"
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
    assert argv[argv.index("--sidecar-asr-pool-tokens") + 1] == "8192"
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


def test_sidecar_asr_refuses_2gpu_tp2_primary_and_allows_single_gpu_split_off(tmp_path: Path) -> None:
    """PR 1 restricts in-process Qwen3-ASR to single-GPU (1xRTX) primary launches:
    2-card TP2 launches (GLM Flash and V4.1) fail closed cleanly before starting containers,
    while forcing COORDINATOR_SPLIT=off on a 2-GPU host selects 1 card and admits ASR."""
    asr_snap = _make_fake_asr_snapshot(tmp_path / "asr-snap")
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")

    # 1. 2-card GLM Flash TP2 + SIDECAR_ASR -> refused fail-closed.
    glmf_tp2 = _family_launch_result(
        tmp_path / "glmf-tp2",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nSIDECAR_ASR={asr_snap}\n",
        physical_gpus=(0, 1),
    )
    assert glmf_tp2.returncode == 2, glmf_tp2.stderr
    assert "restricted to single-GPU (1xRTX) primary launches" in glmf_tp2.stderr
    assert "#1572" in glmf_tp2.stderr

    # 2. 2-card DeepSeek V4.1 TP2 + SIDECAR_ASR -> refused fail-closed.
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    v41_tp2 = _family_launch_result(
        tmp_path / "v41-tp2",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + sparks + f"SIDECAR_ASR={asr_snap}\n",
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
    )
    assert v41_tp2.returncode == 2, v41_tp2.stderr
    assert "restricted to single-GPU (1xRTX) primary launches" in v41_tp2.stderr
    assert "#1572" in v41_tp2.stderr

    # 3. 2-GPU host with COORDINATOR_SPLIT=off selects 1 coordinator card -> ASR admitted cleanly.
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

    # 4. Pinned LFM3-only on 2-GPU host continues to work cleanly without ASR.
    lfm3_2gpu = _family_launch_result(
        tmp_path / "lfm3-2gpu-pinned",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"SIDECAR_LFM3={lfm3_snap}\n"
            "SIDECAR_LFM3_GPU=rtx:0\n"
        ),
        physical_gpus=(0, 1),
        plan_rtx_bytes=91 * GIB,
    )
    assert lfm3_2gpu.returncode == 0, lfm3_2gpu.stderr
    lfm3_argv = _extract_serve_argv(lfm3_2gpu, "serve-glmf")
    assert lfm3_argv[lfm3_argv.index("--sidecar-lfm3-device") + 1] == "0"
    assert "CUDA_MODULE_LOADING=EAGER" in lfm3_argv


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
    # Coordinator gets remote CAFDSC02 peer/auth/plan-hash/deduction flags, NOT local --sidecar-asr-snapshot!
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


def test_sidecar_asr_remote_auth_uses_private_per_launch_dir_and_cleans_up(tmp_path: Path) -> None:
    """Finding #18: remote HMAC auth staging must use a private per-launch 0700 directory
    (never port-keyed), run AFTER port preflight, and clean up remote credentials on teardown."""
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
    res1 = _family_launch_result(
        tmp_path / "auth-run-1", SPLIT_CONFIGS["glm5_flash"], "test/glmf", cfg, physical_gpus=(0,),
    )
    res2 = _family_launch_result(
        tmp_path / "auth-run-2", SPLIT_CONFIGS["glm5_flash"], "test/glmf", cfg, physical_gpus=(0,),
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
    cleanup_indices = [i for i, l in enumerate(lines1) if f"rm -rf -- '{remote_dir_1}'" in l]
    assert preflight_indices and stage_idx > max(preflight_indices), "auth staged before port preflight"
    assert cleanup_indices and max(cleanup_indices) > stage_idx, "remote auth dir was never cleaned up"


def test_asr_sidecar_admit_uses_live_spark_memory_samples_for_idle_ranks(tmp_path: Path) -> None:
    """Finding #19: ranks absent from primary layout must use live `--spark-memory-samples`
    headroom (falling back to RTX under `auto` when an idle Spark is low on memory) while
    reserving the nominal 120 GiB estimate for offline `--total-capacity` planning."""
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

    # 3. Offline `--total-capacity` ignores live samples and uses nominal 120 GiB estimate -> selects Spark!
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
