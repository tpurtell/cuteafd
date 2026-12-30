"""Pure-CPU verification for opt-in Qwen3-TTS sidecar (`SIDECAR_TTS*`, RTX & SM121 Spark).

Covers:
1. `coordinator-gpus.py sidecar-admit --kind tts`: exact single-source Rust planner
   sizing (`tts_sizing`, `2,845,968,640 B`), Spark-first placement (`auto`, `spark-idle`,
   `spark`, `spark:<0..7>`), deterministic co-hosting & multi-Spark spreading via
   `--reserved-spark-rank`, RTX fallback & pinning, `--reserved-bytes` co-residence
   accounting alongside LFM3, and startup refusal on missing/invalid sizing or tight VRAM.
2. `release-common.sh` / `family-keys.sh` key validation & `stop` mode support.
3. End-to-end `run-family.sh` launcher sandbox tests (off-by-default zero-args,
   RTX & Spark `--sidecar-tts-*` forwarding, 2-card V4.1 Spark TTS, deferred
   `CUDA_MODULE_LOADING=LAZY`, co-hosted & spread ASR+TTS with single canonical
   `plan_hash` and zero duplicate Docker mounts, and tight-VRAM startup refusal).
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from launcher_sandbox import FAKE_GPU_UUIDS, fake_gpus, fake_lfm3_sizing, fake_nvidia_smi
from test_run_family_dispatch import LFM3_FIXTURE_CONFIG, SPLIT_CONFIGS, _family_launch_result

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = ROOT / "scripts/lib/coordinator-gpus.py"
COMMON = ROOT / "scripts/lib/release-common.sh"
FAMILY_KEYS = ROOT / "scripts/lib/family-keys.sh"
GIB = 1 << 30
MIB = 1 << 20
ASR_8K = {"pool_tokens": 8192, "native_ledger_bytes": 2_604_170_240}


def _make_tts_sizing() -> dict:
    native = 2_845_968_640
    pt = ((native + 4095) // 4096) * 48
    bt = 67_508_224
    bi = 158_674_944
    blt = 201_461_760
    host = 203_751_424
    rpc = 8_454_144
    proc = 1_596_606_464

    def price(existing_worker: bool, has_blas: bool, has_lt: bool = False) -> dict:
        blas_init = 0 if has_blas else bi
        runtime = (0 if has_lt else blt) + host
        resident = 0 if existing_worker else proc
        return {
            "native_ledger_bytes": native,
            "page_table_bytes": pt,
            "blas_thread_bytes": bt,
            "blas_init_bytes": blas_init,
            "runtime_overhead_bytes": runtime,
            "rpc_buffer_bytes": rpc,
            "process_resident_bytes": resident,
            "total_bytes": native + pt + bt + blas_init + runtime + rpc + resident,
        }

    return {
        "native_ledger_bytes": native,
        "owner_bytes": {
            "weights": 2_268_872_960,
            "kv": 474_284_032,
            "workspace": 102_811_648,
            "graphs": 0,
        },
        "spark": {
            "solo_existing_worker": price(True, False),
            "shared_gemm_existing_worker": price(True, True),
            "shared_blas_existing_worker": price(True, True, True),
            "sidecar_only_new_worker": price(False, False),
        },
    }


TTS_SIZING = _make_tts_sizing()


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
        "lfm3_sizing": fake_lfm3_sizing(ranks=sum(d["kind"] == "rtx" for d in rtx_devices)),
        "spark_ranks": spark_expert_world,
        "spark_expert_world": spark_expert_world,
        "asr_sizing": ASR_8K,
        "tts_sizing": TTS_SIZING,
        "memory_layout": {"devices": rtx_devices},
    }))
    return path


def _make_fake_tts_snapshot(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_tts"}))
    (path / "speech_tokenizer").mkdir(parents=True, exist_ok=True)
    (path / "speech_tokenizer" / "config.json").write_text(json.dumps({"model_type": "qwen3_tts_tokenizer_12hz"}))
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
    # The sandbox prints raw arguments joined with spaces. Preserve embedded JSON quotes.
    return launch.split()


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


# --- coordinator-gpus.py sidecar-admit --kind tts ----------------------------


def test_tts_admit_succeeds_with_exact_pr1_estimate(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 30 * GIB},
            {"category": "kv", "bytes": 60 * GIB},
        ]},
    ])
    res = _selector(
        tmp_path,
        "sidecar-admit",
        "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["kind"] == "tts"
    assert data["logical_device"] == 0
    assert data["gpu_uuid"] == FAKE_GPU_UUIDS[0]
    # 2,268,872,960 B weights + 474,284,032 B KV + 102,811,648 B workspace = 2,845,968,640 B (2.651 GiB)
    assert data["estimated_bytes"] == sum(data["owner_bytes"].values()) == 2_845_968_640
    assert data["owner_bytes"]["graphs"] == 0
    assert data["remaining_primary_kv_bytes"] == 60 * GIB


def test_tts_admit_refuses_tight_v41_max_kv_headroom(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "v41_max.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": int(90.0 * GIB)},
            {"category": "reserve", "bytes": int(4.34 * GIB)},
            {"category": "kv", "bytes": int(1.66 * GIB)},
        ]},
        {"kind": "rtx", "index": 1, "items": [
            {"category": "weights", "bytes": int(90.5 * GIB)},
            {"category": "reserve", "bytes": int(4.39 * GIB)},
            {"category": "kv", "bytes": int(1.11 * GIB)},
        ]},
    ])
    res = _selector(
        tmp_path,
        "sidecar-admit",
        "--kind", "tts",
        "--uuids", f"{FAKE_GPU_UUIDS[0]},{FAKE_GPU_UUIDS[1]}",
        "--deployment", str(deployment),
        "--gpu", "auto",
        gpus=fake_gpus(2),
    )
    assert res.returncode == 2, f"expected refusal, got rc={res.returncode} out={res.stdout}"
    assert "insufficient VRAM headroom for in-process Qwen3-TTS sidecar" in res.stderr
    assert "logical GPU 0" in res.stderr and "logical GPU 1" in res.stderr


def test_tts_admit_picks_rank_and_respects_reserved_bytes(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "dual.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 80 * GIB},
            {"category": "kv", "bytes": 16 * GIB},
        ]},
        {"kind": "rtx", "index": 1, "items": [
            {"category": "weights", "bytes": 82 * GIB},
            {"category": "kv", "bytes": 14 * GIB},
        ]},
    ])
    uuids = f"{FAKE_GPU_UUIDS[0]},{FAKE_GPU_UUIDS[1]}"
    # Without reservation: GPU 0 has 16 GiB headroom > GPU 1's 14 GiB -> picks GPU 0.
    unreserved = _selector(
        tmp_path / "unreserved", "sidecar-admit",
        "--kind", "tts", "--uuids", uuids, "--deployment", str(deployment), "--gpu", "auto",
    )
    assert unreserved.returncode == 0, unreserved.stderr
    assert json.loads(unreserved.stdout)["logical_device"] == 0

    # Once LFM3 reserves 3 GiB on GPU 0 (leaving 13 GiB vs GPU 1's 14 GiB), TTS auto-picks GPU 1.
    reserved = _selector(
        tmp_path / "reserved", "sidecar-admit",
        "--kind", "tts", "--uuids", uuids, "--deployment", str(deployment), "--gpu", "auto",
        "--reserved-bytes", f"0:{3 * GIB}",
    )
    assert reserved.returncode == 0, reserved.stderr
    assert json.loads(reserved.stdout)["logical_device"] == 1

    # Explicit rtx:0 pinning still works when headroom remains sufficient.
    pinned = _selector(
        tmp_path / "pin0", "sidecar-admit",
        "--kind", "tts", "--uuids", uuids, "--deployment", str(deployment), "--gpu", "rtx:0",
        "--reserved-bytes", f"0:{3 * GIB}",
    )
    assert pinned.returncode == 0, pinned.stderr
    assert json.loads(pinned.stdout)["logical_device"] == 0

    # Out-of-bounds rtx:1 fails closed on 1-GPU selection.
    oob = _selector(
        tmp_path / "oob", "sidecar-admit",
        "--kind", "tts", "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(_write_deployment(tmp_path / "single.json", [
            {"kind": "rtx", "index": 0, "items": [
                {"category": "weights", "bytes": 30 * GIB},
                {"category": "kv", "bytes": 50 * GIB},
            ]},
        ])),
        "--gpu", "rtx:1",
        gpus=fake_gpus(1),
    )
    assert oob.returncode == 2
    assert "only 1 coordinator RTX GPU(s)" in oob.stderr


@pytest.mark.parametrize("sizing", [
    None,
    {"native_ledger_bytes": 0, "owner_bytes": TTS_SIZING["owner_bytes"], "spark": TTS_SIZING["spark"]},
    {"native_ledger_bytes": TTS_SIZING["native_ledger_bytes"],
     "owner_bytes": {"weights": 1, "kv": 0, "workspace": 0, "graphs": 0},
     "spark": TTS_SIZING["spark"]},
    {"native_ledger_bytes": TTS_SIZING["native_ledger_bytes"],
     "owner_bytes": TTS_SIZING["owner_bytes"],
     "spark": {}},
])
def test_tts_admit_refuses_missing_or_invalid_sizing(tmp_path: Path, sizing) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [])
    plan = json.loads(deployment.read_text())
    if sizing is None:
        del plan["tts_sizing"]
    else:
        plan["tts_sizing"] = sizing
    deployment.write_text(json.dumps(plan))
    res = _selector(
        tmp_path, "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--configured-sparks", "1",
    )
    assert res.returncode == 2
    assert "deployment" in res.stderr and "TTS" in res.stderr


def test_tts_admit_spark_placement_idle_shared_and_cohosted(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 90 * GIB},
            {"category": "kv", "bytes": 6 * GIB},
        ]},
    ])
    # 1. Explicit spark:0 with 0 configured Sparks fails closed.
    no_spark = _selector(
        tmp_path / "no-spark", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--gpu", "spark:0", gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert no_spark.returncode == 2
    assert "SIDECAR_TTS_GPU=spark:0 requested rank 0" in no_spark.stderr

    # 2. Idle Spark configured: `auto` and `spark-idle` both pick idle Spark 0 (--sidecar-only, 0 B RTX KV delta).
    for policy in ("auto", "spark-idle"):
        idle = _selector(
            tmp_path / f"idle-{policy}", "sidecar-admit", "--kind", "tts",
            "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
            "--sidecar-device", policy, "--configured-sparks", "1", "--gpu", "auto",
            gpus=fake_gpus(1, free_mib=96 << 10),
        )
        assert idle.returncode == 0, idle.stderr
        data = json.loads(idle.stdout)
        assert data["kind"] == "tts"
        assert data["placement"] == "spark"
        assert data["spark_rank"] == 0
        assert data["idle_spark"] is True
        assert data["sidecar_only"] is True
        assert data["truly_dedicated"] is True
        assert data["native_ledger_bytes"] == 2_845_968_640
        assert data["rpc_buffer_bytes"] == 8_454_144
        assert data["primary_kv_delta_bytes"] == 0
        assert data["estimated_bytes"] == TTS_SIZING["spark"]["sidecar_only_new_worker"]["total_bytes"]
        assert data["deduction_bytes"] == (
            TTS_SIZING["spark"]["sidecar_only_new_worker"]["total_bytes"]
            - TTS_SIZING["spark"]["sidecar_only_new_worker"]["process_resident_bytes"]
        )

    # 3. With 2 idle Sparks and Spark 0 already reserved by an earlier sidecar, TTS spreads to Spark 1;
    #    with only 1 idle Spark and Spark 0 reserved, TTS co-hosts on Spark 0 using shared-BLAS pricing!
    spread = _selector(
        tmp_path / "spread", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--sidecar-device", "auto", "--configured-sparks", "2", "--gpu", "auto",
        "--reserved-spark-rank", "0:4000000000:1",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert spread.returncode == 0, spread.stderr
    assert json.loads(spread.stdout)["spark_rank"] == 1

    cohost = _selector(
        tmp_path / "cohost", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
        "--sidecar-device", "auto", "--configured-sparks", "1", "--gpu", "auto",
        "--reserved-spark-rank", "0:4000000000:1",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert cohost.returncode == 0, cohost.stderr
    cohost_data = json.loads(cohost.stdout)
    assert cohost_data["spark_rank"] == 0
    assert cohost_data["sidecar_only"] is True
    assert cohost_data["truly_dedicated"] is True
    assert cohost_data["process_resident_bytes"] == 0
    assert cohost_data["estimated_bytes"] == TTS_SIZING["spark"]["shared_blas_existing_worker"]["total_bytes"]

    # 4. Shared expert Sparks only (S0 has vision encoder, S1 clean):
    #    - `spark-idle` fails closed
    #    - `spark` picks S1 deterministically even though S0 has more free memory
    #    - `spark:0` pins S0 with shared BLAS savings (cuBLAS init + cuBLASLt init = 360,136,704 B)
    shared_dep = tmp_path / "shared_plan.json"
    shared_dep.write_text(json.dumps({
        "spark_ranks": 2,
        "spark_expert_world": 2,
        "tts_sizing": TTS_SIZING,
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
        tmp_path / "shared-idle-fail", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(shared_dep),
        "--sidecar-device", "spark-idle", "--configured-sparks", "2", "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert idle_fail.returncode == 2
    assert "no idle/non-expert Spark" in idle_fail.stderr

    spark_pick = _selector(
        tmp_path / "shared-spark-pick", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(shared_dep),
        "--sidecar-device", "spark", "--configured-sparks", "2", "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert spark_pick.returncode == 0, spark_pick.stderr
    picked = json.loads(spark_pick.stdout)
    assert picked["spark_rank"] == 1
    assert picked["sidecar_only"] is False
    assert picked["truly_dedicated"] is False
    assert picked["estimated_bytes"] == TTS_SIZING["spark"]["solo_existing_worker"]["total_bytes"]

    pin0 = _selector(
        tmp_path / "shared-pin0", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(shared_dep),
        "--sidecar-device", "auto", "--configured-sparks", "2", "--gpu", "spark:0",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert pin0.returncode == 0, pin0.stderr
    pin0_data = json.loads(pin0.stdout)
    assert pin0_data["spark_rank"] == 0
    assert picked["blas_bytes"] - pin0_data["blas_bytes"] == 158_674_944
    assert pin0_data["estimated_bytes"] == TTS_SIZING["spark"]["shared_gemm_existing_worker"]["total_bytes"]
    assert pin0_data["estimated_bytes"] == picked["estimated_bytes"] - 158_674_944


def test_tts_admit_reclaims_replaced_container_pid(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 40 * GIB},
            {"category": "kv", "bytes": 40 * GIB},
        ]},
    ])
    gpus = fake_gpus(1, free_mib=42 << 10, apps=((0, 777, 50 << 10),))
    base = ("sidecar-admit", "--kind", "tts", "--uuids", FAKE_GPU_UUIDS[0],
            "--deployment", str(deployment), "--gpu", "rtx:0")
    refused = _selector(tmp_path / "busy", *base, gpus=gpus)
    assert refused.returncode == 2
    assert "insufficient VRAM headroom" in refused.stderr
    admitted = _selector(tmp_path / "reclaim", *base, "--reclaim-pid", "777", gpus=gpus)
    assert admitted.returncode == 0, admitted.stderr


# --- release-common.sh / family-keys.sh / stop mode --------------------------


def test_tts_sidecar_keys_recognized_validated_and_accepted_by_stop_mode(tmp_path: Path) -> None:
    cfg = tmp_path / "sidecar-tts.config"
    cfg.write_text(
        "MODEL_ID=LiquidAI/Test-Primary\n"
        "SIDECAR_TTS=on\n"
        "SIDECAR_TTS_GPU=auto\n"
        "SIDECAR_TTS_DEFAULT_VOICE=serena\n"
        "SIDECAR_TTS_ALIAS=qwen3-tts,tts-1,tts-1-hd\n"
    )
    script = f'''set -euo pipefail
source "{COMMON}"
source "{FAMILY_KEYS}"
for k in SIDECAR_TTS SIDECAR_TTS_REVISION SIDECAR_TTS_GPU SIDECAR_TTS_DEFAULT_VOICE SIDECAR_TTS_ALIAS; do
  release_known_key "$k"
done
release_load_config "{cfg}" stop
printf 'OK:%s:%s:%s:%s' "$SIDECAR_TTS" "$SIDECAR_TTS_GPU" "$SIDECAR_TTS_DEFAULT_VOICE" "$SIDECAR_TTS_ALIAS"
'''
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout == "OK:on:auto:serena:qwen3-tts,tts-1,tts-1-hd"

    for rt_voice in ("ballad", "cedar", "fable", "marin", "onyx"):
        vcfg = tmp_path / f"voice-{rt_voice}.config"
        vcfg.write_text(
            f"MODEL_ID=LiquidAI/Test-Primary\nSIDECAR_TTS=on\nSIDECAR_TTS_DEFAULT_VOICE={rt_voice}\n"
        )
        vres = subprocess.run(
            ["bash", "-c", f'set -euo pipefail; source "{COMMON}"; release_load_config "{vcfg}" stop'],
            capture_output=True,
            text=True,
        )
        assert vres.returncode == 0, f"{rt_voice}: {vres.stderr}"


@pytest.mark.parametrize("bad_line,expected_err", [
    ("SIDECAR_TTS_REVISION=not-a-sha", "40..64 lowercase hex"),
    ("SIDECAR_TTS_GPU=spark:8", "spark:0..7"),
    ("SIDECAR_TTS_GPU=rtx:2", "spark:0..7"),
    ("SIDECAR_TTS_DEFAULT_VOICE=unknown_voice", "SIDECAR_TTS_DEFAULT_VOICE=unknown_voice is invalid"),
    ("SIDECAR_TTS_ALIAS=tts bad", "whitespace"),
])
def test_release_load_config_rejects_invalid_tts_sidecar_keys(
    tmp_path: Path, bad_line: str, expected_err: str
) -> None:
    cfg = tmp_path / "bad.config"
    cfg.write_text(f"MODEL_ID=LiquidAI/Test-Primary\nSIDECAR_TTS=on\n{bad_line}\n")
    script = f'set -euo pipefail; source "{COMMON}"; release_load_config "{cfg}"'
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode != 0, f"expected failure for {bad_line}"
    assert expected_err in res.stderr, res.stderr


# --- run-family.sh sandbox integration ---------------------------------------


def test_default_off_emits_zero_tts_sidecar_flags(tmp_path: Path) -> None:
    result = _family_launch_result(
        tmp_path,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n",
        physical_gpus=(0,),
    )
    assert result.returncode == 0, result.stderr
    argv = _extract_serve_argv(result, "serve-glmf")
    assert not any(arg.startswith("--sidecar-tts") for arg in argv), argv
    assert "CUDA_MODULE_LOADING=EAGER" not in argv, argv


def test_opt_in_tts_sidecar_forwards_flags_and_bind_mount(tmp_path: Path) -> None:
    snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    res = _family_launch_result(
        tmp_path / "tts-only",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_TTS={snap}\n"
            "SIDECAR_TTS_DEFAULT_VOICE=eric\n"
            "SIDECAR_TTS_ALIAS=qwen3-tts,tts-1,tts-1-hd\n"
        ),
        physical_gpus=(0,),
    )
    assert res.returncode == 0, res.stderr
    argv = _extract_serve_argv(res, "serve-glmf")
    assert argv[argv.index("--sidecar-tts-snapshot") + 1] == str(snap)
    assert argv[argv.index("--sidecar-tts-model-id") + 1] == "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    assert argv[argv.index("--sidecar-tts-device") + 1] == "0"
    owners = json.loads(argv[argv.index("--sidecar-tts-owner-bytes") + 1])
    assert set(owners) == {"weights", "kv", "workspace", "graphs"}
    assert sum(owners.values()) == 2_845_968_640
    assert argv[argv.index("--sidecar-tts-default-voice") + 1] == "eric"
    assert argv[argv.index("--sidecar-tts-alias") + 1] == "qwen3-tts,tts-1,tts-1-hd"
    assert f"{snap}:{snap}:ro" in argv
    assert "CUDA_MODULE_LOADING=EAGER" in argv, argv


def test_tts_sidecar_allowed_alongside_primary_lfm3(tmp_path: Path) -> None:
    snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    res = _family_launch_result(
        tmp_path,
        LFM3_FIXTURE_CONFIG,
        "LiquidAI/LFM3-1.7B-NVFP4",
        f"SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nSIDECAR_TTS={snap}\n",
        physical_gpus=(0,),
    )
    assert res.returncode == 0, res.stderr
    argv = _extract_serve_argv(res, "serve-lfm3")
    assert argv[argv.index("--sidecar-tts-snapshot") + 1] == str(snap)
    assert argv[argv.index("--sidecar-tts-default-voice") + 1] == "vivian"
    assert "CUDA_MODULE_LOADING=EAGER" in argv, argv


def test_tts_and_lfm3_sidecars_coexist_on_glmf_and_v41_fingerprint(tmp_path: Path) -> None:
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    tts_snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")

    # 1. Coexist cleanly on GLM5 Flash
    res_glmf = _family_launch_result(
        tmp_path / "coexist-glmf",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={lfm3_snap}\n"
            f"SIDECAR_TTS={tts_snap}\n"
            "SIDECAR_TTS_ALIAS=tts-1\n"
        ),
        physical_gpus=(0,),
    )
    assert res_glmf.returncode == 0, res_glmf.stderr
    argv_glmf = _extract_serve_argv(res_glmf, "serve-glmf")
    assert argv_glmf[argv_glmf.index("--sidecar-lfm3-snapshot") + 1] == str(lfm3_snap)
    assert argv_glmf[argv_glmf.index("--sidecar-tts-snapshot") + 1] == str(tts_snap)
    assert argv_glmf[argv_glmf.index("--sidecar-tts-alias") + 1] == "tts-1"
    assert f"{lfm3_snap}:{lfm3_snap}:ro" in argv_glmf
    assert f"{tts_snap}:{tts_snap}:ro" in argv_glmf

    # 2. Coexist on DeepSeek V4.1 and confirm SIDECAR_TTS changes the fingerprint
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    base = "MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + sparks
    off_res = _family_launch_result(
        tmp_path / "v41-off",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        base,
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
    )
    assert off_res.returncode == 0, off_res.stderr
    off_argv = _extract_serve_argv(off_res, "serve-native")
    assert not any(a.startswith("--sidecar-tts") for a in off_argv)

    on_res = _family_launch_result(
        tmp_path / "v41-on",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        base + f"SIDECAR_LFM3={lfm3_snap}\nSIDECAR_TTS={tts_snap}\nSIDECAR_TTS_ALIAS=qwen3-tts,tts-1\n",
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
    )
    assert on_res.returncode == 0, on_res.stderr
    on_argv = _extract_serve_argv(on_res, "serve-native")
    assert on_argv[on_argv.index("--sidecar-lfm3-snapshot") + 1] == str(lfm3_snap)
    assert on_argv[on_argv.index("--sidecar-tts-snapshot") + 1] == str(tts_snap)
    assert on_argv[on_argv.index("--sidecar-tts-alias") + 1] == "qwen3-tts,tts-1"
    assert "CUDA_MODULE_LOADING=EAGER" in on_argv, on_argv
    off_fp = next(a for a in off_argv if "CUTEAFD_RELEASE_CONFIG_SHA256=" in a)
    on_fp = next(a for a in on_argv if "CUTEAFD_RELEASE_CONFIG_SHA256=" in a)
    assert off_fp != on_fp


def test_combined_lfm3_and_tts_refused_when_cumulative_headroom_insufficient(tmp_path: Path) -> None:
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    tts_snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    # Plan uses 90 GiB fixed on a 96 GiB card -> 6 GiB free.
    # LFM3 (~2.83 GiB) alone fits (leaving ~3.17 GiB >= 1.5 GiB floor),
    # then TTS (~2.65 GiB) with --reserved-bytes leaves ~0.52 GiB < 1.5 GiB floor -> refused!
    result = _family_launch_result(
        tmp_path,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={lfm3_snap}\n"
            f"SIDECAR_TTS={tts_snap}\n"
        ),
        physical_gpus=(0,),
        plan_rtx_bytes=90 * GIB,
    )
    assert result.returncode == 2, result.stderr
    assert "insufficient VRAM headroom for in-process" in result.stderr
    assert "docker run -d" not in result.stderr


def test_pinned_tts_admitted_before_auto_lfm3_on_two_gpus(tmp_path: Path) -> None:
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    tts_snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    # Two 96 GiB GPUs, each with 90 GiB fixed primary owners -> 6 GiB headroom per GPU.
    # Either sidecar fits alone on either GPU (~2.83 GiB LFM3 or ~2.65 GiB TTS, leaving
    # >= 1.5 GiB primary KV floor), but neither GPU can host BOTH together (~0.52 GiB left).
    # With SIDECAR_LFM3_GPU=auto and SIDECAR_TTS_GPU=rtx:0, pinned TTS MUST admit first on
    # logical GPU 0 so automatic LFM3 lands cleanly on logical GPU 1!
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    res = _family_launch_result(
        tmp_path,
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        (
            "MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            + sparks
            + f"SIDECAR_LFM3={lfm3_snap}\n"
            + "SIDECAR_LFM3_GPU=auto\n"
            + f"SIDECAR_TTS={tts_snap}\n"
            + "SIDECAR_TTS_GPU=rtx:0\n"
        ),
        physical_gpus=(0, 1),
        gpu_free_mib=96 << 10,
        plan_rtx_bytes=90 * GIB,
        extra_args=("--wip", "sidecar"),
    )
    assert res.returncode == 0, res.stderr
    argv = _extract_serve_argv(res, "serve-native")
    assert argv[argv.index("--sidecar-tts-device") + 1] == "0", argv
    assert argv[argv.index("--sidecar-lfm3-device") + 1] == "1", argv


def test_auto_sidecar_prefers_unreserved_rank_when_capped_kv_scores_tie(tmp_path: Path) -> None:
    # Two 96 GiB GPUs, each with 30 GiB fixed + 50 GiB planned KV (16 GiB unallocated slack).
    # Even after pinning one sidecar on rank 0 (~2.65 GiB), BOTH ranks retain their full
    # 50 GiB capped planned KV (tied KV score!). Automatic admission MUST prefer the
    # eligible unreserved rank (rank 1) rather than breaking the tie onto reserved rank 0.
    deployment = _write_deployment(tmp_path / "tied_kv.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 30 * GIB},
            {"category": "kv", "bytes": 50 * GIB},
        ]},
        {"kind": "rtx", "index": 1, "items": [
            {"category": "weights", "bytes": 30 * GIB},
            {"category": "kv", "bytes": 50 * GIB},
        ]},
    ])
    uuids = f"{FAKE_GPU_UUIDS[0]},{FAKE_GPU_UUIDS[1]}"
    res_lfm3 = _selector(
        tmp_path / "lfm3-auto", "sidecar-admit",
        "--kind", "lfm3", "--uuids", uuids, "--deployment", str(deployment), "--gpu", "auto",
        "--reserved-bytes", "0:2845968640",
        gpus=fake_gpus(2, free_mib=96 << 10),
    )
    assert res_lfm3.returncode == 0, res_lfm3.stderr
    data = json.loads(res_lfm3.stdout)
    assert data["logical_device"] == 1
    assert data["remaining_primary_kv_bytes"] == 50 * GIB

    # End-to-end run-family.sh check with ample slack (8 GiB fixed, 64 GiB planned KV on
    # two 96 GiB GPUs): both ranks retain their full 64 GiB planned KV after pinned TTS
    # on rtx:0, so auto LFM3 must still separate cleanly onto logical GPU 1.
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    tts_snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    res_launch = _family_launch_result(
        tmp_path / "launch-tied-kv",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        (
            "MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            + sparks
            + f"SIDECAR_LFM3={lfm3_snap}\n"
            + "SIDECAR_LFM3_GPU=auto\n"
            + f"SIDECAR_TTS={tts_snap}\n"
            + "SIDECAR_TTS_GPU=rtx:0\n"
        ),
        physical_gpus=(0, 1),
        gpu_free_mib=96 << 10,
        plan_rtx_bytes=8 * GIB,
        extra_args=("--wip", "sidecar"),
    )
    assert res_launch.returncode == 0, res_launch.stderr
    argv = _extract_serve_argv(res_launch, "serve-native")
    assert argv[argv.index("--sidecar-tts-device") + 1] == "0", argv
    assert argv[argv.index("--sidecar-lfm3-device") + 1] == "1", argv


def test_preflight_native_media_declares_qwen3_tts_symbols() -> None:
    preflight = ROOT / "scripts/launch/preflight-native-media.py"
    res = subprocess.run(
        [sys.executable, "-c", (
            "import importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('p', {str(preflight)!r})\n"
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            "assert 'qwen3-tts' in mod.REQUIRED\n"
            "syms = set(mod.REQUIRED['qwen3-tts'][3])\n"
            "assert 'cuteafd_tts_required' in syms\n"
            "assert 'cuteafd_tts_synthesize_grouped' in syms\n"
            "print('OK')\n"
        )],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"


def test_sidecar_tts_spark_v41_2gpu_forwards_remote_peer_and_auth_args(tmp_path: Path) -> None:
    tts_snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    base = (
        "MODEL_REVISION=\nEXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
        "SIDECAR_DEVICE=spark\n"
        f"SIDECAR_TTS={tts_snap}\n"
        "SIDECAR_TTS_GPU=spark:2\n"
        "SIDECAR_TTS_DEFAULT_VOICE=serena\n"
        "SIDECAR_TTS_ALIAS=tts-1\n"
        + sparks
    )
    res = _family_launch_result(
        tmp_path / "v41-spark-tts",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        base,
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
        execute_workers=True,
    )
    assert res.returncode == 0, res.stderr
    argv = _extract_serve_argv(res, "serve-native")
    assert "--sidecar-tts-snapshot" not in argv
    assert "--sidecar-tts-device" not in argv
    assert argv[argv.index("--sidecar-tts-peer") + 1] == "10.0.0.3:9203"
    assert argv[argv.index("--sidecar-tts-auth-file") + 1] == "/run/cuteafd/sidecar/auth.key"
    plan_hash = argv[argv.index("--sidecar-tts-plan-hash") + 1]
    assert len(plan_hash) == 64
    assert argv[argv.index("--sidecar-tts-spark-rank") + 1] == "2"
    assert argv[argv.index("--sidecar-tts-default-voice") + 1] == "serena"
    assert int(argv[argv.index("--sidecar-tts-native-ledger-bytes") + 1]) == 2_845_968_640
    assert int(argv[argv.index("--sidecar-tts-deduction-bytes") + 1]) > 2_845_968_640
    assert argv[argv.index("--sidecar-tts-alias") + 1] == "tts-1"
    assert "CUDA_MODULE_LOADING=EAGER" not in argv

    workers = [a for a in _extract_worker_docker_argvs(res) if "--sidecar-listen" in a]
    assert len(workers) == 1, res.stderr
    w = workers[0]
    assert w[w.index("--sidecar-listen") + 1] == "10.0.0.3:9203"
    assert w[w.index("--sidecar-plan-hash") + 1] == plan_hash
    assert w[w.index("--sidecar-tts-snapshot") + 1] == str(tts_snap)
    assert w[w.index("--sidecar-tts-default-voice") + 1] == "serena"
    assert "CUDA_MODULE_LOADING=EAGER" not in w
    dsts = _docker_mount_destinations(w)
    assert len(dsts) == len(set(dsts)), f"duplicate V4.1 worker mount destinations: {dsts}"


def test_sidecar_tts_auto_defers_cuda_module_loading_lazy_until_resolved(tmp_path: Path) -> None:
    tts_snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    sparks = "SPARK_COUNT=2\nSPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
    spark_ok = _family_launch_result(
        tmp_path / "auto-lazy-idle-spark-tts",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "CUDA_MODULE_LOADING=LAZY\n"
            f"SIDECAR_TTS={tts_snap}\n"
            + sparks
        ),
        physical_gpus=(0,),
        preferred_ranks=1,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready\nsidecar-only worker ready"},
    )
    assert spark_ok.returncode == 0, spark_ok.stderr
    argv = _extract_serve_argv(spark_ok, "serve-glmf")
    assert argv[argv.index("--sidecar-tts-peer") + 1] == "10.0.0.2:9103"
    assert "--sidecar-tts-sidecar-only" in argv
    assert "--sidecar-tts-dedicated" in argv
    assert "CUDA_MODULE_LOADING=LAZY" in argv
    assert "CUDA_MODULE_LOADING=EAGER" not in argv

    rtx_fail = _family_launch_result(
        tmp_path / "auto-lazy-rtx-fallback-tts",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_BACKEND=local\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "CUDA_MODULE_LOADING=LAZY\n"
            f"SIDECAR_TTS={tts_snap}\n"
        ),
        physical_gpus=(0,),
    )
    assert rtx_fail.returncode == 2, rtx_fail.stderr
    assert "CUDA_MODULE_LOADING=LAZY cannot be combined with in-process sidecars" in rtx_fail.stderr


def test_sidecar_tts_and_asr_cohosted_and_spread_across_sparks_with_hub_mounts(tmp_path: Path) -> None:
    asr_rev = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
    tts_rev = "85e237c12c027371202489a0ec509ded67b5e4b5"

    def stage_hub_both(base: Path) -> None:
        asr_snap = base / "hf" / "hub" / "models--Qwen--Qwen3-ASR-0.6B" / "snapshots" / asr_rev
        asr_snap.mkdir(parents=True, exist_ok=True)
        (asr_snap / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))
        tts_snap = base / "hf" / "hub" / "models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice" / "snapshots" / tts_rev
        tts_snap.mkdir(parents=True, exist_ok=True)
        (tts_snap / "config.json").write_text(json.dumps({"model_type": "qwen3_tts"}))

    # 1. Co-hosted ASR + TTS on a single idle Spark (rank 1) under generic launcher (`execute_workers=True`):
    #    - Single `expertd-native --sidecar-only` listener at 10.0.0.2:9103 hosting BOTH snapshots
    #    - Same canonical 64-hex `plan_hash` across coordinator ASR, coordinator TTS, and worker
    #    - ZERO duplicate Docker `-v` mount destinations
    cohost_dir = tmp_path / "cohost-1-idle"
    stage_hub_both(cohost_dir)
    sparks_2 = "SPARK_COUNT=2\nSPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
    cohost_res = _family_launch_result(
        cohost_dir,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "SIDECAR_ASR=on\n"
            "SIDECAR_TTS=on\n"
            + sparks_2
        ),
        physical_gpus=(0,),
        preferred_ranks=1,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready\nsidecar-only worker ready"},
        execute_workers=True,
    )
    assert cohost_res.returncode == 0, cohost_res.stderr
    c_argv = _extract_serve_argv(cohost_res, "serve-glmf")
    assert c_argv[c_argv.index("--sidecar-tts-peer") + 1] == "10.0.0.2:9103"
    assert c_argv[c_argv.index("--sidecar-asr-peer") + 1] == "10.0.0.2:9103"
    assert c_argv[c_argv.index("--sidecar-tts-revision") + 1] == tts_rev
    def audio_deductions(argv):
        return sum(int(argv[argv.index(f"--sidecar-{role}-deduction-bytes") + 1]) for role in ("tts", "asr"))

    assert audio_deductions(c_argv) == 6_574_992_560
    tts_hash = c_argv[c_argv.index("--sidecar-tts-plan-hash") + 1]
    asr_hash = c_argv[c_argv.index("--sidecar-asr-plan-hash") + 1]
    assert tts_hash == asr_hash and len(tts_hash) == 64

    cohost_workers = [a for a in _extract_worker_docker_argvs(cohost_res) if "--sidecar-listen" in a]
    assert len(cohost_workers) == 1, cohost_res.stderr
    cw = cohost_workers[0]
    assert "--sidecar-only" in cw
    assert cw[cw.index("--sidecar-plan-hash") + 1] == tts_hash
    assert cw[cw.index("--sidecar-asr-snapshot") + 1].endswith(asr_rev)
    assert cw[cw.index("--sidecar-tts-snapshot") + 1].endswith(tts_rev)
    c_dsts = _docker_mount_destinations(cw)
    assert len(c_dsts) == len(set(c_dsts)), f"duplicate co-hosted worker mounts: {c_dsts}"

    # 2. Spread ASR + TTS across TWO idle Sparks (ranks 1 and 2):
    #    - TTS (larger, admitted first) lands on idle rank 1; ASR lands on idle rank 2
    #    - Auth secret staged to BOTH h1 and h2
    #    - Both workers share the same canonical 64-hex `plan_hash`
    spread_dir = tmp_path / "spread-2-idle"
    stage_hub_both(spread_dir)
    sparks_3 = (
        "SPARK_COUNT=3\n"
        "SPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\n"
        "SPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
        "SPARK_2_HOST=h2\nSPARK_2_LANE_A=10.0.0.3\n"
    )
    spread_res = _family_launch_result(
        spread_dir,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            "SIDECAR_ASR=on\n"
            "SIDECAR_TTS=on\n"
            + sparks_3
        ),
        physical_gpus=(0,),
        preferred_ranks=1,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready\nsidecar-only worker ready"},
        execute_workers=True,
    )
    assert spread_res.returncode == 0, spread_res.stderr
    s_argv = _extract_serve_argv(spread_res, "serve-glmf")
    assert s_argv[s_argv.index("--sidecar-tts-peer") + 1] == "10.0.0.2:9103"
    assert s_argv[s_argv.index("--sidecar-asr-peer") + 1] == "10.0.0.3:9103"
    assert audio_deductions(s_argv) - audio_deductions(c_argv) == 158_674_944 + 201_461_760
    s_tts_hash = s_argv[s_argv.index("--sidecar-tts-plan-hash") + 1]
    s_asr_hash = s_argv[s_argv.index("--sidecar-asr-plan-hash") + 1]
    assert s_tts_hash == s_asr_hash and len(s_tts_hash) == 64

    spread_workers = [a for a in _extract_worker_docker_argvs(spread_res) if "--sidecar-listen" in a]
    assert len(spread_workers) == 2, spread_res.stderr
    by_listen = {w[w.index("--sidecar-listen") + 1]: w for w in spread_workers}
    assert "10.0.0.2:9103" in by_listen and "10.0.0.3:9103" in by_listen
    assert "--sidecar-tts-snapshot" in by_listen["10.0.0.2:9103"]
    assert "--sidecar-asr-snapshot" not in by_listen["10.0.0.2:9103"]
    assert "--sidecar-asr-snapshot" in by_listen["10.0.0.3:9103"]
    assert "--sidecar-tts-snapshot" not in by_listen["10.0.0.3:9103"]
    for w in spread_workers:
        assert w[w.index("--sidecar-plan-hash") + 1] == s_tts_hash
        dsts = _docker_mount_destinations(w)
        assert len(dsts) == len(set(dsts)), f"duplicate spread worker mounts: {dsts}"


def test_sidecar_tts_encoder_only_spark_decouples_sidecar_only_from_dedicated(tmp_path: Path) -> None:
    # 1. `coordinator-gpus.py sidecar-admit --kind tts`: on an encoder-only or drafter-only
    #    Spark rank (`experts=False, engram=False, encoder=...` or `drafter=True`), worker mode
    #    MUST be `sidecar_only=True` while fault isolation stays `truly_dedicated=False`.
    enc_dep = tmp_path / "encoder_only_plan.json"
    enc_dep.write_text(json.dumps({
        "spark_ranks": 2,
        "spark_expert_world": 1,
        "tts_sizing": TTS_SIZING,
        "spark_roles": [
            {"rank": 0, "experts": True, "engram": False, "encoder": None},
            {"rank": 1, "experts": False, "engram": False, "encoder": {"kind": {"kind": "spark", "rank": 1}}},
        ],
        "memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "items": [
                {"category": "weights", "bytes": 90 * GIB},
                {"category": "kv", "bytes": 6 * GIB},
            ]},
            {"kind": "spark", "index": 0, "worker_budget_bytes": 120 * GIB, "items": [{"category": "weights", "bytes": 60 * GIB}]},
            {"kind": "spark", "index": 1, "worker_budget_bytes": 120 * GIB, "items": [{"category": "weights", "bytes": 4 * GIB}]},
        ]},
    }))
    admit = _selector(
        tmp_path / "admit-enc-only", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(enc_dep),
        "--sidecar-device", "auto", "--configured-sparks", "2", "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert admit.returncode == 0, admit.stderr
    data = json.loads(admit.stdout)
    assert data["placement"] == "spark"
    assert data["spark_rank"] == 1
    assert data["sidecar_only"] is True
    assert data["truly_dedicated"] is False

    # Drafter-only Spark rank also has `sidecar_only=True, truly_dedicated=False`.
    drafter_dep = tmp_path / "drafter_only_plan.json"
    drafter_dep.write_text(json.dumps({
        "spark_ranks": 2,
        "spark_expert_world": 1,
        "tts_sizing": TTS_SIZING,
        "spark_roles": [
            {"rank": 0, "experts": True, "engram": False, "encoder": None},
            {"rank": 1, "experts": False, "engram": False, "encoder": None, "drafter": True},
        ],
        "memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "items": [
                {"category": "weights", "bytes": 90 * GIB},
                {"category": "kv", "bytes": 6 * GIB},
            ]},
            {"kind": "spark", "index": 0, "worker_budget_bytes": 120 * GIB, "items": [{"category": "weights", "bytes": 60 * GIB}]},
            {"kind": "spark", "index": 1, "worker_budget_bytes": 120 * GIB, "items": [{"category": "weights", "bytes": 4 * GIB}]},
        ]},
    }))
    drafter_admit = _selector(
        tmp_path / "admit-drafter-only", "sidecar-admit", "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(drafter_dep),
        "--sidecar-device", "auto", "--configured-sparks", "2", "--gpu", "auto",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert drafter_admit.returncode == 0, drafter_admit.stderr
    drafter_data = json.loads(drafter_admit.stdout)
    assert drafter_data["spark_rank"] == 1
    assert drafter_data["sidecar_only"] is True
    assert drafter_data["truly_dedicated"] is False

    # 2. End-to-end `run-family.sh` launch with rank 1 as encoder-only + TTS sidecar:
    #    - Worker on rank 1 receives BOTH `--sidecar-only` and `--encoder-only`
    #    - Coordinator receives `--sidecar-tts-sidecar-only` and does NOT receive `--sidecar-tts-dedicated`
    tts_snap = _make_fake_tts_snapshot(tmp_path / "tts-snap")
    sparks_2 = (
        "SPARK_COUNT=2\n"
        "SPARK_0_HOST=h0\nSPARK_0_LANE_A=10.0.0.1\n"
        "SPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
    )
    enc_plan = {
        "placement_supported": True,
        "fits": True,
        "spark_ranks": 2,
        "spark_expert_world": 1,
        "encoder": {"kind": {"kind": "spark", "rank": 1}, "replicas": []},
        "encoder_plan_hash": "a" * 64,
        "spark_roles": [
            {"rank": 0, "experts": True, "engram": False, "encoder": None},
            {"rank": 1, "experts": False, "engram": False, "encoder": {"kind": {"kind": "spark", "rank": 1}, "replicas": []}},
        ],
    }
    res = _family_launch_result(
        tmp_path / "launch-enc-only-tts",
        {**SPLIT_CONFIGS["glm5_flash"], "vision_config": {"hidden_size": 1024}},
        "test/glmf",
        (
            "EXPERT_PORT=9100\nSPECULATOR=off\nVISION=auto\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_TTS={tts_snap}\n"
            + sparks_2
        ),
        physical_gpus=(0,),
        encoder_plan=enc_plan,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready\nsidecar-only worker ready\nvision encoder ready"},
        execute_workers=True,
    )
    assert res.returncode == 0, res.stderr
    c_argv = _extract_serve_argv(res, "serve-glmf")
    assert c_argv[c_argv.index("--sidecar-tts-peer") + 1] == "10.0.0.2:9103"
    assert c_argv[c_argv.index("--sidecar-tts-spark-rank") + 1] == "1"
    assert "--sidecar-tts-sidecar-only" in c_argv
    assert "--sidecar-tts-dedicated" not in c_argv

    workers = [a for a in _extract_worker_docker_argvs(res) if "--sidecar-listen" in a]
    assert len(workers) == 1, res.stderr
    w = workers[0]
    assert "--sidecar-only" in w
    assert "--encoder-only" in w
    assert w[w.index("--sidecar-tts-snapshot") + 1] == str(tts_snap)
