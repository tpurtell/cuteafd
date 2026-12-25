"""Pure-CPU verification for opt-in in-process Qwen3-TTS sidecar (`SIDECAR_TTS*`).

Covers:
1. `coordinator-gpus.py sidecar-admit --kind tts`: exact PR 1 footprint
   (~2.65 GiB), RTX-only placement (refusing `spark*`), automatic rank
   selection by remaining primary KV headroom, explicit `rtx:0`/`rtx:1`
   pinning, `--reserved-bytes` co-residence accounting alongside LFM3, and
   startup refusal when primary KV headroom is tight.
2. `release-common.sh` / `family-keys.sh` key validation & `stop` mode support.
3. End-to-end `run-family.sh` launcher sandbox tests (off-by-default zero-args,
   opt-in forwarding of `--sidecar-tts-*`, coexistence with `SIDECAR_LFM3` on
   both GLM5 Flash and DeepSeek V4.1 including fingerprint change, support
   alongside primary `lfm3`, and tight-VRAM startup refusal).
"""
from __future__ import annotations

import json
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


def _make_fake_tts_snapshot(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_tts"}))
    (path / "speech_tokenizer").mkdir(parents=True, exist_ok=True)
    (path / "speech_tokenizer" / "config.json").write_text(json.dumps({"model_type": "qwen3_tts_tokenizer_12hz"}))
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


@pytest.mark.parametrize("gpu_sel", ["spark", "spark:0", "spark:3"])
def test_tts_admit_refuses_spark_placement(tmp_path: Path, gpu_sel: str) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 20 * GIB},
            {"category": "kv", "bytes": 60 * GIB},
        ]},
    ])
    res = _selector(
        tmp_path, "sidecar-admit",
        "--kind", "tts",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", gpu_sel,
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res.returncode == 2
    assert "coordinator RTX GPUs only" in res.stderr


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
    ("SIDECAR_TTS_GPU=spark:0", "coordinator RTX GPUs only"),
    ("SIDECAR_TTS_GPU=rtx:2", "auto, rtx, rtx:0 or rtx:1"),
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
    assert "insufficient VRAM headroom for in-process Qwen3-TTS sidecar" in result.stderr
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
