"""Pure-CPU verification for opt-in in-process LFM3 sidecar (`SIDECAR_LFM3*`).

Covers:
1. `coordinator-gpus.py sidecar-admit`: VRAM footprint estimation, RTX-only
   placement (refusing `spark*`), automatic rank selection by remaining primary
   KV headroom, explicit `rtx:0`/`rtx:1` pinning, and startup refusal when
   primary KV headroom is tight (including V4.1 Max 2xRTX 1.66 + 1.11 GiB KV).
2. `release-common.sh` / `family-keys.sh` key validation & `stop` mode support.
3. End-to-end `run-family.sh` launcher sandbox tests (off-by-default zero-args,
   unthrottled opt-in forwarding, optional `--sidecar-lfm3-prefill-rows`,
   self-sidecar refusal on primary `lfm3`, and tight-VRAM startup refusal).
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from launcher_sandbox import FAKE_GPU_UUIDS, fake_gpus, fake_lfm3_sizing, fake_nvidia_smi
from test_run_family_dispatch import (
    LFM3_FIXTURE_CONFIG, LFM3_DRAFTER, _deployment_plans, _nothing_stopped,
    SPLIT_CONFIGS,
    _family_launch_result as _base_family_launch_result,
)

NON_WSL_PROC_VERSION = "Linux version 6.8.0-generic"


def _family_launch_result(
    *args, extra_env: dict[str, str] | None = None, **kwargs
) -> subprocess.CompletedProcess[str]:
    env = {"CUTEAFD_TEST_PROC_VERSION": NON_WSL_PROC_VERSION}
    if extra_env:
        env.update(extra_env)
    return _base_family_launch_result(*args, extra_env=env, **kwargs)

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
        "lfm3_sizing": fake_lfm3_sizing(ranks=sum(d["kind"] == "rtx" for d in rtx_devices)),
        "spark_ranks": spark_expert_world,
        "spark_expert_world": spark_expert_world,
        "memory_layout": {"devices": rtx_devices},
    }))
    return path


def _make_fake_lfm3_snapshot(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": "lfm3"}))
    return path


# --- coordinator-gpus.py sidecar-admit ---------------------------------------


def _load_selector():
    import importlib.util

    spec = importlib.util.spec_from_file_location("coordinator_gpus", SELECTOR)
    assert spec and spec.loader
    cg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cg
    try:
        spec.loader.exec_module(cg)
    finally:
        sys.modules.pop(spec.name, None)
    return cg


@pytest.mark.parametrize("smaller", [0, 1])
def test_lfm3_prices_each_candidate_in_logical_order(tmp_path: Path, monkeypatch, smaller: int) -> None:
    cg = _load_selector()
    gpus = [cg.Gpu(g["index"], g["uuid"], g["pci"], g["total"], g["free"])
            for g in fake_gpus(2, free_mib=96 << 10)]
    monkeypatch.setattr(cg, "inventory", lambda *args, **kwargs: gpus)
    uuids = [gpu.uuid for gpu in reversed(gpus)]
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": i, "items": [{"category": "weights", "bytes": 92 * GIB},
                                              {"category": "kv", "bytes": 4 * GIB}]}
        for i in range(2)
    ])
    plan = json.loads(deployment.read_text())
    sizes = plan["lfm3_sizing"] = fake_lfm3_sizing(dflash2=True, ranks=2)
    # The measured owner split includes attention scratch under Category::Drafter.
    attention_delta, fp8_delta = 8 * 532_480, 26_752_000 - 25_695_232
    delta = attention_delta + fp8_delta
    sizes[smaller]["sms"] = 170
    sizes[smaller]["weights_bytes"] -= attention_delta
    sizes[smaller]["workspace_bytes"] -= fp8_delta
    deployment.write_text(json.dumps(plan))
    large = 3_739_505_040 + (64 + 246) * MIB
    floor = 4 * GIB - large + 1
    monkeypatch.setattr(sys, "argv", [str(SELECTOR), "sidecar-admit", "--uuids", ",".join(uuids),
                        "--deployment", str(deployment), "--lfm3-speculator", "dflash2",
                        "--min-primary-kv-bytes", str(floor)])
    args = cg.parse_args()
    chosen = cg.sidecar_admit(args)
    assert chosen["logical_device"] == smaller and chosen["gpu_uuid"] == uuids[smaller]
    assert chosen["estimated_bytes"] == large - delta
    assert chosen["remaining_primary_kv_bytes"] == 4 * GIB - (large - delta)
    args.gpu = f"rtx:{1 - smaller}"
    with pytest.raises(cg.SelectionError, match="insufficient VRAM"):
        cg.sidecar_admit(args)
    args.min_primary_kv_bytes = 0
    assert cg.sidecar_admit(args)["estimated_bytes"] == large
    sizes.pop()
    deployment.write_text(json.dumps(plan))
    with pytest.raises(cg.SelectionError, match="sizing per coordinator"):
        cg.sidecar_admit(args)


def test_sidecar_admit_succeeds_with_generous_kv_and_tracks_pool_tokens(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 30 * GIB},
            {"category": "kv", "bytes": 60 * GIB},
        ]},
    ])
    res_128k = _selector(
        tmp_path / "128k",
        "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "auto",
        "--pool-tokens", "131072",
        "--max-concurrent", "8",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res_128k.returncode == 0, res_128k.stderr
    data_128k = json.loads(res_128k.stdout)
    assert data_128k["logical_device"] == 0
    assert data_128k["gpu_uuid"] == FAKE_GPU_UUIDS[0]
    # ~1745 MiB weights + ~792 MiB FP8 KV (128K * 6336 B) + ~122 MiB graphs + ~200 MiB active
    # => roughly 2.7..3.1 GiB in-process (sharing the single primary CUDA context).
    assert int(2.6 * GIB) <= data_128k["estimated_bytes"] <= int(3.2 * GIB)
    assert data_128k["remaining_primary_kv_bytes"] > 50 * GIB

    plan = json.loads(deployment.read_text())
    plan["lfm3_sizing"] = fake_lfm3_sizing(pool=65536)
    deployment.write_text(json.dumps(plan))
    res_64k = _selector(
        tmp_path / "64k",
        "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "rtx",
        "--pool-tokens", "65536",
        "--max-concurrent", "8",
        gpus=fake_gpus(1),
    )
    assert res_64k.returncode == 0, res_64k.stderr
    data_64k = json.loads(res_64k.stdout)
    # 65536 fewer tokens * 6336 B/token = 415,236,096 B (~396 MiB) smaller.
    delta = data_128k["estimated_bytes"] - data_64k["estimated_bytes"]
    assert delta == 65536 * 6336


def test_sidecar_admit_requires_matching_drafter_and_charges_it_once(tmp_path: Path) -> None:
    drafted_bytes = 3_739_505_040 + (64 + 246) * MIB
    # Leave the primary one byte below its 512 MiB floor only when drafting.
    kv = drafted_bytes + 512 * MIB - 1
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 96 * GIB - kv},
            {"category": "kv", "bytes": kv},
        ]},
    ])
    base = ("sidecar-admit", "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment))
    on = (*base, "--lfm3-speculator", "dflash2")
    assert _selector(tmp_path / "off", *base, gpus=fake_gpus(1, free_mib=96 << 10)).returncode == 0
    mismatch = _selector(tmp_path / "mismatch", *on)
    assert mismatch.returncode == 2 and "does not match" in mismatch.stderr
    plan = json.loads(deployment.read_text())
    plan["lfm3_sizing"] = fake_lfm3_sizing(dflash2=True)
    deployment.write_text(json.dumps(plan))
    refused = _selector(tmp_path / "tight", *on, gpus=fake_gpus(1, free_mib=96 << 10))
    assert refused.returncode == 2 and "SIDECAR_LFM3_SPECULATOR=off" in refused.stderr
    result = _selector(tmp_path / "fits", *on, "--min-primary-kv-bytes", "0", gpus=fake_gpus(1, free_mib=96 << 10))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["estimated_bytes"] == drafted_bytes
    del plan["lfm3_sizing"]
    deployment.write_text(json.dumps(plan))
    missing = _selector(tmp_path / "missing", *on)
    assert missing.returncode == 2 and "needs LFM3 sizing" in missing.stderr


def test_sidecar_admit_refuses_tight_v41_max_kv_headroom(tmp_path: Path) -> None:
    """V4.1 Max 2xRTX leaves only 1.66 + 1.11 GiB free after fixed owners/reserves:
    in-process LFM3 (~2.83 GiB) MUST fail closed at startup rather than wiping out primary KV."""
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
        "--uuids", f"{FAKE_GPU_UUIDS[0]},{FAKE_GPU_UUIDS[1]}",
        "--deployment", str(deployment),
        "--gpu", "auto",
        "--pool-tokens", "131072",
        "--max-concurrent", "8",
        gpus=fake_gpus(2),
    )
    assert res.returncode == 2, f"expected refusal, got rc={res.returncode} out={res.stdout}"
    assert "insufficient VRAM headroom for in-process LFM3 sidecar" in res.stderr
    assert "logical GPU 0" in res.stderr and "logical GPU 1" in res.stderr


def test_sidecar_admit_uses_spare_free_vram_outside_planned_kv(tmp_path: Path) -> None:
    """With 8 GiB physical free after fixed owners, 2 GiB planned KV, and ~2.83 GiB
    sidecar, subtracting sidecar from physical post-fixed free first leaves ~5.17 GiB,
    which holds all 2 GiB planned KV cleanly (no false rejection)."""
    deployment = _write_deployment(tmp_path / "spare_vram.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 88 * GIB},
            {"category": "kv", "bytes": 2 * GIB},
        ]},
    ])
    res = _selector(
        tmp_path,
        "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", "auto",
        "--pool-tokens", "131072",
        "--max-concurrent", "8",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["logical_device"] == 0
    assert data["primary_kv_headroom_bytes"] == 8 * GIB
    # 8 GiB - ~2.83 GiB = ~5.17 GiB > 2 GiB planned KV => capped at 2 GiB planned KV.
    assert data["remaining_primary_kv_bytes"] == 2 * GIB


def test_sidecar_admit_picks_rank_with_largest_headroom_and_honors_pinning(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "dual.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 75 * GIB},
            {"category": "kv", "bytes": 15 * GIB},
        ]},
        {"kind": "rtx", "index": 1, "items": [
            {"category": "weights", "bytes": 55 * GIB},
            {"category": "kv", "bytes": 35 * GIB},
        ]},
    ])
    uuids = f"{FAKE_GPU_UUIDS[0]},{FAKE_GPU_UUIDS[1]}"
    auto = _selector(
        tmp_path / "auto", "sidecar-admit",
        "--uuids", uuids, "--deployment", str(deployment),
        "--gpu", "auto", "--pool-tokens", "131072", "--max-concurrent", "8",
    )
    assert auto.returncode == 0, auto.stderr
    assert json.loads(auto.stdout)["logical_device"] == 1

    pinned = _selector(
        tmp_path / "pin0", "sidecar-admit",
        "--uuids", uuids, "--deployment", str(deployment),
        "--gpu", "rtx:0", "--pool-tokens", "131072", "--max-concurrent", "8",
    )
    assert pinned.returncode == 0, pinned.stderr
    assert json.loads(pinned.stdout)["logical_device"] == 0

    oob = _selector(
        tmp_path / "oob", "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(_write_deployment(tmp_path / "single.json", [
            {"kind": "rtx", "index": 0, "items": [{"category": "weights", "bytes": 30 * GIB}, {"category": "kv", "bytes": 50 * GIB}]},
        ])),
        "--gpu", "rtx:1", "--pool-tokens", "131072", "--max-concurrent", "8",
        gpus=fake_gpus(1),
    )
    assert oob.returncode == 2
    assert "only 1 coordinator RTX GPU(s)" in oob.stderr


@pytest.mark.parametrize("gpu_sel", ["spark", "spark:0", "spark:3"])
def test_sidecar_admit_refuses_spark_placement(tmp_path: Path, gpu_sel: str) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [{"category": "weights", "bytes": 20 * GIB}, {"category": "kv", "bytes": 60 * GIB}]},
    ])
    res = _selector(
        tmp_path, "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(deployment),
        "--gpu", gpu_sel,
        "--pool-tokens", "131072",
        "--max-concurrent", "8",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res.returncode == 2
    assert "no SM121 Spark kernels yet" in res.stderr


def test_sidecar_admit_reclaims_only_replaced_container_on_restart(tmp_path: Path) -> None:
    deployment = _write_deployment(tmp_path / "plan.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 40 * GIB},
            {"category": "kv", "bytes": 40 * GIB},
        ]},
    ])
    gpus = fake_gpus(1, free_mib=42 << 10, apps=((0, 777, 50 << 10),))
    base = ("sidecar-admit", "--uuids", FAKE_GPU_UUIDS[0], "--deployment", str(deployment),
            "--gpu", "rtx:0", "--pool-tokens", "131072", "--max-concurrent", "8")
    refused = _selector(tmp_path / "busy", *base, gpus=gpus)
    assert refused.returncode == 2
    assert "insufficient VRAM headroom" in refused.stderr
    admitted = _selector(tmp_path / "reclaim", *base, "--reclaim-pid", "777", gpus=gpus)
    assert admitted.returncode == 0, admitted.stderr


# --- release-common.sh / family-keys.sh / stop mode --------------------------


def test_sidecar_keys_recognized_validated_and_accepted_by_stop_mode(tmp_path: Path) -> None:
    cfg = tmp_path / "sidecar.config"
    cfg.write_text(
        "MODEL_ID=LiquidAI/Test-Primary\n"
        "SIDECAR_LFM3=on\n"
        "SIDECAR_LFM3_POOL_TOKENS=131072\n"
        "SIDECAR_LFM3_MAX_CONCURRENT=8\n"
        "SIDECAR_LFM3_GPU=auto\n"
        "SIDECAR_LFM3_ALIAS=lfm3,claude-haiku-*\n"
    )
    script = f'''set -euo pipefail
source "{COMMON}"
source "{FAMILY_KEYS}"
for k in SIDECAR_LFM3 SIDECAR_LFM3_SPECULATOR SIDECAR_LFM3_REVISION SIDECAR_LFM3_POOL_TOKENS SIDECAR_LFM3_MAX_CONCURRENT SIDECAR_LFM3_PREFILL_CHUNK SIDECAR_LFM3_GPU SIDECAR_LFM3_ALIAS; do
  release_known_key "$k"
done
release_load_config "{cfg}" stop
printf 'OK:%s:%s:%s:%s' "$SIDECAR_LFM3" "$SIDECAR_LFM3_POOL_TOKENS" "$SIDECAR_LFM3_GPU" "$SIDECAR_LFM3_ALIAS"
'''
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout == "OK:on:131072:auto:lfm3,claude-haiku-*"


@pytest.mark.parametrize("bad_line,expected_err", [
    ("SIDECAR_LFM3_POOL_TOKENS=100", "multiple of 64"),
    ("SIDECAR_LFM3_POOL_TOKENS=0", "multiple of 64"),
    ("SIDECAR_LFM3_POOL_TOKENS=18446744073709551680", "multiple of 64"),
    ("SIDECAR_LFM3_MAX_CONCURRENT=0", "1..64"),
    ("SIDECAR_LFM3_MAX_CONCURRENT=99", "1..64"),
    ("SIDECAR_LFM3_MAX_CONCURRENT=18446744073709551680", "1..64"),
    ("SIDECAR_LFM3_PREFILL_CHUNK=32", "64..4096"),
    ("SIDECAR_LFM3_PREFILL_CHUNK=8192", "64..4096"),
    ("SIDECAR_LFM3_PREFILL_CHUNK=18446744073709551680", "64..4096"),
    ("SIDECAR_LFM3_GPU=spark:0", "no SM121 Spark kernels yet"),
    ("SIDECAR_LFM3_GPU=rtx:2", "auto, rtx, rtx:0 or rtx:1"),
    ("SIDECAR_LFM3_REVISION=not-a-sha", "40..64 lowercase hex"),
    ("SIDECAR_LFM3_ALIAS=lfm3 bad", "whitespace"),
    ("SIDECAR_LFM3_SPECULATOR=mtp", "auto, off or dflash2"),
])
def test_release_load_config_rejects_invalid_sidecar_keys(
    tmp_path: Path, bad_line: str, expected_err: str
) -> None:
    cfg = tmp_path / "bad.config"
    cfg.write_text(f"MODEL_ID=LiquidAI/Test-Primary\nSIDECAR_LFM3=on\n{bad_line}\n")
    script = f'set -euo pipefail; source "{COMMON}"; release_load_config "{cfg}"'
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode != 0, f"expected failure for {bad_line}"
    assert expected_err in res.stderr, res.stderr


@pytest.mark.parametrize("bad_line,expected_err", [
    ("SIDECAR_LFM3_PREFILL_CHUNK=18446744073709551680", "64..4096"),
    ("SIDECAR_LFM3_MAX_CONCURRENT=18446744073709551680", "1..64"),
    ("SIDECAR_LFM3_POOL_TOKENS=18446744073709551680", "multiple of 64"),
])
def test_run_family_rejects_u64_wrapping_sidecar_values_before_containers(
    tmp_path: Path, bad_line: str, expected_err: str
) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    result = _family_launch_result(
        tmp_path,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3={snap}\n{bad_line}\n",
        physical_gpus=(0,),
    )
    assert result.returncode == 2, result.stderr
    assert expected_err in result.stderr, result.stderr
    assert "docker run -d" not in result.stderr


# --- run-family.sh sandbox integration ---------------------------------------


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


def test_default_off_emits_zero_sidecar_flags(tmp_path: Path) -> None:
    result = _family_launch_result(
        tmp_path,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n",
        physical_gpus=(0,),
    )
    assert result.returncode == 0, result.stderr
    argv = _extract_serve_argv(result, "serve-glmf")
    assert not any(arg.startswith("--sidecar-lfm3") for arg in argv), argv
    assert not any(arg.startswith("CUDA_MODULE_LOADING=") for arg in argv), argv

    # Explicit SIDECAR_LFM3=off + CUDA_MODULE_LOADING=LAZY remains allowed and unchanged.
    res_lazy = _family_launch_result(
        tmp_path / "off-lazy",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3=off\nCUDA_MODULE_LOADING=LAZY\n",
        physical_gpus=(0,),
    )
    assert res_lazy.returncode == 0, res_lazy.stderr
    argv_lazy = _extract_serve_argv(res_lazy, "serve-glmf")
    assert not any(arg.startswith("--sidecar-lfm3") for arg in argv_lazy), argv_lazy
    assert "CUDA_MODULE_LOADING=LAZY" in argv_lazy, argv_lazy


@pytest.mark.parametrize("mode", ["auto", "dflash2", "off"])
def test_static_sidecar_dflash2_is_independent_of_primary(tmp_path: Path, mode: str) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3={snap}\n"
        f"SIDECAR_LFM3_SPECULATOR={mode}\nSIDECAR_LFM3_MAX_CONCURRENT=40\n",
        physical_gpus=(0,), stage_lfm3_dflash2=mode != "off",
    )
    assert result.returncode == 0, result.stderr
    argv = _extract_serve_argv(result, "serve-glmf")
    plan = _deployment_plans(result)[-1]
    for args in (argv, plan):
        assert args[args.index("--sidecar-lfm3-max-sequences") + 1] == "40"
        assert args[args.index("--sidecar-lfm3-snapshot") + 1] == str(snap)
        assert f"{snap}:{snap}:ro" in args
        if mode == "off":
            assert "--sidecar-lfm3-draft" not in args
        else:
            assert args[args.index("--sidecar-lfm3-draft") + 1].endswith(LFM3_DRAFTER)
    assert "--draft" not in argv and "--drafter-snapshot" not in plan
    assert "--sidecar-lfm3-sms" not in argv
    if mode == "off":
        assert "--sidecar-lfm3-sms" not in plan
    else:
        assert plan[plan.index("--sidecar-lfm3-sms") + 1] == "188"


@pytest.mark.parametrize("failure", ["", "missing", "timeout", "dangling"])
def test_lfm3_preflight_checks_the_mounted_hub(tmp_path: Path, failure: str) -> None:
    source = (ROOT / "scripts/launch/run-family.sh").read_text()
    functions = source[source.index("lfm3_draft_revision="):source.index("shared_deployment_args() {")]
    namespace = tmp_path / "namespace"
    (namespace / "hf-home").mkdir(parents=True)
    hf = tmp_path / "custom"
    hf.mkdir()
    hub = tmp_path / "real-hub"
    (hf / "hub").symlink_to(hub, target_is_directory=True)
    target = _make_fake_lfm3_snapshot(hub / "models--LiquidAI--LFM3-1.7B-NVFP4/snapshots"
                                      / "cfe4b5eabe33e828256f760f72c0af600ceff0ad")
    draft = hub / LFM3_DRAFTER
    if failure != "missing":
        _make_fake_lfm3_snapshot(draft)
    if failure == "dangling":
        (draft / "model.safetensors").symlink_to("missing-weight")
    script = f"""set -euo pipefail
source "{COMMON}"
{functions}
namespace_root="{namespace}"
container_hf_home="$namespace_root/hf-home"
site_hub=0
hf_home="{hf}"
RELEASE_HUB_SNAPSHOT=primary
RELEASE_HUB_MOUNTS=(primary)
get() {{ if [[ "$1" == SIDECAR_LFM3 ]]; then echo on; else printf "%s" "${{2:-}}"; fi; }}
nest_snapshots_available() {{ [[ "$1" == "{target}" && "$2" == "{draft}" ]]; }}
timeout() {{
  if [[ "{failure}" == timeout && "$*" == *DFlash2* ]]; then return 124; fi
  command timeout "$@"
}}
shared_lfm3_args qwen4
[[ "$RELEASE_HUB_SNAPSHOT" == primary && "${{RELEASE_HUB_MOUNTS[*]}}" == primary ]]
printf '%s\n' "${{lfm3_args[@]}}" "${{lfm3_mount_args[@]}}"
"""
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True, timeout=10)
    if failure:
        assert result.returncode == 2, result.stderr
        assert {"missing": "nest hf download", "timeout": "did not answer in time",
                "dangling": "dangling links"}[failure] in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        argv = result.stdout.splitlines()
        assert argv[argv.index("--sidecar-lfm3-snapshot") + 1] == str(target)
        assert argv[argv.index("--sidecar-lfm3-draft") + 1] == str(draft)
        assert argv.count(f"{hub}:{hub}:ro") == 1


def test_missing_static_sidecar_drafter_names_download_and_opt_out(tmp_path: Path) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3={snap}\n",
        physical_gpus=(0,), stage_lfm3_dflash2=False, restart=True,
    )
    assert result.returncode == 2, result.stderr
    _nothing_stopped(result)
    assert "nest hf download LiquidAI/LFM3-1.7B-DFlash2 --revision " in result.stderr
    assert "SIDECAR_LFM3_SPECULATOR=off" in result.stderr and "docker run -d" not in result.stderr


def test_opt_in_sidecar_forwards_unthrottled_flags_and_optional_chunk(tmp_path: Path) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    # 1. Default unthrottled (no --sidecar-lfm3-prefill-rows emitted)
    res_default = _family_launch_result(
        tmp_path / "unthrottled",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={snap}\n"
            "SIDECAR_LFM3_ALIAS=lfm3,claude-haiku-*\n"
        ),
        physical_gpus=(0,),
    )
    assert res_default.returncode == 0, res_default.stderr
    argv = _extract_serve_argv(res_default, "serve-glmf")
    assert argv[argv.index("--sidecar-lfm3-snapshot") + 1] == str(snap)
    assert argv[argv.index("--sidecar-lfm3-model-id") + 1] == "LiquidAI/LFM3-1.7B-NVFP4"
    assert argv[argv.index("--sidecar-lfm3-device") + 1] == "0"
    assert argv[argv.index("--sidecar-lfm3-pool-tokens") + 1] == "131072"
    assert argv[argv.index("--sidecar-lfm3-max-sequences") + 1] == "8"
    assert argv[argv.index("--sidecar-lfm3-alias") + 1] == "lfm3,claude-haiku-*"
    assert argv[argv.index("--sidecar-lfm3-draft") + 1].endswith(LFM3_DRAFTER)
    assert "--sidecar-lfm3-prefill-rows" not in argv
    assert f"{snap}:{snap}:ro" in argv
    assert "CUDA_MODULE_LOADING=EAGER" in argv, argv

    # 2. Explicit SIDECAR_LFM3_PREFILL_CHUNK forwards --sidecar-lfm3-prefill-rows
    res_chunk = _family_launch_result(
        tmp_path / "chunked",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={snap}\n"
            "SIDECAR_LFM3_POOL_TOKENS=65536\n"
            "SIDECAR_LFM3_PREFILL_CHUNK=512\n"
        ),
        physical_gpus=(0,),
    )
    assert res_chunk.returncode == 0, res_chunk.stderr
    argv_chunk = _extract_serve_argv(res_chunk, "serve-glmf")
    assert argv_chunk[argv_chunk.index("--sidecar-lfm3-pool-tokens") + 1] == "65536"
    assert argv_chunk[argv_chunk.index("--sidecar-lfm3-prefill-rows") + 1] == "512"


def test_opt_in_sidecar_refuses_self_sidecar_on_primary_lfm3(tmp_path: Path) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    result = _family_launch_result(
        tmp_path,
        LFM3_FIXTURE_CONFIG,
        "LiquidAI/LFM3-1.7B-NVFP4",
        f"SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nSIDECAR_LFM3={snap}\n",
        physical_gpus=(0,),
    )
    assert result.returncode == 2, result.stderr
    assert "unsupported when the primary family is already lfm3" in result.stderr
    assert "docker run -d" not in result.stderr


def test_opt_in_sidecar_v41_forwards_flags_and_changes_fingerprint(tmp_path: Path) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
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
    assert not any(a.startswith("--sidecar-lfm3") for a in off_argv)
    assert not any(a.startswith("CUDA_MODULE_LOADING=") for a in off_argv)

    on_res = _family_launch_result(
        tmp_path / "v41-on",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        base + f"SIDECAR_LFM3={snap}\nSIDECAR_LFM3_ALIAS=lfm3,claude-haiku-*\n",
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
    )
    assert on_res.returncode == 0, on_res.stderr
    on_argv = _extract_serve_argv(on_res, "serve-native")
    assert on_argv[on_argv.index("--sidecar-lfm3-snapshot") + 1] == str(snap)
    assert on_argv[on_argv.index("--sidecar-lfm3-model-id") + 1] == "LiquidAI/LFM3-1.7B-NVFP4"
    assert on_argv[on_argv.index("--sidecar-lfm3-pool-tokens") + 1] == "131072"
    assert on_argv[on_argv.index("--sidecar-lfm3-alias") + 1] == "lfm3,claude-haiku-*"
    assert "--sidecar-lfm3-prefill-rows" not in on_argv
    assert on_argv[on_argv.index("--sidecar-lfm3-draft") + 1].endswith(LFM3_DRAFTER)
    assert "CUDA_MODULE_LOADING=EAGER" in on_argv, on_argv
    # Spark workers must never inherit coordinator CUDA_MODULE_LOADING=EAGER.
    # The env var must appear only once in the entire launch transcript (on the
    # coordinator `docker run -d` line), never in any Spark worker SSH command.
    assert on_res.stderr.count("CUDA_MODULE_LOADING=") == 1, on_res.stderr
    assert any("bash -s --" in line for line in on_res.stderr.splitlines()), on_res.stderr
    # Changing SIDECAR_LFM3 must change the V4.1 container fingerprint label.
    off_fp = next(a for a in off_argv if "CUTEAFD_RELEASE_CONFIG_SHA256=" in a)
    on_fp = next(a for a in on_argv if "CUTEAFD_RELEASE_CONFIG_SHA256=" in a)
    assert off_fp != on_fp


def test_opt_in_sidecar_auto_eager_and_refuses_explicit_lazy_across_families(tmp_path: Path) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    # 1. Explicit CUDA_MODULE_LOADING=LAZY + active sidecar fails closed on GLM Flash.
    glmf_lazy = _family_launch_result(
        tmp_path / "glmf-lazy",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={snap}\nCUDA_MODULE_LOADING=LAZY\n"
        ),
        physical_gpus=(0,),
    )
    assert glmf_lazy.returncode == 2, glmf_lazy.stderr
    assert "CUDA_MODULE_LOADING=LAZY cannot be combined with SIDECAR_LFM3" in glmf_lazy.stderr
    assert "CUDA_MODULE_LOADING=EAGER" in glmf_lazy.stderr
    assert "docker run -d" not in glmf_lazy.stderr

    # 2. Explicit CUDA_MODULE_LOADING=EAGER + active sidecar succeeds cleanly on GLM Flash.
    glmf_eager = _family_launch_result(
        tmp_path / "glmf-eager",
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        (
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={snap}\nCUDA_MODULE_LOADING=EAGER\n"
        ),
        physical_gpus=(0,),
    )
    assert glmf_eager.returncode == 0, glmf_eager.stderr
    glmf_eager_argv = _extract_serve_argv(glmf_eager, "serve-glmf")
    assert glmf_eager_argv.count("CUDA_MODULE_LOADING=EAGER") == 1, glmf_eager_argv

    # 3. Explicit CUDA_MODULE_LOADING=LAZY + active sidecar fails closed on V4.1.
    sparks = "SPARK_COUNT=4\n" + "".join(
        f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4)
    )
    v41_lazy = _family_launch_result(
        tmp_path / "v41-lazy",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        f"MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nAUDIO=off\n{sparks}SIDECAR_LFM3={snap}\nCUDA_MODULE_LOADING=LAZY\n",
        physical_gpus=(0, 1),
        extra_args=("--wip", "sidecar"),
    )
    assert v41_lazy.returncode == 2, v41_lazy.stderr
    assert "CUDA_MODULE_LOADING=LAZY cannot be combined with SIDECAR_LFM3" in v41_lazy.stderr
    assert "CUDA_MODULE_LOADING=EAGER" in v41_lazy.stderr
    assert "docker run -d" not in v41_lazy.stderr

    # 4. Families without the CUDA_MODULE_LOADING config key still auto-enable EAGER
    #    on the coordinator when SIDECAR_LFM3 is active, and stay unset when off.
    qwen_off = _family_launch_result(
        tmp_path / "qwen-off",
        SPLIT_CONFIGS["qwen4"],
        "test/qwen4",
        "SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n",
        physical_gpus=(0,),
    )
    assert qwen_off.returncode == 0, qwen_off.stderr
    qwen_off_argv = _extract_serve_argv(qwen_off, "serve-qwen4")
    assert not any(a.startswith("CUDA_MODULE_LOADING=") for a in qwen_off_argv), qwen_off_argv

    qwen_on = _family_launch_result(
        tmp_path / "qwen-on",
        SPLIT_CONFIGS["qwen4"],
        "test/qwen4",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3={snap}\n",
        physical_gpus=(0,),
    )
    assert qwen_on.returncode == 0, qwen_on.stderr
    qwen_on_argv = _extract_serve_argv(qwen_on, "serve-qwen4")
    assert "CUDA_MODULE_LOADING=EAGER" in qwen_on_argv, qwen_on_argv


def test_opt_in_sidecar_refuses_when_primary_vram_headroom_is_insufficient(tmp_path: Path) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    # Plan uses 92 GiB fixed on a 96 GiB card => only ~4 GiB free -> 4 GiB - 2.83 GiB < 1.5 GiB floor.
    result = _family_launch_result(
        tmp_path,
        SPLIT_CONFIGS["glm5_flash"],
        "test/glmf",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3={snap}\n",
        physical_gpus=(0,),
        plan_rtx_bytes=92 * GIB,
    )
    assert result.returncode == 2, result.stderr
    assert "insufficient VRAM headroom for in-process LFM3 sidecar" in result.stderr
    assert "docker run -d" not in result.stderr


# --- ELASTIC_VMM* (#1290 Track 5 PR 5b) --------------------------------------


def test_elastic_vmm_keys_recognized_validated_and_accepted_by_stop_mode(tmp_path: Path) -> None:
    cfg = tmp_path / "elastic.config"
    cfg.write_text(
        "MODEL_ID=Qwen/Qwen4-35B-A3B-FP8\n"
        "SIDECAR_LFM3=on\n"
        "ELASTIC_VMM=on\n"
        "ELASTIC_VMM_SLAB_MIB=32\n"
        "SIDECAR_PREFIX_FLOOR=0.30\n"
        "SIDECAR_STAGE_TIMEOUT_MS=2500\n"
        "ELASTIC_VMM_MIN_DWELL_MS=6000\n"
        "ELASTIC_VMM_IDLE_EVICT_MS=45000\n"
    )
    script = f'''set -euo pipefail
source "{COMMON}"
source "{FAMILY_KEYS}"
for k in ELASTIC_VMM ELASTIC_VMM_SLAB_MIB SIDECAR_PREFIX_FLOOR SIDECAR_STAGE_TIMEOUT_MS ELASTIC_VMM_MIN_DWELL_MS ELASTIC_VMM_IDLE_EVICT_MS; do
  release_known_key "$k"
done
release_load_config "{cfg}" stop
printf 'OK:%s:%s:%s:%s:%s:%s' "$ELASTIC_VMM" "$ELASTIC_VMM_SLAB_MIB" "$SIDECAR_PREFIX_FLOOR" "$SIDECAR_STAGE_TIMEOUT_MS" "$ELASTIC_VMM_MIN_DWELL_MS" "$ELASTIC_VMM_IDLE_EVICT_MS"
'''
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout == "OK:on:32:0.30:2500:6000:45000"


@pytest.mark.parametrize("bad_line,expected_err", [
    ("ELASTIC_VMM=maybe", "ELASTIC_VMM must be off or on"),
    ("ELASTIC_VMM_SLAB_MIB=2", "multiple of 16 MiB"),
    ("ELASTIC_VMM_SLAB_MIB=8", "multiple of 16 MiB"),
    ("ELASTIC_VMM_SLAB_MIB=24", "multiple of 16 MiB"),
    ("ELASTIC_VMM_SLAB_MIB=18446744073709551632", "multiple of 16 MiB"),
    ("SIDECAR_PREFIX_FLOOR=0.04", "0.05..0.80"),
    ("SIDECAR_PREFIX_FLOOR=0.81", "0.05..0.80"),
    ("SIDECAR_PREFIX_FLOOR=1.0", "0.05..0.80"),
    ("SIDECAR_PREFIX_FLOOR=nan", "0.05..0.80"),
    ("SIDECAR_STAGE_TIMEOUT_MS=10", "50..30000"),
    ("SIDECAR_STAGE_TIMEOUT_MS=60000", "50..30000"),
    ("SIDECAR_STAGE_TIMEOUT_MS=18446744073709551680", "50..30000"),
    ("ELASTIC_VMM_MIN_DWELL_MS=100", "500..300000"),
    ("ELASTIC_VMM_MIN_DWELL_MS=999999", "500..300000"),
    ("ELASTIC_VMM_IDLE_EVICT_MS=500", "0 (hold) or >= 1000"),
])
def test_release_load_config_rejects_invalid_elastic_vmm_keys(
    tmp_path: Path, bad_line: str, expected_err: str
) -> None:
    cfg = tmp_path / "bad_elastic.config"
    cfg.write_text(f"MODEL_ID=Qwen/Qwen4-35B-A3B-FP8\n{bad_line}\n")
    script = f'set -euo pipefail; source "{COMMON}"; release_load_config "{cfg}"'
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode != 0, f"expected failure for {bad_line}"
    assert expected_err in res.stderr, res.stderr


def test_sidecar_admit_elastic_vmm_admits_rtx_pro_6000_and_refuses_5090_tp2_and_tight_kv(
    tmp_path: Path,
) -> None:
    plan_ok = _write_deployment(tmp_path / "ok.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 24 * GIB},
            {"category": "kv", "bytes": 60 * GIB},
        ]},
    ])
    res_ok = _selector(
        tmp_path / "ok",
        "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(plan_ok),
        "--gpu", "auto",
        "--pool-tokens", "131072",
        "--max-concurrent", "8",
        "--elastic-vmm",
        "--elastic-vmm-slab-mib", "16",
        "--sidecar-prefix-floor", "0.25",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res_ok.returncode == 0, res_ok.stderr
    data = json.loads(res_ok.stdout)
    assert data["elastic_vmm"] is True
    assert data["logical_device"] == 0
    # Static reserve is ONLY graph reserve (122 MiB) + 16 MiB dummy slab (~138 MiB),
    # while the full ~2.7 GiB sidecar slot is lent elastically from primary KV!
    assert data["static_reserve_bytes"] == (122 + 16) * MIB
    assert data["elastic_slot_bytes"] % (16 * MIB) == 0
    assert data["lendable_kv_bytes"] >= data["elastic_slot_bytes"]

    # Refuse NVIDIA RTX 5090 explicitly.
    gpus_5090 = fake_gpus(1, total_mib=32 << 10, free_mib=31 << 10)
    gpus_5090[0]["name"] = "NVIDIA GeForce RTX 5090"
    res_5090 = _selector(
        tmp_path / "rtx5090",
        "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(plan_ok),
        "--elastic-vmm",
        gpus=gpus_5090,
    )
    assert res_5090.returncode == 2
    assert "RTX 5090" in res_5090.stderr

    # Refuse 2-GPU TP2 (`PageOwners::Parity`).
    plan_tp2 = _write_deployment(tmp_path / "tp2.json", [
        {"kind": "rtx", "index": 0, "items": [{"category": "weights", "bytes": 24 * GIB}, {"category": "kv", "bytes": 40 * GIB}]},
        {"kind": "rtx", "index": 1, "items": [{"category": "weights", "bytes": 24 * GIB}, {"category": "kv", "bytes": 40 * GIB}]},
    ])
    res_tp2 = _selector(
        tmp_path / "tp2",
        "sidecar-admit",
        "--uuids", f"{FAKE_GPU_UUIDS[0]},{FAKE_GPU_UUIDS[1]}",
        "--deployment", str(plan_tp2),
        "--elastic-vmm",
        gpus=fake_gpus(2, free_mib=96 << 10),
    )
    assert res_tp2.returncode == 2
    assert "single RTX PRO 6000" in res_tp2.stderr

    # Refuse insufficient lendable primary KV above prefix_floor.
    plan_tight = _write_deployment(tmp_path / "tight.json", [
        {"kind": "rtx", "index": 0, "items": [
            {"category": "weights", "bytes": 92 * GIB},
            {"category": "kv", "bytes": 2 * GIB},
        ]},
    ])
    res_tight = _selector(
        tmp_path / "tight",
        "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(plan_tight),
        "--elastic-vmm",
        "--sidecar-prefix-floor", "0.25",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res_tight.returncode == 2
    assert "insufficient lendable primary KV" in res_tight.stderr

    # Refuse < 16 MiB slab size.
    res_small = _selector(
        tmp_path / "small",
        "sidecar-admit",
        "--uuids", FAKE_GPU_UUIDS[0],
        "--deployment", str(plan_ok),
        "--elastic-vmm",
        "--elastic-vmm-slab-mib", "2",
        gpus=fake_gpus(1, free_mib=96 << 10),
    )
    assert res_small.returncode == 2
    assert "multiple of 16 MiB" in res_small.stderr


def test_run_family_elastic_vmm_default_off_zero_flags_and_qwen4_on_forwarding(
    tmp_path: Path,
) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    qwen4_base = "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"

    # 1. Default ELASTIC_VMM=off emits ZERO --elastic-vmm* flags on qwen4
    #    (while SIDECAR_LFM3 still auto-enables a single CUDA_MODULE_LOADING=EAGER).
    res_off = _family_launch_result(
        tmp_path / "qwen4-off",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        qwen4_base + f"SIDECAR_LFM3={snap}\n",
        physical_gpus=(0,),
    )
    assert res_off.returncode == 0, res_off.stderr
    argv_off = _extract_serve_argv(res_off, "serve-qwen4")
    assert argv_off is not None
    assert not any(arg.startswith("--elastic-vmm") for arg in argv_off), argv_off
    assert "--sidecar-prefix-floor" not in argv_off
    assert argv_off.count("CUDA_MODULE_LOADING=EAGER") == 1, argv_off

    # 2. ELASTIC_VMM=on on qwen4 forwards all 6 flags cleanly and enables
    #    CUDA_MODULE_LOADING=EAGER exactly once (never duplicated).
    res_on = _family_launch_result(
        tmp_path / "qwen4-on",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        qwen4_base
        + f"SIDECAR_LFM3={snap}\n"
        + "ELASTIC_VMM=on\n"
        + "ELASTIC_VMM_SLAB_MIB=32\n"
        + "SIDECAR_PREFIX_FLOOR=0.30\n"
        + "SIDECAR_STAGE_TIMEOUT_MS=2500\n"
        + "ELASTIC_VMM_MIN_DWELL_MS=6000\n"
        + "ELASTIC_VMM_IDLE_EVICT_MS=45000\n",
        physical_gpus=(0,),
    )
    assert res_on.returncode == 0, res_on.stderr
    argv_on = _extract_serve_argv(res_on, "serve-qwen4")
    assert argv_on.count("CUDA_MODULE_LOADING=EAGER") == 1, argv_on
    assert argv_on[argv_on.index("--elastic-vmm") + 1] == "on"
    assert "--sidecar-lfm3-draft" not in argv_on and "ELASTIC_VMM has no drafter storage" in res_on.stderr
    explicit = _family_launch_result(
        tmp_path / "elastic-dflash2", SPLIT_CONFIGS["qwen4"], "Qwen/Qwen4-Test",
        qwen4_base + f"SIDECAR_LFM3={snap}\nELASTIC_VMM=on\nSIDECAR_LFM3_SPECULATOR=dflash2\n",
        physical_gpus=(0,), stage_lfm3_dflash2=False,
    )
    assert explicit.returncode == 2 and "dflash2 requires ELASTIC_VMM=off" in explicit.stderr
    assert argv_on[argv_on.index("--elastic-vmm-slab-mib") + 1] == "32"
    assert argv_on[argv_on.index("--sidecar-prefix-floor") + 1] == "0.30"
    assert argv_on[argv_on.index("--sidecar-stage-timeout-ms") + 1] == "2500"
    assert argv_on[argv_on.index("--elastic-vmm-min-dwell-ms") + 1] == "6000"
    assert argv_on[argv_on.index("--elastic-vmm-idle-evict-ms") + 1] == "45000"

    # 3. ELASTIC_VMM=on alone (no sidecar) still sets CUDA_MODULE_LOADING=EAGER once.
    res_elastic_only = _family_launch_result(
        tmp_path / "qwen4-elastic-only",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        qwen4_base + "ELASTIC_VMM=on\n",
        physical_gpus=(0,),
    )
    assert res_elastic_only.returncode == 0, res_elastic_only.stderr
    argv_only = _extract_serve_argv(res_elastic_only, "serve-qwen4")
    assert argv_only.count("CUDA_MODULE_LOADING=EAGER") == 1, argv_only
    assert argv_only[argv_only.index("--elastic-vmm") + 1] == "on"


@pytest.mark.parametrize("family_key,cfg,model_id", [
    ("glm5_flash", SPLIT_CONFIGS["glm5_flash"], "test/glmf"),
    ("mimo_pro", SPLIT_CONFIGS["mimo_pro"], "test/mimo"),
    ("lfm3", LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4"),
])
def test_run_family_elastic_vmm_refuses_non_qwen4_families_before_containers(
    tmp_path: Path, family_key: str, cfg: dict, model_id: str
) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    res = _family_launch_result(
        tmp_path / family_key,
        cfg,
        model_id,
        f"SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3={snap}\nELASTIC_VMM=on\n",
        physical_gpus=(0,),
    )
    assert res.returncode == 2, res.stderr
    assert "admitted only for qwen4/qwen4_moe" in res.stderr, res.stderr
    assert "docker run -d" not in res.stderr


def test_run_family_elastic_vmm_refuses_wsl_spark_host_cache_and_tp2_on_qwen4(
    tmp_path: Path,
) -> None:
    snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    base = f"SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\nSIDECAR_LFM3={snap}\nELASTIC_VMM=on\n"

    # 1. WSL refusal via CUTEAFD_TEST_PROC_VERSION
    res_wsl = _family_launch_result(
        tmp_path / "wsl",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        base,
        physical_gpus=(0,),
        extra_env={"CUTEAFD_TEST_PROC_VERSION": "Linux version 5.15.153.1-microsoft-standard-WSL2"},
    )
    assert res_wsl.returncode == 2, res_wsl.stderr
    assert "unsupported on WSL" in res_wsl.stderr
    assert "docker run -d" not in res_wsl.stderr

    # 2. HOST_CACHE_PLACEMENT=spark refusal
    res_spark = _family_launch_result(
        tmp_path / "spark-hc",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        base + "HOST_CACHE_PLACEMENT=spark\n",
        physical_gpus=(0,),
    )
    assert res_spark.returncode == 2, res_spark.stderr
    assert "HOST_CACHE_PLACEMENT=spark" in res_spark.stderr
    assert "docker run -d" not in res_spark.stderr

    # 3. 2-GPU TP2 refusal
    res_tp2 = _family_launch_result(
        tmp_path / "tp2",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        f"SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=heads\nRTX_GPUS=2\nSIDECAR_LFM3={snap}\nELASTIC_VMM=on\n",
        physical_gpus=(0, 1),
    )
    assert res_tp2.returncode == 2, res_tp2.stderr
    assert "TP2" in res_tp2.stderr
    assert "docker run -d" not in res_tp2.stderr


def test_run_family_elastic_vmm_rechecks_lfm3_after_coresident_asr_and_tts_without_double_count(
    tmp_path: Path,
) -> None:
    """Under Track 5 PR 5c-audio (`ELASTIC_VMM=on`), LFM3, Qwen3-ASR, and Qwen3-TTS ALL
    share the elastic VMM pool with 0 B extra static carveout per audio sidecar (and only
    one per-device 16 MiB dummy slab). Admission must:
      1. Admit LFM3 + ASR + TTS together whenever `lendable_kv >= max(slot_bytes)` without
         double-counting LFM3's static graph reserve or the shared 16 MiB dummy slab;
      2. Fail closed when adding a larger elastic slot (e.g. TTS 2,720 MiB > LFM3-65k 2,352 MiB)
         exceeds `lendable_kv`!"""
    cg = _load_selector()

    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    asr_snap = tmp_path / "asr-snap"
    asr_snap.mkdir(parents=True, exist_ok=True)
    (asr_snap / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))
    tts_snap = tmp_path / "tts-snap"
    tts_snap.mkdir(parents=True, exist_ok=True)
    (tts_snap / "config.json").write_text(json.dumps({"model_type": "qwen3_tts"}))

    slab_bytes = 16 * MIB
    lfm3_static = cg.LFM3_SIDECAR_TP1_GRAPHS_BYTES + slab_bytes  # 138 MiB (graphs + 1x dummy)
    lfm3_65k_slot = ((cg.estimate_lfm3_sidecar_bytes(65_536, 8, decode_graphs=False) + slab_bytes - 1) // slab_bytes) * slab_bytes
    asr_bytes = cg.planned_asr_sidecar_bytes(
        {"asr_sizing": {"pool_tokens": 8_192, "native_ledger_bytes": 2_604_170_240}},
        8_192,
    )
    asr_slot = ((asr_bytes + slab_bytes - 1) // slab_bytes) * slab_bytes
    tts_bytes = 2_845_968_640
    tts_slot = ((tts_bytes + slab_bytes - 1) // slab_bytes) * slab_bytes
    assert lfm3_65k_slot < asr_slot < tts_slot

    def min_kv_for_slot(slot_b: int) -> int:
        kv = slot_b
        while True:
            floor_b = (kv * 25 + 99) // 100
            if kv - floor_b >= slot_b and kv - slab_bytes >= slot_b:
                return kv
            kv += slab_bytes

    min_kv_lfm3_65k = min_kv_for_slot(lfm3_65k_slot)
    min_kv_tts = min_kv_for_slot(tts_slot)
    assert min_kv_lfm3_65k < min_kv_tts

    gpu_free = 97_000 * MIB  # matches `_family_launch_result` default `gpu_free_mib=97000`
    # 1. Elastic LFM3 (65k pool) alone fits, but adding larger elastic TTS (2,720 MiB slot)
    #    breaches `lendable_kv < tts_slot` -> MUST fail closed at startup (rc=2, zero docker run)!
    tight_primary_for_lfm3_65k = gpu_free - (min_kv_lfm3_65k + lfm3_static + 64 * MIB)
    base_cfg_65k = (
        "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
        f"SIDECAR_LFM3={lfm3_snap}\nSIDECAR_LFM3_POOL_TOKENS=65536\nELASTIC_VMM=on\n"
        "ELASTIC_VMM_SLAB_MIB=16\nSIDECAR_PREFIX_FLOOR=0.25\n"
    )
    res_lfm3_only = _family_launch_result(
        tmp_path / "lfm3-only",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        base_cfg_65k,
        physical_gpus=(0,),
        plan_rtx_bytes=tight_primary_for_lfm3_65k,
    )
    assert res_lfm3_only.returncode == 0, res_lfm3_only.stderr

    res_lfm3_plus_tts_breach = _family_launch_result(
        tmp_path / "lfm3-tts-breach",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        base_cfg_65k + f"SIDECAR_TTS={tts_snap}\n",
        physical_gpus=(0,),
        plan_rtx_bytes=tight_primary_for_lfm3_65k,
    )
    assert res_lfm3_plus_tts_breach.returncode == 2, res_lfm3_plus_tts_breach.stderr
    assert "insufficient lendable primary KV" in res_lfm3_plus_tts_breach.stderr, (
        res_lfm3_plus_tts_breach.stderr
    )
    assert "docker run -d" not in res_lfm3_plus_tts_breach.stderr

    # 2. Exact no-double-count boundary for ALL THREE elastic sidecars (`LFM3` + `ASR` + `TTS`):
    #    leave room for primary + `lfm3_static` (122 MiB graphs + 16 MiB shared dummy ONCE!)
    #    + `min_kv_tts` + 16 MiB slack (< 2x dummy or static audio carveout).
    #    ALL THREE MUST admit cleanly with 0 B extra static carveout for ASR & TTS!
    exact_boundary_all3 = gpu_free - (lfm3_static + min_kv_tts + 16 * MIB)
    res_all3 = _family_launch_result(
        tmp_path / "lfm3-asr-tts-exact-boundary",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        base_cfg_65k + f"SIDECAR_ASR={asr_snap}\nSIDECAR_TTS={tts_snap}\n",
        physical_gpus=(0,),
        plan_rtx_bytes=exact_boundary_all3,
    )
    assert res_all3.returncode == 0, (
        "elastic LFM3 + ASR + TTS must share lendable KV with 0 B static carveout for audio "
        "and single 16 MiB dummy slab: " + res_all3.stderr
    )
    argv_all3 = _extract_serve_argv(res_all3, "serve-qwen4")
    assert argv_all3[argv_all3.index("--elastic-vmm") + 1] == "on"
    assert argv_all3[argv_all3.index("--sidecar-lfm3-device") + 1] == "0"
    assert argv_all3[argv_all3.index("--sidecar-asr-device") + 1] == "0"
    assert argv_all3[argv_all3.index("--sidecar-tts-device") + 1] == "0"
    assert "--sidecar-tts-owner-bytes" in argv_all3

    # 3. Standalone elastic ASR + TTS (NO LFM3) also admits cleanly on Qwen4 with 16 MiB dummy only!
    exact_boundary_audio_only = gpu_free - (slab_bytes + min_kv_tts + 16 * MIB)
    res_audio_only = _family_launch_result(
        tmp_path / "elastic-asr-tts-only",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        (
            "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_ASR={asr_snap}\nSIDECAR_TTS={tts_snap}\nELASTIC_VMM=on\n"
            "ELASTIC_VMM_SLAB_MIB=16\nSIDECAR_PREFIX_FLOOR=0.25\n"
        ),
        physical_gpus=(0,),
        plan_rtx_bytes=exact_boundary_audio_only,
    )
    assert res_audio_only.returncode == 0, res_audio_only.stderr
    argv_audio = _extract_serve_argv(res_audio_only, "serve-qwen4")
    assert argv_audio[argv_audio.index("--elastic-vmm") + 1] == "on"
    assert argv_audio[argv_audio.index("--sidecar-asr-device") + 1] == "0"
    assert argv_audio[argv_audio.index("--sidecar-tts-device") + 1] == "0"
    assert "--sidecar-lfm3-snapshot" not in argv_audio


def test_run_family_sidecar_headroom_summary_is_per_device_and_elastic_recheck_does_not_clobber_asr(
    tmp_path: Path,
) -> None:
    """Finding #7: `run-family.sh` tracks remaining primary KV headroom per logical GPU
    (`rem_mib_by_device`), keeping per-device headroom accurate for non-elastic multi-GPU
    sidecars AND emitting `via ELASTIC_VMM` summaries for all elastic RTX sidecars."""
    run_family_path = ROOT / "scripts/launch/run-family.sh"
    run_family_text = run_family_path.read_text()
    assert "last_rem_mib" not in run_family_text, (
        "run-family.sh must track remaining KV headroom per logical device, not via shared last_rem_mib"
    )
    assert 'rem_mib_by_device["$lfm3_device"]="$lfm3_rem_mib"' in run_family_text
    assert 'rem_mib_by_device["$asr_device"]="$asr_rem_mib"' in run_family_text

    # Extract the real `shared_sidecar_args()` function verbatim from `run-family.sh`
    # and drive it against a stub `coordinator-gpus.py` where non-elastic LFM3 lands on
    # logical GPU 0 (12,288 MiB remaining) while ASR lands on logical GPU 1 (43,008 MiB):
    # ASR's summary MUST report GPU 1's 43,008 MiB headroom!
    fn_start = run_family_text.index("shared_sidecar_args() {")
    fn_end = run_family_text.index("\n# CUDA_MODULE_LOADING", fn_start)
    lfm3_fn = run_family_text[run_family_text.index("shared_lfm3_args() {"):run_family_text.index("shared_deployment_args() {")]
    shared_sidecar_fn = lfm3_fn + run_family_text[fn_start:fn_end]

    fake_repo = tmp_path / "fake-repo"
    (fake_repo / "scripts/lib").mkdir(parents=True, exist_ok=True)
    stub_selector = fake_repo / "scripts/lib/coordinator-gpus.py"
    stub_selector.write_text(
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "kind = args[args.index('--kind') + 1]\n"
        "elastic = '--elastic-vmm' in args\n"
        "if kind == 'lfm3':\n"
        "    out = {\n"
        "        'logical_device': 0,\n"
        "        'estimated_bytes': (138 if elastic else 2600) * (1 << 20),\n"
        "        'remaining_primary_kv_bytes': 12 * (1 << 30),\n"
        "    }\n"
        "    if elastic:\n"
        "        out['elastic_slot_bytes'] = 2800 * (1 << 20)\n"
        "        out['lendable_kv_bytes'] = 9 * (1 << 30)\n"
        "    print(json.dumps(out))\n"
        "elif kind == 'asr':\n"
        "    out = {\n"
        "        'logical_device': 0 if elastic else 1,\n"
        "        'estimated_bytes': (0 if elastic else 2450) * (1 << 20),\n"
        "        'remaining_primary_kv_bytes': (12 if elastic else 42) * (1 << 30),\n"
        "    }\n"
        "    if elastic:\n"
        "        out['elastic_slot_bytes'] = 2496 * (1 << 20)\n"
        "        out['lendable_kv_bytes'] = 9 * (1 << 30)\n"
        "    print(json.dumps(out))\n"
        "else:\n"
        "    raise SystemExit(f'unexpected kind: {kind}')\n"
    )
    lfm3_snap = _make_fake_lfm3_snapshot(tmp_path / "lfm3-snap")
    asr_snap = tmp_path / "asr-snap"
    asr_snap.mkdir(parents=True, exist_ok=True)
    (asr_snap / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))

    # Static 2-GPU per-device summary check (GPU 0 vs GPU 1).
    harness = tmp_path / "run_shared_sidecar.sh"
    harness.write_text(
        f'#!/usr/bin/env bash\n'
        f'set -euo pipefail\n'
        f'source "{COMMON}"\n'
        f'repo_root="{fake_repo}"\n'
        f'hf_home="{tmp_path}"\n'
        f'declare -A cfg=(\n'
        f'  [ELASTIC_VMM]=off\n'
        f'  [SIDECAR_LFM3_SPECULATOR]=off\n'
        f'  [SIDECAR_LFM3]="{lfm3_snap}"\n'
        f'  [SIDECAR_ASR]="{asr_snap}"\n'
        f')\n'
        f'get() {{ printf "%s" "${{cfg[$1]:-${{2:-}}}}"; }}\n'
        f'shared_module_loading_args() {{ :; }}\n'
        f'nest_snapshots_available() {{ :; }}\n'
        f'{shared_sidecar_fn}\n'
        f'shared_lfm3_args qwen4\n'
        f'shared_sidecar_args qwen4 "{{}}" "{FAKE_GPU_UUIDS[0]},{FAKE_GPU_UUIDS[1]}"\n'
        f'printf "SUMMARY=%s\\n" "$sidecar_summary"\n'
    )
    res = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        env={**os.environ, "CUTEAFD_TEST_PROC_VERSION": NON_WSL_PROC_VERSION},
        timeout=30,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "on logical GPU 0" in res.stdout and "~12288 MiB primary KV headroom left" in res.stdout, res.stdout
    assert "on logical GPU 1" in res.stdout and "~43008 MiB primary KV headroom left" in res.stdout, res.stdout

    # Elastic 1-GPU summary check: BOTH LFM3 and ASR report `via ELASTIC_VMM`.
    harness_el = tmp_path / "run_shared_sidecar_elastic.sh"
    harness_el.write_text(
        f'#!/usr/bin/env bash\n'
        f'set -euo pipefail\n'
        f'source "{COMMON}"\n'
        f'repo_root="{fake_repo}"\n'
        f'hf_home="{tmp_path}"\n'
        f'declare -A cfg=(\n'
        f'  [ELASTIC_VMM]=on\n'
        f'  [SIDECAR_LFM3]="{lfm3_snap}"\n'
        f'  [SIDECAR_ASR]="{asr_snap}"\n'
        f')\n'
        f'get() {{ printf "%s" "${{cfg[$1]:-${{2:-}}}}"; }}\n'
        f'shared_module_loading_args() {{ :; }}\n'
        f'nest_snapshots_available() {{ :; }}\n'
        f'{shared_sidecar_fn}\n'
        f'shared_lfm3_args qwen4\n'
        f'shared_sidecar_args qwen4 "{{}}" "{FAKE_GPU_UUIDS[0]}"\n'
        f'printf "SUMMARY=%s\\n" "$sidecar_summary"\n'
    )
    res_el = subprocess.run(
        ["bash", str(harness_el)],
        capture_output=True,
        text=True,
        env={**os.environ, "CUTEAFD_TEST_PROC_VERSION": NON_WSL_PROC_VERSION},
        timeout=30,
    )
    assert res_el.returncode == 0, f"stdout={res_el.stdout}\nstderr={res_el.stderr}"
    assert res_el.stdout.count("via ELASTIC_VMM") == 2, res_el.stdout

    # Also verify full end-to-end 1xRTX Qwen4 elastic LFM3 + ASR launch forwards both sidecar flags cleanly.
    res_e2e = _family_launch_result(
        tmp_path / "elastic-lfm3-plus-asr",
        SPLIT_CONFIGS["qwen4"],
        "Qwen/Qwen4-Test",
        (
            "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCOORDINATOR_SPLIT=off\n"
            f"SIDECAR_LFM3={lfm3_snap}\nELASTIC_VMM=on\n"
            f"SIDECAR_ASR={asr_snap}\n"
        ),
        physical_gpus=(0,),
    )
    assert res_e2e.returncode == 0, res_e2e.stderr
    e2e_argv = _extract_serve_argv(res_e2e, "serve-qwen4")
    assert e2e_argv[e2e_argv.index("--elastic-vmm") + 1] == "on"
    assert e2e_argv[e2e_argv.index("--sidecar-lfm3-device") + 1] == "0"
    assert e2e_argv[e2e_argv.index("--sidecar-asr-device") + 1] == "0"
