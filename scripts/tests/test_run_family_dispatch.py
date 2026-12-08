"""run.sh hands every family but DeepSeek V4.1 to scripts/launch/run-family.sh."""
from __future__ import annotations

import contextlib
import ctypes
import errno
import functools
import json
import os
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
from launcher_sandbox import copy_input, serialized_stub_log

ROOT = Path(__file__).resolve().parents[2]


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts" / "lib").mkdir(parents=True)
    (repo / "scripts" / "launch").mkdir(parents=True)
    copy_input(ROOT / "run.sh", repo / "run.sh")
    for name in ("release-common.sh", "checkpoint-family.py", "cdi-gpus.sh"):
        copy_input(ROOT / "scripts" / "lib" / name, repo / "scripts" / "lib" / name)
    fake = repo / "scripts" / "launch" / "run-family.sh"
    fake.write_text('#!/usr/bin/env bash\nprintf "run-family %s\\n" "$*"\n')
    fake.chmod(0o755)
    return repo


def _snapshot(hf: Path, model: str, config: dict, revision: str = "abc") -> None:
    root = hf / "hub" / f"models--{model.replace('/', '--')}"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text(revision)
    (root / "snapshots" / revision).mkdir(parents=True)
    (root / "blobs").mkdir(exist_ok=True)
    (root / "blobs" / f"config-{revision}").write_text(json.dumps(config))
    (root / "snapshots" / revision / "config.json").symlink_to(f"../../blobs/config-{revision}")
    if config.get("audio_config"):
        audio = root / "snapshots" / revision / "audio_tokenizer"
        audio.mkdir()
        (audio / "config.json").write_text("{}")
        (audio / "model.safetensors").write_bytes(b"stub")


def _namespace(tmp_path: Path) -> Path:
    """A SparkNest-style namespace root whose hf-home is the test hub.

    The launcher only takes the site-hub fallback when no namespace exists, so a
    test that asserts the namespace mount must provide one explicitly; otherwise
    the result depends on whether the host running the suite has /mnt/sparknest."""
    namespace = tmp_path / "sparknest"
    namespace.mkdir()
    (namespace / "hf-home").symlink_to(tmp_path / "hf")
    return namespace


def _run(repo: Path, hf: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HF_HOME": str(hf)}
    return subprocess.run(["bash", str(repo / "run.sh"), *args], cwd=repo, env=env,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("gpus", [1, 2])
@pytest.mark.parametrize("attention", ["auto", "heads", "context", "layers"])
@pytest.mark.parametrize("wip", [False, True])
def test_glm_native_attention_reaches_plan_and_coordinator(tmp_path, gpus, attention, wip):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    keys = (f"EXLR8_MANIFEST=up1\nSPARK_COUNT=4\nRTX_GPUS={gpus}\n"
            f"ATTENTION_PLACEMENT={attention}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n")
    result = _family_launch_result(tmp_path, config, "test/exlr8-attention", keys,
                                  extra_args=("--wip", "heads-test") if wip else ())
    supported = attention in ("auto", "heads") or (gpus == 2 and attention in ("context", "layers"))
    if not supported:
        assert result.returncode != 0
        assert "GLM EXLR8 requires heads or two-GPU context/layers attention" in result.stderr
        assert "cuteafd serve-glm --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    coordinators = [line for line in result.stderr.splitlines() if "cuteafd serve-glm --snapshot" in line]
    assert plans and coordinators, result.stderr
    for line in plans:
        argv = shlex.split(line)
        assert argv[argv.index("--attention-placement") + 1] == attention
    assert f"CUTEAFD_ATTENTION_PLACEMENT={attention}" in coordinators[0]


@pytest.mark.parametrize("mode", ["original", "k6-compact", "k8-compact", "fp8-compact"])
def test_core_view_reaches_plan_coordinator_and_workers(tmp_path, mode):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    keys = (f"CORE_VIEW={mode}\nSPARK_COUNT=1\nRTX_GPUS=2\n"
            "SPECULATOR=off\nVISION=off\nAUDIO=off\n")
    source = tmp_path / "selected-checkpoint"
    source.mkdir()
    for name in ["config.json", "config.k6.json", "config.k8.json"]:
        (source / name).write_text(json.dumps(config))
    result = _family_launch_result(tmp_path, config, "test/mc-flash", keys, checkpoint_source=source)
    assert result.returncode == 0, result.stderr
    for command in ["cuteafd plan", "cuteafd serve-glmf --snapshot", "cuteafd expertd-native"]:
        selected = [line for line in result.stderr.splitlines() if command in line]
        assert selected, result.stderr
        for line in selected:
            assert f"--core-view {mode}" in line


def test_core_view_refuses_unknown_value(tmp_path):
    result = _family_launch_result(tmp_path, {"model_type": "glm5_next"}, "test/mc",
                                  "CORE_VIEW=unknown\nSPECULATOR=off\nVISION=off\nAUDIO=off\n")
    assert result.returncode != 0
    assert "CORE_VIEW" in result.stderr


@pytest.mark.parametrize("family", ["deepseek_v41", "deepseek_v4", "mimo_v2"])
def test_original_core_view_is_not_forwarded_to_unsupported_workers(tmp_path, family):
    config = ({"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
               "moe_layer_freq": [0, 1]} if family == "mimo_v2" else {"model_type": family})
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/model"
    # V4.1 does not accept this family key; its original view is implicit.
    selector = "" if family == "deepseek_v41" else "CORE_VIEW=original\n"
    result = _family_launch_result(tmp_path, config, model,
        selector + "SPARK_COUNT=4\nSPECULATOR=off\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    worker_marker = "--profile-args" if family == "deepseek_v41" else "cuteafd expertd-native"
    workers = [line for line in result.stderr.splitlines() if worker_marker in line]
    assert len(workers) == 4, result.stderr
    assert all("--core-view" not in line for line in workers), result.stderr


@pytest.mark.parametrize("value", [None, "LAZY", "EAGER", "eager"])
def test_glm_flash_module_loading_reaches_only_the_coordinator(tmp_path, value):
    """#1878: GLM Flash accepts CUDA_MODULE_LOADING=LAZY|EAGER like V4.1; it sets the
    coordinator container's environment only, and other spellings fail before launch."""
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    keys = "SPARK_COUNT=1\nRTX_GPUS=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if value is not None:
        keys += f"CUDA_MODULE_LOADING={value}\n"
    result = _family_launch_result(tmp_path, config, "test/flash-loading", keys)
    if value == "eager":
        assert result.returncode != 0
        assert "CUDA_MODULE_LOADING must be LAZY or EAGER" in result.stderr
        assert "cuteafd serve-glmf --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    coordinators = [line for line in lines if "cuteafd serve-glmf --snapshot" in line]
    others = [line for line in lines if "cuteafd plan" in line or "cuteafd expertd-native" in line]
    assert coordinators and others, result.stderr
    if value is None:
        assert "CUDA_MODULE_LOADING" not in coordinators[0]
    else:
        assert shlex.split(coordinators[0]).count(f"CUDA_MODULE_LOADING={value}") == 1, coordinators[0]
    assert all("CUDA_MODULE_LOADING" not in line for line in others)


@pytest.mark.parametrize("activations", [None, "a16", "a8"])
@pytest.mark.parametrize("wip", [False, True])
def test_exlr8_prefill_activations_reach_plan_coordinator_and_workers(tmp_path, activations, wip):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    keys = "EXLR8_MANIFEST=up1\nSPARK_COUNT=4\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    args = ("--wip", "a8-test") if wip else ()
    if activations is not None:
        args += ("--set", f"EXLR8_PREFILL_ACTIVATIONS={activations}")
    result = _family_launch_result(tmp_path, config, "test/exlr8", keys, extra_args=args)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plans = [line for line in lines if "cuteafd plan" in line]
    coordinators = [line for line in lines if "cuteafd serve-glm --snapshot" in line]
    workers = [line for line in lines if "cuteafd expertd-native" in line]
    assert plans and coordinators and workers, result.stderr
    for line in plans + coordinators + workers:
        assert "--exlr8-manifest up1" in line
        if activations is None:
            assert "--exlr8-prefill-activations" not in line
        else:
            assert f"--exlr8-prefill-activations {activations}" in line


@pytest.mark.parametrize("wip", [False, True])
def test_flash_native_published_manifest_reaches_plan_coordinator_and_workers(tmp_path, wip):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    keys = ("EXLR8_MANIFEST=k4\nEXLR8_PREFILL_ACTIVATIONS=a16\nSPARK_COUNT=1\nRTX_GPUS=1\n"
            "SPECULATOR=off\nVISION=off\nAUDIO=off\n")
    result = _family_launch_result(tmp_path, config, "test/flash-exlr8", keys,
                                  extra_args=("--wip", "native-test") if wip else ())
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plans = [line for line in lines if "cuteafd plan" in line]
    coordinators = [line for line in lines if "cuteafd serve-glmf --snapshot" in line]
    workers = [line for line in lines if "cuteafd expertd-native" in line]
    assert plans and coordinators and workers, result.stderr
    for line in plans + coordinators + workers:
        assert "--exlr8-manifest k4" in line
        assert "--exlr8-prefill-activations a16" in line


@pytest.mark.parametrize("attention", ["auto", "heads", "context"])
@pytest.mark.parametrize("wip", [False, True])
def test_flash_native_tp2_without_sparks_leaves_attention_to_planner(tmp_path, attention, wip):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    keys = ("EXLR8_MANIFEST=k4\nEXLR8_PREFILL_ACTIVATIONS=a16\nSPARK_COUNT=0\nRTX_GPUS=2\n"
            "COORDINATOR_GPUS=0,1\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"ATTENTION_PLACEMENT={attention}\n")
    result = _family_launch_result(tmp_path, config, "test/flash-exlr8-tp2", keys,
                                  extra_args=("--wip", "native-test") if wip else ())
    assert result.returncode == 0, result.stderr
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    coordinators = [line for line in result.stderr.splitlines() if "cuteafd serve-glmf --snapshot" in line]
    assert plans and coordinators, result.stderr
    assert not any("cuteafd expertd-native" in line for line in result.stderr.splitlines())
    for line in plans:
        argv = shlex.split(line)
        assert argv[argv.index("--attention-placement") + 1] == attention
    assert f"CUTEAFD_ATTENTION_PLACEMENT={attention}" in coordinators[0]
    assert "--split-device 1" in coordinators[0]


def test_glm_native_without_sparks_defers_to_planner(tmp_path):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    keys = ("EXLR8_MANIFEST=up1\nSPARK_COUNT=0\nRTX_GPUS=2\nCOORDINATOR_GPUS=0,1\n"
            "EXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n")
    result = _family_launch_result(tmp_path, config, "test/glm-exlr8-local", keys)
    assert result.returncode == 0, result.stderr
    assert "cuteafd plan" in result.stderr and "cuteafd expertd-native" not in result.stderr


@pytest.mark.parametrize("manifest", ["../k4", "k4.json", "k4/other", "k4;false", "k4 space"])
def test_native_manifest_rejects_paths_and_shell_syntax(tmp_path, manifest):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    result = _family_launch_result(tmp_path, config, "test/exlr8",
        f"EXLR8_MANIFEST={manifest}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n")
    assert result.returncode != 0
    assert "EXLR8_MANIFEST must be a published name, not a path" in result.stderr


@pytest.mark.parametrize("gpus", [1, 2])
@pytest.mark.parametrize("onboard", [None, "auto", "0", "1"])
def test_exlr8_onboarding_reaches_shared_admission_without_zero_override(tmp_path, gpus, onboard):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    keys = (f"EXLR8_MANIFEST=up1\nSPARK_COUNT=4\nRTX_GPUS={gpus}\n"
            "SPECULATOR=off\nVISION=off\nAUDIO=off\nPOOL_TOKENS=auto\n")
    if onboard is not None:
        keys += f"RTX_EXPERT_LAYERS={onboard}\n"
    result = _family_launch_result(tmp_path, config, "test/exlr8", keys)
    assert result.returncode == 0, result.stderr
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    coordinators = [line for line in result.stderr.splitlines() if "cuteafd serve-glm --snapshot" in line]
    assert plans and coordinators, result.stderr
    for line in plans:
        argv = shlex.split(line)
        if onboard in (None, "auto"):
            assert "--rtx-expert-layers" not in argv
        else:
            assert argv[argv.index("--rtx-expert-layers") + 1] == onboard
        assert argv[argv.index("--pool-tokens") + 1] == "0"
    for line in coordinators:
        argv = shlex.split(line)
        if onboard is None:
            assert "--rtx-expert-layers" not in argv
        else:
            assert argv[argv.index("--rtx-expert-layers") + 1] == onboard
        assert argv[argv.index("--pool-tokens") + 1] == "0"


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "deepseek_v4"])
@pytest.mark.parametrize("explicit", [None, 104 << 30])
def test_spark_budget_default_is_planner_owned_and_explicit_ceiling_wins(tmp_path, model_type, explicit):
    config = {"model_type": model_type, "num_hidden_layers": 4, "first_k_dense_replace": 3}
    keys = "SPARK_COUNT=4\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if explicit is not None:
        keys += f"SPARK_MEMORY_CAP={explicit}\n"
    device_budget = explicit or (108 << 30)
    result = _family_launch_result(tmp_path, config, "test/budget", keys,
                                  encoder_plan={"placement_supported": True, "fits": True,
                                                "spark_budget_bytes": 100 << 30})
    assert result.returncode == 0, result.stderr
    plans = [line.split() for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    assert plans
    for plan in plans:
        if explicit is None:
            assert "--spark-memory-cap" not in plan
        else:
            assert plan[plan.index("--spark-memory-cap") + 1] == str(explicit)
    workers = [line for line in result.stderr.splitlines() if "expertd-native" in line]
    assert len(workers) == 4
    # The worker's own reserve components follow the same cap (a global flag).
    assert all(("--spark-memory-cap" in worker) == (explicit is not None) for worker in workers)
    assert all(f"--device-budget-bytes {device_budget} " in worker for worker in workers)


@pytest.mark.parametrize("devices", [[], [{"kind": "spark", "index": 0, "capacity_bytes": 121 << 30}],
    [{"kind": "spark", "index": 0, "worker_budget_bytes": 0}],
    ])
def test_spark_workers_reject_missing_or_zero_planner_budgets(tmp_path, devices):
    result = _family_launch_result(tmp_path,
        {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "test/budget",
        "SPARK_COUNT=4\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        deployment_overrides={"memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "capacity_bytes": 96 << 30, "worker_budget_bytes": 0,
             "items": [], "kv_tokens": 0}, *devices]}})
    assert result.returncode != 0
    assert "no Spark worker allocation ceiling" in result.stderr
    assert "cuteafd expertd-native" not in result.stderr


def test_spark_workers_keep_distinct_per_rank_planner_budgets(tmp_path):
    devices = [{"kind": "spark", "index": i, "worker_budget_bytes": (116 - i) << 30}
               for i in range(4)]
    result = _family_launch_result(tmp_path,
        {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "test/budget",
        "SPARK_COUNT=4\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        deployment_overrides={"memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "capacity_bytes": 96 << 30, "worker_budget_bytes": 0,
             "items": [], "kv_tokens": 0}, *devices]}})
    assert result.returncode == 0, result.stderr
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert len(workers) == 4
    for rank in range(4):
        assert any(f"--rank {rank} " in worker and f"--device-budget-bytes {(116 - rank) << 30}" in worker
                   for worker in workers)




@pytest.mark.parametrize("keys,diagnostic", [
    ("EXLR8_MANIFEST=up1\nEXLR8_PREFILL_ACTIVATIONS=fp8\n", "EXLR8_PREFILL_ACTIVATIONS must be a16 or a8"),
    ("EXLR8_PREFILL_ACTIVATIONS=a8\n", "EXLR8_PREFILL_ACTIVATIONS requires EXLR8_MANIFEST"),
])
def test_exlr8_prefill_activations_reject_invalid_launch_config(tmp_path, keys, diagnostic):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    result = _family_launch_result(tmp_path, config, "test/exlr8", keys + "SPECULATOR=off\n")
    assert result.returncode != 0 and diagnostic in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


def test_kimi_native_exlr8_manifest_forwards_flags_and_rejects_v2_prefill_activations(tmp_path):
    config = {"model_type": "kimi_k31", "architectures": ["KimiK31ForConditionalGeneration"],
              "text_config": {"num_hidden_layers": 93, "first_k_dense_replace": 1, "hidden_size": 7168, "vocab_size": 163840}}
    keys = ("EXLR8_MANIFEST=k1p5\nSPARK_COUNT=6\nRTX_GPUS=2\nCOORDINATOR_GPUS=0,1\n"
            "SPECULATOR=off\nVISION=off\nAUDIO=off\n")
    result = _family_launch_result(tmp_path, config, "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5", keys)
    assert result.returncode == 0, result.stderr
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line]
    coordinators = [line for line in result.stderr.splitlines() if "cuteafd serve-kimi --snapshot" in line]
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert plans and coordinators and len(workers) == 6, result.stderr
    for line in plans + coordinators + workers:
        argv = shlex.split(line)
        assert argv[argv.index("--exlr8-manifest") + 1] == "k1p5", line

    bad = _family_launch_result(
        tmp_path / "bad", config, "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5",
        keys + "EXLR8_PREFILL_ACTIVATIONS=a8\n")
    assert bad.returncode == 2 and "EXLR8_PREFILL_ACTIVATIONS" in bad.stderr
    assert not any("docker run" in line for line in bad.stderr.splitlines())


def _refused_by_the_real_launcher(tmp_path: Path, hf: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the checkout's run-family.sh with options that it refuses. Before it reads them, it removes stale
    container markers from its HOME, and checks their containers with docker or ssh. So this has its own
    HOME with no markers, and its PATH has only fake docker and ssh and the tools it needs. It must not
    use either fake or change any file."""
    own, outside, tools, calls = (tmp_path / name for name in ("own-home", "outside-home", "own-tools", "docker-or-ssh-calls"))
    for folder in (own, outside, tools):
        folder.mkdir()
    (own / "kept").write_text("in its own HOME")
    # With this HOME, the launcher would remove this marker. Its container is made up, and it has no remote host.
    marker = outside / ".cache/cuteafd/instances/made-up/unconfirmed-containers.json"
    assert marker.resolve().is_relative_to(tmp_path.resolve()), "refusing to run: this marker isn't in the test's own folder"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps([{"host": "raptor", "container": "made-up-container"}]))
    for name in ("cat", "dirname", "python3", "readlink", "rm", "timeout"):
        (tools / name).symlink_to(shutil.which(name))
    for name in ("docker", "ssh"):
        # It records the call and prints nothing, so the container would look like it's gone.
        (tools / name).write_text(f'#!{shutil.which("bash")}\necho "{name} $*" >> {shlex.quote(str(calls))}\n')
        (tools / name).chmod(0o755)
    env = {"HOME": str(own), "HF_HOME": str(hf), "LANG": "C.UTF-8", "PATH": str(tools)}
    _check_launch(env, tmp_path)
    before = _files(own, folders=True), _files(outside, folders=True)
    result = subprocess.run([shutil.which("bash"), str(ROOT / "scripts/launch/run-family.sh"), *args],
                            env=env, capture_output=True, text=True, timeout=60)
    assert _files(outside, folders=True) == before[1], "the launcher changed a HOME that isn't its own"
    assert _files(own, folders=True) == before[0], "the launcher changed its own HOME"
    assert not calls.exists(), "the launcher used docker or ssh"
    return result


def test_glm_flash_config_goes_to_run_family(tmp_path: Path) -> None:
    repo, hf = _repo(tmp_path), tmp_path / "hf"
    _snapshot(hf, "zai-org/GLM-5.3-Flash", {"model_type": "glm5_next", "num_hidden_layers": 45,
                                           "layer_types": ["linear_attention"] * 45,
                                           "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 42})
    (repo / "glmf.config").write_text("MODEL_ID=zai-org/GLM-5.3-Flash\nSPECULATOR_MODEL_ID=incoai/x\n")
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --restart\n"
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--restart", "--all")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --restart --all\n"
    # run-family.sh owns the option rules (--all needs --restart).
    real = _refused_by_the_real_launcher(tmp_path, hf, "--config", str(repo / "glmf.config"), "--all")
    assert real.returncode == 2 and real.stderr == "cuteafd release: --all requires --restart\n"
    # The former DeepSeek V4.1 options are configuration keys now, for every family.
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--concurrency", "4")
    assert result.returncode != 0 and "use --set CONCURRENCY=VALUE" in result.stderr
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--set", "CONCURRENCY=4", "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --set CONCURRENCY=4 --restart\n"
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--embedding-placement", "host")
    assert result.returncode == 0, result.stderr
    assert "--embedding-placement host" in result.stdout
    for backend in ("uring", "mincore-routed"):
        result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--table-backend", backend)
        assert result.returncode != 0
        assert "unknown run argument: --table-backend" in result.stderr
    # A ./wip.sh slot reaches run-family.sh, which serves it from the development images.
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--wip", "s1", "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --wip s1 --restart\n"


def test_public_launcher_resolves_family_from_selected_namespace(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    namespace = tmp_path / "namespace"
    model = "local/flash"
    _snapshot(namespace / "hf-home", model, GLMF_TWO_LAYER)
    config = repo / "selected.config"
    config.write_text(f"MODEL_ID={model}\n")
    result = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(config)],
        env={**os.environ, "HF_HOME": str(tmp_path / "missing"), "CUTEAFD_NAMESPACE_ROOT": str(namespace)},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "--family glm5_flash" in result.stdout


def test_deepseek_v41_goes_to_run_family_like_every_family(tmp_path: Path) -> None:
    """run.sh is the same thin dispatcher for DeepSeek V4.1 (#82)."""
    repo, hf = _repo(tmp_path), tmp_path / "hf"
    _snapshot(hf, "deepseek-ai/DeepSeek-V4.1-Flash", {"model_type": "deepseek_v41"})
    (repo / "v41.config").write_text("MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash\n")
    result = _run(repo, hf, "--config", str(repo / "v41.config"), "--set", "DRAFT_LENGTH=7",
                  "--wip", "gate", "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == (f"run-family --config {repo / 'v41.config'} --family deepseek_v41 "
                             "--set DRAFT_LENGTH=7 --wip gate --restart\n")
    result = _run(repo, hf, "--config", str(repo / "v41.config"), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("--family deepseek_v41 --dry-run\n")
    run_sh = (ROOT / "run.sh").read_text()
    # No private launch path is left in run.sh.
    for private in ("serve-native", "expertd-native", "docker run", "release_load_config"):
        assert private not in run_sh, private


@pytest.mark.parametrize("value", [None, "history", "clamped", "off"])
def test_draft_policy_reaches_serve_only_when_not_history(tmp_path: Path, value) -> None:
    keys = f"DRAFT_POLICY={value}\n" if value else ""
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "XiaomiMiMo/MiMo-V2-Flash",
                                  keys + "SPECULATION_TRACE=" + str(tmp_path / "trace.jsonl") + "\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    assert ("--draft-policy off" in launch) == (value == "off"), launch
    assert ("--draft-policy clamped" in launch) == (value == "clamped"), launch
    assert "CUTEAFD_DRAFT_POLICY" not in result.stderr
    assert "CUTEAFD_SPECULATION_TRACE=" in result.stderr


def test_glm53_bare_default_uses_release_dflash2(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3,
    }, "zai-org/GLM-5.3", "")
    assert result.returncode == 0, result.stderr
    assert "GLM 5.3 drafts with DFlash2" in result.stderr
    assert "models--incoai--GLM-5.3-DFlash2/snapshots/abc" in result.stderr


@pytest.mark.parametrize("key", ["COPY_DRAFTS", "COPY_DRAFT_POLICY", "CUTEAFD_COPY_DRAFT_POLICY",
    "DRAFT_SURVIVAL_LENGTHS", "DRAFT_ROW_COST", "DRAFT_CONFIDENCE", "DRAFT_COST_BUCKETS", "MIMO_COPY_WINDOWS", "GLM5_FLASH_DRAFT_POLICY",
    "DRAFT_MODEL_ID", "DRAFT_MODEL_REVISION", "DRAFT_FP8", "DFLASH", "MTP"])
@pytest.mark.parametrize("value", ["on", "off"])
def test_removed_draft_keys_are_unknown(tmp_path: Path, key: str, value: str) -> None:
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3,
    }, "zai-org/GLM-5.3", f"{key}={value}\n")
    assert result.returncode == 2, result.stderr
    assert f"unknown configuration key: {key}" in result.stderr
    assert "deprecated" not in result.stderr and "was removed" not in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("key", ["COPY_DRAFTS", "COPY_DRAFT_POLICY", "DRAFT_CONFIDENCE", "DRAFT_COST_BUCKETS"])
@pytest.mark.parametrize("value", ["on", "off"])
def test_v4_rejects_removed_draft_switches_as_unknown_keys(tmp_path: Path, key: str, value: str) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"},
                                  "deepseek-ai/DeepSeek-V4-Flash-0731", f"{key}={value}\n")
    assert result.returncode != 0
    assert f"unknown configuration key: {key}" in result.stderr


@pytest.mark.parametrize("rows,waves", [(4096, 2), (2048, 1), (512, 3)])
def test_v4_prefill_units_reach_plan_serve_and_container(tmp_path: Path, rows: int, waves: int) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/model",
        f"RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\nPREFILL_ROWS={rows}\n"
        f"PREFILL_WAVES={waves}\nPREFILL_SPAN_ROWS=16384\n")
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert f"--prefill-rows {rows}" in plan
    assert f"--prefill-waves {waves}" in plan
    assert "--prefill-lanes" not in plan
    serve = next(line for line in result.stderr.splitlines() if "serve-dsv4" in line)
    assert f"--prefill-rows {rows}" in serve
    assert f"--prefill-waves {waves}" in serve
    assert "CUTEAFD_PREFILL_SPAN_ROWS=16384" in result.stderr
    assert "--prefill-lanes" not in serve


@pytest.mark.parametrize("value", [None, "auto", "1", "8", "64"])
@pytest.mark.parametrize("config,model", [
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "zai-org/GLM-5.3"),
    ({"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash"),
])
def test_attention_plan_rows_reaches_only_the_coordinator(tmp_path: Path, value, config, model) -> None:
    keys = f"ATTENTION_PLAN_ROWS={value}\n" if value else ""
    if config["model_type"] == "deepseek_v41":
        keys += ("MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nRTX_GPUS=1\n"
                 "RTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\nSPARK_1_HOST=h1\n"
                 "SPARK_1_LANE_A=10.0.0.2\n")
    result = _family_launch_result(tmp_path, config, model, keys)
    assert result.returncode == 0, result.stderr
    launches = [line for line in result.stderr.splitlines() if "docker run -d" in line]
    if value in (None, "auto"):
        assert all("CUTEAFD_ATTENTION_PLAN_ROWS=" not in line for line in launches)
    else:
        assert any(f"CUTEAFD_ATTENTION_PLAN_ROWS={value}" in line for line in launches)
        assert all("CUTEAFD_ATTENTION_PLAN_ROWS=" not in line for line in launches
                   if "cuteafd-spark-expert" in line)


@pytest.mark.parametrize("value", ["0", "-1", "8.0", "maybe", "08"])
def test_attention_plan_rows_rejects_invalid_launcher_values(tmp_path: Path, value) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "glm_moe_dsa", "num_hidden_layers": 4,
                                            "first_k_dense_replace": 3}, "zai-org/GLM-5.3",
                                  f"ATTENTION_PLAN_ROWS={value}\n")
    assert result.returncode != 0
    assert "ATTENTION_PLAN_ROWS must be auto or a positive integer" in result.stderr


@pytest.mark.parametrize("value", [None, "on", "off"])
def test_thermal_report_key_defaults_on_and_reaches_the_coordinator(tmp_path: Path, value) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "XiaomiMiMo/MiMo-V2-Flash",
                                  f"THERMAL={value}\n" if value else "")
    assert result.returncode == 0, result.stderr
    launches = [line for line in result.stderr.splitlines() if "docker run -d" in line]
    assert any("cuteafd-spark-expert" in line for line in launches)
    assert all(f"CUTEAFD_THERMAL={value or 'on'}" in line for line in launches), launches


def test_thermal_report_key_rejects_unknown_value(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "XiaomiMiMo/MiMo-V2-Flash", "THERMAL=maybe\n")
    assert result.returncode != 0
    assert "THERMAL must be on or off" in result.stderr


@pytest.mark.parametrize("value", ["shared", "simple", "simple-rc", "simple-derived", "clever"])
def test_removed_and_unknown_draft_policies_are_rejected(tmp_path: Path, value) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "XiaomiMiMo/MiMo-V2-Flash",
                                  f"DRAFT_POLICY={value}\n")
    assert result.returncode != 0
    assert "DRAFT_POLICY must be history, clamped or off" in result.stderr


def test_family_table_names_every_launchable_family() -> None:
    table = ROOT / "scripts" / "lib" / "checkpoint-family.py"
    cases = {
        "deepseek_v41": {"model_type": "deepseek_v41"},
        "deepseek_v4": {"model_type": "deepseek_v4"},
        "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "glm5_flash": {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
                       "layer_types": ["linear_attention", "deepseek_sparse_attention"]},
        "mimo_v2": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "qwen4": {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
                                                             "layer_types": ["linear_attention", "full_attention"]}},
    }
    for family, config in cases.items():
        path = Path(os.environ.get("TMPDIR", "/tmp")) / f"family-{os.getpid()}-{family}.json"
        path.write_text(json.dumps(config))
        try:
            out = subprocess.run(["python3", str(table), str(path)], capture_output=True, text=True, check=True)
        finally:
            path.unlink()
        assert out.stdout.split()[0] == family


def test_glmf_solved_worker_startup_waits_bootstrap_by_default(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "SPECULATOR=off\nVISION=off\nAUDIO=off\n",
                                  extra_env={"STUB_WORKER_READY": "worker bootstrap ready"})
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    worker = next(line for line in lines if "cuteafd expertd-native" in line)
    coordinator = next(line for line in lines if "cuteafd" in line and "serve-glmf" in line)
    assert "--placement-handshake" not in worker
    assert "--placement-handshake" not in coordinator
    marker = "worker bootstrap ready"
    readiness = next(i for i, line in enumerate(lines) if f"grep -q '{marker}'" in line)
    assert readiness < lines.index(coordinator)
    assert not any("grep -q 'worker ready'" in line for line in lines)


DENSE_CONFIG = {"model_type": "qwen3_5", "text_config": {
    "model_type": "qwen3_5_text", "num_hidden_layers": 32,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 28,
}}


@pytest.mark.parametrize("model", ["Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B-FP8"])
@pytest.mark.parametrize("selection", [None, "off", "dspark"])
@pytest.mark.parametrize("revision", [None, "explicit-revision"])
def test_dense_27b_dspark_default_and_explicit_disable(tmp_path, model, selection, revision):
    config = {**DENSE_CONFIG, "text_config": {**DENSE_CONFIG["text_config"], "hidden_size": 5120}}
    drafter = "RadixArk/Qwen3.8-27B-DSpark"
    selected_revision = revision or "85ef153be924f17ce4bf62726954eeaa4a73e854"
    _snapshot(tmp_path / "hf", drafter, {"speculators_model_type": "dspark"}, selected_revision)
    # A moving main ref must not replace the qualified default or an explicit revision.
    (tmp_path / "hf" / "hub" / f"models--{drafter.replace('/', '--')}" / "refs" / "main").write_text("unavailable-main")
    keys = "SPARK_COUNT=0\n" + (f"SPECULATOR={selection}\n" if selection else "")
    if revision:
        keys += f"SPECULATOR_MODEL_REVISION={revision}\n"
    if selection == "dspark":
        keys += "DRAFT_LENGTH=3\nDRAFT_KV_CACHE=i8\n"
    result = _family_launch_result(tmp_path, config, model, keys,
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = shlex.split(next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line))
    plan = shlex.split(next(line for line in result.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line))
    assert ("--draft" in launch) == (selection != "off")
    assert ("--drafter-snapshot" in plan) == (selection != "off")
    if selection != "off":
        snapshot = str(tmp_path / "hf" / "hub" / f"models--{drafter.replace('/', '--')}" / "snapshots" / selected_revision)
        assert launch[launch.index("--draft") + 1] == snapshot
        assert plan[plan.index("--drafter-snapshot") + 1] == snapshot
    if selection == "dspark":
        assert launch[launch.index("--draft-length") + 1] == "3"
        for command in (launch, plan):
            assert command[command.index("--draft-kv-cache") + 1] == "i8"


@pytest.mark.parametrize("model", ["Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B-FP8"])
@pytest.mark.parametrize("depth", [None, 1, 2, 3])
def test_dense_27b_native_mtp_needs_no_external_checkpoint(tmp_path, model, depth):
    config = {**DENSE_CONFIG, "text_config": {**DENSE_CONFIG["text_config"],
        "hidden_size": 5120, "mtp_num_hidden_layers": 1}}
    keys = "SPARK_COUNT=0\nSPECULATOR=mtp\n"
    if depth is not None:
        keys += f"SPECULATOR_DEPTH={depth}\n"
    result = _family_launch_result(tmp_path, config, model, keys,
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = shlex.split(next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line))
    plan = shlex.split(next(line for line in result.stderr.splitlines() if "cuteafd plan " in line))
    assert launch[launch.index("--mtp") + 1] == str(depth or 1)
    assert plan[plan.index("--speculator") + 1] == "mtp"
    assert launch[launch.index("--draft-kv-cache") + 1] == "bf16"
    assert plan[plan.index("--draft-kv-cache") + 1] == "bf16"
    assert "--draft" not in launch and "--drafter-snapshot" not in plan
    assert "cuteafd expertd-native" not in result.stderr


@pytest.mark.parametrize("draft_kv,expected", [(None, "i8"), ("bf16", "bf16"), ("fp8", "fp8"), ("i8", "i8")])
def test_dense_27b_dspark_defaults_draft_kv_to_i8_and_preserves_explicit(tmp_path, draft_kv, expected):
    config = {**DENSE_CONFIG, "text_config": {**DENSE_CONFIG["text_config"],
        "hidden_size": 5120, "mtp_num_hidden_layers": 1}}
    drafter = "RadixArk/Qwen3.8-27B-DSpark"
    revision = "85ef153be924f17ce4bf62726954eeaa4a73e854"
    (tmp_path / "hf" / "hub" / f"models--{drafter.replace('/', '--')}" / "snapshots" / revision).mkdir(parents=True)
    keys = "SPARK_COUNT=0\nSPECULATOR=dspark\n" + (f"DRAFT_KV_CACHE={draft_kv}\n" if draft_kv else "")
    result = _family_launch_result(tmp_path, config, "Qwen/Qwen3.8-27B-FP8", keys,
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = shlex.split(next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line))
    plan = shlex.split(next(line for line in result.stderr.splitlines()
                            if "cuteafd plan " in line and "--resolve-settings-only" not in line))
    assert launch[launch.index("--draft-kv-cache") + 1] == expected
    assert plan[plan.index("--draft-kv-cache") + 1] == expected


@pytest.mark.parametrize("cache_keys,entries,boundaries", [
    ("", 20, 1),
    ("PREFIX_CACHE_ENTRIES=4\nPREFIX_CACHE_MARK_MIB=1024\nPREFIX_POINT_BOUNDARIES=2\n", 4, 2),
    ("PREFIX_CACHE_ENTRIES=0\nPREFIX_POINT_BOUNDARIES=0\n", 0, 0),
])
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
def test_dense_qwen_wip_uses_native_single_gpu_and_no_workers(tmp_path: Path, cache_keys, entries, boundaries, kv_format) -> None:
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        "SPARK_COUNT=0\nCONCURRENCY=8\n" + f"GQA_KV_CACHE={kv_format}\n" + cache_keys,
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line)
    assert f"--gqa-kv-cache {kv_format}" in launch
    assert "--max-sequences 8" in launch
    assert launch.count("--host-cache-bytes") == 1 and "--host-cache-bytes auto" in launch
    assert f"--prefix-cache-entries {entries}" in launch
    assert f"--prefix-point-boundaries {boundaries}" in launch
    if "PREFIX_CACHE_MARK_MIB" in cache_keys:
        assert "--prefix-cache-mark-mib 1024" in launch
    assert "--pool-tokens 0" in launch and "--vision off --audio off" in launch
    assert "--max-context-tokens auto" in launch
    for unsupported in ("--local-experts", "--peers", "--split-device"):
        assert unsupported not in launch
    assert "cuteafd expertd-native" not in result.stderr
    assert "ssh h0" not in result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert "--spark-ranks 0" in plan and "--state-slots" not in plan
    assert f"--prefix-cache-entries {entries}" in plan
    assert "--prefill-rows 4096" in plan and "--require-ready" not in plan


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B-FP8"])
def test_dense_qwen_requires_resolved_coordinator_prefill_unit(tmp_path, model):
    shape = {"prefill_unit_rows": 4096, "prefill_waves": 1, "prefill_span_rows": 4096}
    result = _family_launch_result(tmp_path, DENSE_CONFIG, model,
        "SPARK_COUNT=0\nSPECULATOR=off\n", extra_args=("--wip", "dense-test"),
        deployment_overrides=shape,
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    assert "serve-qwen35 --snapshot" in result.stderr
    assert "cuteafd expertd-native" not in result.stderr
    assert "ssh h0" not in result.stderr


@pytest.mark.parametrize("key,value", [("EXPERT_PORT", "20480"),
    ("SPARK_EXPERT_DOCKER_INFERENCE", "unused-worker:release"),
    ("SPARK_EXPERT_DOCKER_DEV", "unused-worker:dev")])
def test_dense_qwen_rejects_unused_worker_configuration(tmp_path, key, value):
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        f"SPARK_COUNT=0\n{key}={value}\n", extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode != 0
    assert f"unused configuration key: {key}" in result.stderr
    assert "serve-qwen35 --snapshot" not in result.stderr


@pytest.mark.parametrize("missing", ["prefill_unit_rows", "prefill_waves"])
def test_dense_qwen_does_not_bypass_shared_prefill_contract(tmp_path, missing):
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        "SPARK_COUNT=0\n", extra_args=("--wip", "dense-test"),
        deployment_overrides={missing: 0},
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode != 0
    assert "the qwen3_5 deployment plan names no prefill" in result.stderr
    assert "serve-qwen35 --snapshot" not in result.stderr


@pytest.mark.parametrize("family", ["mimo_v2", "deepseek_v41"])
@pytest.mark.parametrize("wip", [False, True])
@pytest.mark.parametrize("allowed", [True, False, None, "true", "absent"])
def test_deployment_planned_permission_is_strict_and_wip_only(tmp_path, family, wip, allowed):
    config = {"model_type": "deepseek_v41"} if family == "deepseek_v41" else {
        "model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "XiaomiMiMo/MiMo-V2-Flash"
    keys = ("MODEL_REVISION=\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
            if family == "deepseek_v41" else "SPARK_COUNT=0\nEXPERT_BACKEND=local\n")
    result = _family_launch_result(tmp_path, config, model, keys + "SPECULATOR=off\nVISION=off\nAUDIO=off\n",
        extra_args=("--wip", "planned-test") if wip else (),
        deployment_overrides={"executable": False, "wip_launchable": allowed})
    assert (result.returncode == 0) == (wip and allowed is True), result.stderr
    plans = [line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line]
    assert plans and ("--require-ready" not in plans[0]) == wip, result.stderr
    if result.returncode:
        assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("family", ["mimo_v2", "deepseek_v41"])
@pytest.mark.parametrize("launch", [None, {"family": "wrong"}])
def test_deployment_wip_still_requires_matching_launch_family(tmp_path, family, launch):
    config = {"model_type": "deepseek_v41"} if family == "deepseek_v41" else {
        "model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "XiaomiMiMo/MiMo-V2-Flash"
    keys = ("MODEL_REVISION=\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
            if family == "deepseek_v41" else "SPARK_COUNT=0\nEXPERT_BACKEND=local\n")
    result = _family_launch_result(tmp_path, config, model, keys + "SPECULATOR=off\nVISION=off\nAUDIO=off\n",
        extra_args=("--wip", "planned-test"),
        deployment_overrides={"executable": False, "wip_launchable": True, "launch": launch})
    assert result.returncode != 0
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("keys,diagnostic", [
    ("SPARK_COUNT=1\n", "no Spark layout"),
    ("SPARK_COUNT=0\nEXPERT_BACKEND=spark\n", "no Spark layout"),
    ("SPARK_COUNT=0\nVISION=rtx\n", "media execution is not qualified"),
    ("SPARK_COUNT=0\nEMBEDDING=host\n", "requires device token embedding"),
])
def test_dense_qwen_refuses_unqualified_configuration(tmp_path: Path, keys: str, diagnostic: str) -> None:
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B", keys,
                                  extra_args=("--wip", "dense-test"))
    assert result.returncode != 0, result.stderr
    assert diagnostic in result.stderr
    assert "docker run -d" not in result.stderr


def test_dense_qwen_refuses_failed_native_plan(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B", "SPARK_COUNT=0\n",
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": False, "fits": False, "spark_ranks": 0, "hints": ["missing export"]})
    assert result.returncode != 0
    assert "invalid deployment specification" in result.stderr
    assert "missing export" in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("family", ["deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "mimo_v2", "qwen4", "qwen3_5"])
@pytest.mark.parametrize("failure", ["refused", "wrong-launch-family", "wrong-spark-admission"])
def test_every_family_failed_wip_deployment_prints_planner_hints(tmp_path, family, failure):
    config = ({"model_type": "deepseek_v41"} if family == "deepseek_v41" else
              {"model_type": "deepseek_v4"} if family == "deepseek_v4" else
              {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3} if family == "glm5" else
              DENSE_CONFIG if family == "qwen3_5" else SPLIT_CONFIGS["mimo_flash" if family == "mimo_v2" else family])
    keys = "SPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if family == "deepseek_v41":
        keys += "MODEL_REVISION=\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=1\n"
    elif family == "qwen3_5":
        keys += "SPARK_COUNT=0\n"
    overrides = {"executable": False, "wip_launchable": failure != "refused"}
    if failure == "wrong-launch-family":
        overrides["launch"] = {"family": "wrong"}
    if failure == "wrong-spark-admission":
        overrides["spark_admission"] = "worker_local"
    hints = ["missing native export", "requested allocation exceeds budget"]
    result = _family_launch_result(tmp_path, config, "test/model", keys,
        extra_args=("--wip", "refusal-test"), encoder_plan={"hints": hints},
        deployment_overrides=overrides)
    assert result.returncode != 0, result.stderr
    assert "invalid deployment specification" in result.stderr
    for hint in hints:
        assert hint in result.stderr
    assert "docker run -d" not in result.stderr


def test_glmf_zero_spark_launch_does_not_enable_worker_selection(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
                                  extra_env={"CUTEAFD_PLACEMENT_HANDSHAKE": "1"})
    assert result.returncode == 0, result.stderr
    assert "--placement-handshake" not in result.stderr
    assert "cuteafd expertd-native" not in result.stderr


def test_glmf_tp2_combine_consumes_shared_before_reusing_exchange_slot() -> None:
    source = (ROOT / "rust/crates/cuteafd-daemon/src/families/glm5_flash/engine.rs").read_text()
    pair = source.split("    fn tp2_pair(", 1)[1].split("    fn tp2_publish(", 1)[0]
    assert "self.tp2_rank(1, layer, lane, w1, rows, w1.delta.buffer.ptr, decode)?;" in pair
    assert "self.tp2_rank(1, layer, lane, w1, rows, w1.shared.buffer.ptr)" not in pair
    assert "self.ffn_on(1, w1, &peer.layers[layer], self.cfg.moe_intermediate, cap, w1.shared.buffer.ptr, scalar)?;" in pair
    assert pair.index("self.ffn_on(1,") < pair.index("self.tp2_rank(1,")
    assert "copy_d2d_async" not in pair
    publish = source.split("    fn tp2_publish(", 1)[1].split("    fn router_on(", 1)[0]
    assert 'self.exchange_push(self.exchange()?, "main", 1, slot(layer, true, lane), w1.delta.buffer.ptr, rows * self.cfg.hidden * 2)' in publish
    assert "w1.shared.buffer.ptr" not in publish
    for body in (pair, publish):
        assert "tp2_prepared_peer(prepared_peer)?" in body
        assert "self.peer_workspaces(" not in body
    header = (ROOT / "native/shared/include/cuteafd_experts.h").read_text()
    assert "No output/input overlap." in header


def test_glmf_remote_dflash_metadata_and_terminal_ownership_ordering() -> None:
    family = ROOT / "rust/crates/cuteafd-daemon/src/families/glm5_flash"
    remote = (family.parent.parent / "shared/draft/remote_dflash.rs").read_text()
    shared = (family.parent.parent / "shared/speculation/dflash.rs").read_text()
    update = shared.split("    pub(crate) fn update_with(", 1)[1].split("    fn put(", 1)[0]
    assert update.index("self.put(&self.context_positions") < update.index("ready()?")
    assert "let DraftContext::Gqa(context) = &self.context" in update
    assert update.index("self.put(&context.slots") < update.index("ready()?") < update.index("self.linear(")
    draft = shared.split("    fn draft_from(", 1)[1].split("let (s, l)", 1)[0]
    assert "if let AttentionWorkspace::Gqa(attention) = &w.attention" in draft
    for metadata in ("w.positions", "attention.tables", "head.anchors"):
        assert draft.index(f"self.put(&{metadata}") < draft.index("input(&ids, w.h.buffer")
    assert "if let Some(head) = &w.head { self.put(&head.anchors" in draft
    transport = remote.split("    pub fn update(", 1)[1].split("    pub fn put_taps(", 1)[0]
    assert "self.synchronize()?" not in transport
    assert "cuda_stream_synchronize" not in transport
    bridge = (family.parent.parent / "shared/draft/remote.rs").read_text()
    final_ack = bridge.split("    pub fn finish_request(", 1)[1].split("    pub fn finish_terminal(", 1)[0]
    assert final_ack.index("self.exchange.wait(0, CONTEXT)") < final_ack.index("cuda_stream_synchronize")
    release = (family / "serve.rs").read_text().split("fn release(", 1)[1].split("#[derive", 1)[0]
    assert release.index("family.finish_request()") < release.index("cache.release(")
    publish = bridge.split("    pub fn publish_context(", 1)[1].split("    pub fn acknowledge_context(", 1)[0]
    assert publish.index("self.exchange.wait(0, CONTEXT)") < publish.index("self.exchange.push_planes(0, CONTEXT")
    acknowledge = bridge.split("    pub fn acknowledge_context(", 1)[1].split("\n    }", 1)[0]
    assert "self.exchange.wait(1, CONTEXT)" in publish and "self.exchange.signal(1, CONTEXT)" in acknowledge
    assert bridge.index("    pub fn publish_context(") < bridge.index("    pub fn acknowledge_context(")
    assert transport.index("self.bridge.publish_context(") < transport.index("self.bridge.acknowledge_context()")
    taps = remote.split("    pub fn tap_streams_at(", 1)[1].split("    pub fn update(", 1)[0]
    assert "self.target.taps.buffer.ptr" in taps and "push_planes" not in taps
    owner = remote.split("pub(crate) struct RemoteDflash", 1)[1].split("impl<'a>", 1)[0]
    assert owner.index("pub draft:") < owner.index("bridge: RemoteBridge")
    shared_owner = bridge.split("pub(crate) struct RemoteBridge", 1)[1].split("impl<'a>", 1)[0]
    assert shared_owner.index("pub exchange:") < shared_owner.index("pub stream:")
    drain = (family / "engine.rs").read_text().split("    pub(crate) fn synchronize(", 1)[1].split("    fn start(", 1)[0]
    assert "drain_ranks(" in drain
    shutdown = (family / "engine.rs").read_text().split("    fn shutdown_submission(", 1)[1].split("    fn publish_tp2_abort(", 1)[0]
    assert shutdown.index("ranks:") < shutdown.index("links:") < shutdown.index("copies:") < shutdown.index("graphs:")
    assert "drafter.finish_terminal(drained)" in shutdown
    assert "synchronize_remote()" in drain
    serving = (family / "serve.rs").read_text()
    assert "drafter.require_live()?;" in serving
    prime = remote.split("    pub fn prime(", 1)[1].split("    fn launch_head(", 1)[0]
    assert "self.draft.prime_remote()" in prime
    assert "self.launch_head(&head, rows, true)?" in prime
    assert "self.launch_head(&head, rows, false)?" in prime
    assert prime.index("self.launch_head(&head, rows, true)?") < prime.index("self.launch_head(&head, rows, false)?") < prime.index("cuda_stream_synchronize(self.bridge.exchange.stream(0))")
    assert "cuda_stream_synchronize(self.bridge.exchange.stream(0))" in prime
    assert "self.bridge.exchange.wait(" not in prime and "self.bridge.exchange.push" not in prime
    isolated = shared.split("    pub(crate) fn prime_remote(", 1)[1].split("    fn workspace(", 1)[0]
    assert "0..TAP_ROWS" in isolated and "1..=self.max_sequences" in isolated
    assert "self.prime_rank(true)" in isolated
    assert isolated.index("self.prime_rank(false)?") < isolated.index("split.peer.prime_remote()") < isolated.index("split.exchange.add(")
    assert "HeadCall::Launch(&head), true, paired)" in isolated
    assert isolated.index("self.draft_from_rank(") < isolated.index("for ring in")
    assert "DraftAttention::Gqa(layer)" in isolated and "self.discard_context(slot)?" in isolated
    assert "buffers.push(&layer.page_table)" in isolated
    assert "&attention.lengths, &attention.query_offsets" in isolated
    head_trip = bridge.split("    pub fn round_trip_head(", 1)[1].split("\n}\n", 1)[0]
    assert "head_route(self.head_rank," in head_trip
    route = bridge.split("fn head_route(", 1)[1].split("impl<'a> Prepared", 1)[0]
    assert route.index("if rank == 1 { return head(true); }") < route.index("send_hidden()?")
    assert "head(hidden, logits, self.stream.raw)" in head_trip
    assert "head(target_hidden.cast_const(), target_logits.cast_mut(), self.exchange.stream(0))" in head_trip
    startup = (family / "mod.rs").read_text().split("    pub fn with_engine<", 1)[1]
    assert startup.index("draft.prime(&engine.embedding, engine.draft_head())?") < startup.index("let result = with_startup_graphs(")




def test_family_table_matches_the_rust_launch_fixtures(tmp_path: Path) -> None:
    """checkpoint-family.py and cuteafd-loader plan::launch read the same cases the
    same way (both spellings, exact pattern lengths, agreement)."""
    table = ROOT / "scripts" / "lib" / "checkpoint-family.py"
    fixtures = ROOT / "rust" / "crates" / "cuteafd-loader" / "tests" / "fixtures" / "launch-families.json"
    for case in json.loads(fixtures.read_text()):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(case["config"]))
        out = subprocess.run(["python3", str(table), str(path)], capture_output=True, text=True)
        got = out.stdout.strip() if out.returncode == 0 else None
        assert got == case["line"], (case["name"], out.stderr)


def _real_planner_keys(raw: str, drop: tuple[str, ...] = ()) -> str:
    """A shipped example's keys for a real-planner launch: the snapshot supplies the model.

    The launcher refuses template REPLACE-ME hosts (#2736), so the copy it reads gets
    real-looking ones; host names never reach the planner. `drop` removes further keys.
    """
    dropped = ("MODEL_ID=", "MODEL_REVISION=", *(f"{key}=" for key in drop))
    return "\n".join(line.replace("REPLACE-ME-spark-", "spark-") for line in raw.splitlines()
                     if not line.startswith(dropped)) + "\nMODEL_REVISION=\n"


# This only stops a stuck launch. Launches with the real planner run many shell and jq processes, so they
# slow down on a busy host. On a Ryzen 9 5900X, the MiMo V2.6 Pro launch took 16 s in quiet runs, and 23 s
# with other jobs running. This doesn't catch a slow launch or plan.
LAUNCH_HANG_SECONDS = 120
LAUNCH_CLEANUP_SECONDS = 10

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.syscall.restype = ctypes.c_long


def _session_processes(session: int) -> list[int]:
    """The running processes in `session`. A new session's ID is its first process's ID."""
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = Path("/proc", entry, "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        # After the name, which may contain ")": state, parent, process group and session.
        state, _, _, member = stat.rpartition(")")[2].split()[:4]
        if int(member) == session and state not in ("Z", "X"):
            found.append(int(entry))
    return found


def _kernel_call(number: int, *arguments: int) -> int:
    """Some Python builds don't have the pidfd calls, so use the kernel's. Their numbers are the same on
    every architecture."""
    result = _LIBC.syscall(*(ctypes.c_long(value) for value in (number, *arguments)))
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def _has_exited(handle: int, seconds: float = 0) -> bool:
    """Wait up to `seconds` for the process that `handle` names to exit."""
    poll = select.poll()
    poll.register(handle, select.POLLIN)
    return bool(poll.poll(seconds * 1000))


def _stop(handle: int) -> None:
    try:
        _kernel_call(424, handle, signal.SIGKILL, 0, 0)  # pidfd_send_signal
    except ProcessLookupError:
        pass


def _handle_in_session(pid: int, session: int) -> int | None:
    """A pidfd for `pid`, if it's running in `session`. The handle keeps naming one process even if its
    ID is reused. That process must still be running after its session is checked. Until it's reaped,
    nothing else can have its ID, so the session is its own.

    If `pid` has stopped, or now belongs to a thread or another user's process, this returns None. EINVAL
    can also mean a wrong call, but then the process is still running and _stop_session reports it."""
    try:
        handle = _kernel_call(434, pid, 0)  # pidfd_open
    except OSError as error:
        if error.errno not in (errno.ESRCH, errno.ENOENT, errno.EINVAL):
            raise
        return None
    matches = False
    try:
        matches = os.getsid(pid) == session and not _has_exited(handle)
    except (ProcessLookupError, PermissionError):
        pass
    finally:
        if not matches:
            os.close(handle)
    return handle if matches else None


def _stop_in_session(pid: int, session: int) -> None:
    """Stop `pid` if it's still running in `session`."""
    handle = _handle_in_session(pid, session)
    if handle is None:
        return
    try:
        _stop(handle)
    finally:
        os.close(handle)


# The only setting that a launch takes from the test run: the fake host memory that the real planner uses.
# conftest.py sets it, and so do the Rust tests that start these launches. It isn't a path. The test or
# _launch_environment sets everything else, so a launch never uses a real host's folders, even without conftest.py.
LAUNCH_SETTINGS = {"CUTEAFD_TEST_HOST"}
# Settings that can choose a launch's folders. A test may set one only to a path inside its own folder.
FOLDER_SETTING = re.compile(r"HOME|HF_HOME|TMPDIR|PROFILE_DIR|(?:XDG|WIP|PEERSWARM)_\w+"
                            r"|(?:CUTEAFD|RELEASE)_\w*(?:ROOT|DIR|HOME|CACHE|BUILD|STATE|STAG|LAYOUT|VENV)\w*")
LAUNCH_CACHE = "Developer/cuteafd/peerswarm.state/caches"


class _LaunchEnvironment(dict):
    """A launcher's settings. Failure reports can print arguments and local variables, so its repr
    never shows the values."""

    def __repr__(self) -> str:
        return f"<{len(self)} settings, not shown>"


def _check_launch_folders(env: dict[str, str], folder: Path) -> None:
    """A launch deletes and replaces files in some of its folders. After following links, each one must be
    inside `folder`, the test's own folder."""
    places = {name: value for name, value in env.items() if FOLDER_SETTING.fullmatch(name) and value}
    if env.get("CUTEAFD_NAMESPACE_ROOT"):
        places["the namespace's hf-home"] = os.path.join(env["CUTEAFD_NAMESPACE_ROOT"], "hf-home")
    # The checkout's peerswarm.sh can use PEERSWARM_CACHES. A copied launcher doesn't have that file.
    cache = env.get("CUTEAFD_CACHE_ROOT") or env.get("PEERSWARM_CACHES") or os.path.join(env["HOME"], LAUNCH_CACHE)
    for name in ("builds", "run-config", "wip-run", "wip-slots"):
        places[f"the cache's {name}"] = os.path.join(cache, name)
    for name, value in places.items():
        if not os.path.isabs(value) or not Path(value).resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"{name} isn't inside the test's own folder")


@functools.lru_cache(maxsize=None)
def _launchers_find_programs_in_path() -> bool:
    """Whether the launch scripts find docker and ssh only through PATH, and never change it."""
    scripts = [ROOT / "run.sh", ROOT / "scripts/launch/run-family.sh", *(ROOT / "scripts/lib" / name for name in (
        "release-common.sh", "peerswarm.sh", "cdi-gpus.sh", "family-keys.sh", "attention-placement.sh"))]
    other_way = re.compile(r"(?<![\w.~])/(?:[\w.-]+/)*(?:docker|ssh)(?![\w./-])|\bcommand -p\b|^\s*(?:export )?PATH=", re.MULTILINE)
    return not any(other_way.search(script.read_text()) for script in scripts)


def _check_launch(env: dict[str, str], folder: Path) -> None:
    """Check a launch before it starts. It may only write to or delete from `folder`, the test's own folder,
    and its docker and ssh must be the test's own fakes."""
    _check_launch_folders(env, folder)
    for name in ("docker", "ssh"):
        found = shutil.which(name, path=env["PATH"])
        if found is None or not Path(found).resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"{name} isn't the test's own fake")
    if not _launchers_find_programs_in_path():
        raise ValueError("a launch script can find docker or ssh without PATH")


def _launch_environment(folder: Path, settings: dict[str, str]) -> _LaunchEnvironment:
    """The settings for a launch in `folder`, the test's own folder: `settings`, LAUNCH_SETTINGS from this
    process, and the launch's own folders and made-up host files. It never looks for a model online, and its
    Python doesn't write bytecode into the checkout."""
    from launcher_sandbox import FAKE_GPU_UUIDS
    temporary, inputs = folder / "launch-tmp", folder / "launch-inputs"
    folders = {"CUTEAFD_FUSE_SYSFS_ROOT": inputs / "fuse", "CUTEAFD_GPU_POWERD_DIR": inputs / "gpu-powerd",
               "CUTEAFD_SPARKNEST_RUN_DIR": inputs / "sparknest-run"}
    for place in (temporary, *folders.values()):
        place.mkdir(parents=True, exist_ok=True)
    spec = inputs / "nvidia.yaml"
    spec.write_text("devices:\n" + "".join(f"  - name: {name}\n" for name in (*FAKE_GPU_UUIDS, "0", "1", "all")))
    return _LaunchEnvironment({name: os.environ[name] for name in LAUNCH_SETTINGS if name in os.environ}
                              | {name: str(place) for name, place in folders.items()}
                              | {"CUTEAFD_CDI_CHECK": "off", "CUTEAFD_CDI_SPECS": str(spec), "HF_HUB_OFFLINE": "1",
                                 "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
                              | settings | {"HOME": str(folder / "home"), "TMPDIR": str(temporary)})


class _LaunchCleanupError(RuntimeError):
    """A launcher's cleanup failed, so some of its processes may still be running."""


def _error_name(error: BaseException) -> str:
    """An error's type and errno name. Its own text and fields may contain settings."""
    code = errno.errorcode.get(error.errno) if isinstance(error, OSError) else None
    return f"{type(error).__name__}, {code}" if code else type(error).__name__


def _start_failure(error: BaseException) -> BaseException:
    """A new error to raise instead of `error`, which was raised while starting a launcher. Its text, fields
    and traceback can all contain settings, so this copies only its type and errno."""
    if isinstance(error, KeyboardInterrupt):
        return KeyboardInterrupt()
    if isinstance(error, SystemExit):
        return SystemExit(error.code if error.code is None or isinstance(error.code, int) else 1)
    if isinstance(error, OSError) and error.errno in errno.errorcode:
        return OSError(error.errno, os.strerror(error.errno))  # Python picks the matching type, such as FileNotFoundError.
    return RuntimeError(f"couldn't start the launcher ({_error_name(error)})")


def _stop_session(process: subprocess.Popen) -> list[str]:
    """Stop everything in a launcher's session, then stop and reap the launcher, even if something fails.
    Returns what failed. After any failure, its other processes may still be running."""
    if process.returncode is not None:
        return ["the launcher was already reaped, so its session couldn't be checked"]
    problems = []
    try:
        deadline = time.monotonic() + LAUNCH_CLEANUP_SECONDS
        while not problems and (running := _session_processes(process.pid)):
            if time.monotonic() >= deadline:
                problems.append(f"still running after {LAUNCH_CLEANUP_SECONDS} s: {len(running)}")
                break
            for pid in running:
                try:
                    _stop_in_session(pid, process.pid)
                except Exception as error:
                    problems.append(f"couldn't stop a process ({_error_name(error)})")
            time.sleep(0.02)
    except Exception as error:
        problems.append(f"couldn't list its processes ({_error_name(error)})")
    finally:
        # Nothing has reaped the launcher yet, so its ID is still its own.
        for finish in (process.kill, lambda: process.wait(timeout=LAUNCH_CLEANUP_SECONDS)):
            try:
                finish()
            except Exception as error:
                problems.append(f"couldn't stop and reap the launcher ({_error_name(error)})")
    return problems


def _run_launcher(command: list[str], *, env: dict[str, str], stdout, stderr,
                  seconds: float = LAUNCH_HANG_SECONDS) -> subprocess.CompletedProcess:
    """Run `command` in its own session. If it runs longer than `seconds`, stop everything in that
    session, then raise TimeoutExpired. Killing its process group isn't enough, because `timeout`
    starts another one. If the cleanup fails too, the error says so and keeps the first one."""
    env = _LaunchEnvironment(env)
    # `subprocess` keeps copies of the settings in its own local variables, and its errors can contain them.
    # A new error is raised outside `except`, so it doesn't keep the old one, even as a hidden context.
    failure = None
    try:
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
    except BaseException as error:
        failure = _start_failure(error)
    if failure is not None:
        raise failure
    reason = None
    try:
        code = process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        reason = subprocess.TimeoutExpired(command, seconds)
    except BaseException as error:
        reason = error
    if reason is None:
        return subprocess.CompletedProcess(command, code)
    problems = _stop_session(process)
    if problems:
        text = "the launcher's cleanup failed, so some of its processes may still be running: " + "; ".join(problems)
        if isinstance(reason, Exception):
            reason = ExceptionGroup("the launcher was stopped, and its cleanup failed", [reason, _LaunchCleanupError(text)])
        else:
            reason.add_note(text)  # It still stops the test run as usual.
    raise reason


def test_a_handle_names_only_a_running_process_in_the_right_session() -> None:
    process = subprocess.Popen(["sleep", "30"], env={"PATH": os.environ["PATH"]}, start_new_session=True)
    handle = None
    try:
        handle = _handle_in_session(process.pid, process.pid)
        assert handle is not None
        assert _handle_in_session(process.pid, os.getsid(0)) is None, "got a handle in the wrong session"
        _stop_in_session(process.pid, os.getsid(0))
        assert not _has_exited(handle, 0.5), "a running process looks stopped"
        _stop(handle)
        assert _has_exited(handle, 10), "the process wasn't stopped"
        # It isn't reaped yet, so its ID and session still exist.
        assert _handle_in_session(process.pid, process.pid) is None, "got a handle for a stopped process"
    finally:
        if handle is not None:
            os.close(handle)
        process.kill()  # It isn't reaped yet, so this can't reach another process.
        process.wait(timeout=10)


def _launched_handle(name: str, pid: int, session: int, parent: int) -> int:
    """A handle for a process that a test launched, checked by its session and parent."""
    handle = _handle_in_session(pid, session)
    assert handle is not None, f"{name} stopped, or left the launcher's session, before its handle was opened"
    try:
        actual = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[1])
        stopped = _has_exited(handle)  # If it's still running, the parent above is its own.
    except OSError:
        actual, stopped = None, True
    if stopped or actual != parent:
        os.close(handle)
        raise AssertionError(f"{name} stopped while its handle was opened" if stopped else f"{name} has the wrong parent")
    return handle


def test_a_launched_handle_names_the_process_that_is_not_the_right_one() -> None:
    process = subprocess.Popen(["sleep", "30"], env={"PATH": os.environ["PATH"]}, start_new_session=True)
    try:
        os.close(_launched_handle("child", process.pid, process.pid, os.getpid()))
        with pytest.raises(AssertionError, match="^child has the wrong parent"):
            _launched_handle("child", process.pid, process.pid, process.pid)
        process.kill()
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)  # It has stopped, but it isn't reaped yet.
        with pytest.raises(AssertionError, match="^child stopped, or left the launcher's session, before its handle was opened"):
            _launched_handle("child", process.pid, process.pid, os.getpid())
    finally:
        process.kill()  # If it's already reaped, this does nothing.
        process.wait(timeout=10)


# A child in the launcher's process group, then one that `timeout` runs in another group. Each ends by
# itself within 30 s, even if the cleanup is broken.
STUCK_LAUNCHER = """
sleep 30 & echo "child $!" >> "$1"
timeout 30 bash -c 'echo "grandchild $$" >> "$1"; exec sleep 30' _ "$1" & echo "timeout $!" >> "$1"
echo "launcher $$" >> "$1"; wait"""
STUCK_PARENTS = {"launcher": None, "child": "launcher", "timeout": "launcher", "grandchild": "timeout"}


def _open_stuck_handles(started: Path, handles: dict[str, int]) -> dict[str, int]:
    """Open a handle for each process in STUCK_LAUNCHER while it's running. Returns their IDs."""
    deadline = time.monotonic() + 4
    while not started.exists() or started.read_text().count("\n") < len(STUCK_PARENTS):
        assert time.monotonic() < deadline, "the processes didn't all start"
        time.sleep(0.02)
    pids = {name: int(pid) for name, pid in (line.split() for line in started.read_text().splitlines())}
    assert set(pids) == set(STUCK_PARENTS) and len(set(pids.values())) == len(pids), "the processes aren't all different"
    for name, parent in STUCK_PARENTS.items():
        handles[name] = _launched_handle(name, pids[name], pids["launcher"], pids[parent] if parent else os.getpid())
    return pids


def _still_running(handles: dict[str, int], seconds: float) -> list[str]:
    """Wait up to `seconds` for every process, then return the names of those still running."""
    deadline = time.monotonic() + seconds
    return sorted(name for name, handle in handles.items()
                  if not _has_exited(handle, max(0.0, deadline - time.monotonic())))


def _stop_handles(handles: dict[str, int]) -> None:
    """Stop every process that's still running. This uses only the handles, so it can't stop any other process."""
    try:
        for handle in handles.values():
            _stop(handle)
        left = _still_running(handles, 10)
    finally:
        for handle in handles.values():
            os.close(handle)
    assert not left, f"couldn't stop: {left}"


def _assert_launcher_is_gone(handle: int) -> None:
    assert _has_exited(handle, 5), "the launcher is still running"
    try:
        os.waitid(3, handle, os.WEXITED | os.WNOHANG | os.WNOWAIT)  # 3 is P_PIDFD, which some Python builds don't have.
    except ChildProcessError:
        return
    raise AssertionError("the launcher wasn't reaped")


@contextlib.contextmanager
def _stuck_launcher(tmp_path: Path):
    """A running launcher, its processes' IDs and their handles. Anything left is stopped at the end."""
    started, handles = tmp_path / "started", {}
    process = subprocess.Popen(["bash", "-c", STUCK_LAUNCHER, "launcher", str(started)],
                               env={"PATH": os.environ["PATH"]}, start_new_session=True)
    try:
        yield process, _open_stuck_handles(started, handles), handles
    finally:
        try:
            _stop_handles(handles)
        finally:
            process.kill()  # If it's already reaped, this does nothing.
            process.wait(timeout=10)


def test_a_stuck_launcher_and_all_its_children_are_stopped(tmp_path: Path) -> None:
    started, handles, problems = tmp_path / "started", {}, []

    def open_handles() -> None:
        try:
            _open_stuck_handles(started, handles)
        except BaseException as error:
            problems.append(error)

    opener = threading.Thread(target=open_handles)
    opener.start()
    result = None
    try:
        try:
            with (tmp_path / "output").open("wb") as output:
                result = _run_launcher(["bash", "-c", STUCK_LAUNCHER, "launcher", str(started)], env={"PATH": os.environ["PATH"]},
                                       stdout=output, stderr=output, seconds=5)
        except subprocess.TimeoutExpired:
            pass
        finally:
            opener.join()
        assert not problems, f"couldn't check every process: {problems}"
        assert result is None, "the launcher wasn't stopped at its limit"
        running = _still_running(handles, 5)
        assert not running, f"still running after the launcher was stopped: {running}"
        _assert_launcher_is_gone(handles["launcher"])
    finally:
        _stop_handles(handles)


@pytest.mark.parametrize("fault", ["listing", "stopping", "deadline"])
def test_a_failed_cleanup_still_stops_and_reaps_the_launcher(tmp_path: Path, monkeypatch, fault: str) -> None:
    with _stuck_launcher(tmp_path) as (process, pids, handles):
        call = _kernel_call

        def fail_to_list(session: int) -> list[int]:
            raise OSError(errno.EIO, "made-up error")

        def fail_to_open_child(number: int, *arguments: int) -> int:
            if number == 434 and arguments[0] == pids["child"]:
                raise OSError(errno.ENOSYS, "made-up error")
            return call(number, *arguments)

        if fault == "listing":
            monkeypatch.setitem(globals(), "_session_processes", fail_to_list)
        elif fault == "stopping":
            monkeypatch.setitem(globals(), "_kernel_call", fail_to_open_child)
        else:
            monkeypatch.setitem(globals(), "_stop_in_session", lambda pid, session: None)
            monkeypatch.setitem(globals(), "LAUNCH_CLEANUP_SECONDS", 1)
        problems = _stop_session(process)
        _assert_launcher_is_gone(handles["launcher"])
        children = ["child", "grandchild", "timeout"]
        expected, left = {"listing": ("couldn't list its processes (OSError, EIO)", children),
                          "stopping": ("couldn't stop a process (OSError, ENOSYS)", ["child"]),
                          "deadline": ("still running after 1 s: 4", children)}[fault]
        assert problems == [expected], f"cleanup reported {problems}"
        stopped = {name: handle for name, handle in handles.items() if name not in left}
        assert not _still_running(stopped, 5), "a process that could be stopped is still running"
        # The launcher is gone. The rest are still running, so the cleanup was right to report a failure.
        assert _still_running(handles, 0) == left


@pytest.mark.parametrize("times", ["once", "always"])
@pytest.mark.parametrize("step, code", [("open", errno.ESRCH), ("open", errno.ENOENT), ("open", errno.EINVAL),
                                        ("session", errno.ESRCH), ("session", errno.EPERM)],
                         ids=["open-ESRCH", "open-ENOENT", "open-EINVAL", "session-ESRCH", "session-EPERM"])
def test_a_reused_process_id_does_not_end_or_hide_a_cleanup(tmp_path: Path, monkeypatch, step: str, code: int,
                                                            times: str) -> None:
    with _stuck_launcher(tmp_path) as (process, pids, handles):
        call, getsid, failed = _kernel_call, os.getsid, []

        def fail(pid: int) -> None:
            if pid == pids["child"] and (times == "always" or not failed):
                failed.append(pid)
                raise OSError(code, "made-up error")

        def failing_call(number: int, *arguments: int) -> int:
            if number == 434 and step == "open":
                fail(arguments[0])
            return call(number, *arguments)

        def failing_getsid(pid: int) -> int:
            if step == "session":
                fail(pid)
            return getsid(pid)

        monkeypatch.setitem(globals(), "_kernel_call", failing_call)
        monkeypatch.setattr(os, "getsid", failing_getsid)
        if times == "always":
            monkeypatch.setitem(globals(), "LAUNCH_CLEANUP_SECONDS", 1)
        problems = _stop_session(process)
        assert failed, "the made-up error wasn't used"
        _assert_launcher_is_gone(handles["launcher"])
        # If it still can't be stopped, the cleanup must say so. Everything else is always stopped.
        expected = ["still running after 1 s: 1"] if times == "always" else []
        assert problems == expected, f"cleanup reported {problems}"
        others = _still_running({name: handle for name, handle in handles.items() if name != "child"}, 5)
        assert not others, f"still running: {others}"
        assert _has_exited(handles["child"], 0 if times == "always" else 5) == (times == "once")


@pytest.mark.parametrize("kind", ["timeout", "error", "interrupt", "exit"])
def test_a_failed_cleanup_does_not_hide_why_the_launcher_was_stopped(tmp_path: Path, monkeypatch, kind: str) -> None:
    first = {"error": RuntimeError("made-up error"), "interrupt": KeyboardInterrupt(), "exit": SystemExit(3)}.get(kind)
    wait, waits, handles = subprocess.Popen.wait, [], {}

    def fail_to_list(session: int) -> list[int]:
        handles["launcher"] = _launched_handle("launcher", session, session, os.getpid())
        raise OSError(errno.EIO, "made-up error")

    def failing_wait(process: subprocess.Popen, timeout: float | None = None) -> int:
        waits.append(timeout)
        if first is not None and len(waits) == 1:
            raise first
        return wait(process, timeout=timeout)

    monkeypatch.setitem(globals(), "_session_processes", fail_to_list)
    monkeypatch.setattr(subprocess.Popen, "wait", failing_wait)
    try:
        with (tmp_path / "output").open("wb") as output, pytest.raises(BaseException) as caught:
            _run_launcher(["sleep", "30"], env={"PATH": os.environ["PATH"]}, stdout=output, stderr=output, seconds=0.1)
        _assert_launcher_is_gone(handles["launcher"])
        text = ("the launcher's cleanup failed, so some of its processes may still be running: "
                "couldn't list its processes (OSError, EIO)")
        if kind in ("interrupt", "exit"):
            assert caught.value is first, "the first error is hidden"
            assert getattr(first, "__notes__", []) == [text], "the cleanup failure is hidden"
        else:
            errors = getattr(caught.value, "exceptions", (caught.value,))
            assert any(type(error) is subprocess.TimeoutExpired if first is None else error is first for error in errors), \
                "the first error is hidden"
            assert [str(error) for error in errors if type(error) is _LaunchCleanupError] == [text], "the cleanup failure is hidden"
    finally:
        _stop_handles(handles)


def test_a_reaped_launchers_session_is_never_searched(monkeypatch) -> None:
    process = subprocess.Popen(["true"], env={"PATH": os.environ["PATH"]}, start_new_session=True)
    process.wait(timeout=10)

    def search(session: int) -> list[int]:
        raise AssertionError("searched for a session whose ID may be reused")

    monkeypatch.setitem(globals(), "_session_processes", search)
    problems = _stop_session(process)
    assert problems == ["the launcher was already reaped, so its session couldn't be checked"], f"cleanup reported {problems}"


def test_a_finished_launcher_returns_its_exit_code(tmp_path: Path) -> None:
    with (tmp_path / "output").open("wb") as output:
        result = _run_launcher(["bash", "-c", "echo done; exit 3"], env={"PATH": os.environ["PATH"]}, stdout=output, stderr=output)
    assert (result.returncode, (tmp_path / "output").read_text()) == (3, "done\n")


def _made_up_key() -> str:
    return "-".join(["made", "up", "launcher", "key"])  # So source lines in a report don't contain it.


def _everything_kept_by(error: BaseException) -> str:
    """The text, fields and notes of an error and every error linked to it."""
    texts, todo, seen = [], [error], set()
    while todo:
        error = todo.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        fields = {name: getattr(error, name, None) for name in dir(error) if not name.startswith("__")}
        texts.append(f"{error} {error!r} {error.args!r} {fields!r} {getattr(error, '__notes__', None)!r}")
        todo += [linked for linked in (error.__cause__, error.__context__, *getattr(error, "exceptions", ())) if linked is not None]
    return "\n".join(texts)


def _made_up_settings(failure: str) -> dict:
    """Two made-up private settings. For some failures, one of them can't be passed to a program."""
    key = _made_up_key()
    bad = {"character": {"BAD": key + "\ud800"}, "nul": {"BAD": key + "\0"}, "name": {f"BAD={key}": key},
           "type": {"BAD": [key]}}.get(failure, {})
    return {"PATH": "/usr/bin:/bin", "MADE_UP_KEY": key, **bad}


def _fail_to_start(failure: str):
    """Stands in for Popen. It raises an error that holds the settings, from a frame that holds them too."""
    def popen(command, *, env, **options):
        env_list = [f"{name}={value}" for name, value in env.items()]
        error = {"os": OSError(errno.EACCES, env_list[-1], env_list[-1], None, env_list[-1]),
                 "interrupt": KeyboardInterrupt(env_list[-1]), "exit": SystemExit(env_list[-1])}[failure]
        error.settings = env_list
        raise error
    return popen


START_FAILURES = {"start": FileNotFoundError, "character": RuntimeError, "nul": RuntimeError, "name": RuntimeError,
                  "type": RuntimeError, "os": PermissionError, "interrupt": KeyboardInterrupt, "exit": SystemExit}


@pytest.mark.parametrize("failure", ["timeout", "cleanup", *START_FAILURES])
def test_a_launcher_failure_does_not_show_its_settings(tmp_path: Path, monkeypatch, failure: str) -> None:
    def fail(session: int) -> list[int]:
        raise RuntimeError("cleanup failed")

    if failure == "cleanup":
        monkeypatch.setitem(globals(), "_session_processes", fail)
    if failure in ("os", "interrupt", "exit"):
        monkeypatch.setattr(subprocess, "Popen", _fail_to_start(failure))
    command = ["/missing/launcher"] if failure == "start" else ["sleep", "2"]
    with (tmp_path / "output").open("wb") as output, pytest.raises(BaseException) as caught:
        _run_launcher(command, env=_made_up_settings(failure), stdout=output, stderr=output, seconds=0.1)
    # Don't print either text: this checks that neither has a setting.
    kept = _made_up_key() in _everything_kept_by(caught.value)
    # Every frame, argument and local variable, with nothing filtered out.
    report = str(caught.getrepr(style="long", showlocals=True, funcargs=True, chain=True, tbfilter=False,
                                truncate_locals=False))
    shown, hidden = _made_up_key() in report, "settings, not shown>" in report
    del report
    assert not kept, "the error keeps a setting"
    assert not shown, "the report shows a setting"
    if failure != "cleanup":  # pytest doesn't show local variables for an error group.
        assert hidden, "the report doesn't hide the settings"
    expected = {"timeout": subprocess.TimeoutExpired, "cleanup": ExceptionGroup, **START_FAILURES}[failure]
    assert type(caught.value) is expected
    if failure == "exit":
        assert caught.value.code == 1


# Settings that a real run may have. None of them may reach a launch from the test run.
OUTSIDE_SETTINGS = (
    "CUTEAFD_BUILD_ROOT", "CUTEAFD_CACHE_ROOT", "CUTEAFD_GATE_VENV", "CUTEAFD_KACHE_CACHE_DIR", "CUTEAFD_LOCK_DIR",
    "CUTEAFD_MADE_UP_ROOT", "CUTEAFD_NAMESPACE_ROOT", "CUTEAFD_PROFILE_DIR", "CUTEAFD_REMOTE_CACHE_ROOT",
    "CUTEAFD_SITE_HUB", "CUTEAFD_SOURCE_ROOT", "CUTEAFD_TEST_BUILD_ROOT", "HF_HOME", "HOME", "PEERSWARM_CACHES",
    "PEERSWARM_MADE_UP_DIR", "PEERSWARM_ROOT", "PEERSWARM_STATE_DIR", "PROFILE_DIR", "RELEASE_PROFILE_NSYS_ROOT",
    "TMPDIR", "WIP_LAYOUT_SLOT", "WIP_ROOT", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    # Launches only read these, but they must never be real folders or files.
    "CUTEAFD_CDI_SPECS", "CUTEAFD_FUSE_SYSFS_ROOT", "CUTEAFD_GPU_POWERD_DIR", "CUTEAFD_SPARKNEST_RUN_DIR")


def test_a_launcher_takes_only_the_settings_it_needs(tmp_path: Path, monkeypatch) -> None:
    unwanted = (*OUTSIDE_SETTINGS, "MADE_UP_API_KEY", "MADE_UP_SETTING", "CUTEAFD_MADE_UP_SETTING",
                "CUTEAFD_MADE_UP_TOKEN", "RELEASE_PROFILE_MADE_UP", "AWS_SECRET_ACCESS_KEY")
    for name in unwanted:
        monkeypatch.setenv(name, _made_up_key())
    env = _launch_environment(tmp_path, {"PATH": "/usr/bin:/bin", "HF_HOME": str(tmp_path / "hf"), "STUB_MADE_UP": "added"})
    assert env["STUB_MADE_UP"] == "added"
    taken = sorted(name for name, value in env.items() if value == _made_up_key())
    assert not taken, f"the launch took settings it doesn't need: {taken}"
    assert sorted(set(env) - LAUNCH_SETTINGS) == [
        "CUTEAFD_CDI_CHECK", "CUTEAFD_CDI_SPECS", "CUTEAFD_FUSE_SYSFS_ROOT", "CUTEAFD_GPU_POWERD_DIR",
        "CUTEAFD_SPARKNEST_RUN_DIR", "HF_HOME", "HF_HUB_OFFLINE", "HOME", "LANG", "PATH", "PYTHONDONTWRITEBYTECODE",
        "STUB_MADE_UP", "TMPDIR"]
    for name in ("CUTEAFD_CDI_SPECS", "CUTEAFD_FUSE_SYSFS_ROOT", "CUTEAFD_GPU_POWERD_DIR", "CUTEAFD_SPARKNEST_RUN_DIR"):
        assert Path(env[name]).is_relative_to(tmp_path), f"{name} isn't the test's own"


@pytest.mark.parametrize("name", ["docker", "ssh"])
@pytest.mark.parametrize("kind", ["missing", "outside", "link"])
def test_a_launch_never_starts_without_its_own_fake_programs(tmp_path: Path, name: str, kind: str) -> None:
    launch, outside = tmp_path / "launch", tmp_path / "outside"
    fakes = launch / "bin"
    for place in (fakes, outside):
        place.mkdir(parents=True)
    for program in ("docker", "ssh"):
        place = outside if program == name and kind != "missing" else fakes
        if program != name or kind != "missing":
            (place / program).write_text("#!/bin/sh\n")
            (place / program).chmod(0o755)
    if kind == "link":
        (fakes / name).symlink_to(outside / name)
    env = _launch_environment(launch, {"PATH": f"{fakes}:{outside}", "HF_HOME": str(launch / "hf")})
    with pytest.raises(ValueError, match=f"^{name} isn't the test's own fake$"):
        _check_launch(env, launch)


def _files(folder: Path, folders: bool = False) -> dict[str, tuple]:
    """Every file in `folder`, with its contents and when it last changed. With `folders`, this includes
    folders, so it finds files that were made and then deleted."""
    return {str(path.relative_to(folder)): (path.read_bytes() if path.is_file() else None, path.stat().st_mtime_ns)
            for path in sorted((folder, *folder.rglob("*"))) if path.is_file() or (folders and path.is_dir())}


def test_a_wip_launch_replaces_files_only_in_its_own_folder(tmp_path: Path, monkeypatch) -> None:
    launch, outside = tmp_path / "launch", tmp_path / "outside"
    layout = "wip-run/folder-test/serve-default"
    own, other = launch / "home" / LAUNCH_CACHE / layout, outside / layout
    # A WIP launch deletes both of these in the cache folder it uses. Even a wrong one is in this test's folder.
    for old in (own, own.with_name("serve-default.tmp"), other, other.with_name("serve-default.tmp")):
        assert old.resolve().is_relative_to(tmp_path.resolve()), "refusing to launch: this could delete outside the test"
        old.mkdir(parents=True)
        (old / "old-file").write_text(f"a made-up file in {'its own' if launch in old.parents else 'an outside'} folder")
    before = _files(outside)
    for name in OUTSIDE_SETTINGS:
        monkeypatch.setenv(name, str(outside))
    result = _family_launch_result(launch, SPLIT_CONFIGS["qwen4"], "test/model",
                                   "SPECULATOR=off\nVISION=off\nAUDIO=off\n", extra_args=("--wip", "folder-test"))
    assert _files(outside) == before, "the launch used the outside folder"
    assert result.returncode == 0, result.stderr
    assert not (own / "old-file").exists() and not own.with_name("serve-default.tmp").exists(), "it kept its old layout"
    assert (own / "lib/libcuteafd_native.so").is_file(), "it didn't write its new layout"


@pytest.mark.parametrize("name", ["CUTEAFD_BUILD_ROOT", "CUTEAFD_CACHE_ROOT", "CUTEAFD_MADE_UP_ROOT", "CUTEAFD_NAMESPACE_ROOT",
                                  "CUTEAFD_REMOTE_CACHE_ROOT", "PEERSWARM_CACHES", "PEERSWARM_STATE_DIR", "PROFILE_DIR", "WIP_ROOT",
                                  "XDG_CACHE_HOME", "the namespace's hf-home", "the cache's wip-run"])
@pytest.mark.parametrize("kind", ["outside", "link", "relative"])
def test_a_launch_never_starts_with_a_folder_outside_its_test(tmp_path: Path, monkeypatch, name: str, kind: str) -> None:
    launch, outside = tmp_path / "launch", tmp_path / "outside"
    launch.mkdir()
    outside.mkdir()
    (launch / "link").symlink_to(outside)
    value = {"outside": str(outside), "link": str(launch / "link/folder"), "relative": "folder"}[kind]
    if name.startswith("the "):
        # These follow a link inside a folder that's otherwise private.
        parent, child = {"the namespace's hf-home": (launch / "namespace", "hf-home"),
                         "the cache's wip-run": (launch / "cache", "wip-run")}[name]
        parent.mkdir()
        (parent / child).symlink_to(outside if kind == "outside" else launch / "link/folder" if kind == "link" else "../link")
        extra = {"the namespace's hf-home": "CUTEAFD_NAMESPACE_ROOT", "the cache's wip-run": "CUTEAFD_CACHE_ROOT"}[name]
        extra_env = {extra: str(parent)}
    else:
        extra_env = {name: value}

    def start(*arguments, **options):
        raise AssertionError("the launch started")

    monkeypatch.setitem(globals(), "_run_launcher", start)
    with pytest.raises(ValueError, match=f"^{re.escape(name)} isn't inside the test's own folder$"):
        _family_launch_result(launch, {"model_type": "deepseek_v4"}, "test/model",
                              "SPECULATOR=off\nVISION=off\nAUDIO=off\n", extra_env=extra_env)


def _build_wip_native_fixture(path: Path) -> Path:
    exports = ('_mlir_cuteafd_vision_attention_d64_cuda_init', '_mlir_cuteafd_vision_attention_d72_cuda_init',
               'cuteafd_audio_create', '_mlir_cuteafd_audio_layer_norm_1024_1_1_cuda_init',
               'cuteafd_pcm_create', '_mlir_cuteafd_audio_pcm_causal_conv7_h256_cuda_init')
    subprocess.run(['cc', '-shared', '-fPIC', '-x', 'c', '-', '-o', str(path)],
                   input=''.join(f'void {name}(void) {{}}\n' for name in exports), text=True, check=True)
    return path


def _family_launch_result(tmp_path: Path, family_config: dict, model: str, keys: str,
                          physical_gpus: tuple[int, ...] | None = None, *, preflight_error: bool = False,
                          busy_gpus: tuple[int, ...] = (), plan_rtx_bytes: int | None = None,
                          restart: bool = False, preferred_ranks: int | None = None,
                          gpu_free_mib: int = 97000, gpu_total_mib: int = 98304,
                          cuda_total_bytes: int | None = None,
                          container_pids: tuple[int, ...] = (),
                          gpu_allocations: tuple[tuple[int, int], ...] = (),
                          previous_peers: str | None = None, encoder_plan: dict | None = None,
                          extra_args: tuple[str, ...] = (), with_nest: bool = True,
                          extra_env: dict[str, str] | None = None,
                          program_manifest: dict | None = None,
                          launcher_source: Path | None = None,
                          deployment_overrides: dict | None = None,
                          probe_fails: bool = False, root_launcher: bool = False,
                          checkpoint_source: Path | None = None,
                          execute_workers: bool = False,
                          native_fixture: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run the real run-family.sh up to its docker calls (docker/ssh/nest/curl are stubs
    that print their argv) and return what it would launch. nvidia-smi reports
    PHYSICAL_GPUS (default 0 and 1, V4.1 0 alone; BUSY_GPUS with 2 GiB free); the deployment plan charges each
    coordinator GPU PLAN_RTX_BYTES of fixed owners (default 8 GiB)."""
    repo = tmp_path / "repo"
    (repo / "scripts" / "lib").mkdir(parents=True)
    (repo / "scripts" / "launch").mkdir(parents=True)
    if root_launcher:
        copy_input(ROOT / "run.sh", repo / "run.sh")
    copy_input(launcher_source or ROOT / "scripts" / "launch" / "run-family.sh", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "launch" / "preflight-native-media.py", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "launch" / "preflight-fp8-bf16.py", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "launch" / "spark-memory-probe.py", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "lib" / "checkpoint-family.py", repo / "scripts" / "lib")
    copy_input(ROOT / "scripts" / "lib" / "release-common.sh", repo / "scripts" / "lib")
    from launcher_sandbox import stub_cuda_capacity
    stub_cuda_capacity(repo / "scripts/lib/release-common.sh",
                       cuda_total_bytes if cuda_total_bytes is not None else gpu_total_mib * 2**20)
    copy_input(ROOT / "scripts" / "lib" / "cdi-gpus.sh", repo / "scripts" / "lib")
    copy_input(ROOT / "scripts" / "lib" / "coordinator-gpus.py", repo / "scripts" / "lib")
    # release-common.sh stages serving_capacity.rs through shared_inputs.
    native_v41 = family_config.get("model_type") == "deepseek_v41"
    if native_v41:
        programs = Path("rust/crates/cuteafd-core/src/coordinator_programs.rs")
        copy_input(ROOT / programs, repo / programs)
        (repo / "scripts" / "build").mkdir(exist_ok=True)
        (repo / "scripts" / "build" / "verify-sparkinfer-source.py").write_text("print('test-pin')\n")
    wip = "--wip" in extra_args
    exact_count = 0 if "EXPERT_BACKEND=local" in keys else 1
    for line in keys.splitlines():
        if line.startswith("SPARK_COUNT="):
            exact_count = int(line.split("=", 1)[1])
    if encoder_plan is not None:
        encoder_plan = {**encoder_plan, "spark_ranks": exact_count}
    if wip:
        (repo / "scripts" / "build").mkdir(exist_ok=True)
        (repo / "scripts" / "build" / "verify-sparkinfer-source.py").write_text("print('test-pin')\n")
    hf = tmp_path / "hf"
    _snapshot(hf, model, family_config, "a" * 40 if native_v41 else "abc")
    if family_config.get("model_type") == "mimo_v2":
        (hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots/abc/dflash").mkdir(exist_ok=True)

    if "CORE_VIEW=k6-compact" in keys:
        selected = hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc")
        (selected / "config.k6.json").write_text(json.dumps(family_config))
    if "CORE_VIEW=k8-compact" in keys:
        selected = hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc")
        (selected / "config.k8.json").write_text(json.dumps(family_config))
    if "SPECULATOR_MODEL_ID=test/draft" in keys:
        _snapshot(hf, "test/draft", {"speculators_model_type":"dspark"})
    if model == "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC" and not (
            hf / "hub/models--Inferact--Kimi-K3.1-Pro-DSpark").exists():
        _snapshot(hf, "Inferact/Kimi-K3.1-Pro-DSpark", {"speculators_model_type": "dspark"},
                  "c197a09072916cf63172df2d9d4baef0b77ed83a")
    if checkpoint_source is not None:
        staged = hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc")
        # Header fixtures have huge sparse tensor payloads; never materialize them.
        for child in staged.iterdir():
            if child.is_file():
                child.unlink()
        shutil.copytree(checkpoint_source, staged, dirs_exist_ok=True, copy_function=os.link)
    if family_config.get("model_type") == "glm_moe_dsa" and not (hf / "hub/models--incoai--GLM-5.3-DFlash2").exists():
        _snapshot(hf, "incoai/GLM-5.3-DFlash2", {"architectures": ["DFlash2DraftModel"]})
    if family_config.get("model_type") == "inkling2_loop" and not (
            hf / "hub/models--incoai--Inkling-2-Mini-DFlash2").exists():
        _snapshot(hf, "incoai/Inkling-2-Mini-DFlash2", {"architectures": ["DFlash2DraftModel"]},
                  "4f9088ea66c21f2b99ed657d1941c306b03e84d2")
    if family_config.get("model_type") == "muse_spark" and not (
            hf / "hub/models--nvidia--Muse-Spark-Open-816B-A42B-DFlash2").exists():
        # Muse's plan reads the drafter it charges, so stage the shipped
        # DFlash2 drafter's header-exact config (the same fixture the loader
        # test uses) at the revision the shipped config names.
        _snapshot(hf, "nvidia/Muse-Spark-Open-816B-A42B-DFlash2",
                  json.loads((ROOT / "rust/crates/cuteafd-daemon/src/families/muse_spark/fixtures"
                              "/drafters/nvidia.json").read_text()),
                  "22e2669e4c60689f9bff0749a34d9d8e59ce7cd6")
    if family_config.get("model_type") == "glm5_next" and (extra_env or {}).get("STUB_REAL_PLANNER"):
        # Split DFlash admission reads the draft config and tensor headers.
        cache = "models--incoai--GLM-5.3-Flash-DFlash2"
        staged = hf / "hub" / cache
        if not staged.exists():
            source = Path(extra_env["STUB_REAL_HF_HOME"]) / "hub" / cache
            staged.symlink_to(source.resolve(strict=True), target_is_directory=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Launcher tests model an idle host, independent of real API listeners.
    (bin_dir / "ss").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "ss").chmod(0o755)
    if native_fixture is None and wip:
        native_fixture = _build_wip_native_fixture(tmp_path / 'fixture-native.so')
    audio_backend = ("pcm-bf16-aot-v1" if family_config.get("model_type") == "muse_spark" else
                     "mimo_audio_fp32_v1/cuda13000/cufft12000/cublas13.0.0/cute_aot_sm121/export" + "cd" * 32)
    stub_log = serialized_stub_log(tmp_path / "stub-stderr.lock")
    for tool in ("docker", "ssh", "nest") if with_nest else ("docker", "ssh"):
        # Serialize stub stderr logging with flock: concurrent worker legs
        # share one stderr fd, and bash's printf builtin flushes stdio across
        # multiple write(2) calls for multiline args (declare -f) or long
        # lines (2016 B on Homebrew bash 5.3.20, 4096 B on system bash).
        (bin_dir / tool).write_text('#!/usr/bin/env bash\n' + stub_log
                                    + ('case "$*" in *"python3 -I -"*) echo ' + repr(json.dumps({"bytes": 124211863552, "boot_id": "fixture", "age_seconds": 0, "cached": False})) + '; exit 0 ;; esac\n' if tool == "ssh" else '')
                                    + ('case "$*" in *"docker run --rm"*"python3"*) exit 2 ;; esac\n'
                                       if preflight_error and tool == "ssh" else '') +
                                    'case "$*" in *"docker logs"*) echo "${STUB_WORKER_READY:-worker bootstrap ready}"; echo "vision encoder ready"; '
                                    'printf "audio encoder ready \\033[3mbackend\\033[0m\\033[2m=\\033[0m%s\\n" '
                                    '"${STUB_AUDIO_BACKEND:-' + audio_backend + '}" ;; esac\n' +
                                    ('case "$*" in image\\ inspect*) echo test-pin ;; '
                                     'cp\\ *) dst="${@: -1}"; mkdir -p "$dst"; '
                                     'touch "$dst/cuteafd" "$dst/release-entrypoint.sh"; '
                                     f'cp {shlex.quote(str(native_fixture))} "$dst/libcuteafd_native.so"; '
                                     'if [[ "$2" == *verify-sparkinfer-source.py ]]; then printf "print(42)\\n" > "$dst/verify-sparkinfer-source.py"; fi ;; esac\n'
                                     if tool == "docker" and wip else '') +
                                    (f"case \"$*\" in *\"cuteafd plan\"*) echo '{{\"spark_ranks\":{preferred_ranks}}}' ;; esac\n"
                                     if tool == "docker" and preferred_ranks is not None and encoder_plan is None else '') +
                                    ('case "$*" in *"cuteafd plan"*) n=1; prev=""; for a in "$@"; do '
                                     '[[ "$prev" != --spark-ranks ]] || n="$a"; prev="$a"; done; '
                                     'printf \'{"spark_ranks":%s}\\n\' "$n" ;; esac\n'
                                     if tool == "docker" and preferred_ranks is None and encoder_plan is None and not native_v41 else '') +
                                    (f"case \"$*\" in *\"cuteafd plan\"*) printf '%s\\n' '{json.dumps(encoder_plan)}' ;; esac\n"
                                     if tool == "docker" and encoder_plan is not None else '') +
                                    ("case \"$*\" in top*) printf '%s\\n' PID " +
                                     " ".join(map(str, container_pids)) + " ;; esac\n"
                                     if tool == "docker" and container_pids else '') +
                                    (f"case \"$*\" in inspect*) echo '[\"serve-qwen4\",\"--peers\",\"{previous_peers}\"]' ;; esac\n"
                                     if tool == "docker" and previous_peers is not None else ''))
        if tool == "ssh" and execute_workers:
            with (bin_dir / tool).open("a") as stream:
                stream.write('if [[ "$*" == *"release_hub_mounts ()"* ]]; then while [[ "$1" == -* ]]; do shift 2; done; shift; command="$*"; '
                             'if [[ -n "${STUB_REMOTE_HF_HOME:-}" ]]; then command="${command//${HF_HOME}/${STUB_REMOTE_HF_HOME}}"; fi; '
                             'exec bash -c "$command"; fi\n')
        if tool == "ssh" and native_v41:
            with (bin_dir / tool).open("a") as stream:
                stream.write('case "$*" in *spark_tp_roles*|*"python3 -"*"tp"[1-8]*) echo "${STUB_SPARK_ROLES:-tp2}" ;; *"docker container inspect"*) exit 1 ;; esac\n')
        if tool == "docker":
            stub = (bin_dir / tool).read_text()
            intercept = ('case "$*" in *" plan "*"--resolve-settings-only"*|*" plan "*"--deployment"*) exec python3 "$STUB_DEPLOYMENT" "$@" ;; '
                         'inspect*State.Status*) echo running; exit 0 ;; esac\n')
            if native_fixture is not None and not wip:
                intercept += ('case "$*" in *"python3"*"/opt/cuteafd/lib/libcuteafd_native.so RELEASE"*) '
                              'while [[ $1 != /opt/cuteafd/lib/libcuteafd_native.so ]]; do shift; done; shift; '
                              f'exec python3 - {shlex.quote(str(native_fixture))} "$@" ;; esac\n')
            if probe_fails:
                # A slot binary that predates the family's serve command rejects it.
                intercept += 'case "$*" in *"/opt/cuteafd-serve-probe"*) exit 2 ;; esac\n'
            stub = stub.replace('case "$*" in', intercept + 'case "$*" in', 1)
            if native_v41:
                stub += ('case "$*" in container\\ inspect*|inspect\\ *) ' + ('if [[ "$*" == *-wip* ]]; then exit 0; else exit 1; fi' if wip else 'exit 1') + ' ;; image\\ inspect*) echo test-pin ;; esac\n'
                         'case "$*" in *"cuteafd plan"*) printf \'{"spark_ranks":%s,"prefill_unit_rows":4096,"prefill_waves":1,"prefill_span_rows":4096}\\n\' '
                         '"$STUB_SPARK_COUNT" ;; esac\n')
            if program_manifest is None:
                stub += 'case "$*" in *"PROGRAMS.json"*) exit 1 ;; esac\n'
            else:
                manifest_path = tmp_path / "PROGRAMS.json"
                manifest_path.write_text(json.dumps(program_manifest))
                stub += '''case "$*" in *"PROGRAMS.json"*)
while [[ $1 != -c ]]; do shift; done
code="${2//\\/opt\\/cuteafd\\/share\\/PROGRAMS.json/$STUB_PROGRAMS}"
shift 2
exec python3 -c "$code" "$@"
;; esac
'''
            (bin_dir / tool).write_text(stub)
        (bin_dir / tool).chmod(0o755)
    (bin_dir / "curl").write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' \'{"data":[{"id":"test/model"}]}\'\n')
    (bin_dir / "curl").chmod(0o755)
    from launcher_sandbox import fake_gpus, fake_nvidia_smi
    fake_nvidia_smi(bin_dir)
    if physical_gpus is None:
        physical_gpus = (0,) if native_v41 else (0, 1)
    gpus = fake_gpus(max(physical_gpus) + 1, gpu_total_mib, gpu_free_mib, busy_gpus,
                     tuple((0, pid, mib) for pid, mib in gpu_allocations))
    gpus = [gpu for gpu in gpus if gpu["index"] in physical_gpus]
    if native_v41:
        (bin_dir / "curl").write_text(
            '#!/usr/bin/env bash\nprintf \'{"object":"list","data":[{"id":"%s"}]}\\n\' '
            '"${STUB_SERVED_MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash}"\n')
    deployment_stub = tmp_path / "deployment-stub.py"
    import inspect
    from launcher_sandbox import fake_resolved_settings
    deployment_stub.write_text(inspect.getsource(fake_resolved_settings) + "\n" + """import json, os, re, subprocess, sys
args = sys.argv[1:]
if "--resolve-settings-only" in args:
    from pathlib import Path
    hf = Path(os.environ["HF_HOME"])
    checkpoint = json.loads(os.environ["STUB_CHECKPOINT"])
    if "/run/cuteafd-p3d-kv-check.config" in args:
        source = next(a.split(":")[0] for a in args if a.endswith(":/run/cuteafd-p3d-kv-check.config:ro"))
        named = dict(line.split("=", 1) for line in Path(source).read_text().splitlines() if "=" in line)
        model_type = checkpoint.get("model_type","")
        draft = named.get("DRAFT_KV_CACHE")
        drafter = args[args.index("--speculator") + 1]
        if draft == "i4" or (draft == "i8" and drafter == "mtp"):
            print("Error: unsupported DRAFT_KV_CACHE",file=sys.stderr)
            sys.exit(2)
        print(json.dumps(dict(speculator="off")))
        sys.exit(0)
    if "/run/cuteafd-kv-check.config" in args:
        # The launcher's early record check, like the Rust resolver: GLM 5.3 and ML4 serve
        # every record (MlaKvLayout::glm), GLM Flash fp8, bf16, i8 and i4 (MlaKvLayout::glm_flash), Kimi also
        # bf16 and integer records on qualified setups (MlaKvLayout::kimi + KvFormats::require_qualified_setup),
        # Hy4-flash serves matched fp8/fp8, bf16/bf16, and the 4 qualified integer pairs (HY4_FLASH_K2_MLA_KV_SERVING),
        # and Hy4 serves fp8, bf16 and integer records on qualified setups (HY4_K2_MLA_KV_SERVING);
        # every other record is refused unless the fixture says this build serves its K2 lane.
        source = next(a.split(":")[0] for a in args if a.endswith(":/run/cuteafd-kv-check.config:ro"))
        named = dict(line.split("=", 1) for line in Path(source).read_text().splitlines() if "=" in line)
        family = {"glm_moe_dsa": "glm5", "glm5_next": "glm5_flash", "mistral_large4": "mistral_large4",
                  "kimi_k3": "kimi_k3", "kimi_k31": "kimi_k3", "hy_v4_vl": "hy4",
                  "hy_v4_flash": "hy4_flash"}[checkpoint.get("model_type", "")]
        glm = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")
        served = {"glm5": glm, "mistral_large4": glm,
                  "glm5_flash": ("fp8", "bf16", "i8", "i4"),
                  "kimi_k3": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
                  "hy4_flash": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
                  "hy4": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")}.get(family, ("fp8", "bf16"))
        if family in ("glm5", "mistral_large4") and os.environ.get("STUB_NO_RECORD_PROGRAMS"):  # check_record_programs
            print(f"Error: {family} {named}: needs the missing coordinator export", file=sys.stderr)
            sys.exit(2)
        kv_named = {k: v for k, v in named.items() if k.endswith("_KV_CACHE")}
        refused = [f"{k}={v}" for k, v in kv_named.items() if v not in served]
        if refused and not os.environ.get("STUB_K2_KERNELS"):
            print(f"Error: {family} {' '.join(refused)}: MLA KV cache needs the K2 kernels", file=sys.stderr)
            sys.exit(2)
        # check_view_record_writer, for the core view the launcher passes.
        mla = named.get("MLA_KV_CACHE", "fp8")
        if family == "glm5" and mla != "fp8" and os.environ.get("STUB_FP8_ATTENTION_VIEW") == named["CORE_VIEW"]:
            print(f"Error: GLM 5.3 checkpoint test/model has FP8 attention weights, and {mla} KV "
                  "isn't available with them yet: use MLA_KV_CACHE=fp8", file=sys.stderr)
            sys.exit(2)
        # check_ml4_drafter, with the launch's own speculator and TP2 choice.
        if family == "mistral_large4" and named.get("DRAFT_KV_CACHE") != "fp8" and os.environ.get("STUB_BAD_ML4_DRAFTER"):
            final = [args[args.index("--speculator") + 1], named["TP2_DFLASH"]]
            if final == os.environ["STUB_BAD_ML4_DRAFTER"].split():
                print(f"Error: Mistral Large 4 {named['DRAFT_KV_CACHE']} drafter records: bad params.json", file=sys.stderr)
                sys.exit(2)
        if family == "kimi_k3":
            spec = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
            drafter_snap = args[args.index("--drafter-snapshot") + 1] if "--drafter-snapshot" in args else None
            draft_val = named.get("DRAFT_KV_CACHE", "fp8")
            draft_is_block = False
            if spec != "off" and drafter_snap:
                dcfg_path = Path(drafter_snap) / "config.json"
                if dcfg_path.is_file():
                    dcfg = json.loads(dcfg_path.read_text())
                    draft_is_block = (dcfg.get("speculators_model_type") == "dspark"
                        or "dspark" in str(dcfg.get("model_type", "")).lower())
            elif spec == "dspark":
                draft_is_block = True
            if spec != "off" and draft_is_block and draft_val not in ("fp8", "bf16"):
                print(f"Error: Kimi block dSpark rings are GQA planes (bf16, fp8): DRAFT_KV_CACHE={draft_val} names MLA drafter records", file=sys.stderr)
                sys.exit(2)
            kv_parts = []
            if named.get("MLA_KV_CACHE", "fp8") not in ("fp8", "bf16"):
                kv_parts.append(f"MLA_KV_CACHE={named['MLA_KV_CACHE']}")
            if spec != "off" and not draft_is_block and draft_val not in ("fp8", "bf16"):
                kv_parts.append(f"DRAFT_KV_CACHE={draft_val}")
            if kv_parts:
                kv_label = ", ".join(kv_parts)
                rtx = int(named.get("RTX_GPUS", "2"))
                att = named.get("ATTENTION_PLACEMENT", "auto")
                if att == "auto":
                    att = "context" if rtx == 2 else "layers"
                raw_rows = named.get("DECODE_ROWS", "auto")
                drows = 64 if raw_rows in ("", "auto") else int(raw_rows)
                is_k31 = checkpoint.get("model_type") == "kimi_k31"
                model_id = args[args.index("--checkpoint-model-id") + 1] if "--checkpoint-model-id" in args else ""
                has_split_core = (named.get("CORE_VIEW", "original") != "original" or "Core-K6" in model_id)
                if drows > 64:
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested with DECODE_ROWS={drows} (max 64)", file=sys.stderr)
                    sys.exit(2)
                if rtx == 2 and att != "context":
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested on 2 RTX GPUs with ATTENTION_PLACEMENT={att}", file=sys.stderr)
                    sys.exit(2)
                if not is_k31 and rtx == 1:
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested on 1 RTX GPU with Kimi K3 dense (RTX_GPUS=1)", file=sys.stderr)
                    sys.exit(2)
                if not is_k31 and not has_split_core:
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested with Kimi K3 original BF16 core (has_split_core=false)", file=sys.stderr)
                    sys.exit(2)
        if family in ("hy4_flash", "hy4"):
            plan_idx = args.index("plan") if "plan" in args else -1
            snap_dir = Path(args[plan_idx + 1]) if plan_idx >= 0 and plan_idx + 1 < len(args) else None
            view_name = named.get("CORE_VIEW", "original")
            cfg_file = {"k8-compact": "config.k8.json", "k6-compact": "config.k6.json"}.get(view_name, "config.json")
            selected_ckpt = checkpoint
            if snap_dir is not None and (snap_dir / cfg_file).is_file():
                try:
                    selected_ckpt = json.loads((snap_dir / cfg_file).read_text())
                except Exception as exc:
                    print(f"Error: parsing selected CORE_VIEW={view_name} config {cfg_file}: {exc}", file=sys.stderr)
                    sys.exit(2)
            elif snap_dir is not None and view_name in ("k8-compact", "k6-compact"):
                print(f"Error: selecting CORE_VIEW={view_name}: {cfg_file} missing", file=sys.stderr)
                sys.exit(2)
        if family == "hy4_flash":
            mla = named.get("MLA_KV_CACHE", "i8")
            swa = named.get("SWA_KV_CACHE", "i8")
            mla_int = mla in ("i8", "i8:i8", "i4", "i4:i8")
            swa_int = swa == "i8"
            if swa == "fp8" and mla != "fp8":
                print("Error: hy4_flash SWA_KV_CACHE=fp8 is only the MLA layers' own FP8 record", file=sys.stderr)
                sys.exit(2)
            if mla_int != swa_int:
                print("Error: hy4_flash integer KV requires integer records on both MLA and SWA layers", file=sys.stderr)
                sys.exit(2)
            if (not mla_int and not swa_int) and swa != mla:
                print("Error: hy4_flash non-integer sliding-window layers must match MLA_KV_CACHE", file=sys.stderr)
                sys.exit(2)
            rtx = int(named.get("RTX_GPUS", "1"))
            att = named.get("ATTENTION_PLACEMENT", "auto")
            spec = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
            tp2 = named.get("TP2_DFLASH", "on" if rtx == 2 and spec == "dfly2" else "off")
            raw_rows = named.get("DECODE_ROWS", "auto")
            drows = 64 if raw_rows in ("", "auto") else int(raw_rows)
            conc = int(named.get("CONCURRENCY", "16"))
            if rtx == 1 and att in ("context", "layers"):
                print(f"Error: Hy4-flash attention placement refused: {att} requires two coordinator GPUs with peer access", file=sys.stderr)
                sys.exit(2)
            if drows > 128:
                print(f"Error: --decode-rows {drows} exceeds hy4_flash program capacity 128", file=sys.stderr)
                sys.exit(2)
            if drows < conc:
                print(f"Error: --decode-rows {drows} is smaller than lane member count {conc}", file=sys.stderr)
                sys.exit(2)
            if spec == "dfly2":
                if selected_ckpt.get("dfly_num_hidden_layers") != 5:
                    print("Error: Hy4-flash SPECULATOR=dfly2 requires a bundled DFly2 drafter in the selected view config", file=sys.stderr)
                    sys.exit(2)
                if selected_ckpt.get("dfly_context_local_window") not in (None, 0):
                    print("Error: Hy4 DFly2 requires shared full recall, slot0 fusion and hidden correction", file=sys.stderr)
                    sys.exit(2)
            if mla_int or swa_int:
                if rtx == 2 and att in ("heads", "layers"):
                    print(f"Error: hy4_flash integer KV is not qualified with 2-GPU ATTENTION_PLACEMENT={att}", file=sys.stderr)
                    sys.exit(2)
                if rtx == 2 and spec == "dfly2" and tp2 == "off":
                    print(f"Error: hy4_flash 2-GPU integer KV (MLA_KV_CACHE={mla}, SWA_KV_CACHE={swa}) with DFly2 does not support TP2_DFLASH=off", file=sys.stderr)
                    sys.exit(2)
                if os.environ.get("STUB_HY4F_MISSING_PROGRAMS"):
                    print(f"Error: this build has no Hy4-flash programs for the selected KV records: missing hy4f_mla_dsa_decode_{mla.replace(':', '_')}", file=sys.stderr)
                    sys.exit(2)
                if os.environ.get("STUB_HY4F_MISSING_DRAFT_PROGRAMS") and spec == "dfly2":
                    pfx = "hy4f2" if (rtx == 2 and tp2 == "on") else "hy4f"
                    print(f"Error: this build has no Hy4-flash programs for the selected KV records: missing {pfx}_draft_attention_{mla.replace(':', '_')}", file=sys.stderr)
                    sys.exit(2)
        mla = named.get("MLA_KV_CACHE", "")
        if family == "hy4" and mla not in ("", "fp8", "bf16"):
            rtx = int(named.get("RTX_GPUS", "1"))
            att = named.get("ATTENTION_PLACEMENT", "auto")
            spec = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
            tp2 = named.get("TP2_DFLASH", "on" if rtx == 2 and spec == "dfly2" else "off")
            raw_rows = named.get("DECODE_ROWS", "auto")
            drows = 64 if raw_rows in ("", "auto") else int(raw_rows)
            conc = int(named.get("CONCURRENCY", "16"))
            if rtx == 1 and att in ("context", "layers"):
                print(f"Error: Hy4 attention placement refused: {att} requires two coordinator GPUs with peer access", file=sys.stderr)
                sys.exit(2)
            if drows > 128:
                print(f"Error: --decode-rows {drows} exceeds hy4 program capacity 128", file=sys.stderr)
                sys.exit(2)
            if drows < conc:
                print(f"Error: --decode-rows {drows} is smaller than lane member count {conc}", file=sys.stderr)
                sys.exit(2)
            if spec == "dfly2":
                if selected_ckpt.get("dfly_num_hidden_layers") != 5:
                    print("Error: Hy4 SPECULATOR=dfly2 requires a bundled DFly2 drafter in the selected view config", file=sys.stderr)
                    sys.exit(2)
                if selected_ckpt.get("dfly_context_local_window") not in (None, 0):
                    print("Error: Hy4 DFly2 requires shared full recall, dense MLP, causal attention, slot0 fusion, and hidden correction", file=sys.stderr)
                    sys.exit(2)
            if rtx == 2 and att in ("heads", "layers"):
                print(f"Error: Hy4 2-GPU integer MLA_KV_CACHE={mla} does not support ATTENTION_PLACEMENT={att}", file=sys.stderr)
                sys.exit(2)
            if rtx == 2 and spec == "dfly2" and tp2 == "off":
                print(f"Error: Hy4 2-GPU integer MLA_KV_CACHE={mla} with DFly2 does not support TP2_DFLASH=off", file=sys.stderr)
                sys.exit(2)
            if os.environ.get("STUB_HY4_MISSING_PROGRAMS"):
                print(f"Error: this build has no Hy4 programs for the selected KV records: missing hy4_mla_dsa_decode_{mla.replace(':', '_')}", file=sys.stderr)
                sys.exit(2)
            if os.environ.get("STUB_HY4_MISSING_DRAFT_PROGRAMS") and spec == "dfly2":
                pfx = "hy42" if (rtx == 2 and tp2 == "on") else "hy4"
                print(f"Error: this build has no Hy4 programs for the selected KV records: missing {pfx}_draft_attention_{mla.replace(':', '_')}", file=sys.stderr)
                sys.exit(2)
        print(json.dumps(dict(speculator="off")))
        sys.exit(0)
    if checkpoint.get("model_type", "") in ("kimi_k3", "kimi_k31"):
        selected = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
        if selected == "auto":
            def option(flag, default): return args[args.index(flag) + 1] if flag in args else default
            qualified = (option("--checkpoint-model-id", "") == "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC"
                and option("--rtx", "1") in ("1", "2") and option("--core-view", "original") in ("original", "k6-compact")
                and option("--mla-kv-cache", "fp8") == "fp8" and option("--draft-kv-cache", "fp8") in ("fp8", "bf16"))
            selected = "dspark" if qualified else "off"
        if selected not in ("off", "dflash2", "dspark"):
            print(f"SPECULATOR={selected} does not apply to kimi_k3", file=sys.stderr)
            sys.exit(2)
        print(json.dumps(dict(speculator=selected, default_drafter="Inferact/Kimi-K3.1-Pro-DSpark",
            default_drafter_revision="c197a09072916cf63172df2d9d4baef0b77ed83a")))
        sys.exit(0)
    if checkpoint.get("model_type", "").startswith("mimo"):
        selected = "off"
        if (Path(os.environ["STUB_CONFIG_PATH"]).parent / "dflash").is_dir():
            selected = "dflash2"
    else:
        selected = "dflash2" if (hf / "hub/models--incoai--GLM-5.3-Flash-DFlash2").is_dir() else "off"
    print(json.dumps(dict(speculator=selected, default_drafter="incoai/GLM-5.3-Flash-DFlash2")))
    sys.exit(0)
if os.environ.get("STUB_REAL_PLANNER"):
    # The stub runs on the host, so honor the container's bind namespace.
    binds = []
    for index, arg in enumerate(args[:-1]):
        if arg in ("-v", "--volume"):
            source, destination, *_ = args[index + 1].split(":")
            binds.append((source, destination.rstrip("/")))
    binds.sort(key=lambda bind: len(bind[1]), reverse=True)
    args = args[args.index("plan"):]
    for index, arg in enumerate(args):
        for source, destination in binds:
            if arg == destination or arg.startswith(destination + "/"):
                args[index] = source + arg[len(destination):]
                break
    args[1] = os.environ["STUB_REAL_SNAPSHOT"]
    args += ["--workspace-manifest", os.environ["STUB_REAL_PROGRAMS"],
             "--hf-home", os.environ["STUB_REAL_HF_HOME"]]
    result = subprocess.run([os.environ["STUB_REAL_PLANNER"], *args],
        capture_output=True, text=True, timeout=int(os.environ.get("STUB_REAL_PLANNER_TIMEOUT", "30")),
        env={**os.environ, "HF_HOME": os.environ["STUB_REAL_HF_HOME"]})
    open(os.environ["STUB_REAL_PLAN_OUTPUT"], "w").write(result.stdout)
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    sys.exit(result.returncode)
if os.environ.get("STUB_REAL_DEPLOYMENT"):
    with open(os.environ["STUB_REAL_DEPLOYMENT"]) as stream:
        deployment = json.load(stream)
    if os.environ.get("STUB_APPLY_CLI_SETTINGS") == "1":
        # The Rust fixture supplies the plan; the CLI normally adds resolved settings.
        resolved = fake_resolved_settings(args, deployment["family"], deployment["spark_ranks"])
        if deployment["family"] == "glm5_flash" and deployment.get("replay_records"):
            resolved["replay_records"]["value"] = deployment["replay_records"]
        deployment.setdefault("resolved_settings", resolved)
    print(json.dumps(deployment))
    sys.exit(0)
def value(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default
config = json.loads(os.environ["STUB_CHECKPOINT"])
config_path = os.environ["STUB_CONFIG_PATH"]
if value("--core-view") in ("k6-compact", "k8-compact"):
    bits = value("--core-view")[1]
    config_path = os.path.join(os.path.dirname(config_path), f"config.k{bits}.json")
described = subprocess.check_output([sys.executable, os.environ["STUB_FAMILY_READER"], config_path], text=True).split()
family, _, first, last = described
ranks = int(os.environ["STUB_PREFERRED_RANKS"] if os.environ["STUB_FORCE_PREFERRED"] else value("--spark-ranks", os.environ["STUB_PREFERRED_RANKS"]))
peers = value("--deployment-peers", "").split(",")[:ranks] if ranks else []
report = json.loads(os.environ["STUB_ENCODER_PLAN"])
report.update(spark_ranks=ranks)
if family == "mimo_v2":
    report["prefill_lanes"] = 3
gpus = int(value("--rtx", "1"))
if family in {"glm5_flash", "kimi_k3"}:
    report.setdefault("tp2_dflash", gpus == 2 and value("--speculator") == "dflash2"
        and value("--tp2-dflash", "true") == "true")
def size_bytes(text):
    match = re.fullmatch(r"([0-9]+(?:\\.[0-9]{1,6})?)(B|MB|GB|MiB|GiB)?", text)
    return int(float(match.group(1)) * {None: 1, "B": 1, "MB": 10**6, "GB": 10**9, "MiB": 2**20, "GiB": 2**30}[match.group(2)])
spark_capacity = size_bytes(value("--spark-memory-cap")) if value("--spark-memory-cap") else (
    report.get("spark_budget_bytes", 108 << 30) if family in {"kimi_k3", "step5"} else 108 << 30)
placement_ready = report.get("placement_supported", True) and report.get("fits", True)
shared = family in {"step5", "kimi_k3", "glm5", "glm5_flash", "deepseek_v4", "qwen4", "qwen4_moe", "mistral_large4"}
# The planner's fixed depth (prefill_waves::depth): three units with Sparks.
waves = int(value("--prefill-waves", "0")) or (1 if not (shared or family in {"ernie55_flash", "ergo"}) or ranks == 0 else 3)
if family == "mimo_v2":
    waves = 3
# ERNIE without Sparks takes the measured 2048-row dSpark unit; with Sparks it cuts the shared reserve.
unit = int(value("--prefill-rows", "0")) or (2048 if family == "ernie55_flash" and value("--speculator") == "dspark" and ranks == 0 else {1: 4096, 2: 4096, 3: 2752, 4: 2048}[waves])
span = int(value("--prefill-span-rows", "0")) or (16384 if family == "mimo_v2" else unit * waves)
default_lanes = ("2" if gpus >= 2 else "1") if family == "deepseek_v41" else "1"
decode_lanes = int(value("--decode-lanes", default_lanes))
if (family == "deepseek_v41" and decode_lanes not in (1, 2)) or (family != "deepseek_v41" and decode_lanes != 1):
    sys.exit("unsupported --decode-lanes for " + family)
if family in ("deepseek_v41", "mimo_v2") and int(value("--concurrency", "16")) == 1:
    decode_lanes = 1
raw_decode_rows = value("--decode-rows", "auto")
default_rows = 64
if family == "deepseek_v41" and gpus == 1 and decode_lanes == 1:
    default_rows = min(128, max(64, int(value("--concurrency", "16")) * (int(value("--draft-length", "7")) + 1)))
decode_rows = default_rows if raw_decode_rows in (None, "", "auto") else int(raw_decode_rows)
if decode_rows < 1:
    sys.exit("DECODE_ROWS must be auto or a positive integer")
if family == "glm5_flash" and gpus == 2 and decode_rows > 64:
    sys.exit("glm5_flash on 2 RTX GPUs supports DECODE_ROWS up to 64 (missing glmf2_*_m128)")
if family == "glm5_flash" and decode_rows > 128:
    sys.exit("glm5_flash on 1 RTX GPU supports DECODE_ROWS up to 128 (missing glmf_*_m256)")
if family == "minimax_m3" and decode_rows > 128:
    sys.exit("minimax_m3 supports DECODE_ROWS up to 128 (missing minimax_m3_*_m256)")
if family == "inkling2" and decode_rows > 128:
    sys.exit("inkling2 supports DECODE_ROWS up to 128 (missing inkling2_*_m256)")
if family == "inkling2_mini" and decode_rows > 128:
    sys.exit("inkling2_mini supports DECODE_ROWS up to 128 (missing inkling2_mini_*_m256)")
if family == "qwen4" and decode_rows > 128:
    sys.exit("qwen4 supports DECODE_ROWS up to 128 (missing qwen4_*_m256)")
if family == "muse_spark" and decode_rows > 128:
    sys.exit("muse_spark supports DECODE_ROWS up to 128 (missing wider decode admission)")
if family == "hy4_flash" and decode_rows > 128:
    sys.exit("hy4_flash supports DECODE_ROWS up to 128 (missing hy4f_*_m256)")
if family == "hy4" and decode_rows > 128:
    sys.exit("hy4 supports DECODE_ROWS up to 128 (missing hy4_*_m256)")
if family == "ernie55_flash" and decode_rows > 128:
    sys.exit("ernie55_flash supports DECODE_ROWS up to 128 (missing ernie55f_*_m256)")
if family not in ("deepseek_v41", "glm5_flash", "minimax_m3", "inkling2", "inkling2_mini", "kimi_k3", "qwen4", "muse_spark", "hy4_flash", "hy4", "ernie55_flash") and decode_rows > 64:
    sys.exit(f"{family} supports DECODE_ROWS up to 64 (missing {family}_*_m128)")
if family == "kimi_k3" and decode_rows > 128:
    sys.exit("kimi_k3 supports DECODE_ROWS up to 128 (missing kimi_k3_*_m256)")
report.update(prefill_unit_rows=unit, prefill_waves=waves, prefill_span_rows=span, prefill_transports=int(ranks > 0),
    decode_lanes=decode_lanes, decode_rows=decode_rows)
expert_world = int(report.get("spark_expert_world", ranks))
roles = report.get("spark_roles", [dict(rank=i, experts=i < expert_world, layers=[], encoder=None, audio_encoder=None, drafter=None) for i in range(ranks)])
for key, field in (("encoder", "encoder"), ("audio_encoder", "audio_encoder")):
    placement = report.get(key)
    if placement and placement["kind"]["kind"] == "spark":
        for rank in [placement["kind"]["rank"], *placement.get("replicas", [])]:
            next(role for role in roles if role["rank"] == rank)[field] = placement
ranks = len(roles)
report["spark_ranks"] = ranks
peers = peers[:expert_world]
requested_replay = value("--replay-records", "own")
resolved_replay = (
    ("shared" if gpus == 1 and int(value("--pool-tokens", "0") or 0) == 0 and expert_world > 0 else "own")
    if requested_replay == "auto"
    else requested_replay
)
if family == "glm5_flash":
    report["replay_records"] = resolved_replay
deployment = dict(encoder=report.get("encoder"), audio_encoder=report.get("audio_encoder"),
    encoder_plan_hash=report.get("encoder_plan_hash", "ab" * 32), spark_expert_world=expert_world,
    replay_records=report.get("replay_records"), spark_roles=roles, version=1, family=family, executable=family != "qwen3_5" and placement_ready, wip_launchable=placement_ready, rtx_gpus=gpus, spark_ranks=ranks,
    topology=dict(tp=expert_world), peers=peers,
    speculator=("mtp" if config.get("text_config", config).get("mtp_num_hidden_layers", 0) > 0
        else "off") if family == "qwen4" and value("--speculator") == "auto" else value("--speculator", "off"), prefill_unit_rows=unit, prefill_waves=waves, prefill_span_rows=span, prefill_reserve_rows=8192, decode_lanes=decode_lanes, decode_rows=decode_rows,
    admission=dict(kv_pool_size=value("--kv-pool-size"), memory_policy={}),
    spark_admission="coordinator_authoritative",
    launch=dict(family=family, first_expert_layer=int(first), last_expert_layer=None if last == "-1" else int(last)),
    artifact_requirements=dict(spark_tp_role=f"tp{expert_world}" if family == "deepseek_v41" and expert_world not in (0, 4) else None), report=report,
    memory_layout=dict(devices=[dict(kind="rtx", index=i, items=[dict(category="weights", bytes=int(os.environ["STUB_PLAN_RTX_BYTES"])),
                                                                 dict(category="kv", bytes=64 << 30)]) for i in range(gpus)] +
                               [dict(kind="spark", index=role["rank"], capacity_bytes=spark_capacity, worker_budget_bytes=spark_capacity, items=[]) for role in roles]))
deployment["resolved_settings"] = fake_resolved_settings(args, family, expert_world)
if family == "glm5_flash":
    deployment["replay_records"] = report["replay_records"] = deployment["resolved_settings"]["replay_records"]["value"]
deployment.update(json.loads(os.environ["STUB_DEPLOYMENT_OVERRIDES"]))
if deployment.get("wip_launchable") == "absent":
    deployment.pop("wip_launchable")
print(json.dumps(deployment))
""")
    config = repo / "f.config"
    initial_count = 0 if "EXPERT_BACKEND=local" in keys else 1
    config.write_text(f"MODEL_ID={model}\nSPARK_COUNT={initial_count}\n" + "".join(
        f"SPARK_{rank}_HOST=h{rank}\nSPARK_{rank}_LANE_A=10.0.0.{rank + 1}\n" for rank in range(8)) + keys)
    env = _launch_environment(tmp_path, {"HF_HOME": str(hf), "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "STUB_PROGRAMS": str(tmp_path / "PROGRAMS.json"), "STUB_SPARK_COUNT": str(exact_count),
           "STUB_DEPLOYMENT": str(deployment_stub), "STUB_CHECKPOINT": json.dumps(family_config), "STUB_MODEL_ID": model,
           "STUB_CONFIG_PATH": str(hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc") / "config.json"),
           "STUB_FAMILY_READER": str(repo / "scripts/lib/checkpoint-family.py"),
           "STUB_PREFERRED_RANKS": str(preferred_ranks if preferred_ranks is not None else 1),
           "STUB_FORCE_PREFERRED": "1" if preferred_ranks is not None and encoder_plan is None else "",
           "STUB_ENCODER_PLAN": json.dumps(encoder_plan or {"spark_ranks": exact_count}),
           "STUB_DEPLOYMENT_OVERRIDES": json.dumps(deployment_overrides or {}),
           "STUB_PLAN_RTX_BYTES": str(plan_rtx_bytes if plan_rtx_bytes is not None else 8 << 30),
           "FAKE_GPUS": json.dumps(gpus),
           **(extra_env or {})})
    if not with_nest:
        # Hide any nest the host has, keeping only the stub directory and the system tools.
        env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    _check_launch(env, tmp_path)
    # Capture through files, not pipes: the per-host worker legs print
    # concurrently, and a pipe capture also loses a writer that is a moment
    # behind the launcher when it exits.
    stdout_path, stderr_path = tmp_path / "launch.stdout", tmp_path / "launch.stderr"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        completed = _run_launcher(["bash", str(repo / "run.sh" if root_launcher else repo / "scripts" / "launch" / "run-family.sh"), "--config", str(config),
                                   *(["--restart"] if restart else []), *extra_args],
                                  env=env, stdout=stdout, stderr=stderr)

    def read(path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")

    # V4.1 launches its experts through a heredoc (the command line is stdin, so
    # it prints no worker argv); every other family prints one per host.
    active_count = len(encoder_plan.get("spark_roles", range(exact_count))) if encoder_plan else exact_count
    expected = 0 if native_v41 or completed.returncode else active_count
    deadline = time.monotonic() + 10
    while True:
        text = read(stderr_path)
        if text.count("cuteafd expertd-native") >= expected or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return subprocess.CompletedProcess(completed.args, completed.returncode, read(stdout_path), text)


def capture_native_exlr8_launch(snapshot: Path, deployment_path: Path, temporary: Path) -> None:
    """Pass the real native plan through the launcher; stub only hardware and payloads."""
    deployment = json.loads(deployment_path.read_text())
    config = json.loads((snapshot / "config.json").read_text())
    ranks, gpus = deployment["spark_ranks"], deployment["rtx_gpus"]
    keys = (f"SPARK_COUNT={ranks}\nRTX_GPUS={gpus}\nSPECULATOR={deployment['speculator']}\n"
            f"VISION={deployment['report']['vision']}\nAUDIO=off\n"
            f"EXLR8_MANIFEST={deployment['exlr8']['manifest']}\n"
            f"ATTENTION_PLACEMENT={'context' if gpus == 2 else 'heads'}\n")
    if deployment["speculator"] == "dflash2":
        keys += "SPECULATOR_MODEL_ID=incoai/GLM-5.3-DFlash2\n"
    keys += "".join(f"SPARK_{rank}_HOST=worker-{rank}\nSPARK_{rank}_LANE_A=192.0.2.{rank + 1}\n"
                    for rank in range(ranks))
    result = _family_launch_result(temporary, config, "test/glm53-exlr8", keys,
        physical_gpus=tuple(range(gpus)), root_launcher=True, extra_args=("--wip", "native-budget-test"),
        extra_env={"STUB_REAL_DEPLOYMENT": str(deployment_path), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if "cuteafd expertd-native" in line]
    assert len(workers) == ranks, result.stderr
    devices = {device["index"]: device for device in deployment["memory_layout"]["devices"]
               if device["kind"] == "spark"}
    for rank, worker in enumerate(sorted(workers, key=lambda w: int(w[w.index("--rank") + 1]))):
        assert worker[worker.index("--world") + 1] == str(ranks)
        assert int(worker[worker.index("--device-budget-bytes") + 1]) == devices[rank]["worker_budget_bytes"]


def _assert_real_deployment_ledger(deployment: dict) -> None:
    """One physical device owns one allocation ceiling and one copy of each tower."""
    devices = deployment["memory_layout"]["devices"]
    identities = [(device["kind"], device["index"]) for device in devices]
    assert len(identities) == len(set(identities)), ("duplicate device ledger", devices)
    for role in deployment["spark_roles"]:
        matches = [device for device in devices
                   if device["kind"] == "spark" and device["index"] == role["rank"]]
        assert len(matches) == 1, ("missing Spark role ledger", role, devices)
        device = matches[0]
        ceiling = device.get("worker_budget_bytes")
        assert type(ceiling) is int and ceiling > 0, ("missing Spark allocation ceiling", device)
        for field, prefix in (("encoder", "vision"), ("audio_encoder", "audio")):
            placement = role.get(field)
            if placement is None:
                continue
            if prefix == "vision":
                assert not any(item["group"] in ("vision weights", "vision tower") for item in device["items"]), (role, device)
            weight_groups = ("vision packed weight arena",) if prefix == "vision" else ("audio weights", "audio tower")
            weights = [item for item in device["items"] if item["group"] in weight_groups]
            scratch = [item for item in device["items"] if item["group"] == f"{prefix} scratch"]
            overhead = [item for item in device["items"] if item["group"] == f"{prefix} CUDA overhead"]
            assert len(weights) == 1 and weights[0]["bytes"] == placement["weights"], (role, device)
            # V4.1 splits measured CUDA overhead out of its scratch reservation.
            assert len(scratch) == 1 and len(overhead) <= 1, (role, device)
            assert sum(item["bytes"] for item in scratch + overhead) == placement["scratch"], (role, device)


def _read_real_deployment(path: Path) -> dict:
    deployment = json.loads(path.read_text())
    _assert_real_deployment_ledger(deployment)
    return deployment


def test_real_deployment_ledger_accepts_shared_tower_expert_rank():
    _assert_real_deployment_ledger(_shared_tower_expert_deployment())


def _shared_tower_expert_deployment() -> dict:
    return {"spark_roles": [{"rank": 2, "experts": True,
                            "encoder": {"weights": 20, "scratch": 8}}],
            "memory_layout": {"devices": [{"kind": "spark", "index": 2,
                "worker_budget_bytes": 100, "items": [
                    {"group": "routed_expert", "bytes": 30},
                    {"group": "vision packed weight arena", "bytes": 20},
                    {"group": "vision scratch", "bytes": 6},
                    {"group": "vision CUDA overhead", "bytes": 2}]}]}}


@pytest.mark.parametrize("defect", ["duplicate_device", "missing_device", "missing_ceiling",
                                  "duplicate_weights", "duplicate_scratch", "wrong_scratch", "legacy_weights", "legacy_tower", "wrong_weights"])
def test_real_deployment_ledger_rejects_inconsistent_physical_owners(defect):
    deployment = _shared_tower_expert_deployment()
    devices = deployment["memory_layout"]["devices"]
    device = devices[0]
    if defect == "duplicate_device":
        devices.append(device.copy())
    elif defect == "missing_device":
        devices.clear()
    elif defect == "missing_ceiling":
        device["worker_budget_bytes"] = 0
    elif defect == "duplicate_weights":
        device["items"].append(device["items"][1].copy())
    elif defect == "duplicate_scratch":
        device["items"].append(device["items"][2].copy())
    elif defect in ("legacy_weights", "legacy_tower"):
        device["items"][1]["group"] = "vision weights" if defect == "legacy_weights" else "vision tower"
    elif defect == "wrong_weights":
        device["items"][1]["bytes"] += 1
    else:
        device["items"][2]["bytes"] += 1
    with pytest.raises(AssertionError):
        _assert_real_deployment_ledger(deployment)


def _capture_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                 programs: Path, hf_home: Path, temporary: Path,
                                 model: str, family: str) -> tuple:
    """Shipped config -> real launcher argv -> real CPU contract admission.

    Fakes only hardware and execution: the planner reads the actual snapshot,
    drafter and exporter metadata, not a canned deployment response.
    """
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        model, keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == family, deployment
    assert deployment["spark_ranks"] == int(config["SPARK_COUNT"]), deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # Numeric contexts pin a floor; automatic context follows admitted capacity.
    declared = config.get("MAX_CONTEXT_TOKENS", "auto") or "auto"
    if declared != "auto":
        assert deployment["memory_layout"]["pool_tokens"] >= int(declared), deployment
    assert deployment["report"]["placement_supported"], deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr
    return result, deployment


def capture_resolver_config_parity(snapshot: Path, example: Path, binary: Path,
                                   programs: Path, hf_home: Path, temporary: Path,
                                   *, native_fixture: Path | None = None,
                                   plan_timeout: int = 30) -> None:
    """Real launcher and direct config plan, identical explicit device inputs."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    hub = temporary / "hf/hub"
    hub.mkdir(parents=True)
    for model in (config.get("SPECULATOR_MODEL_ID"), "incoai/GLM-5.3-Flash-DFlash2",
                  "incoai/GLM-5.3-DFlash2", "nvidia/Muse-Spark-Open-816B-A42B-DFlash2",
                  "Inferact/Kimi-K3.1-Pro-DSpark", "incoai/Inkling-2-Mini-DFlash2"):
        if model:
            cache = "models--" + model.replace("/", "--")
            source = hf_home / "hub" / cache
            if source.is_dir() and not (hub / cache).exists():
                (hub / cache).symlink_to(source.resolve(), target_is_directory=True)
    keys = _real_planner_keys(raw)
    if "API_KEY_FILE" not in config and "ADDR" not in config:
        key = temporary / "api-key"
        key.write_text("fixture-key\n")
        keys += f"API_KEY_FILE={key}\n"
    output = temporary / "resolver-deployment.json"
    identity = config.get("MODEL_ID", "test/resolver-parity")
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        identity, keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        cuda_total_bytes=101_973_491_712, gpu_free_mib=98304,
        native_fixture=native_fixture,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off",
            "STUB_REAL_PLANNER_TIMEOUT": str(plan_timeout),
            "STUB_SPARK_ROLES": f"tp{config['SPARK_COUNT']}",
            "STUB_SERVED_MODEL_ID": identity})
    assert result.returncode == 0, result.stderr
    launched = _read_real_deployment(output)
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if " plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    argv = plans[0]
    direct = subprocess.run([str(binary), "plan", str(snapshot), "--deployment", "--config", str(example),
        "--hf-home", str(hf_home), "--workspace-manifest", str(programs),
        "--gpu-memory-cap", argv[argv.index("--gpu-memory-cap") + 1],
        *(["--spark-memory-samples", json.dumps(launched["spark_memory_measurements"])]
          if "--spark-memory-samples" in argv else [])],
        capture_output=True, text=True, timeout=plan_timeout, env={**os.environ, "HF_HOME": str(hf_home)})
    assert direct.returncode == 0, direct.stderr
    planned = json.loads(direct.stdout)
    for key in launched["resolved_settings"]:
        assert launched["resolved_settings"][key]["value"] == planned["resolved_settings"][key]["value"], (example.name, key, launched["resolved_settings"], planned["resolved_settings"])
    assert launched["report"]["fits"] == planned["report"]["fits"], example.name
    def onboard(value):
        return (value.get("estimated_placement") or {}).get("onboard_layers", value["report"].get("onboard_layers"))
    assert onboard(launched) == onboard(planned), (example.name, onboard(launched), onboard(planned))
    assert launched["memory_layout"]["pool_tokens"] == planned["memory_layout"]["pool_tokens"], (example.name, launched["memory_layout"]["pool_tokens"], planned["memory_layout"]["pool_tokens"])
    if example.name == "glm53-flash-exlr8-k4-min.config":
        assert onboard(planned) == 18, planned
        assert planned["memory_layout"]["pool_tokens"] >= 2_097_152, planned
        assert planned["resolved_settings"]["index_cache"]["value"] == "compact"


def capture_resolver_config_parity_batch(manifest_path: Path, binary: Path,
                                         programs: Path, hf_home: Path,
                                         temporary: Path, workers: int) -> None:
    """Run capture_resolver_config_parity across all live example configs once per process.

    Reuses one read-only launcher template cache and one compiled dummy WIP native fixture
    across isolated per-config sandboxes, parallelized up to `workers` subprocess lanes.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import sys
    import launcher_sandbox

    cases = json.loads(manifest_path.read_text())
    if not cases:
        return
    templates = temporary / "sandbox-templates"
    templates.mkdir(parents=True, exist_ok=True)
    launcher_sandbox.configure(templates)
    shared_native = _build_wip_native_fixture(temporary / "fixture-native.so")

    # Schedule heaviest families first (longest-processing-time-first) to avoid tail stalls.
    heavy_prefixes = ("kimi-", "step5-", "muse-", "glm53-", "deepseek-", "v41-", "hy4-", "mistral-")
    def priority(item: tuple[int, dict]) -> tuple[int, str]:
        name = Path(item[1]["example"]).name
        rank = next((i for i, p in enumerate(heavy_prefixes) if name.startswith(p)), len(heavy_prefixes))
        return (rank, name)

    ordered = sorted(enumerate(cases), key=priority)
    plan_timeout = 60 if workers > 1 else 30

    def run_case(index: int, entry: dict) -> tuple[str, float]:
        case_dir = temporary / f"case-{index}"
        case_dir.mkdir(parents=True, exist_ok=True)
        example = Path(entry["example"])
        snapshot = Path(entry["snapshot"])
        started = time.monotonic()
        capture_resolver_config_parity(
            snapshot, example, binary, programs, hf_home, case_dir,
            native_fixture=shared_native, plan_timeout=plan_timeout,
        )
        return example.name, time.monotonic() - started

    if workers <= 1:
        for index, entry in ordered:
            name, elapsed = run_case(index, entry)
            print(f"resolver parity: {name} ({elapsed:.2f}s)", file=sys.stderr)
        return

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_case, index, entry): Path(entry["example"]).name for index, entry in ordered}
        for future in as_completed(futures):
            name = futures[future]
            try:
                _, elapsed = future.result()
                print(f"resolver parity: {name} ({elapsed:.2f}s)", file=sys.stderr)
            except BaseException as exc:
                failures.append((name, exc))
    if failures:
        first_name, first_exc = failures[0]
        summary = ", ".join(f"{name}: {exc}" for name, exc in failures[:5])
        raise AssertionError(f"resolver parity failed for {len(failures)} config(s) ({summary})") from first_exc


def capture_glm_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                    programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise shipped config -> real launcher argv -> real CPU Recipe admission."""
    _, deployment = _capture_real_planner_launch(snapshot, example, binary, programs, hf_home,
        temporary, "test/glm-real-plan", "glm5")
    assert deployment["prefill_unit_rows"] == 2752 and deployment["prefill_waves"] == 3, deployment


def capture_glm_flash_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                          programs: Path, hf_home: Path, temporary: Path) -> None:
    """Flash's local/Spark layouts through its actual launcher and contract."""
    _, deployment = _capture_real_planner_launch(snapshot, example, binary, programs, hf_home,
        temporary, "test/glmf-real-plan", "glm5_flash")
    local = deployment["spark_ranks"] == 0
    assert deployment["prefill_unit_rows"] == (4096 if local else 2752), deployment
    assert deployment["prefill_waves"] == (1 if local else 3), deployment
    assert deployment["report"]["phase_ledger"], deployment
    if example.name == "glm53-flash-exl3-k4-mc-k6-max.config":
        assert deployment["report"]["encoder"]["kind"]["kind"] != "off", deployment
        strict_dir = temporary / "vision-on"
        strict_dir.mkdir()
        strict_output = strict_dir / "real-deployment.json"
        raw = example.read_text()
        config = dict(line.split("=", 1) for line in raw.splitlines()
                      if line and not line.startswith("#") and "=" in line)
        keys = _real_planner_keys(raw)
        gpus = int(config["RTX_GPUS"])
        strict_keys = "\n".join(line for line in keys.splitlines()
                                if not line.startswith("VISION=")) + "\nVISION=rtx\n"
        strict = _family_launch_result(strict_dir, json.loads((snapshot / "config.json").read_text()),
            "test/glm-real-plan", strict_keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
            extra_args=("--wip", "real-planner-test"), extra_env={
                "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
                "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
                "STUB_REAL_PLAN_OUTPUT": str(strict_output), "CUTEAFD_CDI_CHECK": "off"})
        assert strict.returncode == 0, strict.stderr
        vision_on = _read_real_deployment(strict_output)
        assert deployment["memory_layout"]["pool_tokens"] == vision_on["memory_layout"]["pool_tokens"]
        assert deployment["report"]["onboard_layers"] == 42


def capture_muse_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                     programs: Path, hf_home: Path, temporary: Path) -> None:
    """Muse's shipped min/max configs through the real launcher and contract."""
    drafter = "models--nvidia--Muse-Spark-Open-816B-A42B-DFlash2"
    hub = temporary / "hf" / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    (hub / drafter).symlink_to((hf_home / "hub" / drafter).resolve(), target_is_directory=True)
    _, deployment = _capture_real_planner_launch(snapshot, example, binary, programs, hf_home,
        temporary, "test/muse-real-plan", "muse_spark")
    assert deployment["prefill_waves"] == 3, deployment
    assert deployment["prefill_unit_rows"] >= 1024, deployment


def capture_v41_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                    programs: Path, hf_home: Path, temporary: Path) -> None:
    """A shipped V4.1 config through the real launcher argv and CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # Fake only hardware and execution: the planner reads the actual snapshot,
    # drafter and native export manifests, not a canned deployment response.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/v41-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_SPARK_ROLES": f"tp{config['SPARK_COUNT']}",
            "STUB_SERVED_MODEL_ID": "test/v41-real-plan",
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if " plan " in line and "--deployment" in line and "--pool-tokens" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    if "KV_POOL_SIZE" in config:
        assert plans[0][plans[0].index("--kv-pool-size") + 1] == config["KV_POOL_SIZE"]
    assert "prefill reserve does not fit" not in result.stderr
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "deepseek_v41", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # One shared prefill policy sizes the reserve and cuts it into three units.
    assert (deployment["prefill_reserve_rows"], deployment["prefill_unit_rows"],
            deployment["prefill_waves"]) == (8192, 2752, 3), deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 1048576, deployment
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "serve-native" in line and "--snapshot" in line)
    assert serve[serve.index("--prefill-batch-tokens") + 1] == "2752"
    assert serve[serve.index("--prefill-waves") + 1] == "3"
    assert serve[serve.index("--prefill-reserve-rows") + 1] == "8192"


def capture_kimi_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                     programs: Path, hf_home: Path, temporary: Path) -> None:
    """Kimi's actual launcher auto pool/attention must reach the real CPU planner."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    keys = _real_planner_keys(raw, drop=("ATTENTION_PLACEMENT",))
    # Keep actual drafter headers for speculating examples in the isolated HF root.
    if drafter_id := config.get("SPECULATOR_MODEL_ID"):
        drafter = "models--" + drafter_id.replace("/", "--")
        hub = temporary / "hf" / "hub"
        hub.mkdir(parents=True)
        (hub / drafter).symlink_to((hf_home / "hub" / drafter).resolve(), target_is_directory=True)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/kimi-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # Single-owner placement retains the solver's Heads label with Whole-only modes.
    expected = "context" if gpus == 2 else "heads"
    assert deployment["report"]["attention_placement"] == expected, deployment
    maximum = 1048576
    served = min(maximum, deployment["memory_layout"]["pool_tokens"])
    assert any(note.startswith(f"Kimi API max context: {served} tokens;")
               for note in deployment["memory_layout"]["notes"]), deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert plans[0][plans[0].index("--attention-placement") + 1] == "auto"
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if "serve-kimi --snapshot" in line)
    assert "--pool-tokens" not in serve
    assert "CUTEAFD_ATTENTION_PLACEMENT=auto" in serve
    assert ("--split-device" in serve) == (gpus == 2)
    for device in deployment["memory_layout"]["devices"]:
        if device["kind"] == "rtx":
            context_items = [item for item in device["items"] if item["group"].startswith("context ")]
            assert bool(context_items) == (gpus == 2)

def capture_v4_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                   programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise a shipped DeepSeek V4 config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # Fake only hardware and execution: the planner reads the real checkpoint,
    # drafter and exporter metadata through the shared V4 Recipe.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/v4-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "deepseek_v4", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 1048576, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert plans[0][plans[0].index("--spark-ranks") + 1] == config["SPARK_COUNT"]
    assert "prefill reserve does not fit" not in result.stderr


def capture_qwen_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                     programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise a shipped dense Qwen config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # The launcher resolves the default dSpark drafter from HF_HOME, which the
    # sandbox replaces with a stub hub; link the installed snapshot into it so
    # the real plan reads the actual drafter metadata.
    if config.get("SPECULATOR") == "dspark":
        name = config.get("SPECULATOR_MODEL_ID", "RadixArk/Qwen3.8-27B-DSpark")
        revision = config.get("SPECULATOR_MODEL_REVISION") or "85ef153be924f17ce4bf62726954eeaa4a73e854"
        installed = hf_home / "hub" / f"models--{name.replace('/', '--')}" / "snapshots" / revision
        staged = temporary / "hf" / "hub" / f"models--{name.replace('/', '--')}" / "snapshots" / revision
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.symlink_to(installed)
    # Fake only hardware and execution. The planner reads the actual snapshot
    # and exporter metadata, not a canned deployment response.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/qwen-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # The automatic pool still holds the checkpoint's selected context, and KV
    # pages keep the planner's page geometry.
    assert deployment["memory_layout"]["pool_tokens"] >= 262144, deployment
    assert deployment["memory_layout"]["pool_tokens"] % 64 == 0, deployment
    assert deployment["prefill_unit_rows"] == 4096 and deployment["prefill_waves"] == 1, deployment
    assert deployment["spark_ranks"] == 0 and deployment["rtx_gpus"] == 1, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr

def capture_qwen4_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                    programs: Path, hf_home: Path, temporary: Path) -> None:
    """Shipped Qwen config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    assert int(config["SPARK_COUNT"]) == 0, "Qwen shipped configs are RTX-only (0 Sparks)"
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/qwen-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "qwen4", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["prefill_waves"] == 1 and deployment["prefill_unit_rows"] == 4096, deployment
    layout = deployment["memory_layout"]
    # Automatic pool: the checkpoint's own 262144-token context, then whatever
    # the card admits on top (636672 EXL3, 439040 NVFP4).
    assert layout["pool_tokens"] >= 262144, layout
    devices = layout["devices"]
    assert [device["kind"] for device in devices] == ["rtx"], devices
    assert devices[0]["kv_tokens"] == layout["pool_tokens"], devices
    groups = {item["group"] for item in devices[0]["items"]}
    # The shared Recipe filled the layout: pool, step workspaces and graphs.
    assert {"records", "state", "decode step", "prefill step", "weight arena"} <= groups, groups
    assert "graph reserve: qwen4.graphs.0" in groups, groups
    report = deployment["report"]
    # Automatic vision uses the KV minimum, not the 2M target, and the
    # launcher passes the admitted owner (or Off) to serving.
    encoder = report["encoder"]
    assert encoder["kind"]["kind"] == "rtx", encoder
    assert "vision packed weight arena" in groups, groups
    # Host owners come from the same recipe (no charge_host pass): PLE staging
    # and row cache, retained upload bounds and logits, against a host budget.
    host = {item["group"] for item in report["host_ledger"]["items"]}
    assert {"staging/mapped-table", "mapped-table/row-cache", "staging/tables-and-sync",
            "workspace/logits-host"} <= host, host
    assert any(budget["id"] == "host" for budget in report["phase_ledger"]["budgets"]), report["phase_ledger"]
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    serve = shlex.split(next(line for line in result.stderr.splitlines()
                             if "serve-qwen4 --snapshot" in line))
    assert "--local-experts" in serve, serve
    assert serve[serve.index("--vision") + 1] == f"rtx:{encoder['kind']['gpu']}", serve
    assert serve[serve.index("--pool-tokens") + 1] == "0", serve
    assert "prefill reserve does not fit" not in result.stderr



def capture_qwen4_real_spark_launch(snapshot: Path, example: Path, binary: Path,
                                   programs: Path, hf_home: Path, temporary: Path) -> None:
    """Installed EXL3 + four Sparks must keep expert roles through launcher dispatch."""
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/qwen-real-sparks", "RTX_GPUS=1\nGPU_MEMORY_CAP=31.8GiB\nSPARK_COUNT=4\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        physical_gpus=(0,), root_launcher=True, execute_workers=True,
        extra_args=("--wip", "qwen-real-sparks"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["spark_expert_world"] == 4 and deployment["spark_ranks"] == 4, deployment
    assert deployment["speculator"] == "off", deployment
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert "--local-experts" not in serve and "--mtp" not in serve, serve
    # SSH traces echo the remote shell payload as well as its Docker command.
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if line.startswith("docker run -d ") and "cuteafd expertd-native --snapshot" in line]
    assert len(workers) == 4, result.stderr
    assert all(role["experts"] and role["layers"] for role in deployment["spark_roles"]), deployment

def capture_mimo_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                     programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise shipped config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    sparks = int(config["SPARK_COUNT"])
    # Fake only hardware and execution. The planner reads the actual snapshot
    # and exporter metadata, not a canned deployment response.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/mimo-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "mimo_v2", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["rtx_gpus"] == gpus, deployment
    assert deployment["spark_ranks"] == sparks, deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 1048576, deployment
    assert deployment["prefill_waves"] == 3, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr
    # The plan charges the native MTP depth serve-mimo receives (0 without --mtp).
    serves = [shlex.split(line) for line in result.stderr.splitlines()
              if "serve-mimo" in line and "docker run -d" in line]
    assert len(serves) == 1, result.stderr
    serve = serves[0]
    serve_mtp = serve[serve.index("--mtp") + 1] if "--mtp" in serve else "0"
    assert "--native-mtp-layers" not in plans[0], plans[0]
    assert deployment["resolved_settings"]["native_mtp_layers"]["value"] == int(serve_mtp), (deployment["resolved_settings"], serve)
    # A shipped DFlash2 config charges its drafter in the admitted layout.
    if config.get("SPECULATOR") == "dflash2":
        assert "--draft" in serve, serve
        lead = next(device for device in deployment["memory_layout"]["devices"]
                    if device["kind"] == "rtx" and device["index"] == 0)
        assert any(item["category"] == "drafter" and item["bytes"] > 0 for item in lead["items"]), lead


def capture_native_exlr8_capability_deployment(deployment_path: Path) -> None:
    """Inspect actual launcher validation for declared native coordinator worlds."""
    deployment = json.loads(deployment_path.read_text())
    assert deployment["family"] == "glm5_flash"
    assert deployment["rtx_gpus"] in (1, 2)
    assert deployment["wip_launchable"] is True
    source = (ROOT / "scripts/lib/family-keys.sh").read_text()
    functions = []
    for name in ("release_spark_worker_budget", "release_spark_role_budget", "release_validate_deployment"):
        match = re.search(rf"^{name}\(\) \{{\n.*?^\}}$", source, re.MULTILINE | re.DOTALL)
        assert match, f"missing actual launcher function {name}"
        functions.append(match.group())
    script = '\n'.join(functions) + r'''
release_die() { printf '%s\n' "$*" >&2; exit 1; }
wip_slot=native-budget-test
plan="$(cat "$1")"
release_spark_worker_budget "$plan" "$2"
for ((rank=0; rank<$2; rank++)); do release_spark_role_budget "$plan" "$rank"; done
release_validate_deployment "$plan" glm5_flash
'''
    result = subprocess.run(["bash", "-euc", script, "native-capability", str(deployment_path),
                             str(deployment["spark_expert_world"])], capture_output=True, text=True)
    experts = {role["rank"] for role in deployment["spark_roles"] if role["experts"]}
    devices = [device for device in deployment["memory_layout"]["devices"]
               if device["kind"] == "spark" and device["index"] in experts]
    assert len(devices) == deployment["spark_expert_world"]
    assert result.returncode == 0, result.stderr
    budgets = [int(value) for value in result.stdout.splitlines()]
    assert budgets[0] == max(device["worker_budget_bytes"] for device in devices)
    assert budgets[1:] == [device["worker_budget_bytes"] for device in sorted(devices, key=lambda device: device["index"])]


def _coordinator_launches(stderr: str) -> list[list[str]]:
    launches = []
    for line in stderr.splitlines():
        if not line.startswith("docker run -d "):
            continue
        tokens = shlex.split(line)
        if "cuteafd" in tokens and any(re.fullmatch(r"serve-[a-z0-9-]+", argument)
                                      for argument in tokens[tokens.index("cuteafd") + 1:]):
            launches.append(tokens)
    return launches


@pytest.mark.parametrize("path", ["/builds/graph-reserve-extra", "/builds/serve-fixture with spaces"])
@pytest.mark.parametrize("command", ["serve-dsv4", "--vision off --audio off serve-native"])
def test_coordinator_launch_matching_ignores_serve_in_worker_paths(path, command):
    worker = (f'ssh worker-0 docker run -d -e HF_HOME={shlex.quote(path)} '
              'image cuteafd expertd-native --rank 0')
    local_worker = f'docker run -d -e HF_HOME={shlex.quote(path)} image cuteafd expertd-native'
    coordinator = f'docker run -d -v {shlex.quote(path + ":/hf")} image cuteafd {command} --listen 127.0.0.1:1'
    assert _coordinator_launches("\n".join([worker, local_worker, coordinator])) == [shlex.split(coordinator)]
    assert not _coordinator_launches(worker + "\n" + local_worker)


def capture_real_eight_rank_launch(snapshot: Path, deployment_path: Path, temporary: Path) -> dict:
    """Rust contract supplies actual headers/deployment; only hardware is stubbed."""
    deployment = json.loads(deployment_path.read_text())
    config = json.loads((snapshot / "config.json").read_text())
    family = deployment["family"]
    # Never probe a live server's default port on the shared gate host (#1048).
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        api_port = listener.getsockname()[1]
    keys = (f"ADDR=127.0.0.1:{api_port}\nSPARK_COUNT=8\nSPECULATOR=off\nVISION=off\nAUDIO=off\nMODEL_REVISION=\n"
            "COORDINATOR_DOCKER_INFERENCE=coordinator:test\nSPARK_EXPERT_DOCKER_INFERENCE=spark:test\n"
            "MAX_CONTEXT_TOKENS=262144\nMAX_OUTPUT_TOKENS=32768\nHOST_CACHE_BYTES=0\nPOOL_TOKENS=262144\n"
            f"RTX_GPUS={deployment['rtx_gpus']}\nSPARK_HOSTS=" +
            ",".join(f"worker-{rank}" for rank in range(8)) + "\n")
    keys += "".join(f"SPARK_{rank}_HOST=worker-{rank}\nSPARK_{rank}_LANE_A=192.0.2.{rank + 1}\n"
                    for rank in range(8))
    if family == "deepseek_v41":
        keys += "RTX_EXPERT_LAYERS=auto\n"
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/eight-rank"
    result = _family_launch_result(temporary, config, model, keys,
        physical_gpus=tuple(range(deployment["rtx_gpus"])), root_launcher=True,
        checkpoint_source=snapshot,
        extra_env={"STUB_REAL_DEPLOYMENT": str(deployment_path),
                   "STUB_APPLY_CLI_SETTINGS": "1", "STUB_SPARK_ROLES": "tp2;tp3;tp6;tp8",
                   "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr + result.stdout
    lines = _coordinator_launches(result.stderr)
    assert len(lines) == 1, result.stderr
    tokens = lines[0]
    argv = tokens[tokens.index("cuteafd"):]
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if "cuteafd expertd-native" in line]
    if family != "deepseek_v41":
        assert len(workers) == 8, result.stderr
        for rank, worker in enumerate(sorted(workers, key=lambda w: int(w[w.index("--rank") + 1]))):
            assert worker[worker.index("--rank") + 1] == str(rank)
            assert worker[worker.index("--world") + 1] == "8"
            device = next(device for device in deployment["memory_layout"]["devices"]
                          if device["kind"] == "spark" and device["index"] == rank)
            assert int(worker[worker.index("--device-budget-bytes") + 1]) == device["worker_budget_bytes"]
    layer_bytes = None
    if family == "deepseek_v41":
        arithmetic = subprocess.run(["bash", "-euc", 'source "$1"; release_spark_layer_bytes 8',
            "eight-rank", str(ROOT / "scripts/lib/release-common.sh")], capture_output=True, text=True, check=True)
        layer_bytes = int(arithmetic.stdout)
    return {"argv": argv, "layer_bytes": layer_bytes}


@pytest.mark.parametrize("family_config,model,row_key,rtx,ranks", [
    ({"model_type": "step5_vl", "text_config": {"model_type": "step5", "num_hidden_layers": 92,
      "moe_layer_list": list(range(3, 91))}}, "test/Step-5-NVFP4", "PREFILL_ROWS", 1, 4),
    ({"model_type": "step5_vl", "text_config": {"model_type": "step5", "num_hidden_layers": 92,
      "moe_layer_list": list(range(3, 91))}}, "test/Step-5", "PREFILL_ROWS", 2, 6),
    ({"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
      "first_k_dense_replace": 1, "moe_layer_freq": 1}}, "test/Kimi-K3", "PREFILL_ROWS", 2, 6),
    ({"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
      "mtp_num_hidden_layers": 1, "layer_types": ["linear_attention", "full_attention"]}},
     "test/Qwen4", "PREFILL_ROWS", 1, 4),
    ({"model_type": "deepseek_v4", "num_hidden_layers": 61}, "test/V4", "PREFILL_ROWS", 1, 4),
])
@pytest.mark.parametrize("explicit", [False, True])
def test_shared_prefill_launcher_forwards_resolved_units_without_span(
    tmp_path: Path, family_config: dict, model: str, row_key: str, rtx: int, ranks: int, explicit: bool,
) -> None:
    keys = (f"SPARK_COUNT={ranks}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"RTX_GPUS={rtx}\nCOORDINATOR_GPUS=" + ("0,1" if rtx == 2 else "0") + "\n")
    keys += "".join(f"SPARK_{rank}_HOST=h{rank}\nSPARK_{rank}_LANE_A=10.0.0.{rank + 1}\n"
                    for rank in range(1, ranks))
    if explicit:
        keys += f"{row_key}=1024\nPREFILL_WAVES=2\n"
    unit, waves = (1024, 2) if explicit else (4096 if family_config["model_type"] == "deepseek_v4" else 2048, 2)
    result = _family_launch_result(tmp_path, family_config, model, keys,
        extra_args=("--wip", "prefill-shape"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30},
        deployment_overrides={"prefill_unit_rows": unit, "prefill_waves": waves, "prefill_span_rows": 32768})
    assert result.returncode == 0, result.stderr
    plan = next(shlex.split(line) for line in result.stderr.splitlines()
                if "cuteafd plan" in line and "--deployment" in line)
    if explicit:
        assert plan[plan.index("--prefill-rows") + 1] == str(unit)
        assert plan[plan.index("--prefill-waves") + 1] == str(waves)
    assert "--prefill-lanes" not in plan
    command_name = {"kimi_k3": "serve-kimi", "qwen4_exp": "serve-qwen4", "deepseek_v4": "serve-dsv4"}.get(
        family_config["model_type"], "serve-step5")
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "docker run -d" in line and command_name in line)
    assert serve.count("--prefill-rows") == serve.count("--prefill-waves") == 1
    assert "--prefill-slots" not in serve
    assert serve[serve.index("--prefill-rows") + 1] == str(unit)
    assert serve[serve.index("--prefill-waves") + 1] == str(waves)
    assert "--prefill-span-rows" not in serve
    assert "PREFILL_SPAN_ROWS" not in result.stdout + result.stderr
    assert f"Resolved prefill: PREFILL_ROWS={unit} PREFILL_WAVES={waves}\n" in result.stdout + "\n"


@pytest.mark.parametrize("unit,waves,span", [(2752, 3, 16384), (1024, 3, 6144)])
def test_mimo_prefill_launcher_forwards_exact_unit_wave_and_span(tmp_path, unit, waves, span):
    result = _family_launch_result(tmp_path,
        {"model_type": "mimo_v2", "hidden_size": 6144, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "test/mimo", f"SPECULATOR=off\nVISION=off\nAUDIO=off\nPREFILL_ROWS={unit}\nPREFILL_WAVES={waves}\n",
        deployment_overrides={"prefill_unit_rows": unit, "prefill_waves": waves, "prefill_span_rows": span})
    assert result.returncode == 0, result.stderr
    plan = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line and "--deployment" in line)
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if "docker run -d" in line and "serve-mimo" in line)
    assert plan.count("--prefill-rows") == 1
    assert plan[plan.index("--prefill-rows") + 1] == str(unit)
    assert plan[plan.index("--prefill-waves") + 1] == str(waves)
    assert "--prefill-lanes" not in plan
    for flag, value in [("--prefill-rows", unit), ("--prefill-waves", waves), ("--prefill-span-rows", span)]:
        assert serve.count(flag) == 1
        assert serve[serve.index(flag) + 1] == str(value)
    assert f"PREFILL_SPAN_ROWS={span}" in result.stdout


@pytest.mark.parametrize("keys", ["", "PREFILL_ROWS=1024\n"])
def test_mimo_prefill_launcher_rejects_legacy_batch_key(tmp_path, keys):
    result = _family_launch_result(tmp_path,
        {"model_type": "mimo_v2", "hidden_size": 6144, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "test/mimo", "SPECULATOR=off\nVISION=off\nAUDIO=off\nPREFILL_BATCH_TOKENS=2048\n" + keys)
    assert result.returncode == 2, result.stderr
    assert "unused configuration key: PREFILL_BATCH_TOKENS" in result.stderr
    assert "cuteafd plan" not in result.stderr
    assert "docker run -d" not in result.stderr


def test_mimo_prefill_launcher_leaves_unset_unit_to_planner(tmp_path):
    result = _family_launch_result(tmp_path,
        {"model_type": "mimo_v2", "hidden_size": 6144, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "test/mimo", "SPECULATOR=off\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    plan = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line and "--deployment" in line)
    assert "--prefill-rows" not in plan


@pytest.mark.parametrize("wip", [False, True])
def test_serving_coordinator_and_workers_use_host_identity(tmp_path, wip):
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
        "SPECULATOR=off\nVISION=off\nAUDIO=off\n",
        extra_args=("--wip", "slot-test") if wip else ())
    assert result.returncode == 0, result.stderr
    coordinator = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert f"--user {os.getuid()}:{os.getgid()}" in coordinator
    assert "HF_HOME=/hf" in coordinator
    assert "CUTEAFD_BENCH_DIR=/run/cuteafd/bench" in coordinator
    # Dashboard fidelity reuses the host's verified reference cache (no re-download).
    assert "/.cache/cuteafd/fidelity:/run/cuteafd/fidelity" in coordinator
    assert "CUTEAFD_FIDELITY_CACHE=/run/cuteafd/fidelity" in coordinator
    # Nothing may be bind-mounted under the container HOME: Docker would create
    # root-owned parents there, and the non-root coordinator's placement handoff fails.
    assert ":/tmp/cuteafd-home/" not in coordinator
    worker = result.stderr.split("ssh h0 release_die ()", 1)[1]
    assert 'id -u' in worker and 'id -g' in worker
    assert 'release_serving_docker_args; cuteafd_cdi_gpu_args all || exit 2; docker run -d' in worker or ('release_serving_docker_args; cuteafd_cdi_gpu_args all' in worker and 'docker run -d' in worker)
    assert '"${RELEASE_SERVING_ARGS[@]}"' in worker
    assert '/root/' not in coordinator + worker


@pytest.mark.parametrize("qwen", [False, True])
def test_wip_startup_plans_use_staged_slot_mounts_and_entrypoint(tmp_path, qwen):
    config = ({**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"},
               "vision_config": {"depth": 24}}
              if qwen else {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                            "moe_layer_freq": [0, 1], "vision_config": {"depth": 28}})
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32,
            "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []}}
    namespace = _namespace(tmp_path)
    result = _family_launch_result(tmp_path, config, "test/model",
                                  "VISION=rtx\nAUDIO=off\nRTX_GPUS=1\nSPECULATOR=off\nWIP_INSTANCE=plan-test\n",
                                  preferred_ranks=1 if qwen else None, encoder_plan=plan,
                                  extra_args=("--wip", "slot-test"),
                                  extra_env={"CUTEAFD_NAMESPACE_ROOT": str(namespace)})
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plans = [line for line in lines if "cuteafd plan" in line]
    assert len(plans) == 1
    staging = next(i for i, line in enumerate(lines) if "docker cp" in line and ".cuteafd-wip" in line)
    for preflight in plans:
        assert staging < lines.index(preflight)
        assert "cuteafd-coordinator-dev cuteafd plan" in preflight
        for part in ("bin", "lib", "share"):
            assert f"wip-run/plan-test/slot-test/serve-default/{part}:/opt/cuteafd/{part}:ro" in preflight
        assert "--entrypoint /opt/cuteafd/share/release-entrypoint.sh" in preflight
        # Draft snapshots resolve under HF_HOME inside the full namespace mount.
        assert f"HF_HOME={namespace}/hf-home" in preflight and f"{namespace}:{namespace}:ro" in preflight


@pytest.mark.parametrize("budget,total,embedding", [("", 32768, "host"), ("31.8", 98304, "host"), ("", 98304, "gpu")])
def test_mimo_full_context_profile_respects_physical_and_logical_memory(tmp_path, budget, total, embedding):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    keys = f"GPU_MEMORY_CAP={budget + 'GiB' if budget else ''}\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    result = _family_launch_result(tmp_path, config, "test/mimo", keys, gpu_total_mib=total)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--max-context-tokens auto" in launch
    assert f"--max-sequences {8 if embedding == 'host' else 16}" in launch
    assert f"--embedding-placement {embedding}" in launch
    assert "--pool-tokens 0" in launch


@pytest.mark.parametrize("family", ["glm5_flash", "glm5", "mimo_v2", "deepseek_v4", "qwen4"])
@pytest.mark.parametrize("budget,total", [("", 32768), ("31.8", 98304), ("", 98304)])
def test_family_prelaunch_plan_uses_coordinator_card_memory(tmp_path, family, budget, total):
    result = _family_launch_result(
        tmp_path, ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
                   if family == "glm5" else {"model_type": "deepseek_v4"}
                   if family == "deepseek_v4" else SPLIT_CONFIGS["mimo_flash" if family == "mimo_v2" else family]), "test/model",
        f"GPU_MEMORY_CAP={budget + 'GiB' if budget else ''}\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        gpu_total_mib=total, gpu_free_mib=total)
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    args = plan.split()
    expected = float(budget) if budget else total / 1024
    assert int(args[args.index("--gpu-memory-cap") + 1]) == int(expected * 2**30)
    serve = shlex.split(next(line for line in result.stderr.splitlines() if " serve-" in line and "--snapshot" in line))
    assert float(serve[serve.index("--coordinator-weight-budget-gib") + 1]) == int(expected * 2**30) / 2**30
    assert "--coordinator-weight-budget-gib" not in args
    assert args.count("--gpu-memory-cap") == 1
    assert "94.97" not in plan


@pytest.mark.parametrize("family", ["glm5_flash", "glm5", "mimo_v2", "deepseek_v4", "qwen4", "deepseek_v41"])
@pytest.mark.parametrize("budget,total,override,expected", [
    ("", 98304, "", 16), ("", 32768, "", 8), ("32", 98304, "", 8),
    ("32.001", 98304, "", 16), ("96", 32768, "", 8),
    ("32", 98304, "config", 4), ("", 98304, "set", 4),
])
@pytest.mark.parametrize("rtx_gpus", [1, 2])
def test_shared_concurrency_default_reaches_plan_and_serve(tmp_path, family, budget, total, override, expected, rtx_gpus):
    config = ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
              if family == "glm5" else {"model_type": "deepseek_v4"}
              if family == "deepseek_v4" else {"model_type": "deepseek_v41"}
              if family == "deepseek_v41" else SPLIT_CONFIGS["mimo_flash" if family == "mimo_v2" else family])
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/model"
    keys = (f"GPU_MEMORY_CAP={budget + 'GiB' if budget else ''}\nRTX_GPUS={rtx_gpus}\n"
            "SPECULATOR=off\nVISION=off\nAUDIO=off\n")
    if family == "deepseek_v41":
        keys += ("MODEL_REVISION=\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\n"
                 "SPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n")
    if family == "qwen4" and rtx_gpus == 2:
        keys += "SPARK_COUNT=0\n"
    if override:
        keys += f"CONCURRENCY={4 if override == 'config' else 7}\n"
    result = _family_launch_result(tmp_path, config, model, keys, physical_gpus=tuple(range(rtx_gpus)),
                                   gpu_total_mib=total, gpu_free_mib=total - 1024,
                                   extra_args=("--set", "CONCURRENCY=4") if override == "set" else ())
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plans = [line for line in lines if "cuteafd plan" in line and "--deployment" in line]
    assert plans, result.stderr
    for plan in plans:
        args = plan.split()
        assert args.count("--concurrency") == 1
        assert args[args.index("--concurrency") + 1] == str(expected)
    serving = next(line for line in lines if "serve-native --snapshot" in line) if family == "deepseek_v41" else next(
        line for line in lines if "--max-sequences" in line and "--snapshot" in line)
    flag = "--concurrency" if family == "deepseek_v41" else "--max-sequences"
    assert f"{flag} {expected}" in serving


@pytest.mark.parametrize("value", ["fp8", "invalid"])
def test_glm_attention_precision_reaches_plan_and_serve(tmp_path, value):
    result = _family_launch_result(tmp_path,
        {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "test/model", f"SPECULATOR=off\nVISION=off\nAUDIO=off\nATTENTION_PRECISION={value}\n")
    if value == "invalid":
        assert result.returncode != 0
        assert "ATTENTION_PRECISION must be bf16 or fp8" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-glm" in line and "--snapshot" in line)
    assert "--attention-precision fp8" in plan
    assert "--attention-precision fp8" in serve


def test_mimo_worker_selection_is_default_on_both_ends(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(
        tmp_path, config, "test/mimo",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready"})
    assert result.returncode == 0, result.stderr
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    coordinator = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--placement-handshake" not in worker
    assert "--placement-handshake" not in coordinator
    assert "worker bootstrap ready" in result.stderr


@pytest.mark.parametrize("embedding", ["host", "gpu"])
def test_mimo_small_card_profile_keeps_explicit_overrides(tmp_path, embedding):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    keys = f"EMBEDDING={embedding}\nMAX_CONTEXT_TOKENS=65536\nCONCURRENCY=2\nPOOL_TOKENS=131072\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    result = _family_launch_result(tmp_path, config, "test/mimo", keys, gpu_total_mib=32768)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--max-context-tokens 65536" in launch
    assert "--max-sequences 2" in launch
    assert f"--embedding-placement {embedding}" in launch
    assert "--pool-tokens 131072" in launch


@pytest.mark.parametrize("setting,expected", [
    ("", "fp8"), ("bf16", "bf16"), ("fp8", "fp8"), ("bf16:bf16", "bf16"),
    ("i8", "i8"), ("i8:i4", "i8:i4"), ("i4", "i4"),
])
def test_qwen_kv_cache_is_explicit_and_fp8_default(tmp_path, setting, expected):
    keys = "" if not setting else f"GQA_KV_CACHE={setting}\n"
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/qwen", keys)
    assert result.returncode == 0
    launch = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    assert plans
    # Equivalent spellings reach plan and serve in their canonical form.
    assert _kv_flag(launch, "--gqa-kv-cache") == expected
    assert all(_kv_flag(line, "--gqa-kv-cache") == expected for line in plans)
    assert "--kv-format" not in result.stderr and "--kv-cache" not in result.stderr


@pytest.mark.parametrize("setting", ["int8", "fp8:bf16", "i4:i8"])
def test_qwen_invalid_kv_cache_fails_before_launch(tmp_path, setting):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/qwen", f"GQA_KV_CACHE={setting}\n")
    assert result.returncode == 2
    expected = f"GQA_KV_CACHE={setting} is not a qwen4 KV cache format (supported: fp8, bf16, i8, i8:i4, i4)"
    refused = expected in result.stderr
    launched = "serve-qwen4 --snapshot" in result.stderr or "docker run -d" in result.stderr
    assert refused
    assert not launched


def _kv_flag(line: str, flag: str) -> str | None:
    argv = shlex.split(line)
    return argv[argv.index(flag) + 1] if flag in argv else None


def _kv_kind_config(family: str) -> dict:
    return {
        "qwen4": SPLIT_CONFIGS["qwen4"],
        "mimo_flash": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "glm5_flash": SPLIT_CONFIGS["glm5_flash"],
        "deepseek_v4": {"model_type": "deepseek_v4"},
    }[family]


@pytest.mark.parametrize("family", ["qwen4", "mimo_flash", "glm5", "deepseek_v4"])
def test_removed_kv_cache_key_is_unknown(tmp_path, family):
    model = {"glm5": "zai-org/GLM-5.3"}.get(family, "test/model")
    result = _family_launch_result(tmp_path, _kv_kind_config(family), model, "SPECULATOR=off\nKV_CACHE=fp8\n")
    assert result.returncode == 2, result.stderr
    assert "unknown configuration key: KV_CACHE" in result.stderr
    assert "deprecated" not in result.stderr and "was removed" not in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("family,extra,message", [
    ("glm5", "GQA_KV_CACHE=fp8\n", "GQA_KV_CACHE does not apply to glm5: it has no full-attention GQA cache this key "
     "selects (its KV cache keys: MLA_KV_CACHE, DRAFT_KV_CACHE)"),
    ("glm5_flash", "SWA_KV_CACHE=bf16\n", "SWA_KV_CACHE does not apply to glm5_flash: it has no sliding-window cache"),
    ("qwen4", "MLA_KV_CACHE=fp8\n", "MLA_KV_CACHE does not apply to qwen4: it has no MLA cache this key selects "
     "(its KV cache keys: GQA_KV_CACHE)"),
    ("qwen4", "DRAFT_KV_CACHE=fp8\n", "DRAFT_KV_CACHE does not apply to qwen4: it has no selectable drafter cache"),
    ("mimo_flash", "MLA_KV_CACHE=fp8\n", "MLA_KV_CACHE does not apply to mimo_v2: it has no MLA cache this key selects "
     "(its KV cache keys: GQA_KV_CACHE, SWA_KV_CACHE, DRAFT_KV_CACHE)"),
    ("deepseek_v4", "GQA_KV_CACHE=bf16\n", "(its KV cache keys: none)"),
])
def test_a_kv_cache_key_for_a_kind_the_family_lacks_names_its_keys(tmp_path, family, extra, message):
    model = {"glm5": "zai-org/GLM-5.3"}.get(family, "test/model")
    result = _family_launch_result(tmp_path, _kv_kind_config(family), model, "SPECULATOR=off\n" + extra)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert "docker run -d" not in result.stderr


# The launcher refuses values outside the GLM registry and RoPE storage for NoPE records. Served
# records reach the plan and serve (test_glm_mla_kv_cache_reaches_the_plan_and_serve).
@pytest.mark.parametrize("family,extra,message", [
    ("glm5_flash", "MLA_KV_CACHE=fp8:i8\n", "MLA_KV_CACHE=fp8:i8: glm5_flash MLA records have no RoPE key (NoPE)"),
    ("glm5_flash", "MLA_KV_CACHE=i8:i8\n", "MLA_KV_CACHE=i8:i8: glm5_flash MLA records have no RoPE key (NoPE)"),
    ("glm5", "MLA_KV_CACHE=fp8:i8\n",
     "MLA_KV_CACHE=fp8:i8 is not a glm5 KV cache format (supported: fp8, bf16, i8, i8:i8, i4, i4:i8)"),
    ("glm5", "MLA_KV_CACHE=i8:i4\n",
     "MLA_KV_CACHE=i8:i4 is not a glm5 KV cache format (supported: fp8, bf16, i8, i8:i8, i4, i4:i8)"),
])
def test_fixed_and_nope_mla_caches_refuse_other_values(tmp_path, family, extra, message):
    model = {"glm5": "zai-org/GLM-5.3"}.get(family, "test/model")
    result = _family_launch_result(tmp_path, _kv_kind_config(family), model, "SPECULATOR=off\n" + extra)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("family", ["glm5", "glm5_flash"])
@pytest.mark.parametrize("value", ["fp8", "fp8:bf16"])
def test_fixed_mla_cache_accepts_its_format_spelled_out(tmp_path, family, value):
    model = {"glm5": "zai-org/GLM-5.3"}.get(family, "test/model")
    result = _family_launch_result(tmp_path, _kv_kind_config(family), model, f"SPECULATOR=off\nMLA_KV_CACHE={value}\n")
    assert result.returncode == 0, result.stderr
    # fp8 spelled out reaches the plan canonically; an fp8 serve takes no MLA flag.
    plan = shlex.split(next(line for line in result.stderr.splitlines()
                            if "cuteafd plan " in line and "--resolve-settings-only" not in line))
    assert plan[plan.index("--mla-kv-cache") + 1] == "fp8"
    assert "--mla-kv-cache" not in next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)


def test_kv_format_is_an_unknown_key(tmp_path):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/qwen", "KV_FORMAT=fp8\n")
    assert result.returncode == 2, result.stderr
    assert "unknown configuration key: KV_FORMAT" in result.stderr
    assert "deprecated" not in result.stderr and "was removed" not in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("setting,expected", [("", None), ("i8", "i8"), ("i8:i8", "i8"), ("bf16", "bf16")])
def test_mimo_kv_cache_omits_the_flag_unless_set(tmp_path, setting, expected):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    keys = "SPECULATOR=off\n" + ("" if not setting else f"GQA_KV_CACHE={setting}\n")
    result = _family_launch_result(tmp_path, config, "test/mimo", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    # The planner always charges the resolved format (the documented default when unset).
    assert plans and all(_kv_flag(line, "--gqa-kv-cache") == (expected or "i8") for line in plans)
    assert _kv_flag(launch, "--gqa-kv-cache") == expected


@pytest.mark.parametrize("setting", ["int8", "i8:bf16"])
def test_mimo_invalid_kv_cache_fails_before_launch(tmp_path, setting):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", f"SPECULATOR=off\nGQA_KV_CACHE={setting}\n")
    assert result.returncode == 2, result.stderr
    assert f"GQA_KV_CACHE={setting} is not a mimo_v2 KV cache format" in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("family,extra,unused", [
    ("qwen4", "MIMO_FP8_HEAD=on\n", "MIMO_FP8_HEAD"),
    ("mimo_flash", "QWEN_FP8_DECODE=on\n", "QWEN_FP8_DECODE"),
    ("deepseek_v41", "MLA_KV_CACHE=fp8\n", "MLA_KV_CACHE"),
])
def test_a_key_the_family_never_reads_fails_before_launch(tmp_path, family, extra, unused):
    configs = {
        "qwen4": SPLIT_CONFIGS["qwen4"],
        "mimo_flash": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "glm5_flash": SPLIT_CONFIGS["glm5_flash"],
        "deepseek_v4": {"model_type": "deepseek_v4"},
        "deepseek_v41": {"model_type": "deepseek_v41"},
    }
    model = {"glm5": "zai-org/GLM-5.3", "deepseek_v41": "deepseek-ai/DeepSeek-V4.1-Flash"}.get(family, "test/model")
    keys = "SPECULATOR=off\n" + extra
    if family == "deepseek_v41":
        keys += ("MODEL_REVISION=\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\n"
                 "SPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n")
    result = _family_launch_result(tmp_path, configs[family], model, keys)
    assert result.returncode == 2, result.stderr
    assert f"unused configuration key: {unused}" in result.stderr
    assert "docker run -d" not in result.stderr


def test_the_wip_slot_root_a_card_config_names_launches_every_family(tmp_path):
    # The card harness launches each card from a generated config that names the
    # WIP root it staged, and the shared `--wip` staging hands that root to every
    # rank's staging script. A family whose allowed set omits it dies before any
    # container runs ("unused configuration key: WIP_ROOT"), so the key must be
    # accepted here and must reach the ranks, as each Spark names it: the same
    # builds-relative root under that host's own cache root (expanded there).
    root = tmp_path / "home" / "Developer/cuteafd/peerswarm.state/caches" / "builds" / "configured" / "wip"
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nWIP_ROOT={root}\n",
        extra_args=("--wip", "slot-test"))
    assert result.returncode == 0, result.stderr
    assert "unused configuration key" not in result.stderr
    stages = [line for line in result.stderr.splitlines() if line.startswith("ssh h0 bash -s -- slot-test")]
    spark_root = "$HOME/Developer/cuteafd/peerswarm.state/caches/builds/configured/wip"
    assert any(f" {spark_root} " in line for line in stages), "\n".join(stages)
    assert not any(str(root) in line for line in stages), "\n".join(stages)


def test_mimo_transport_timing_is_resolved_once_for_both_endpoints():
    source = (ROOT / "rust/crates/cuteafd-daemon/src/families/mimo_v2/mod.rs").read_text()
    timing = "let timing = cuteafd_transport::protocol_v2_timing_from_env();"
    start = source.index(timing)
    link = source.index("let link = |endpoint: u32, waves: usize, request:", start)
    end = source.index("crate::shared::memory_report::release_load_staging", link)
    assert start < link
    assert source.count(timing) == 1
    assert "TcpTransportConfig { timing," in source[link:end]
    assert "timing: false" not in source[link:end]


@pytest.mark.parametrize("config,keys,env,endpoints", [
    ({"model_type": "deepseek_v4"}, "", {}, 2),
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "", {}, 4),
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "PREFILL_WAVES=1\n", {}, 1),
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "PREFILL_WAVES=4\n", {}, 5),
    ({"model_type": "glm5_next"}, "", {}, 1),
    ({"model_type": "glm5_next"}, "PREFILL_WAVES=4\n", {}, 1),
    ({"model_type": "qwen4_exp"}, "", {}, 1),
    ({"model_type": "mimo_v2_flash"}, "", {}, 1),
    ({"model_type": "mimo_v2", "hidden_size": 6144}, "", {}, 1),
    ({"model_type": "mimo_v2", "hidden_size": 6144}, "PREFILL_WAVES=4\n", {}, 1),
])
def test_worker_endpoint_count_matches_family_connection_ownership(tmp_path, config, keys, env, endpoints):
    dense_layers = config.get("first_k_dense_replace", 0)
    fixture = {"num_hidden_layers": 4, "layer_types": ["linear_attention"] * 4,
        "mlp_layer_types": ["dense"] * dense_layers + ["sparse"] * (4 - dense_layers), **config}
    result = _family_launch_result(tmp_path, fixture, "test/model",
        "EXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + keys,
        extra_env=env)
    assert result.returncode == 0, result.stderr
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert workers
    assert all("--rdma-endpoints" not in line and "--capacity" not in line for line in workers)
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    assert all(f"{name}={value}" in launch for name, value in env.items())


@pytest.mark.parametrize("mode,wide", [("fp8", False), ("bf16", True), ("bf16-decode", False)])
def test_only_wide_optional_bf16_changes_worker_ring_admission(tmp_path, mode, wide):
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 4}, "test/model",
        f"EXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\nEXPERT_INPUT={mode}\n")
    assert result.returncode == 0, result.stderr
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    assert "--bf16-ingress" not in worker
    coordinator = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert f"--expert-input {mode}" in coordinator


def test_qwen_tp1_explicit_pool_host_maps_physical_rails(tmp_path: Path) -> None:
    config = {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}}
    result = _family_launch_result(tmp_path, config, "test/model",
                                  "SPARK_HOSTS=moa\nEXPERT_BACKEND=spark\nSPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    assert "moa" in worker
    assert "--rank 0 --world 1" in worker
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--peers 10.55.0.6:" in launch
    assert "--local-experts" not in launch
    assert not any("ssh" in line and "h0" in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("hosts,message", [
    ("moa,moa", "exactly SPARK_COUNT"),
    ("unknown", "unknown Spark pool host"),
    ("moa,", "comma-separated Spark pool host list"),
    ("moa,moa\nSPARK_COUNT=2", "duplicate host"),
])
def test_explicit_pool_hosts_reject_invalid_selection(tmp_path: Path, hosts: str, message: str) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  f"SPARK_HOSTS={hosts}\nEXPERT_BACKEND=spark\nSPECULATOR=off\n")
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert "cuteafd expertd-native" not in result.stderr
    assert "cuteafd serve-qwen4" not in result.stderr


@pytest.mark.parametrize("count", [2, 8])
def test_generic_custom_hosts_reach_workers_from_config(tmp_path, count):
    hosts = [f"worker-{rank}" for rank in range(count)]
    keys = f"SPARK_COUNT={count}\nSPARK_HOSTS={','.join(reversed(hosts))}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    keys += "".join(f"SPARK_{rank}_HOST={host}\nSPARK_{rank}_LANE_A=192.0.2.{rank + 1}\n"
                    for rank, host in enumerate(hosts))
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 4},
                                  "test/model", keys, root_launcher=True)
    assert result.returncode == 0, result.stderr
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert len(workers) == count
    for rank, host in enumerate(reversed(hosts)):
        worker = next(line for line in workers if f"--rank {rank} --world {count}" in line)
        assert host in worker
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    assert "--peers " + ",".join(f"192.0.2.{count - rank}:" + "19441" for rank in range(count)) in launch


@pytest.mark.parametrize("count", range(1, 9))
def test_explicit_custom_hosts_use_configured_rails_in_csv_order(count):
    hosts = [f"spark-{rank}.example" for rank in range(count)]
    script = ['set -eu', 'source "$1"']
    for rank, host in enumerate(hosts):
        script += [f'SPARK_{rank}_HOST={host}', f'SPARK_{rank}_LANE_A=192.0.2.{rank + 1}',
                   f'SPARK_{rank}_LANE_B=198.51.100.{rank + 1}']
    script.append(f'release_spark_host_rows "{",".join(reversed(hosts))}" {count}')
    result = subprocess.run(["bash", "-c", "\n".join(script), "test",
                             str(ROOT / "scripts/lib/release-common.sh")],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"{rank} {host} 192.0.2.{count - rank} 198.51.100.{count - rank}"
        for rank, host in enumerate(reversed(hosts))]


@pytest.mark.parametrize("count", [9, 10])
def test_custom_hosts_reject_out_of_transport_range_worlds(count):
    hosts = ",".join(f"spark-{rank}.example" for rank in range(count))
    result = subprocess.run(["bash", "-c", 'set -eu; source "$1"; release_spark_host_rows "$2" "$3"',
                             "test", str(ROOT / "scripts/lib/release-common.sh"), hosts, str(count)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert f"SPARK_HOSTS must name exactly SPARK_COUNT={count} hosts" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("host,lane_a,message", [
    ("spark-5.example", "", "configure SPARK_<rank>_HOST and LANE_A"),
    ("spark-5.example,spark-5.example", "192.0.2.6", "duplicate host"),
    ("spark-5.example,", "192.0.2.6", "comma-separated Spark pool host list"),
    ("spark;bad", "192.0.2.6", "comma-separated Spark pool host list"),
])
def test_explicit_custom_hosts_fail_closed(host, lane_a, message):
    env = {**os.environ, "SPARK_5_HOST": "spark-5.example", "SPARK_5_LANE_A": lane_a}
    result = subprocess.run(["bash", "-c", 'set -eu; source "$1"; release_spark_host_rows "$2" "$3"',
                             "test", str(ROOT / "scripts/lib/release-common.sh"), host,
                             str(len(host.split(",")))], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert message in result.stderr


def test_explicit_custom_host_secondary_rail_is_optional():
    env = {**os.environ, "SPARK_5_HOST": "spark-5.example", "SPARK_5_LANE_A": "192.0.2.6",
           "SPARK_5_LANE_B": ""}
    result = subprocess.run(["bash", "-c", 'set -eu; source "$1"; release_spark_host_rows spark-5.example 1',
                             "test", str(ROOT / "scripts/lib/release-common.sh")], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "0 spark-5.example 192.0.2.6 \n"


def _coordinator_gpus(launch: str) -> list[int]:
    """The coordinator container's GPUs as host indices, in CUDA (logical) order."""
    from launcher_sandbox import FAKE_GPU_UUIDS
    argv = shlex.split(launch)
    cdi = [FAKE_GPU_UUIDS.index(a.split("=", 1)[1]) for a in argv if a.startswith("nvidia.com/gpu=")]
    visible = next(a.split("=", 1)[1] for a in argv if a.startswith("CUDA_VISIBLE_DEVICES="))
    assert [FAKE_GPU_UUIDS.index(u) for u in visible.split(",")] == cdi, launch
    return cdi


def _family_launch_lines(tmp_path: Path, family_config: dict, model: str, keys: str) -> str:
    return _family_launch_result(tmp_path, family_config, model, keys).stderr


@pytest.mark.parametrize("value", [None, "auto", "0", "5", "all"])
def test_deepseek_v4_honors_explicit_rtx_expert_limit(tmp_path, value):
    keys = "" if value is None else f"RTX_EXPERT_LAYERS={value}\n"
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4", "num_hidden_layers": 61}, "test/dsv4", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-dsv4" in line)
    if value is None:
        assert "--local-expert-layers" not in launch and "--rtx-expert-layers" not in launch
    else:
        assert f"--rtx-expert-layers {value}" in launch


@pytest.mark.parametrize("value", [None, "auto", "0", "5", "all"])
def test_glm53_honors_explicit_tp2_expert_limit(tmp_path, value):
    keys = "" if value is None else f"RTX_EXPERT_LAYERS={value}\n"
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 9, "first_k_dense_replace": 3,
    }, "test/glm", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glm " in line)
    assert "--local-expert-layers" not in launch
    if value is None:
        assert "--rtx-expert-layers" not in launch
    else:
        assert f"--rtx-expert-layers {value}" in launch


@pytest.mark.parametrize("explicit", [False, True])
def test_glm53_units_span_forwards_the_planned_units_waves_and_span(tmp_path, explicit):
    keys = "PREFILL_ROWS=2048\nPREFILL_WAVES=3\nPREFILL_SPAN_ROWS=6144\n" if explicit else ""
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 9, "first_k_dense_replace": 3,
    }, "test/glm", keys)
    assert result.returncode == 0, result.stderr
    plan = next(shlex.split(line) for line in result.stderr.splitlines()
                if "cuteafd plan" in line and "--deployment" in line)
    # Default: the planner's fixed three units of the reserve.
    unit, waves, span = (2048, 3, 6144) if explicit else (2752, 3, 8256)
    if explicit:
        for flag, value in [("--prefill-rows", unit), ("--prefill-waves", waves), ("--prefill-span-rows", span)]:
            assert plan[plan.index(flag) + 1] == str(value)
    assert "--prefill-lanes" not in plan
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "docker run -d" in line and "serve-glm" in line)
    for flag, value in [("--prefill-rows", unit), ("--prefill-waves", waves), ("--prefill-span-rows", span)]:
        assert serve.count(flag) == 1 and serve[serve.index(flag) + 1] == str(value)
    assert not any("CUTEAFD_PREFILL_SPAN_ROWS" in arg or "CUTEAFD_GLM_PREFILL_LANES" in arg for arg in serve)
    assert "--prefill-slots" not in serve
    assert (f"Resolved prefill: PREFILL_ROWS={unit} PREFILL_WAVES={waves} "
            f"PREFILL_SPAN_ROWS={span}") in result.stdout


@pytest.mark.parametrize("mode,kind", [(None, "spark"), ("auto", "rtx"), ("spark:0", "spark"), ("rtx:0", "rtx"),
                                       ("off", "off")])
def test_mistral_large4_launch_places_its_pixtral_encoder_where_the_plan_does(tmp_path, mode, kind):
    """VISION (default auto) follows the plan's encoder placement on the shared path: a Spark
    replica starts its encoder at the plan's span cap (3080 rows: 55 merged rows of 55 plus a
    marker each) and serve-glm connects to it; an RTX tower loads in serve-glm; off is text."""
    config = {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
              "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1},
              "vision_config": {"model_type": "pixtral", "num_hidden_layers": 30}}
    placement = {"kind": kind, **({"rank": 0} if kind == "spark" else {"gpu": 0} if kind == "rtx" else {})}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1, "max_image_tokens": 55 * 56,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": placement, "replicas": []}}
    keys = "RTX_GPUS=1\nSPECULATOR=off\nAUDIO=off\n" + (f"VISION={mode}\n" if mode else "")
    result = _family_launch_result(tmp_path, config, "test/ml4", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if "docker run -d" in line and "serve-glm" in line) + " "
    worker = next(line for line in lines if "cuteafd expertd-native" in line)
    assert (" --vision off " in launch) if kind == "off" else (f" --vision {kind}:0 " in launch), launch
    assert ("--vision-peers 10.0.0.1:19442" in launch) == (kind == "spark")
    assert ("--encoder-listen" in worker) == (kind == "spark")
    if kind == "spark":
        assert f"--encoder-plan-hash {'ab' * 32}" in worker and f"--encoder-plan-hash {'ab' * 32}" in launch
        assert "--encoder-max-tokens 3080" in worker
        assert "--encoder-revision abc" in worker and "--encoder-revision abc" in launch


@pytest.mark.parametrize("vision", ["rtx", "off"])
def test_mistral_large4_media_cache_reaches_plan_and_serve_only_with_vision(tmp_path, vision):
    config = {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
              "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1},
              "vision_config": {"model_type": "pixtral", "num_hidden_layers": 30}}
    placement = {"kind": "rtx", "gpu": 0} if vision == "rtx" else {"kind": "off"}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1, "max_image_tokens": 55 * 56,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": placement, "replicas": []}}
    keys = f"RTX_GPUS=1\nSPECULATOR=off\nAUDIO=off\nVISION={'auto' if vision == 'rtx' else 'off'}\nMEDIA_CACHE_BYTES=2GiB\n"
    result = _family_launch_result(tmp_path, config, "test/ml4", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "docker run -d" in line and "serve-glm" in line)
    planned = next(shlex.split(line) for line in result.stderr.splitlines()
                   if "cuteafd plan" in line and "--deployment" in line)
    for argv in (serve, planned):
        assert ("--media-cache-bytes" in argv) == (vision == "rtx")
        if vision == "rtx":
            assert argv[argv.index("--media-cache-bytes") + 1] == "2GiB"


@pytest.mark.parametrize("gpus", [1, 2])
def test_mistral_large4_defaults_to_its_bundled_drafter_and_honors_explicit_off(tmp_path, gpus):
    config = {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
              "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}}
    result = _family_launch_result(tmp_path, config, "test/ml4",
                                   f"RTX_GPUS={gpus}\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    plan = next(shlex.split(line) for line in result.stderr.splitlines()
                if "cuteafd plan" in line and "--deployment" in line)
    assert plan[plan.index("--attention-placement") + 1] == "auto"
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "docker run -d" in line and "serve-glm" in line)
    assert "--dspark" in serve and "--draft" not in serve
    assert not any(arg.startswith("--draft=") for arg in serve)
    assert plan[plan.index("--speculator") + 1] == "dspark"
    assert "--draft-block" not in serve  # The bundled checkpoint supplies its native depth.
    assert ("--split-device" in serve) == (gpus == 2)
    for flag in ("--prefill-rows", "--prefill-waves", "--prefill-span-rows"):
        assert serve.count(flag) == 1
    # The bundled mtp_dspark drafts from the target checkpoint itself: no drafter snapshot.
    drafted = _family_launch_result(tmp_path / "dspark", config, "test/ml4",
                                    f"RTX_GPUS={gpus}\nSPECULATOR=dspark\nVISION=off\nAUDIO=off\n")
    assert drafted.returncode == 0, drafted.stderr
    serve = next(shlex.split(line) for line in drafted.stderr.splitlines()
                 if "docker run -d" in line and "serve-glm" in line)
    assert "--dspark" in serve and "--draft" not in serve
    plan = next(shlex.split(line) for line in drafted.stderr.splitlines()
                if "cuteafd plan" in line and "--deployment" in line)
    assert plan[plan.index("--speculator") + 1] == "dspark"
    fixed = _family_launch_result(tmp_path / "fixed", config, "test/ml4",
        f"RTX_GPUS={gpus}\nSPECULATOR=dspark\nDRAFT_LENGTH=2\nVISION=off\nAUDIO=off\n")
    assert fixed.returncode == 0, fixed.stderr
    fixed_serve = next(shlex.split(line) for line in fixed.stderr.splitlines()
                      if "docker run -d" in line and "serve-glm" in line)
    assert "--dspark" in fixed_serve
    assert fixed_serve[fixed_serve.index("--draft-length") + 1] == "2"
    disabled = _family_launch_result(tmp_path / "off", config, "test/ml4",
                                    f"RTX_GPUS={gpus}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n")
    assert disabled.returncode == 0, disabled.stderr
    serve = next(shlex.split(line) for line in disabled.stderr.splitlines()
                 if "docker run -d" in line and "serve-glm" in line)
    assert "--dspark" not in serve and "--draft" not in serve
    plan = next(shlex.split(line) for line in disabled.stderr.splitlines()
                if "cuteafd plan" in line and "--deployment" in line)
    assert plan[plan.index("--speculator") + 1] == "off"
    refused = _family_launch_result(tmp_path / "spec", config, "test/ml4", "SPECULATOR=dflash2\nVISION=off\nAUDIO=off\n")
    assert refused.returncode != 0 and "bundled mtp_dspark" in refused.stderr
    # Its ml42 head split runs heads and context on two GPUs as explicit requests.
    for mode in ("context", "heads"):
        placed = _family_launch_result(tmp_path / mode, config, "test/ml4",
                                       f"RTX_GPUS=2\nATTENTION_PLACEMENT={mode}\nVISION=off\nAUDIO=off\n")
        assert placed.returncode == 0, placed.stderr
        plan = next(shlex.split(line) for line in placed.stderr.splitlines()
                    if "cuteafd plan" in line and "--deployment" in line)
        assert plan[plan.index("--attention-placement") + 1] == mode
    refused = _family_launch_result(tmp_path / "bad", config, "test/ml4", "ATTENTION_PLACEMENT=ring\nVISION=off\nAUDIO=off\n")
    assert refused.returncode != 0 and "auto, layers, heads or context" in refused.stderr


def test_glm53_all_local_two_rtx_launch_has_no_spark_peers(tmp_path):
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3,
    }, "test/glm", "SPARK_COUNT=0\nRTX_GPUS=2\nRTX_EXPERT_LAYERS=all\nSPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glm " in line)
    assert "--split-device 1" in launch
    assert "--rtx-expert-layers all" in launch
    assert "--peers" not in launch
    assert "cuteafd expertd-native" not in result.stderr
    assert "--local-experts" not in launch
    assert "--prefill-waves 1" in launch and "CUTEAFD_GLM_PREFILL_LANES" not in launch
    assert "--rdma-endpoints" not in result.stderr


@pytest.mark.parametrize("value", [None, "auto", "0", "2", "all"])
def test_glm_flash_forwards_explicit_rtx_expert_onboarding(tmp_path, value):
    keys = "SPECULATOR=off\n"
    if value is not None:
        keys += f"RTX_EXPERT_LAYERS={value}\n"
    result = _family_launch_result(tmp_path, {
        "model_type": "glm5_next", "num_hidden_layers": 2,
        "mlp_layer_types": ["sparse"] * 2,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"],
    }, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    if value is None:
        assert "--rtx-expert-layers" not in launch
    else:
        assert f"--rtx-expert-layers {value}" in launch


@pytest.mark.parametrize("value", ["-1", "max", "50%", "101%", "half", "5x"])
def test_glm53_rejects_invalid_tp2_expert_limit_before_launch(tmp_path, value):
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3,
    }, "test/glm", f"RTX_EXPERT_LAYERS={value}\n")
    assert result.returncode == 2 and "RTX_EXPERT_LAYERS must be" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines()) and "nest drop-caches" not in result.stderr


@pytest.mark.parametrize("value", [None, "off", "on"])
def test_glm53_rejects_retired_peer_expert_ranges(tmp_path, value):
    keys = "" if value is None else f"RTX_EXPERT_PEER={value}\n"
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3,
    }, "test/glm", keys)
    if value is not None:
        assert result.returncode == 2
        assert "unused configuration key: RTX_EXPERT_PEER" in result.stderr
        assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines()) and "nest drop-caches" not in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glm " in line)
        assert "--peer-expert-ranges" not in launch


@pytest.mark.parametrize("value", [None, "off", "on"])
def test_deepseek_v4_rejects_retired_peer_expert_ranges(tmp_path, value):
    keys = "" if value is None else f"RTX_EXPERT_PEER={value}\n"
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/dsv4", keys)
    if value == "on":
        assert result.returncode == 2
        assert "GPU1 whole-layer expert ranges were replaced by TP2 halves (v3 P4); remove RTX_EXPERT_PEER" in result.stderr
        assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())
    else:
        assert result.returncode == 0, result.stderr
        launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-dsv4" in line)
        assert "--peer-expert-ranges" not in launch


@pytest.mark.parametrize("value", ["-1", "max", "50%", "101%", "half", "5x"])
def test_deepseek_v4_rejects_invalid_local_limit_before_launch(tmp_path, value):
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/dsv4",
                                  f"RTX_EXPERT_LAYERS={value}\n")
    assert result.returncode == 2 and "RTX_EXPERT_LAYERS must be" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines()) and "nest drop-caches" not in result.stderr


@pytest.mark.parametrize("layout,physical_gpus,split", [
    ("RTX_GPUS=1\n", (0, 1), False),
    ("RTX_GPUS=auto\n", (0,), False),
    ("COORDINATOR_GPUS=1\n", (0, 1), False),
    ("COORDINATOR_GPUS=0,1\nCOORDINATOR_SPLIT=off\n", (0, 1), False),
    ("RTX_GPUS=auto\n", (0, 1), True),
    ("RTX_GPUS=2\n", (0, 1), True),
    ("COORDINATOR_GPUS=1,0\n", (0, 1), True),
    ("RTX_GPUS=1\nCOORDINATOR_SPLIT=heads\n", (0, 1), True),
])
@pytest.mark.parametrize("precision", ["", "GLM5_FLASH_KDA_FP8=auto\nGLM5_FLASH_FP8_HEAD=auto\n"])
def test_glmf_precision_defaults_follow_serving_split(tmp_path, layout, physical_gpus, split, precision):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  layout + precision,
                                  physical_gpus=physical_gpus)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert ("--split-device" in launch) == split
    # The shared Rust resolver selects the checkpoint/topology head; shell passes auto.
    # Native KDA and BF16 heads stay unchanged on every topology.
    assert "--kda-fp8 off" in launch
    assert "--fp8-head auto" in launch
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    assert plans and all("--fp8-head auto" in plan and plan.count("--fp8-head") == 1 for plan in plans), plans
    assert launch.count("--kda-fp8") == launch.count("--fp8-head") == 1
    assert launch.count("--snapshot ") == 1
    assert "--kda-output-shard" not in launch
    assert "--kda-prefill-expanded" not in launch
    # Prefill over FP8 weights defaults to W8A8 MLA + FFN: nothing forwarded (daemon default mla/true),
    # KDA W8A8 stays opt-in, and KDA FP8 conversion stays off.
    assert "--fp8-prefill" not in shlex.split(launch)
    assert "CUTEAFD_FP8_PREFILL=auto" in launch


@pytest.mark.parametrize("keys,shard", [("", False), ("GLM5_FLASH_KDA_FP8=row128\n", True),
                                        ("GLM5_FLASH_KDA_FP8=row128\nGLM5_FLASH_KDA_SPLIT=partials\n", False),
                                        ("GLM5_FLASH_KDA_FP8=off\n", False)])
def test_glmf_split_token_rows_follow_fp8_kda(tmp_path, keys, shard):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "RTX_GPUS=2\n" + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert ("--kda-output-shard" in launch) == shard


@pytest.mark.parametrize("layout", ["RTX_GPUS=1\n", "RTX_GPUS=2\n"])
@pytest.mark.parametrize("kda,head", [("off", "off"), ("row128", "on"), ("channel", "off")])
def test_glmf_explicit_precision_wins_on_either_layout(tmp_path, layout, kda, head):
    keys = f"GLM5_FLASH_KDA_FP8={kda}\nGLM5_FLASH_FP8_HEAD={head}\n"
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  layout + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert f"--kda-fp8 {kda}" in launch
    assert f"--fp8-head {'true' if head == 'on' else 'false'}" in launch
    assert launch.count("--kda-fp8") == launch.count("--fp8-head") == 1
    assert launch.count("--snapshot ") == 1


@pytest.mark.parametrize("layout,keys,kda,head", [
    ("RTX_GPUS=1\n", "GLM5_FLASH_KDA_FP8=off\n", "off", "auto"),
    ("RTX_GPUS=1\n", "GLM5_FLASH_FP8_HEAD=off\n", "off", "false"),
    ("RTX_GPUS=2\n", "GLM5_FLASH_KDA_FP8=off\n", "off", "auto"),
    ("RTX_GPUS=2\n", "GLM5_FLASH_FP8_HEAD=off\n", "off", "false"),
])
def test_glmf_precision_overrides_are_independent(tmp_path, layout, keys, kda, head):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  layout + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert f"--kda-fp8 {kda}" in launch
    assert f"--fp8-head {head}" in launch


@pytest.mark.parametrize("layout,accepted", [("RTX_GPUS=1\n", True), ("RTX_GPUS=2\n", False)])
def test_glmf_kda_prefill_validation_uses_resolved_precision(tmp_path, layout, accepted):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "GLM5_FLASH_KDA_FP8=row128\nFP8_PREFILL=mla,ffn,kda-in,kda-o\n" + layout)
    assert result.returncode == (0 if accepted else 2), result.stderr
    if accepted:
        assert "CUTEAFD_FP8_PREFILL=mla,ffn,kda-in,kda-o" in result.stderr
    else:
        assert "GLM5_FLASH_KDA_SPLIT=partials" in result.stderr
        assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,expected", [
    ("GLM5_FLASH_KDA_FP8=row128\n", ["--kda-fp8 row128"]),
    ("GLM5_FLASH_KDA_FP8=channel\n", ["--kda-fp8 channel"]),
    ("GLM5_FLASH_FP8_HEAD=on\n", ["--fp8-head true"]),
    ("FP8_PREFILL=off\n", ["CUTEAFD_FP8_PREFILL=off"]),
    ("FP8_PREFILL=ffn\n", ["CUTEAFD_FP8_PREFILL=ffn"]),
    ("FP8_PREFILL=mla,ffn,kda-in\n", ["CUTEAFD_FP8_PREFILL=mla,ffn,kda-in"]),
    ("GLM5_FLASH_KDA_FP8=row128\nGLM5_FLASH_KDA_SPLIT=partials\nFP8_PREFILL=kda-o\n",
     ["CUTEAFD_FP8_PREFILL=kda-o"]),
])
def test_glmf_single_copy_fp8_options_are_forwarded(tmp_path, keys, expected):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    for option in expected:
        assert option in launch, launch


@pytest.mark.parametrize("key,value,message", [
    ("FP8_PREFILL", "all", "FP8_PREFILL invalid group"),
    ("FP8_PREFILL", "mla,mla", "FP8_PREFILL repeats group"),
    ("FP8_PREFILL", "mla,", "FP8_PREFILL must be"),
    ("GLM5_FLASH_ATTENTION_FP8_PREFILL", "mla", "unknown configuration key"),
    ("GLM5_FLASH_FFN_FP8_PREFILL", "on", "unknown configuration key"),
    ("FP8_EXPERT_PREFILL", "auto", "unknown configuration key"),
    # The pre-v5.1 spellings are gone: a generic unknown/unused-key refusal, no alias.
    ("GLM5_FLASH_FP8_PREFILL", "mla", "GLM5_FLASH_FP8_PREFILL"),
    ("GLMF_FP8_PREFILL", "mla", "GLMF_FP8_PREFILL"),
    ("GLMF_KDA_FP8", "row128", "GLMF_KDA_FP8"),
    ("GLMF_FP8_HEAD", "on", "GLMF_FP8_HEAD"),
    ("GLM5_FLASH_FP8_HEAD", "maybe", "GLM5_FLASH_FP8_HEAD must be auto, on, off or packed"),
    ("GLM5_FLASH_FP8_HEAD", "bf16", "GLM5_FLASH_FP8_HEAD must be auto, on, off or packed"),
    ("GLM5_FLASH_INDEX_CACHE", "tails", "GLM5_FLASH_INDEX_CACHE must be"),
])
def test_glmf_invalid_fp8_options_fail_before_workers_launch(tmp_path, key, value, message):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf",
                                  f"GLM5_FLASH_KDA_FP8=off\n{key}={value}\n")
    assert result.returncode != 0 and message in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "cuteafd plan" not in line
                   and "python3 -I -" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("layout,physical_gpus", [("RTX_GPUS=1\n", (0, 1)), ("RTX_GPUS=auto\n", (0,)),
                                                  ("COORDINATOR_GPUS=0,1\nCOORDINATOR_SPLIT=off\n", (0, 1))])
def test_glmf_packed_head_reaches_serve_and_plan_on_one_gpu(tmp_path, layout, physical_gpus):
    """GLM5_FLASH_FP8_HEAD=packed (mirroring V41_FP8_HEAD=packed) keeps the exact 12-bit head:
    serve-glmf and its plan both get --fp8-head packed, once, beside the default native KDA."""
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  layout + "GLM5_FLASH_FP8_HEAD=packed\n", physical_gpus=physical_gpus)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert "--split-device" not in launch
    assert "--fp8-head packed" in launch and launch.count("--fp8-head") == 1, launch
    assert "--kda-fp8 off" in launch
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    assert plans and all("--fp8-head packed" in plan and plan.count("--fp8-head") == 1 for plan in plans), plans


@pytest.mark.parametrize("layout", ["RTX_GPUS=2\n", "RTX_GPUS=auto\n", "COORDINATOR_GPUS=1,0\n"])
@pytest.mark.parametrize("model", ["test/glmf", "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6"])
def test_glmf_packed_head_split_validation_reaches_checkpoint_aware_daemon(tmp_path, layout, model):
    # The launcher does not know the head format. Native K6 ignores conversion;
    # the daemon separately refuses packed BF16 heads on a split.
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], model,
                                  layout + "GLM5_FLASH_FP8_HEAD=packed\n", physical_gpus=(0, 1))
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert "--split-device" in launch and "--fp8-head packed" in launch, launch
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    assert plans and all("--fp8-head packed" in plan for plan in plans), plans


def test_glmf_packed_head_refuses_an_explicit_tensor_target_head(tmp_path):
    """The packed head runs its own exact GEMV, like the FP8 head: tensor is refused, exact forwarded."""
    keys = "RTX_GPUS=1\nGLM5_FLASH_FP8_HEAD=packed\n"
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  keys + "GLM5_FLASH_TARGET_HEAD=tensor\n")
    assert result.returncode == 2 and "set GLM5_FLASH_FP8_HEAD=off" in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())
    (tmp_path / "exact").mkdir()
    result = _family_launch_result(tmp_path / "exact", SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  keys + "GLM5_FLASH_TARGET_HEAD=exact\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert "--fp8-head packed" in launch and "--target-head exact" in launch, launch


GLMF_TWO_LAYER = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
                  "layer_types": ["linear_attention", "deepseek_sparse_attention"]}


@pytest.mark.parametrize("keys,forwarded", [
    # auto (unset) forwards nothing: the shared setting applies (tensor over the BF16 head; the FP8 head's
    # own program otherwise), so both default launch lines are unchanged.
    ("", None), ("GLM5_FLASH_TARGET_HEAD=auto\n", None), ("GLM5_FLASH_FP8_HEAD=off\n", None),
    ("GLM5_FLASH_FP8_HEAD=off\nGLM5_FLASH_TARGET_HEAD=auto\n", None),
    # Explicit settings are forwarded; exact stays an explicit diagnostic.
    ("GLM5_FLASH_FP8_HEAD=off\nGLM5_FLASH_TARGET_HEAD=tensor\n", "tensor"),
    ("GLM5_FLASH_FP8_HEAD=off\nGLM5_FLASH_TARGET_HEAD=exact\n", "exact"),
    ("GLM5_FLASH_TARGET_HEAD=exact\n", "exact")])
def test_glmf_target_head_defaults_to_tensor_with_the_bf16_head(tmp_path, keys, forwarded):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf",
                                  "RTX_GPUS=1\n" + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert ("--target-head" in launch) == (forwarded is not None), launch
    if forwarded:
        assert f"--target-head {forwarded}" in launch, launch


def test_glmf_fp8_head_launch_is_identical_with_and_without_the_target_head_key(tmp_path):
    """The FP8-head default config is byte-for-byte unaffected by the target-head default."""
    lines = []
    for index, keys in enumerate(["", "GLM5_FLASH_TARGET_HEAD=auto\n"]):
        root = tmp_path / str(index)
        root.mkdir()
        result = _family_launch_result(root, GLMF_TWO_LAYER, "test/glmf",
                                      "RTX_GPUS=1\n" + keys)
        assert result.returncode == 0, result.stderr
        launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
        assert "--fp8-head auto" in launch and "--target-head" not in launch, launch
        lines.append(launch.replace(str(root), "ROOT"))
    assert lines[0] == lines[1], lines


@pytest.mark.parametrize("keys,message", [
    ("GLM5_FLASH_FP8_HEAD=off\nGLM5_FLASH_TARGET_HEAD=fp8\n", "GLM5_FLASH_TARGET_HEAD must be auto, exact or tensor"),
    # The launcher's FP8 head default (auto) is on: an explicit tensor target head needs the BF16 head.
    ("GLM5_FLASH_TARGET_HEAD=tensor\n", "set GLM5_FLASH_FP8_HEAD=off"),
    ("GLM5_FLASH_FP8_HEAD=on\nGLM5_FLASH_TARGET_HEAD=tensor\n", "set GLM5_FLASH_FP8_HEAD=off"),
])
def test_glmf_target_head_rejects_bad_values_and_explicit_tensor_with_the_fp8_head(tmp_path, keys, message):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf", keys)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("value", [None, "exact", "tensor", "fp8"])
def test_glmf_serving_head_has_no_arithmetic_selection(tmp_path, value):
    keys = "" if value is None else f"GLM5_FLASH_DRAFT_HEAD={value}\n"
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf",
                                  "RTX_GPUS=1\n" + keys)
    if value is None:
        assert result.returncode == 0, result.stderr
        launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
        assert "--draft-head" not in launch, launch
        return
    assert result.returncode == 2, result.stderr
    assert "unused configuration key: GLM5_FLASH_DRAFT_HEAD" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,forwarded", [("", None), ("TARGET_HEAD=tensor\n", "tensor"),
                                           ("TARGET_HEAD=exact\n", "exact")])
def test_target_head_key_is_forwarded_to_the_coordinator_only_when_set(tmp_path, keys, forwarded):
    """TARGET_HEAD (every family's BF16 target head) reaches the coordinator as CUTEAFD_TARGET_HEAD only
    when set: unset launch lines are unchanged and the engine's default (tensor) applies."""

    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf",
                                  "RTX_GPUS=1\n" + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert ("CUTEAFD_TARGET_HEAD" in launch) == (forwarded is not None), launch
    if forwarded:
        assert f"CUTEAFD_TARGET_HEAD={forwarded}" in launch, launch


def test_target_head_key_rejects_bad_values_before_launch(tmp_path):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf", "TARGET_HEAD=fp8\n")
    assert result.returncode == 2 and "TARGET_HEAD must be tensor or exact" in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())



def test_fixed_length_without_drafter_preserves_precision_defaults(tmp_path):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf",
                                  "RTX_GPUS=1\nSPECULATOR=off\nDRAFT_LENGTH=4\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert "--draft-length 4" in launch, launch
    assert "--draft-linear" not in launch, launch
    assert "--draft-fp8" not in launch, launch


@pytest.mark.parametrize("keys,forwarded", [("", None), ("GLM5_FLASH_DRAFT_LINEAR=w8a16\n", None),
                                           ("GLM5_FLASH_DRAFT_LINEAR=wide\n", "wide"),
                                           ("GLM5_FLASH_DRAFT_LINEAR=w8a8\n", "w8a8")])
def test_glmf_draft_linear_is_forwarded_only_past_w8a16(tmp_path, keys, forwarded):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf",
                                  "RTX_GPUS=1\n" + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    if forwarded is None:
        assert "--draft-linear" not in launch, launch
    else:
        assert f"--draft-linear {forwarded}" in launch and launch.count("--draft-linear") == 1, launch


def test_glmf_draft_linear_rejects_unknown_values_before_launch(tmp_path):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf",
                                  "GLM5_FLASH_DRAFT_LINEAR=w4a16\n")
    assert result.returncode != 0 and "GLM5_FLASH_DRAFT_LINEAR must be w8a16, wide or w8a8" in result.stderr, \
        result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "cuteafd plan" not in line
                   and "python3 -I -" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,env", [
    ("", []),
    ("GLM5_FLASH_EXL3_WORKER_PATH=async\n", []),
    ("GLM5_FLASH_EXL3_WORKER_PATH=blocking\n", ["-e CUTEAFD_EXL3_WORKER_PATH=blocking"]),
    ("GLM5_FLASH_EXL3_ROUTE_DUMP=/data/routes-1\n",
     ["-v /data/routes-1:/data/routes-1", "-e CUTEAFD_EXL3_ROUTE_DUMP=/data/routes-1/routes",
      "-e CUTEAFD_EXL3_ROUTE_DUMP_CALLS=200000"]),
    ("GLM5_FLASH_EXL3_ROUTE_DUMP=/data/r\nGLM5_FLASH_EXL3_ROUTE_DUMP_CALLS=5000\n",
     ["-e CUTEAFD_EXL3_ROUTE_DUMP=/data/r/routes", "-e CUTEAFD_EXL3_ROUTE_DUMP_CALLS=5000"]),
])
def test_glmf_exl3_worker_env_reaches_only_the_spark_workers(tmp_path, keys, env):
    """The Spark worker's host path and route capture are worker environment: forwarded to
    every Spark rank's container, never to the coordinator; the defaults add nothing."""
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    workers = [line for line in lines if "cuteafd expertd-native" in line]
    coordinator = next(line for line in lines if "cuteafd serve-glmf" in line)
    assert workers and "CUTEAFD_EXL3_" not in coordinator
    for worker in workers:
        for flag in env:
            assert f" {flag} " in worker, worker
        if not env:
            assert "CUTEAFD_EXL3_WORKER_PATH" not in worker and "CUTEAFD_EXL3_ROUTE_DUMP" not in worker


@pytest.mark.parametrize("keys,message", [
    ("GLM5_FLASH_EXL3_WORKER_PATH=spin\n", "GLM5_FLASH_EXL3_WORKER_PATH must be async or blocking"),
    ("GLM5_FLASH_EXL3_ROUTE_DUMP=routes\n", "GLM5_FLASH_EXL3_ROUTE_DUMP must be an absolute directory"),
    ("GLM5_FLASH_EXL3_ROUTE_DUMP=/data/r x\n", "GLM5_FLASH_EXL3_ROUTE_DUMP must be an absolute directory"),
    ("GLM5_FLASH_EXL3_ROUTE_DUMP=/data/r\nGLM5_FLASH_EXL3_ROUTE_DUMP_CALLS=0\n",
     "GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS must be a positive call count"),
    ("GLM5_FLASH_EXL3_ROUTE_DUMP=/data/r\nSPARK_COUNT=0\n", "GLM5_FLASH_EXL3_ROUTE_DUMP records Spark expert calls"),
])
def test_glmf_exl3_worker_env_rejects_bad_requests_before_launch(tmp_path, keys, message):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf", keys)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,compact", [("", False), ("GLM5_FLASH_INDEX_CACHE=keys\n", False),
                                         ("GLM5_FLASH_INDEX_CACHE=compact\n", True)])
def test_glmf_index_cache_is_forwarded_only_when_compact(tmp_path, keys, compact):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert ("--index-cache compact" in launch) == compact, launch
    assert "--index-cache keys" not in launch


@pytest.mark.parametrize("keys,expected,absent", [
    ("", ["--prefill-waves 3", "--prefill-rows 2752", "--prefill-span-rows 8256"],
     ["--headroom-gib", "--graph-budget-mib"]),
    ("PREFILL_WAVES=4\nPREFILL_ROWS=2048\n",
     ["--prefill-waves 4", "--prefill-rows 2048", "--prefill-span-rows 8192"], []),
    ("PREFILL_WAVES=1\n", ["--prefill-waves 1", "--prefill-rows 4096", "--prefill-span-rows 4096"], []),
    # The shared memory policy replaces GLM Flash's own headroom and graph-budget keys.
    ("FAMILY_RESERVE=1GiB\n", ["cuteafd --family-reserve 1GiB serve-glmf", "--prefill-waves 3"],
     ["--headroom-gib", "--graph-budget-mib", "--gpu-reserve"]),
    ("GPU_RESERVE=2GiB\n", ["cuteafd --gpu-reserve 2GiB serve-glmf"], ["--headroom-gib", "--graph-budget-mib"]),
])
def test_glmf_resolved_units_and_memory_policy_are_forwarded(tmp_path, keys, expected, absent):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-glmf --snapshot" in line)
    for option in expected:
        assert option in launch, launch
    argv = shlex.split(launch)
    for flag in ["--prefill-rows", "--prefill-waves", "--prefill-span-rows"]:
        assert argv.count(flag) == 1, launch
    plan = next(shlex.split(line) for line in result.stderr.splitlines()
                if "cuteafd plan" in line and "--deployment" in line)
    if "PREFILL_WAVES=" in keys:
        assert plan[plan.index("--prefill-waves") + 1] == keys.split("PREFILL_WAVES=", 1)[1].splitlines()[0]
    assert "--prefill-lanes" not in plan
    for option in absent:
        assert option not in launch, launch


@pytest.mark.parametrize("key,value,message", [
    ("PREFILL_WAVES", "0", "PREFILL_WAVES must be 1 to 4"),
    ("PREFILL_WAVES", "5", "PREFILL_WAVES must be 1 to 4"),
    ("PREFILL_ROWS", "2000", "PREFILL_ROWS must be a multiple of 64"),
    ("PREFILL_ROWS", "8192", "PREFILL_ROWS must be a multiple of 64"),
    ("PREFILL_ROWS", "0", "PREFILL_ROWS must be a multiple of 64"),
    # Deleted outright: no alias and no removed-key diagnostic.
    ("GLM5_FLASH_HEADROOM_GIB", "1", "unknown configuration key: GLM5_FLASH_HEADROOM_GIB"),
    ("GLM5_FLASH_GRAPH_BUDGET_MIB", "512", "unknown configuration key: GLM5_FLASH_GRAPH_BUDGET_MIB"),
    ("FAMILY_RESERVE", "-1", "FAMILY_RESERVE must be a size"),
    ("FAMILY_RESERVE", "10%", "FAMILY_RESERVE must be a size"),
    ("MEMORY_PADDING", "10%", "MEMORY_PADDING must be a size"),
    ("MEMORY_PADDING", "-1", "MEMORY_PADDING must be a size"),
    ("GRAPH_DISABLE_LOW_MEM", "10%", "GRAPH_DISABLE_LOW_MEM must be a size"),
    ("GRAPH_DISABLE_LOW_MEM", "spark=50MiB", "GRAPH_DISABLE_LOW_MEM must be a size"),
    ("GRAPH_NODE_PADDING", "rtx=1", "GRAPH_NODE_PADDING must be a percentage"),
    ("GRAPH_NODE_PADDING", "-1", "GRAPH_NODE_PADDING must be a percentage"),
    ("GRAPH_NODE_PADDING", "rtx=1,rtx=2", "GRAPH_NODE_PADDING must be a percentage"),
    ("GPU_RESERVE", "1TiB", "GPU_RESERVE must be a size"),
])
def test_glmf_invalid_units_or_memory_keys_fail_before_workers_launch(tmp_path, key, value, message):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", f"{key}={value}\n")
    assert result.returncode == 2 and message in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


MEMORY_POLICY_KEYS = {
    "GPU_MEMORY_CAP": ("--gpu-memory-cap", "80GiB"), "SPARK_MEMORY_CAP": ("--spark-memory-cap", "100GiB"),
    "GPU_RESERVE": ("--gpu-reserve", "3GiB"), "SPARK_RESERVE": ("--spark-reserve", "2.5GiB"),
    "FAMILY_RESERVE": ("--family-reserve", "512MiB"), "MEMORY_PADDING": ("--memory-padding", "100MiB"), "KV_TARGET_TOKENS": ("--kv-target-tokens", "1048576"),
    "GRAPH_DISABLE_LOW_MEM": ("--graph-disable-low-mem", "gpu0=50MiB,gpu1=0"),
    "GRAPH_NODE_PADDING": ("--graph-node-padding", "rtx=2.5%,spark=20"),
    "KV_MIN_TOKENS": ("--kv-min-tokens", "131072"), "KV_MAX_TOKENS": ("--kv-max-tokens", "4194304"),
}


@pytest.mark.parametrize("family", ["glm5_flash", "glm5", "mimo_v2", "deepseek_v4", "qwen4", "kimi_k3"])
def test_every_memory_policy_key_reaches_the_plan_and_the_serve_argv(tmp_path, family):
    config = ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
              if family == "glm5" else {"model_type": "deepseek_v4"}
              if family == "deepseek_v4" else {"model_type": "kimi_k3", "text_config": {
                  "model_type": "kimi_linear", "num_hidden_layers": 93,
                  "first_k_dense_replace": 1, "moe_layer_freq": 1}}
              if family == "kimi_k3" else SPLIT_CONFIGS["mimo_flash" if family == "mimo_v2" else family])
    keys = "RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + "".join(
        f"{key}={value}\n" for key, (_, value) in MEMORY_POLICY_KEYS.items())
    result = _family_launch_result(tmp_path, config, "test/model", keys)
    assert result.returncode == 0, result.stderr
    plan = shlex.split(next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line and "--deployment" in line))
    serve = shlex.split(next(line for line in result.stderr.splitlines() if " serve-" in line and "--snapshot" in line))
    serve = serve[serve.index("cuteafd"):]
    subcommand = next(index for index, token in enumerate(serve) if token.startswith("serve-"))
    for key, (flag, value) in MEMORY_POLICY_KEYS.items():
        # Global flags: they precede the serve subcommand.
        assert serve.count(flag) == 1 and serve.index(flag) < subcommand, (key, serve)
        assert serve[serve.index(flag) + 1] == value, (key, serve)
        if key == "GPU_MEMORY_CAP":
            # The plan takes the resolved cap: the smaller of the card and the key, in bytes
            # (Qwen4 also subtracts NVML-reported foreign occupancy from it).
            used = (98304 - 97000) << 20 if family == "qwen4" else 0
            assert plan.count(flag) == 1 and plan[plan.index(flag) + 1] == str((80 << 30) - used), plan
        else:
            assert plan.count(flag) == 1 and plan[plan.index(flag) + 1] == value, (key, plan)
    workers = [shlex.split(line) for line in result.stderr.splitlines() if "expertd-native" in line]
    for worker in workers:
        assert worker[worker.index("--spark-memory-cap") + 1] == "100GiB"
        assert worker[worker.index("--spark-reserve") + 1] == "2.5GiB"
        assert worker[worker.index("--graph-node-padding") + 1] == "rtx=2.5%,spark=20"
        assert "--gpu-memory-cap" not in worker and "--family-reserve" not in worker and "--memory-padding" not in worker and "--graph-disable-low-mem" not in worker


@pytest.mark.parametrize("key,value", [("GPU_MEMORY_CAP", "90%"), ("SPARK_MEMORY_CAP", "50%"),
    ("GPU_RESERVE", "2TiB"), ("SPARK_RESERVE", "1.0000001GiB"), ("FAMILY_RESERVE", "1 GiB"),
    ("KV_TARGET_TOKENS", "2M"), ("KV_MIN_TOKENS", "0"), ("KV_MAX_TOKENS", "-1")])
def test_memory_policy_keys_reject_percentages_and_invalid_units(tmp_path, key, value):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model", f"{key}={value}\n")
    assert result.returncode != 0
    assert f"{key} must be" in result.stderr or "unquoted whitespace" in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("key", ["COORDINATOR_GPU_BUDGET_GIB", "MEMORY_RESERVATION", "SPARK_DEVICE_BUDGET_BYTES",
                                 "GLM5_FLASH_HEADROOM_GIB", "GLM5_FLASH_GRAPH_BUDGET_MIB", "COORDINATOR_GPU_HEADROOM_GIB"])
def test_replaced_memory_keys_are_unknown(tmp_path, key):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model", f"{key}=1\n")
    assert result.returncode != 0
    assert f"unknown configuration key: {key}" in result.stderr


GLMF_CONFIG = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
               "layer_types": ["linear_attention", "deepseek_sparse_attention"]}


@pytest.mark.parametrize("family", ["mimo_v2", "glm5_flash", "step5", "qwen4", "qwen3_5", "deepseek_v4", "glm5", "deepseek_v41"])
@pytest.mark.parametrize("mode", [None, "unrestricted", "exact"])
def test_packed_prefill_mode_forwarding(tmp_path, family, mode):
    config = {"glm5_flash": GLMF_CONFIG, "qwen3_5": DENSE_CONFIG,
              "qwen4": {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
                        "layer_types": ["linear_attention", "full_attention"]}},
              "step5": {"model_type": "step5_vl", "text_config": {"model_type": "step5", "num_hidden_layers": 92,
                        "moe_layer_list": list(range(3, 91))}},
              "mimo_v2": {"model_type": "mimo_v2", "hidden_size": 6144,
                          "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
              "deepseek_v4": {"model_type": "deepseek_v4"},
              "deepseek_v41": {"model_type": "deepseek_v41"},
              "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}}[family]
    keys = "SPECULATOR=off\nVISION=off\nAUDIO=off\n" + (f"PREFILL_PACKING={mode}\n" if mode else "")
    model = "test/packed"
    if family == "deepseek_v41":
        model = "deepseek-ai/DeepSeek-V4.1-Flash"
        keys += "MODEL_REVISION=\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
    if family == "step5":
        keys += "SPARK_COUNT=4\nRTX_GPUS=1\n" + "".join(
            f"SPARK_{rank}_HOST=h{rank}\nSPARK_{rank}_LANE_A=10.0.0.{rank + 1}\n" for rank in range(1, 4))
    if family == "qwen3_5":
        keys += "SPARK_COUNT=0\n"
    result = _family_launch_result(tmp_path, config, model, keys,
        deployment_overrides={"executable": True} if family == "qwen3_5" else None,
        encoder_plan={"spark_budget_bytes": 108 << 30} if family == "step5" else
            {"placement_supported": True, "fits": True, "spark_ranks": 0} if family == "qwen3_5" else None)
    assert result.returncode == 0, result.stderr
    command = {"glm5_flash": "serve-glmf", "mimo_v2": "serve-mimo", "step5": "serve-step5",
               "qwen4": "serve-qwen4", "qwen3_5": "serve-qwen35", "deepseek_v4": "serve-dsv4", "glm5": "serve-glm",
               "deepseek_v41": "serve-native"}[family]
    launch = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd" in line and command in shlex.split(line))
    if mode is None:
        assert "--prefill-packing" not in launch
    else:
        assert launch[launch.index("--prefill-packing") + 1] == mode


@pytest.mark.parametrize("mode", [None, "unrestricted", "exact"])
def test_kimi_packed_prefill_mode_forwarding(tmp_path, mode):
    config = {"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
        "first_k_dense_replace": 1, "moe_layer_freq": 1}}
    keys = "SPARK_COUNT=6\nRTX_GPUS=2\nCOORDINATOR_GPUS=0,1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    keys += "".join(f"SPARK_{rank}_HOST=h{rank}\nSPARK_{rank}_LANE_A=10.0.0.{rank + 1}\n" for rank in range(1, 6))
    if mode:
        keys += f"PREFILL_PACKING={mode}\n"
    result = _family_launch_result(tmp_path, config, "test/Kimi-K3", keys,
        extra_args=("--wip", "packed-kimi"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30})
    assert result.returncode == 0, result.stderr
    launch = next(shlex.split(line) for line in result.stderr.splitlines() if "serve-kimi --snapshot" in line)
    if mode is None:
        assert "--prefill-packing" not in launch
    else:
        assert launch[launch.index("--prefill-packing") + 1] == mode


def test_packed_prefill_mode_rejects_unknown_value(tmp_path):
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", "PREFILL_PACKING=approximate\n")
    assert result.returncode == 2 and "PREFILL_PACKING must be unrestricted or exact" in result.stderr


@pytest.mark.parametrize("mode", [None, "unrestricted", "exact"])
def test_glmf_shared_packing_option_needs_no_batch_gate(tmp_path, mode):
    keys = f"PREFILL_PACKING={mode}\n" if mode else ""
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    if mode is None:
        assert "--prefill-packing" not in launch
    else:
        assert launch[launch.index("--prefill-packing") + 1] == mode


@pytest.mark.parametrize("keys,expected,absent", [
    ("", (), ("CUTEAFD_GLMF_ROUTE_RING_CHECK", "CUTEAFD_GLMF_DRAFT_POLICY")),
])
def test_glmf_draft_policy_keys_reach_the_coordinator(tmp_path, keys, expected, absent):
    """The shared draft policy has no family switch and no route ring."""
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    for option in expected:
        assert option in launch, (option, launch)
    for option in absent:
        assert option not in launch, (option, launch)


@pytest.mark.parametrize("keys,message", [
    ("GLM5_FLASH_DRAFT_POLICY=shared\n", "unknown configuration key: GLM5_FLASH_DRAFT_POLICY"),
    ("GLM5_FLASH_DRAFT_POLICY=cycle\n", "unknown configuration key: GLM5_FLASH_DRAFT_POLICY"),
    ("GLM5_FLASH_ROUTE_RING_CHECK=on\n", "unknown configuration key: GLM5_FLASH_ROUTE_RING_CHECK"),
    ("GLM5_FLASH_DRAFT_TRACE=yes\n", "unknown configuration key: GLM5_FLASH_DRAFT_TRACE"),
])
def test_glmf_draft_policy_keys_reject_bad_values_before_launch(tmp_path, keys, message):
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", keys)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,forwarded", [("", None), ("GLM5_FLASH_KDA_STATE=f32\n", None),
                                             ("GLM5_FLASH_KDA_STATE=bf16\n", "bf16"),
                                             ("GLM5_FLASH_KDA_STATE=bf16-tile\n", "bf16-tile")])
@pytest.mark.parametrize("projection", ("off", "row128", "channel"))
def test_glmf_kda_state_is_forwarded_with_either_kda_storage(tmp_path, keys, forwarded, projection):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  f"RTX_GPUS=1\nGLM5_FLASH_KDA_FP8={projection}\n" + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    if forwarded is None:
        assert "--kda-state" not in launch
    else:
        assert f"--kda-state {forwarded}" in launch and launch.count("--kda-state") == 1


@pytest.mark.parametrize("keys,message", [
    ("RTX_GPUS=2\nGLM5_FLASH_KDA_FP8=off\nGLM5_FLASH_KDA_STATE=bf16\n", "without a head split"),
    ("RTX_GPUS=1\nGLM5_FLASH_KDA_FP8=off\nGLM5_FLASH_KDA_STATE=fp16\n", "GLM5_FLASH_KDA_STATE must be"),
])
def test_glmf_kda_state_rejects_unsupported_layouts_before_launch(tmp_path, keys, message):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  keys)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,schedule", [("", None), ("GLM5_FLASH_EXL3_SCHEDULE=default\n", None),
                                            ("GLM5_FLASH_EXL3_SCHEDULE=gb10\n", "gb10")])
def test_glmf_exl3_schedule_reaches_only_the_spark_workers(tmp_path, keys, schedule):
    """The Spark EXL3 decode schedule is a worker option: gb10 is forwarded to every Spark
    rank as --exl3-schedule gb10, the default passes nothing, the coordinator never sees it."""
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    worker = next(line for line in lines if "cuteafd expertd-native" in line)
    coordinator = next(line for line in lines if "cuteafd serve-glmf" in line)
    assert "--exl3-schedule" not in coordinator
    if schedule is None:
        assert "--exl3-schedule" not in worker, worker
    else:
        assert f"--exl3-schedule {schedule} " in worker, worker


@pytest.mark.parametrize("keys,message", [
    ("GLM5_FLASH_EXL3_SCHEDULE=fast\n", "GLM5_FLASH_EXL3_SCHEDULE must be default or gb10"),
    ("GLM5_FLASH_EXL3_SCHEDULE=gb10\nSPARK_COUNT=0\n", "GLM5_FLASH_EXL3_SCHEDULE=gb10 is a Spark expert schedule"),
])
def test_glmf_exl3_schedule_rejects_bad_requests_before_launch(tmp_path, keys, message):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", keys)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,expected", [("", None), ("GLM5_FLASH_PREFIX_MARKS=arena\n", "arena"),
                                           ("GLM5_FLASH_PREFIX_MARKS=pool\n", "pool")])
def test_glmf_prefix_marks_are_forwarded(tmp_path, keys, expected):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    if expected is None:
        assert "--prefix-marks" not in launch, launch
    else:
        assert f"--prefix-marks {expected}" in launch and launch.count("--prefix-marks") == 1, launch


@pytest.mark.parametrize("keys,expected", [
    ("GLM5_FLASH_PREFIX_MARKS=pool\n", "auto"),
    ("GLM5_FLASH_PREFIX_MARKS=pool\nHOST_CACHE_BYTES=64GiB\n", "64GiB"),
    ("GLM5_FLASH_PREFIX_MARKS=pool\nHOST_CACHE_BYTES=0\n", "0"),
    ("GLM5_FLASH_PREFIX_MARKS=arena\n", "auto"),
    ("", "auto"),
])
def test_glmf_marks_default_to_host_retention(tmp_path, keys, expected):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert launch.count("--host-cache-bytes") == 1 and f"--host-cache-bytes {expected}" in launch, launch


@pytest.mark.parametrize("keys,expected", [("", None), ("GLM5_FLASH_PREFIX_MARKS=arena\n", "arena"),
                                           ("GLM5_FLASH_PREFIX_MARKS=pool\n", "pool")])
def test_glmf_prefix_marks_reach_the_encoder_plan(tmp_path, keys, expected):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []}}
    result = _family_launch_result(tmp_path, config, "zai-org/GLM-5.3-Flash",
                                  f"RTX_GPUS=1\nSPECULATOR=off\nVISION=auto\n{keys}", encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    planner = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line and "--deployment" in line)
    for command in [launch, planner]:
        if expected is None:
            assert "--prefix-marks" not in command, command
        else:
            assert command.count("--prefix-marks") == 1 and f"--prefix-marks {expected}" in command, command


def test_glmf_prefix_marks_reject_unknown_stores_before_launch(tmp_path):
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/glmf",
                                  "GLM5_FLASH_PREFIX_MARKS=host\n")
    assert result.returncode == 2 and "GLM5_FLASH_PREFIX_MARKS must be arena or pool" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,shared", [("", True), ("GLM5_FLASH_REPLAY_RECORDS=own\n", False),
                                        ("GLM5_FLASH_REPLAY_RECORDS=shared\n", True)])
def test_glmf_replay_records_are_forwarded_only_when_shared(tmp_path, keys, shared):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "RTX_GPUS=1\n" + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert ("--replay-records shared" in launch) == shared, launch
    assert "--replay-records own" not in launch


@pytest.mark.parametrize("keys,message", [
    ("RTX_GPUS=2\nGLM5_FLASH_REPLAY_RECORDS=shared\n", "without a head split"),
    ("RTX_GPUS=1\nGLM5_FLASH_REPLAY_RECORDS=host\n", "GLM5_FLASH_REPLAY_RECORDS must be own or shared"),
])
def test_glmf_replay_records_reject_unsupported_layouts_before_launch(tmp_path, keys, message):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  keys)
    assert result.returncode != 0 and message in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "cuteafd plan" not in line
                   and "python3 -I -" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,expected_flag", [
    ("", None),
    ("DECODE_ROWS=auto\n", None),
    ("DECODE_ROWS=64\n", "--decode-rows 64"),
    ("DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_glmf_decode_rows_are_forwarded_from_global_key(tmp_path, keys, expected_flag):
    """DECODE_ROWS=128 (and explicit 64) reaches the coordinator as --decode-rows N; auto/unset
    omits it; no Spark worker sees it."""
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "RTX_GPUS=1\n" + keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if "cuteafd serve-glmf" in line)
    if expected_flag is None:
        assert "--decode-rows" not in launch, launch
    else:
        assert expected_flag in launch and launch.count("--decode-rows") == 1, launch
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


def test_glmf_wide_decode_rows_take_shared_replay_records(tmp_path):
    """128-row steps keep their records in the prefill scratch too: both keys reach the coordinator."""
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "RTX_GPUS=1\nDECODE_ROWS=128\n"
                                  "GLM5_FLASH_REPLAY_RECORDS=shared\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert "--decode-rows 128" in launch and "--replay-records shared" in launch, launch


@pytest.mark.parametrize("keys,message", [
    ("RTX_GPUS=2\nDECODE_ROWS=128\n", "glmf2_*_m128"),
    ("RTX_GPUS=1\nDECODE_ROWS=256\n", "glmf_*_m256"),
    ("RTX_GPUS=1\nDECODE_ROWS=wide\n", "DECODE_ROWS must be auto or a positive integer"),
    ("RTX_GPUS=1\nGLM5_FLASH_DECODE_ROWS=128\n", "GLM5_FLASH_DECODE_ROWS"),
])
def test_glmf_decode_rows_reject_unsupported_layouts_before_launch(tmp_path, keys, message):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  keys)
    assert result.returncode != 0 and message in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   and "cuteafd plan" not in line and "python3 -I -" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,expected_flag", [
    ("", None),
    ("DECODE_ROWS=auto\n", None),
    ("DECODE_ROWS=64\n", "--decode-rows 64"),
    ("DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_inkling_decode_rows_are_forwarded_from_global_key(tmp_path, keys, expected_flag):
    config = {"model_type": "inkling2", "text_config": {"num_hidden_layers": 48}}
    result = _family_launch_result(tmp_path, config, "test/inkling",
                                   "RTX_GPUS=2\nSPARK_COUNT=6\n" + keys,
                                   extra_args=("--wip", "inkling-test"))
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if "serve-inkling2" in line and "--snapshot" in line)
    assert _kv_flag(launch, "--gqa-kv-cache") == "i8"
    assert _kv_flag(launch, "--swa-kv-cache") == "i8"
    if expected_flag is None:
        assert "--decode-rows" not in launch, launch
    else:
        assert expected_flag in launch and launch.count("--decode-rows") == 1, launch
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


@pytest.mark.parametrize("keys,expected_flag", [
    ("", None),
    ("DECODE_ROWS=auto\n", None),
    ("DECODE_ROWS=64\n", "--decode-rows 64"),
    ("DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_muse_decode_rows_are_forwarded_from_global_key(tmp_path, keys, expected_flag):
    from test_serve_launch_new_families import MUSE
    result = _family_launch_result(
        tmp_path, MUSE, "test/muse", "RTX_GPUS=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + keys,
        extra_args=("--wip", "muse-test"))
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if "cuteafd serve-muse" in line)
    if expected_flag is None:
        assert "--decode-rows" not in launch, launch
    else:
        assert expected_flag in launch and launch.count("--decode-rows") == 1, launch
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


@pytest.mark.parametrize("family", ["glm5_flash", "qwen3_5"])
def test_probe_dump_root_is_mounted_for_remote_row_dumps(tmp_path, family):
    dense = family == "qwen3_5"
    config = DENSE_CONFIG if dense else SPLIT_CONFIGS[family]
    model = "Qwen/Qwen3.5-9B" if dense else "test/glmf"
    keys = "RTX_GPUS=1\n" + ("SPARK_COUNT=0\n" if dense else "")
    options = {"extra_args": ("--wip", "dense-test"),
               "encoder_plan": {"placement_supported": True, "fits": True, "spark_ranks": 0}} if dense else {}
    root = tmp_path / "dumps"
    root.mkdir()
    result = _family_launch_result(tmp_path, config, model,
                                  keys + f"PROBE_DUMP_ROOT={root}\n", **options)
    assert result.returncode == 0, result.stderr
    serve = "serve-qwen35" if dense else "serve-glmf"
    launch = next(line for line in result.stderr.splitlines() if f"cuteafd {serve}" in line)
    assert f"-v {root}:{root} -e CUTEAFD_PROBE_DUMP_ROOT={root}" in launch
    result = _family_launch_result(tmp_path / "unset", config, model, keys, **options)
    assert result.returncode == 0 and "CUTEAFD_PROBE_DUMP_ROOT" not in result.stderr
    result = _family_launch_result(tmp_path / "missing", config, model,
                                  keys + f"PROBE_DUMP_ROOT={tmp_path}/absent\n", **options)
    assert result.returncode == 2 and "PROBE_DUMP_ROOT must be" in result.stderr
    blocked = ("docker run ", "ssh ", "nest ") if dense else ("docker ", "ssh ", "nest ")
    assert not any(line.startswith(blocked) and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


def test_glmf_kda_rejects_invalid_conversion_before_launch(tmp_path):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf",
                                  "GLM5_FLASH_KDA_FP8=invalid\n")
    assert result.returncode == 2 and "GLM5_FLASH_KDA_FP8 must be" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("family", ["glm5", "glm5_flash"])
@pytest.mark.parametrize("selection, expected", [(None, None), ("auto", None), ("on", "true"), ("off", "false")])
def test_glm_drafter_quantization_is_explicit(tmp_path, family, selection, expected):
    config = ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
              if family == "glm5" else SPLIT_CONFIGS["glm5_flash"])
    model = "test/model" if family == "glm5" else "zai-org/GLM-5.3-Flash"
    keys = f"SPECULATOR=dflash2\nSPECULATOR_MODEL_ID={model}\n"
    if selection is not None:
        keys += f"SPECULATOR_FP8={selection}\n"
    result = _family_launch_result(tmp_path, config, model, keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    if expected is None:
        assert "--draft-fp8" not in launch
    else:
        assert f"--draft-fp8 {expected}" in launch


@pytest.mark.parametrize("family,selection,expected", [
    ("glm5", None, "fp8"), ("glm5", "bf16", "bf16"), ("glm5", "fp8", "fp8"),
    ("glm5_flash", None, "fp8"), ("glm5_flash", "bf16", "bf16"), ("glm5_flash", "fp8", "fp8"),
    ("mimo_v2", None, "i8"), ("mimo_v2", "bf16", "bf16"), ("mimo_v2", "fp8", "fp8"), ("mimo_v2", "i8", "i8"),
])
def test_drafter_kv_format_is_independent_of_target_kv(tmp_path, family, selection, expected):
    configs = {
        "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "glm5_flash": SPLIT_CONFIGS["glm5_flash"],
        "mimo_v2": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
    }
    keys = ""
    if selection is not None:
        keys += f"DRAFT_KV_CACHE={selection}\n"
    result = _family_launch_result(tmp_path, configs[family], "test/model", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    plan = next(line for line in result.stderr.splitlines()
                if "cuteafd plan " in line and "--resolve-settings-only" not in line)
    assert f"--draft-kv-cache {expected}" in launch
    assert f"--draft-kv-cache {expected}" in plan


@pytest.mark.parametrize("value", ["invalid", "i8", "i4", "fp8:fp8"])
def test_invalid_drafter_kv_rejects_before_starting_containers(tmp_path, value):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/model",
                                  f"DRAFT_KV_CACHE={value}\n")
    assert result.returncode == 2, result.stderr
    assert f"DRAFT_KV_CACHE={value} is not a glm5_flash KV cache format (supported: fp8, bf16)" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("family, value, canonical", [
    ("glm5", None, "fp8"), ("glm5", "fp8:bf16", "fp8"), ("glm5", "i8:bf16", "i8"), ("glm5", "i8:i8", "i8:i8"),
    ("glm5", "i4:i8", "i4:i8"), ("glm5", "bf16", "bf16"), ("glm5_flash", None, "fp8"),
    ("glm5_flash", "bf16", "bf16"), ("glm5_flash", "i8:bf16", "i8"), ("glm5_flash", "i4", "i4")])
def test_glm_mla_kv_cache_reaches_the_plan_and_serve(tmp_path, family, value, canonical):
    """MLA_KV_CACHE (canonical spelling) reaches the launch's plan. Serve takes the record its
    plan names, and an fp8 launch takes no MLA flag. Every other record passes the early check."""
    config = ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
              if family == "glm5" else SPLIT_CONFIGS["glm5_flash"])
    result = _family_launch_result(tmp_path, config, "test/model", f"MLA_KV_CACHE={value}\n" if value else "")
    assert result.returncode == 0, result.stderr
    early = [line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line]
    assert len(early) == (0 if canonical == "fp8" else 1), early
    plan = shlex.split(next(line for line in result.stderr.splitlines()
                            if "cuteafd plan " in line and "--resolve-settings-only" not in line))
    assert plan[plan.index("--mla-kv-cache") + 1] == canonical
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    if canonical != "fp8":
        assert serve.count("--mla-kv-cache") == 1 and f"--mla-kv-cache {canonical}" in serve, serve
    else:
        assert "--mla-kv-cache" not in serve


@pytest.mark.parametrize("requested,planned", [("i8", None), ("i8", "i4"), ("bf16", "i8"), ("fp8", "i8")])
def test_glmf_serve_never_starts_with_a_record_its_plan_did_not_size(tmp_path, requested, planned):
    """A plan that sizes another record (or, for a non-fp8 launch, names none) fails the launch."""
    settings = {name: {"value": value, "provenance": "auto"} for name, value in (
        ("coordinator_weight_budget_gib", 96), ("index_cache", "keys"), ("draft_linear", "w8a16"),
        ("replay_records", "own"))}
    if planned:
        settings["mla_kv_cache"] = {"value": planned, "provenance": "explicit"}
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/model",
                                   f"MLA_KV_CACHE={requested}\n",
                                   deployment_overrides={"resolved_settings": settings})
    assert result.returncode != 0
    assert (f"the deployment plan sizes {planned or 'fp8'} MLA KV records, not MLA_KV_CACHE={requested}"
            in result.stderr), result.stderr
    assert not any("cuteafd serve-" in line or line.startswith("docker run -d") for line in result.stderr.splitlines())


ML4_CONFIG = {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
              "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}}
ML4_KEYS = "SPECULATOR=dspark\nAUDIO=off\nVISION=off\n"


@pytest.mark.parametrize("family", ["glm5", "mistral_large4"])
@pytest.mark.parametrize("key,setting,message", [
    ("MLA_KV_CACHE", "mla_kv_cache", "MLA KV records"), ("DRAFT_KV_CACHE", "draft_kv_cache", "drafter records")])
@pytest.mark.parametrize("requested,planned", [("i8", None), ("i8", "bf16"), ("fp8", "i8")])
def test_glm_and_ml4_never_serve_a_record_the_plan_did_not_size(tmp_path, family, key, setting, message,
                                                                requested, planned):
    """The target and ML4's drafter are each compared with the plan. GLM 5.3's DFlash2 is
    another kind of drafter, and isn't."""
    if family == "glm5" and key == "DRAFT_KV_CACHE":
        pytest.skip("GLM 5.3's DFlash2 isn't an MLA drafter")
    config, keys = ((ML4_CONFIG, ML4_KEYS) if family == "mistral_large4" else
                    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, ""))
    settings = {"coordinator_weight_budget_gib": {"value": 96, "provenance": "auto"}}
    if planned:
        settings[setting] = {"value": planned, "provenance": "explicit"}
    result = _family_launch_result(tmp_path, config, "test/model", f"{keys}{key}={requested}\n",
                                   deployment_overrides={"resolved_settings": settings})
    assert result.returncode != 0
    assert (f"the deployment plan sizes {planned or 'fp8'} {message}, not {key}={requested}" in result.stderr), result.stderr
    assert not any("cuteafd serve-" in line or line.startswith("docker run -d") for line in result.stderr.splitlines())


@pytest.mark.parametrize("value, canonical", [("bf16", "bf16"), ("i8:bf16", "i8"), ("i8:i8", "i8:i8"), ("i4:i8", "i4:i8")])
def test_ml4_target_and_drafter_records_are_independent(tmp_path, value, canonical):
    """One launch has different target and drafter records."""
    result = _family_launch_result(tmp_path, ML4_CONFIG, "test/model",
                                   f"{ML4_KEYS}MLA_KV_CACHE={value}\nDRAFT_KV_CACHE=i8\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    assert f"--mla-kv-cache {canonical}" in serve and "--draft-kv-cache i8" in serve, serve


@pytest.mark.parametrize("family, keys", [
    ("glm5", "MLA_KV_CACHE=i8\n"), ("glm5", "MLA_KV_CACHE=bf16\n"), ("glm5", "MLA_KV_CACHE=i4:i8\n"),
    ("mistral_large4", "DRAFT_KV_CACHE=bf16\n"), ("mistral_large4", "DRAFT_KV_CACHE=i8\n"),
    ("mistral_large4", "MLA_KV_CACHE=i8:i8\n")])
def test_refused_glm_record_stops_nothing_under_restart(tmp_path, family, keys):
    """A GLM-family record whose programs the image lacks is refused by the settings-only plan
    (stubbed) before --restart tears down the running coordinator or workers."""
    config = {"glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
              "mistral_large4": {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
                                 "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4,
                                                 "first_k_dense_replace": 1}}}[family]
    keys = (ML4_KEYS if family == "mistral_large4" else "") + keys
    result = _family_launch_result(tmp_path, config, "test/model", keys, restart=True,
                                   extra_env={"STUB_NO_RECORD_PROGRAMS": "1"})
    assert result.returncode == 2, result.stderr
    assert "needs the missing coordinator export" in result.stderr and "nothing was stopped" in result.stderr
    lines = result.stderr.splitlines()
    assert any("--resolve-settings-only" in line and "/run/cuteafd-kv-check.config" in line for line in lines)
    for line in lines:
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line


def _nothing_stopped(result):
    for line in result.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line


@pytest.mark.parametrize("value", ["fp8", "bf16", "i8"])
@pytest.mark.parametrize("speculator", ["off", ""])
def test_ml4_ignores_its_drafter_record_without_a_drafter(tmp_path, value, speculator):
    """The plan names no drafter record, the early check isn't needed, and serve isn't sent bf16
    or i8. FP8 is sent as before. An empty SPECULATOR also serves without a drafter."""
    keys = ML4_KEYS.replace("SPECULATOR=dspark", f"SPECULATOR={speculator}")
    result = _family_launch_result(tmp_path, ML4_CONFIG, "test/model", f"{keys}DRAFT_KV_CACHE={value}\n")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    assert not any("/run/cuteafd-kv-check.config" in line for line in lines)
    serve = next(line for line in lines if "cuteafd serve-" in line)
    assert "--dspark" not in serve, serve
    if value == "fp8":
        assert serve.count("--draft-kv-cache") == 1 and "--draft-kv-cache fp8" in serve, serve
    else:
        assert "--draft-kv-cache" not in serve, serve
        assert f"note: DRAFT_KV_CACHE={value} is ignored with SPECULATOR=off" in lines


@pytest.mark.parametrize("value", ["bf16", "i8"])
@pytest.mark.parametrize("tp2", ["on", "off"])
@pytest.mark.parametrize("model, override", [("test/model", ""), ("test/override-model", "SPECULATOR_MODEL_ID=test/other\n")])
def test_ml4_checks_the_real_drafter_before_restart_stops_anything(tmp_path, value, tp2, model, override):
    """The early check gets the launch's own checkpoint, speculator and TP2 choice. If it refuses
    the drafter (stubbed; Rust tests cover the rule), the launch ends before anything is stopped."""
    result = _family_launch_result(tmp_path, ML4_CONFIG, model,
                                   f"{ML4_KEYS}{override}TP2_DFLASH={tp2}\nDRAFT_KV_CACHE={value}\n", restart=True,
                                   extra_env={"STUB_BAD_ML4_DRAFTER": f"dspark {tp2}"})
    assert result.returncode == 2, result.stderr
    assert f"{value} drafter records: bad params.json" in result.stderr and "nothing was stopped" in result.stderr
    check = next(line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line)
    assert f"--checkpoint-model-id {model} " in check, check
    _nothing_stopped(result)


@pytest.mark.parametrize("value", ["i4", "int8"])
def test_ml4_still_refuses_records_its_drafter_never_takes_without_a_drafter(tmp_path, value):
    keys = ML4_KEYS.replace("SPECULATOR=dspark", "SPECULATOR=off")
    result = _family_launch_result(tmp_path, ML4_CONFIG, "test/model", f"{keys}DRAFT_KV_CACHE={value}\n", restart=True)
    assert result.returncode == 2, result.stderr
    assert f"DRAFT_KV_CACHE={value} is not a glm5 KV cache format (supported: fp8, bf16, i8)" in result.stderr
    _nothing_stopped(result)


@pytest.mark.parametrize("value", ["i8", "i4"])
@pytest.mark.parametrize("override", ["", "SPECULATOR_MODEL_ID=test/draft\n"])
@pytest.mark.parametrize("speculator", ["dflash2", "off"])
def test_glm_refuses_integer_drafter_records_before_restart_stops_anything(tmp_path, value, override, speculator):
    """GLM 5.3's DFlash2 never takes one, whatever target or drafter model the launch names."""
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    default = "" if override or speculator == "off" else "SPECULATOR_MODEL_ID=incoai/GLM-5.3-DFlash2\n"
    result = _family_launch_result(tmp_path, config, "test/override-model",
                                   f"SPECULATOR={speculator}\n{default}{override}DRAFT_KV_CACHE={value}\n", restart=True)
    assert result.returncode == 2, result.stderr
    assert f"DRAFT_KV_CACHE={value} is not a glm5 KV cache format (supported: fp8, bf16)" in result.stderr
    _nothing_stopped(result)


@pytest.mark.parametrize("value", ["bf16", "i8", "i8:i8", "i4", "i4:i8"])
def test_glm_fp8_attention_weights_refuse_the_record_before_restart_stops_anything(tmp_path, value):
    """The early check gets the launch's core view. If the plan refuses the record for that
    view's FP8 attention weights, the launch ends before --restart stops anything. The refusal
    is stubbed; Rust tests cover the rule."""
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    result = _family_launch_result(tmp_path, config, "test/model", f"MLA_KV_CACHE={value}\n", restart=True,
                                   extra_env={"STUB_FP8_ATTENTION_VIEW": "original"})
    assert result.returncode == 2, result.stderr
    assert f"GLM 5.3 checkpoint test/model has FP8 attention weights, and {value} KV isn't available" in result.stderr
    assert "nothing was stopped" in result.stderr
    for line in result.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line


@pytest.mark.parametrize("value", ["fp8", "bf16", "i8"])
def test_ml4_drafter_record_reaches_the_plan_and_serve(tmp_path, value):
    """FP8 needs no early check. BF16 and i8 pass it. The target stays FP8."""
    result = _family_launch_result(tmp_path, ML4_CONFIG, "test/model", f"{ML4_KEYS}DRAFT_KV_CACHE={value}\n")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    assert sum("/run/cuteafd-kv-check.config" in line for line in lines) == (0 if value == "fp8" else 1)
    plan = shlex.split(next(line for line in lines
                            if "cuteafd plan " in line and "--resolve-settings-only" not in line))
    assert plan[plan.index("--mla-kv-cache") + 1] == "fp8" and "--draft-kv-cache" not in plan
    serve = next(line for line in lines if "cuteafd serve-" in line)
    assert serve.count("--draft-kv-cache") == 1 and f"--draft-kv-cache {value}" in serve, serve
    assert "--mla-kv-cache" not in serve


@pytest.mark.parametrize("family,keys,expected_flags", [
    ("mimo_v2", "GQA_KV_CACHE=fp8\n", {"--gqa-kv-cache": "fp8"}),
    ("mimo_v2", "GQA_KV_CACHE=i8:i4\n", {"--gqa-kv-cache": "i8:i4"}),
    ("mimo_v2", "GQA_KV_CACHE=i4\n", {"--gqa-kv-cache": "i4"}),
    ("mimo_v2", "DRAFT_KV_CACHE=i8\n", {}),
    ("step5", "GQA_KV_CACHE=i8\n", {"--gqa-kv-cache": "i8", "--swa-kv-cache": "fp8"}),
    ("step5", "GQA_KV_CACHE=bf16\nSWA_KV_CACHE=fp8\n", {"--gqa-kv-cache": "bf16", "--swa-kv-cache": "fp8"}),
    ("step5", "GQA_KV_CACHE=i8:i4\nSWA_KV_CACHE=bf16\n", {"--gqa-kv-cache": "i8:i4", "--swa-kv-cache": "bf16"}),
    ("muse_spark", "GQA_KV_CACHE=fp8\nSWA_KV_CACHE=bf16\n", {"--gqa-kv-cache": "fp8", "--swa-kv-cache": "bf16"}),
    ("muse_spark", "GQA_KV_CACHE=i4\nSWA_KV_CACHE=i8\n", {"--gqa-kv-cache": "i4", "--swa-kv-cache": "i8"}),
    ("muse_spark", "SWA_KV_CACHE=i8\n", {"--gqa-kv-cache": "i8", "--swa-kv-cache": "i8"}),
    ("muse_spark", "DRAFT_KV_CACHE=i8\n", {"--gqa-kv-cache": "i8", "--swa-kv-cache": "i8"}),
])
def test_p3c_optin_records_launch_without_settings_only_hop(tmp_path, family, keys, expected_flags):
    from test_serve_launch_new_families import STEP5, MUSE
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]} if family == "mimo_v2" else {"step5": STEP5, "muse_spark": MUSE}[family]
    result = _family_launch_result(tmp_path, config, "test/model", "SPECULATOR=off\nVISION=off\nAUDIO=off\n" + keys, restart=True)
    assert result.returncode == 0, result.stderr
    assert "/run/cuteafd-p3c-kv-check.config" not in result.stderr
    assert "--resolve-settings-only" not in result.stderr
    serve_cmd = {"mimo_v2": "serve-mimo --snapshot", "step5": "serve-step5 --snapshot", "muse_spark": "serve-muse --snapshot"}[family]
    serve = next(line for line in result.stderr.splitlines() if serve_cmd in line)
    for flag, value in expected_flags.items():
        assert _kv_flag(serve, flag) == value, (family, keys, flag, serve)


@pytest.mark.parametrize("family,record,mode", [
    ("qwen3_5", "i8", "mtp"), ("qwen3_5", "i4", "off"), ("minimax_m3", "i8", "off"),
    ("inkling2", "i4", "off"), ("inkling2_mini", "i4", "off"),
])
def test_p3d_unserved_records_refuse_before_restart(tmp_path, family, record, mode):
    configs = {
        "qwen4": SPLIT_CONFIGS["qwen4"], "qwen3_5": DENSE_CONFIG,
        "inkling2": {"model_type": "inkling2", "text_config": {"num_hidden_layers": 48}},
        "inkling2_mini": {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}},
        "minimax_m3": {"model_type": "minimax_m3_vl", "text_config": {
            "num_hidden_layers": 60, "moe_layer_freq": [0] * 3 + [1] * 57}},
    }
    config = configs[family]
    model = "Qwen/Qwen3.5-9B" if family == "qwen3_5" else "test/model"
    topology = "SPARK_COUNT=0\n" if family == "qwen3_5" else ""
    result = _family_launch_result(tmp_path, config, model,
                                   f"SPECULATOR={mode}\nVISION=off\nAUDIO=off\nDRAFT_KV_CACHE={record}\n" + topology, restart=True)
    assert result.returncode == 2, result.stderr
    actions = result.stderr.splitlines()
    if mode == "mtp":
        assert "unsupported DRAFT_KV_CACHE" in result.stderr and "nothing was stopped" in result.stderr
        assert any("--resolve-settings-only --speculator mtp" in line for line in actions)
    else:
        assert f"DRAFT_KV_CACHE={record} is not a {family} KV cache format" in result.stderr
    for line in actions:
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line


@pytest.mark.parametrize("family", ["step5", "muse_spark"])
def test_p3c_windowed_swa_i4_diagnostic_before_restart(tmp_path, family):
    from test_serve_launch_new_families import STEP5, MUSE
    config = {"step5": STEP5, "muse_spark": MUSE}[family]
    result = _family_launch_result(tmp_path, config, "test/model",
                                   "SPECULATOR=off\nVISION=off\nAUDIO=off\nSWA_KV_CACHE=i4\n", restart=True)
    assert result.returncode == 2, result.stderr
    assert "supported: fp8, bf16, i8" in result.stderr
    assert not any(line.startswith(("docker rm", "docker stop", "docker run -d"))
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("family", ["mimo_v2", "muse_spark"])
def test_p3c_windowed_draft_i4_refused_before_restart(tmp_path, family):
    from test_serve_launch_new_families import MUSE
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]} if family == "mimo_v2" else MUSE
    result = _family_launch_result(tmp_path, config, "test/model",
                                   "SPECULATOR=off\nVISION=off\nAUDIO=off\nDRAFT_KV_CACHE=i4\n", restart=True)
    assert result.returncode == 2, result.stderr
    assert "DRAFT_KV_CACHE=i4 is not a" in result.stderr
    assert not any(line.startswith(("docker rm", "docker stop", "docker run -d"))
                   for line in result.stderr.splitlines())


_KV_SPARKS = "".join(f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(6))
_KV_LANES = {
    "kimi_k3": ({"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
                 "first_k_dense_replace": 1, "moe_layer_freq": 1}}, "wrldsuksgo2mars/Kimi-K3-EXL3-K2",
                "SPARK_COUNT=6\nRTX_GPUS=2\nSPECULATOR=off\n" + _KV_SPARKS),
    "hy4": ({"model_type": "hy_v4_vl", "text_config": {"model_type": "hy_v4_vl_text", "num_hidden_layers": 78,
             "mlp_layer_types": ["dense"] + ["sparse"] * 77}}, "wrldsuksgo2mars/Hy4-EXL3-K4-MC",
            "SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCORE_VIEW=original\n"),
    "hy4_flash": ({"model_type": "hy_v4_flash", "num_hidden_layers": 42, "mlp_layer_types": ["dense"] + ["sparse"] * 41},
                  "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                  "SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCORE_VIEW=original\n"),
}


def _kv_lane_launch(tmp_path, family, keys, **kwargs):
    config, model, base = _KV_LANES[family]
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, **({"spark_ranks": 0} if family != "kimi_k3" else {})}
    overrides = {"prefill_unit_rows": 2048, "prefill_waves": 1, **(kwargs.pop("deployment_overrides", None) or {})}
    return _family_launch_result(tmp_path, config, model, base + keys, physical_gpus=(0, 1),
                                 extra_args=("--wip", "kv"), encoder_plan=planned,
                                 deployment_overrides=overrides, **kwargs)


@pytest.mark.parametrize("family, keys, served, checked", [
    ("kimi_k3", "", "fp8", False), ("kimi_k3", "MLA_KV_CACHE=bf16\nDRAFT_KV_CACHE=bf16\n", "bf16", False),
    ("hy4", "MLA_KV_CACHE=bf16:bf16\n", "bf16", False),
    ("hy4_flash", "MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\n", "fp8", False),
    ("hy4_flash", "MLA_KV_CACHE=bf16\nSWA_KV_CACHE=bf16\n", "bf16", False),
    # Kimi, Hy4, and Hy4-flash all serve their qualified integer records directly without STUB_K2_KERNELS.
    ("hy4", "MLA_KV_CACHE=i4:i8\n", "i4:i8", True),
    ("hy4_flash", "", "i8", True),
    ("hy4_flash", "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", "i8", True),
    ("hy4_flash", "MLA_KV_CACHE=i8:i8\nSWA_KV_CACHE=i8\n", "i8:i8", True),
    ("hy4_flash", "MLA_KV_CACHE=i4\nSWA_KV_CACHE=i8\n", "i4", True),
    ("hy4_flash", "MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\n", "i4:i8", True)])
def test_kimi_and_hy4_served_records_skip_the_early_check(tmp_path, family, keys, served, checked):
    """bf16/fp8 serve without an early check; qualified integer records pass the early check directly."""
    result = _kv_lane_launch(tmp_path, family, keys)
    assert result.returncode == 0, result.stderr
    early = [line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line]
    assert len(early) == (1 if checked else 0), early
    serve = shlex.split(next(line for line in result.stderr.splitlines()
                             if any(f"{name} --snapshot" in line for name in ("serve-kimi", "serve-hy4", "serve-hy4f"))))
    assert serve[serve.index("--mla-kv-cache") + 1] == served
    if family == "hy4_flash":
        swa = dict(line.split("=", 1) for line in keys.splitlines()).get("SWA_KV_CACHE", "i8")
        assert serve[serve.index("--swa-kv-cache") + 1] == swa
    else:
        assert "--swa-kv-cache" not in serve


_KIMI_CARDS = {
    "kimi-k31-mc-min": (
        {"model_type": "kimi_k31", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC",
        "SPARK_COUNT=6\nRTX_GPUS=1\nCORE_VIEW=k6-compact\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
    "kimi-k31-mc-max": (
        {"model_type": "kimi_k31", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC",
        "SPARK_COUNT=6\nRTX_GPUS=2\nCORE_VIEW=original\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
    "kimi-k3-max": (
        {"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6",
        "SPARK_COUNT=6\nRTX_GPUS=2\nSPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/kimi-dflash2\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
    "kimi-k3-bf16-max": (
        {"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3-EXL3-K2",
        "SPARK_COUNT=6\nRTX_GPUS=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
}


def _kimi_card_launch(tmp_path, card, extra, **kwargs):
    config, model, base = _KIMI_CARDS[card]
    keys = base + extra
    if "SPECULATOR_MODEL_ID=test/kimi-dflash2" in keys:
        _snapshot(tmp_path / "hf", "test/kimi-dflash2",
                  {"architectures": ["DFlash2DraftModel"], "dflash_config": {"attention_mode": "mla"}})
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30,
               "encoder": None, "encoder_plan_hash": "ab" * 32}
    overrides = {"prefill_unit_rows": 2048, "prefill_waves": 1}
    if "deployment_overrides" in kwargs:
        overrides.update(kwargs.pop("deployment_overrides"))
    return _family_launch_result(tmp_path, config, model, keys, physical_gpus=(0, 1),
                                 extra_args=("--wip", "kv"), encoder_plan=planned,
                                 deployment_overrides=overrides, **kwargs)


@pytest.mark.parametrize("card,extra,setting_marker", [
    ("kimi-k31-mc-max", "MLA_KV_CACHE=i8\nDECODE_ROWS=128\n", "DECODE_ROWS=128"),
    ("kimi-k31-mc-max", "MLA_KV_CACHE=i8\nDECODE_ROWS=96\n", "DECODE_ROWS=96"),
    ("kimi-k31-mc-max", "MLA_KV_CACHE=i4:i8\nATTENTION_PLACEMENT=heads\n", "ATTENTION_PLACEMENT=heads"),
    ("kimi-k3-max", "MLA_KV_CACHE=i8:i8\nATTENTION_PLACEMENT=layers\n", "ATTENTION_PLACEMENT=layers"),
    ("kimi-k3-max", "MLA_KV_CACHE=i4\nRTX_GPUS=1\n", "RTX_GPUS=1"),
    ("kimi-k3-max", "MLA_KV_CACHE=i4\nCOORDINATOR_SPLIT=off\n", "RTX_GPUS=1"),
    ("kimi-k3-bf16-max", "MLA_KV_CACHE=i8\n", "original BF16 core"),
    ("kimi-k31-mc-max", "SPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/kimi-dflash2\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nDECODE_ROWS=128\n", "DECODE_ROWS=128"),
    ("kimi-k3-max", "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nATTENTION_PLACEMENT=heads\n", "ATTENTION_PLACEMENT=heads"),
    ("kimi-k3-max", "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nRTX_GPUS=1\n", "RTX_GPUS=1"),
    ("kimi-k3-bf16-max", "SPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/kimi-dflash2\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n", "original BF16 core"),
])
def test_refused_kimi_integer_kv_setups_stop_nothing_under_restart(tmp_path, card, extra, setting_marker):
    """Every one of the 4 untested Kimi integer-KV setups (for target or active DFlash2 i8) is
    refused during --resolve-settings-only before --restart tears down any running container."""
    result = _kimi_card_launch(tmp_path, card, extra, restart=True)
    assert result.returncode == 2, result.stderr
    assert "has not been tested" in result.stderr and setting_marker in result.stderr
    assert "nothing was stopped" in result.stderr
    lines = result.stderr.splitlines()
    assert any("--resolve-settings-only" in line and "/run/cuteafd-kv-check.config" in line for line in lines)
    for line in lines:
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line
        assert "serve-kimi --snapshot" not in line, line


@pytest.mark.parametrize("rtx, spec, extra_keys, raw_kv, canonical", [
    (1, "off", "", "i8:bf16", "i8"),
    (1, "dfly2", "", "i8:i8", "i8:i8"),
    (1, "dfly2", "ATTENTION_PLACEMENT=heads\n", "i4:bf16", "i4"),
    (2, "off", "ATTENTION_PLACEMENT=context\n", "i4:i8", "i4:i8"),
    (2, "dfly2", "ATTENTION_PLACEMENT=auto\n", "i8", "i8"),
    (2, "dfly2", "ATTENTION_PLACEMENT=context\nTP2_DFLASH=on\n", "i4", "i4"),
    (2, "dfly2", "", None, "fp8"),
    (2, "dfly2", "", "bf16", "bf16"),
])
def test_hy4_integer_mla_kv_reaches_plan_and_serve_across_qualified_regimes(
    tmp_path, rtx, spec, extra_keys, raw_kv, canonical
):
    """Hy4 accepts fp8/bf16 and all 4 integer MLA KV formats across qualified 1x/2x regimes,
    runs the early program check only for integer records, and forwards canonical spellings to
    both plan and serve-hy4."""
    config = {"model_type": "hy_v4_vl", "dfly_num_hidden_layers": 5,
              "text_config": {"model_type": "hy_v4_vl_text", "num_hidden_layers": 78,
                              "mlp_layer_types": ["dense"] + ["sparse"] * 77}}
    keys = (f"SPARK_COUNT=0\nRTX_GPUS={rtx}\nEXPERT_BACKEND=local\nSPECULATOR={spec}\n"
            f"VISION=off\nAUDIO=off\nCORE_VIEW=original\n{extra_keys}")
    if raw_kv is not None:
        keys += f"MLA_KV_CACHE={raw_kv}\n"
    planned = {"placement_supported": True, "fits": True, "spark_ranks": 0, "encoder": None,
               "encoder_plan_hash": "ab" * 32}
    result = _family_launch_result(
        tmp_path, config, "wrldsuksgo2mars/Hy4-EXL3-K4-MC", keys,
        physical_gpus=(0,) if rtx == 1 else (0, 1), extra_args=("--wip", "hy4kv"),
        encoder_plan=planned, deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
    )
    assert result.returncode == 0, result.stderr
    early = [line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line]
    is_int = canonical not in ("fp8", "bf16")
    assert len(early) == (1 if is_int else 0), early
    if is_int:
        assert f"--speculator {spec}" in early[0], early[0]
    plan = shlex.split(next(line for line in result.stderr.splitlines()
                            if "cuteafd plan " in line and "--resolve-settings-only" not in line))
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-hy4 --snapshot" in line))
    assert plan[plan.index("--mla-kv-cache") + 1] == canonical
    assert serve[serve.index("--mla-kv-cache") + 1] == canonical


@pytest.mark.parametrize("keys, expected_setting, fmt", [
    # Refusal 1: 2x RTX ATTENTION_PLACEMENT=heads + integer MLA KV
    ("RTX_GPUS=2\nSPECULATOR=off\nATTENTION_PLACEMENT=heads\nMLA_KV_CACHE=i8\n", "ATTENTION_PLACEMENT=heads", "i8"),
    ("RTX_GPUS=2\nSPECULATOR=dfly2\nATTENTION_PLACEMENT=heads\nMLA_KV_CACHE=i4:i8\n", "ATTENTION_PLACEMENT=heads", "i4:i8"),
    # Refusal 2: 2x RTX ATTENTION_PLACEMENT=layers + integer MLA KV
    ("RTX_GPUS=2\nSPECULATOR=off\nATTENTION_PLACEMENT=layers\nMLA_KV_CACHE=i8:i8\n", "ATTENTION_PLACEMENT=layers", "i8:i8"),
    ("RTX_GPUS=2\nSPECULATOR=dfly2\nATTENTION_PLACEMENT=layers\nMLA_KV_CACHE=i4\n", "ATTENTION_PLACEMENT=layers", "i4"),
    # Refusal 3: 2x RTX TP2_DFLASH=off + DFly2 + integer MLA KV
    ("RTX_GPUS=2\nSPECULATOR=dfly2\nTP2_DFLASH=off\nMLA_KV_CACHE=i8\n", "TP2_DFLASH=off", "i8"),
    ("RTX_GPUS=2\nSPECULATOR=auto\nTP2_DFLASH=off\nMLA_KV_CACHE=i4:i8\n", "TP2_DFLASH=off", "i4:i8"),
])
def test_hy4_integer_mla_kv_refusals_stop_nothing_under_restart(tmp_path, keys, expected_setting, fmt):
    """All three Hy4 integer-only refusals name both setting and format and fail BEFORE --restart
    stops any running coordinator or Spark container."""
    config = {"model_type": "hy_v4_vl", "dfly_num_hidden_layers": 5,
              "text_config": {"model_type": "hy_v4_vl_text", "num_hidden_layers": 78,
                              "mlp_layer_types": ["dense"] + ["sparse"] * 77}}
    full = "SPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\nCORE_VIEW=original\n" + keys
    planned = {"placement_supported": True, "fits": True, "spark_ranks": 0, "encoder": None,
               "encoder_plan_hash": "ab" * 32}
    result = _family_launch_result(
        tmp_path, config, "wrldsuksgo2mars/Hy4-EXL3-K4-MC", full,
        physical_gpus=(0, 1), extra_args=("--wip", "hy4kv"), restart=True,
        encoder_plan=planned, deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
    )
    assert result.returncode == 2, result.stderr
    assert expected_setting in result.stderr and f"MLA_KV_CACHE={fmt}" in result.stderr, result.stderr
    assert "nothing was stopped" in result.stderr, result.stderr
    for line in result.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line
        assert "serve-hy4 --snapshot" not in line, line


def test_hy4_missing_integer_programs_stop_nothing_under_restart(tmp_path):
    """Early require_installed refusal in settings-only plan stops nothing under --restart."""
    result = _kv_lane_launch(tmp_path, "hy4", "MLA_KV_CACHE=i8\n", restart=True,
                             extra_env={"STUB_HY4_MISSING_PROGRAMS": "1"})
    assert result.returncode == 2, result.stderr
    assert "no Hy4 programs" in result.stderr and "nothing was stopped" in result.stderr, result.stderr
    lines = result.stderr.splitlines()
    assert any("--resolve-settings-only" in line and "/run/cuteafd-kv-check.config" in line for line in lines)
    for line in lines:
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert "serve-hy4 --snapshot" not in line, line


def test_kimi_mismatched_actual_drafter_snapshot_stops_nothing_under_restart(tmp_path):
    """When SPECULATOR=dflash2 is paired with an explicit SPECULATOR_MODEL_ID whose actual
    config.json is block dSpark, DRAFT_KV_CACHE=i8 is refused pre-stop without tearing down
    any running container."""
    snap = tmp_path / "hf/hub/models--test--dspark-override/snapshots/rev1"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"speculators_model_type": "dspark"}))
    refs = snap.parents[1] / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("rev1")
    result = _kimi_card_launch(
        tmp_path, "kimi-k3-max",
        "SPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/dspark-override\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n",
        restart=True,
    )
    assert result.returncode == 2, result.stderr
    assert "block dSpark" in result.stderr and "DRAFT_KV_CACHE=i8" in result.stderr
    assert "nothing was stopped" in result.stderr
    lines = result.stderr.splitlines()
    assert any("--resolve-settings-only" in line and "/run/cuteafd-kv-check.config" in line
               and "--drafter-snapshot" in line for line in lines), lines
    for line in lines:
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line
        assert "serve-kimi --snapshot" not in line, line


@pytest.mark.parametrize("card,extra,expected_mla,expect_early", [
    ("kimi-k3-bf16-max", "SPECULATOR=off\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nDECODE_ROWS=128\n", "fp8", False),
    ("kimi-k3-bf16-max", "SPECULATOR=off\nMLA_KV_CACHE=bf16\nDRAFT_KV_CACHE=i8\n", "bf16", False),
    ("kimi-k31-mc-max", "SPECULATOR=off\nMLA_KV_CACHE=i8\nDRAFT_KV_CACHE=i8\n", "i8", True),
    ("kimi-k31-mc-max", "SPECULATOR=off\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=bf16\n", "fp8", False),
])
def test_kimi_speculator_off_ignores_supported_draft_kv_and_agrees_with_plan(tmp_path, card, extra, expected_mla, expect_early):
    """When SPECULATOR=off, supported DRAFT_KV_CACHE values (including i8) are ignored: no
    --draft-kv-cache reaches plan or serve-kimi, and float targets skip the early check."""
    result = _kimi_card_launch(tmp_path, card, extra)
    assert result.returncode == 0, result.stderr
    early = [line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line]
    assert len(early) == (1 if expect_early else 0), early
    plan = shlex.split(next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line))
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-kimi --snapshot" in line))
    assert plan[plan.index("--mla-kv-cache") + 1] == expected_mla
    assert serve[serve.index("--mla-kv-cache") + 1] == expected_mla
    assert "--draft-kv-cache" not in plan, plan
    assert "--draft-kv-cache" not in serve, serve


def test_kimi_speculator_off_refuses_plan_that_emits_draft_kv_cache(tmp_path):
    """If a plan wrongly reports resolved_settings.draft_kv_cache under SPECULATOR=off, the
    launcher refuses before starting serve-kimi."""
    result = _kimi_card_launch(
        tmp_path, "kimi-k31-mc-max",
        "SPECULATOR=off\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n",
        deployment_overrides={"resolved_settings": {
            "coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"},
            "draft_fp8": {"value": False, "provenance": "auto"},
            "draft_kv_cache": {"value": "i8", "provenance": "explicit"},
        }},
    )
    assert result.returncode != 0
    assert "with SPECULATOR=off" in result.stderr, result.stderr
    assert "serve-kimi --snapshot" not in result.stderr, result.stderr


def test_kimi_reverse_override_dspark_label_with_mla_dflash2_snapshot(tmp_path):
    """Reverse override (`SPECULATOR=dspark` + explicit `SPECULATOR_MODEL_ID` pointing to an
    actual MLA DFlash2 snapshot): provisional defaults lookup does not fail-refuse on the
    `dspark` label, post-snapshot pre-stop check validates the actual MLA DFlash2 config, and
    qualified launches succeed while untested setups still refuse pre-stop."""
    ok = _kimi_card_launch(
        tmp_path / "ok", "kimi-k31-mc-max",
        "SPECULATOR=dspark\nSPECULATOR_MODEL_ID=test/kimi-dflash2\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n",
    )
    assert ok.returncode == 0, ok.stderr
    lines = ok.stderr.splitlines()
    assert any("--resolve-settings-only" in line and "/run/cuteafd-kv-check.config" in line
               and "--speculator dspark" in line and "--drafter-snapshot" in line for line in lines), lines
    plan = shlex.split(next(line for line in lines if "cuteafd plan" in line and "--deployment" in line))
    serve = shlex.split(next(line for line in lines if "serve-kimi --snapshot" in line))
    assert plan[plan.index("--draft-kv-cache") + 1] == "i8"
    assert serve[serve.index("--draft-kv-cache") + 1] == "i8"

    refused = _kimi_card_launch(
        tmp_path / "refused", "kimi-k31-mc-max",
        "SPECULATOR=dspark\nSPECULATOR_MODEL_ID=test/kimi-dflash2\nMLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nDECODE_ROWS=128\n",
        restart=True,
    )
    assert refused.returncode == 2, refused.stderr
    assert "has not been tested" in refused.stderr and "DECODE_ROWS=128" in refused.stderr
    assert "DRAFT_KV_CACHE=i8" in refused.stderr and "nothing was stopped" in refused.stderr
    for line in refused.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line
        assert "serve-kimi --snapshot" not in line, line


@pytest.mark.parametrize("card,extra,expected_mla,expected_draft", [
    ("kimi-k31-mc-min", "MLA_KV_CACHE=i8:bf16\n", "i8", None),
    ("kimi-k31-mc-min", "MLA_KV_CACHE=i8:i8\n", "i8:i8", None),
    ("kimi-k31-mc-min", "MLA_KV_CACHE=i4\n", "i4", None),
    ("kimi-k31-mc-min", "MLA_KV_CACHE=i4:i8\n", "i4:i8", None),
    ("kimi-k31-mc-max", "MLA_KV_CACHE=i4:i8\nATTENTION_PLACEMENT=auto\n", "i4:i8", None),
    ("kimi-k3-max", "MLA_KV_CACHE=i8\nDRAFT_KV_CACHE=i8\nSPECULATOR_FP8=on\n", "i8", "i8"),
    ("kimi-k3-max", "MLA_KV_CACHE=i4:i8\nDRAFT_KV_CACHE=i8\nSPECULATOR_FP8=off\n", "i4:i8", "i8"),
    ("kimi-k3-max", "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n", "fp8", "i8"),
])
def test_kimi_integer_kv_qualified_cards_launch_cleanly(tmp_path, card, extra, expected_mla, expected_draft):
    """All 3 qualified Kimi cards launch cleanly across all 4 integer target formats, DFlash2 i8,
    and SPECULATOR_FP8=on|off, passing the early check and forwarding canonical flags to plan and serve."""
    result = _kimi_card_launch(tmp_path, card, extra)
    assert result.returncode == 0, result.stderr
    early = [line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line]
    assert len(early) == 1, early
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-kimi --snapshot" in line))
    plan = shlex.split(next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line))
    assert serve[serve.index("--mla-kv-cache") + 1] == expected_mla
    assert plan[plan.index("--mla-kv-cache") + 1] == expected_mla
    if expected_draft is not None:
        assert serve[serve.index("--draft-kv-cache") + 1] == expected_draft
        assert plan[plan.index("--draft-kv-cache") + 1] == expected_draft


@pytest.mark.parametrize("extra,resolved_settings,expected_error", [
    ("MLA_KV_CACHE=i8\n", {"coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"},
                           "draft_fp8": {"value": True, "provenance": "auto"}},
     "the deployment plan sizes fp8 MLA KV records, not MLA_KV_CACHE=i8"),
    ("MLA_KV_CACHE=i4:i8\n", {"coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"},
                              "draft_fp8": {"value": True, "provenance": "auto"},
                              "mla_kv_cache": {"value": "i8", "provenance": "explicit"}},
     "the deployment plan sizes i8 MLA KV records, not MLA_KV_CACHE=i4:i8"),
    ("MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n", {"coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"},
                                               "draft_fp8": {"value": True, "provenance": "auto"}},
     "the deployment plan sizes fp8 drafter KV records, not DRAFT_KV_CACHE=i8"),
    ("MLA_KV_CACHE=i8\nDRAFT_KV_CACHE=i8\n", {"coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"},
                                              "draft_fp8": {"value": True, "provenance": "auto"},
                                              "mla_kv_cache": {"value": "i8", "provenance": "explicit"},
                                              "draft_kv_cache": {"value": "bf16", "provenance": "explicit"}},
     "the deployment plan sizes bf16 drafter KV records, not DRAFT_KV_CACHE=i8"),
])
def test_kimi_serve_never_starts_with_a_record_its_plan_did_not_size(tmp_path, extra, resolved_settings, expected_error):
    """Mirroring GLM Flash: if the deployment plan's resolved_settings names a different target or
    drafter KV record than requested, run-family.sh refuses before starting serve-kimi."""
    result = _kimi_card_launch(tmp_path, "kimi-k3-max", extra,
                               deployment_overrides={"resolved_settings": resolved_settings})
    assert result.returncode != 0
    assert expected_error in result.stderr, result.stderr
    assert "serve-kimi --snapshot" not in result.stderr, result.stderr


@pytest.mark.parametrize("kv", ["fp8", "bf16"])
@pytest.mark.parametrize("card,extra", [
    ("kimi-k31-mc-max", "DECODE_ROWS=128\n"),
    ("kimi-k31-mc-max", "ATTENTION_PLACEMENT=heads\n"),
    ("kimi-k3-max", "ATTENTION_PLACEMENT=layers\n"),
    ("kimi-k3-max", "RTX_GPUS=1\n"),
    ("kimi-k3-bf16-max", ""),
])
def test_kimi_fp8_and_bf16_keep_all_four_setups_working(tmp_path, kv, card, extra):
    """FP8 and BF16 Kimi routes remain 100% unaffected and skip the early integer KV check."""
    result = _kimi_card_launch(tmp_path, card, f"MLA_KV_CACHE={kv}\n" + extra)
    assert result.returncode == 0, result.stderr
    assert "/run/cuteafd-kv-check.config" not in result.stderr
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-kimi --snapshot" in line))
    assert serve[serve.index("--mla-kv-cache") + 1] == kv


@pytest.mark.parametrize("keys, rtx, placement, exp_mla, exp_swa", [
    ("", 1, "auto", "i8", "i8"),
    ("", 1, "heads", "i8", "i8"),
    ("", 2, "auto", "i8", "i8"),
    ("", 2, "context", "i8", "i8"),
    ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\n", 1, "auto", "fp8", "fp8"),
    ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\n", 2, "heads", "fp8", "fp8"),
    ("MLA_KV_CACHE=bf16\nSWA_KV_CACHE=bf16\n", 2, "heads", "bf16", "bf16"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", 1, "auto", "i8", "i8"),
    ("MLA_KV_CACHE=i8:bf16\nSWA_KV_CACHE=i8\n", 1, "heads", "i8", "i8"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", 2, "auto", "i8", "i8"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", 2, "context", "i8", "i8"),
    ("MLA_KV_CACHE=i8:i8\nSWA_KV_CACHE=i8\n", 1, "heads", "i8:i8", "i8"),
    ("MLA_KV_CACHE=i8:i8\nSWA_KV_CACHE=i8\n", 2, "context", "i8:i8", "i8"),
    ("MLA_KV_CACHE=i4\nSWA_KV_CACHE=i8\n", 1, "heads", "i4", "i8"),
    ("MLA_KV_CACHE=i4:bf16\nSWA_KV_CACHE=i8\n", 2, "context", "i4", "i8"),
    ("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\n", 1, "heads", "i4:i8", "i8"),
    ("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\n", 2, "context", "i4:i8", "i8"),
])
def test_hy4_flash_accepted_kv_pairs_and_placements_reach_plan_and_serve(tmp_path, keys, rtx, placement, exp_mla, exp_swa):
    """All 6 allowed Hy4-flash KV pairs (matched fp8/fp8, bf16/bf16, and 4 qualified integer pairs)
    reach both plan and serve on qualified placements without STUB_K2_KERNELS."""
    config, model, _ = _KV_LANES["hy4_flash"]
    base = (f"SPARK_COUNT=0\nRTX_GPUS={rtx}\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"CORE_VIEW=original\nATTENTION_PLACEMENT={placement}\n")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(tmp_path, config, model, base + keys,
                                   physical_gpus=(0,) if rtx == 1 else (0, 1),
                                   extra_args=("--wip", "kv"), encoder_plan=planned,
                                   deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1})
    assert result.returncode == 0, result.stderr
    plan = shlex.split(next(line for line in result.stderr.splitlines()
                            if "cuteafd plan " in line and "--deployment" in line))
    assert plan[plan.index("--mla-kv-cache") + 1] == exp_mla
    if "SWA_KV_CACHE=" in keys:
        assert plan[plan.index("--swa-kv-cache") + 1] == exp_swa
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-hy4f --snapshot" in line))
    assert serve[serve.index("--mla-kv-cache") + 1] == exp_mla
    assert serve[serve.index("--swa-kv-cache") + 1] == exp_swa


@pytest.mark.parametrize("keys, rtx, placement, refusal", [
    # Refusal A: 2-GPU ATTENTION_PLACEMENT=heads with default i8/i8 and every integer KV pair.
    ("", 2, "heads", "2-GPU ATTENTION_PLACEMENT=heads"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", 2, "heads", "2-GPU ATTENTION_PLACEMENT=heads"),
    ("MLA_KV_CACHE=i8:i8\nSWA_KV_CACHE=i8\n", 2, "heads", "2-GPU ATTENTION_PLACEMENT=heads"),
    ("MLA_KV_CACHE=i4\nSWA_KV_CACHE=i8\n", 2, "heads", "2-GPU ATTENTION_PLACEMENT=heads"),
    ("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\n", 2, "heads", "2-GPU ATTENTION_PLACEMENT=heads"),
    # Refusal B: unqualified mixed float (fp8/bf16), mixed integer/non-integer pairs, fp8 SWA without fp8 MLA, SWA=i4.
    ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=bf16\n", 1, "auto", "non-integer sliding-window layers must match"),
    ("SWA_KV_CACHE=bf16\n", 2, "context", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=bf16\n", 1, "auto", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=i4\nSWA_KV_CACHE=bf16\n", 2, "context", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=i8:i8\nSWA_KV_CACHE=bf16\n", 2, "context", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=bf16\n", 2, "context", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=bf16\nSWA_KV_CACHE=i8\n", 1, "auto", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=i8\n", 2, "context", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=fp8\n", 2, "context", "requires integer records on both MLA and SWA layers"),
    ("MLA_KV_CACHE=bf16\n", 2, "context", "requires integer records on both MLA and SWA layers"),
    ("SWA_KV_CACHE=fp8\n", 1, "auto", "only the MLA layers' own FP8"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=fp8\n", 2, "context", "only the MLA layers' own FP8"),
    ("MLA_KV_CACHE=i4\nSWA_KV_CACHE=fp8\n", 1, "auto", "only the MLA layers' own FP8"),
    ("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=fp8\n", 2, "context", "only the MLA layers' own FP8"),
    ("MLA_KV_CACHE=bf16\nSWA_KV_CACHE=fp8\n", 1, "auto", "only the MLA layers' own FP8"),
    ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=i4\n", 1, "auto", "is not a hy4_flash KV cache format"),
    ("MLA_KV_CACHE=bf16\nSWA_KV_CACHE=i4\n", 1, "auto", "is not a hy4_flash KV cache format"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i4\n", 1, "auto", "is not a hy4_flash KV cache format"),
    ("MLA_KV_CACHE=i4\nSWA_KV_CACHE=i4\n", 2, "context", "is not a hy4_flash KV cache format"),
])
def test_hy4_flash_refused_kv_pairs_and_2gpu_heads_stop_nothing_under_restart(tmp_path, keys, rtx, placement, refusal):
    """Refusal A (2-GPU heads with integer KV) and Refusal B (unqualified fp8/bf16, mixed integer
    pairs, SWA=i4, non-fp8 MLA with fp8 SWA) fail closed BEFORE --restart stops any container."""
    config, model, _ = _KV_LANES["hy4_flash"]
    base = (f"SPARK_COUNT=0\nRTX_GPUS={rtx}\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"CORE_VIEW=original\nATTENTION_PLACEMENT={placement}\n")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(tmp_path, config, model, base + keys,
                                   physical_gpus=(0,) if rtx == 1 else (0, 1),
                                   extra_args=("--wip", "kv"), encoder_plan=planned,
                                   deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
                                   restart=True)
    assert result.returncode == 2, result.stderr
    assert refusal in result.stderr, result.stderr
    for line in result.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line
        assert "serve-hy4f --snapshot" not in line, line


@pytest.mark.parametrize("keys, spec, refusal", [
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nTP2_DFLASH=off\n", "dfly2", "TP2_DFLASH=off"),
    ("MLA_KV_CACHE=i8:i8\nSWA_KV_CACHE=i8\nTP2_DFLASH=off\n", "auto", "TP2_DFLASH=off"),
    ("MLA_KV_CACHE=i4\nSWA_KV_CACHE=i8\nTP2_DFLASH=off\n", "dfly2", "TP2_DFLASH=off"),
    ("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\nTP2_DFLASH=off\n", "auto", "TP2_DFLASH=off"),
])
def test_hy4_flash_2gpu_integer_kv_tp2_dflash_off_stops_nothing_under_restart(tmp_path, keys, spec, refusal):
    """2-GPU Hy4-flash integer KV with active DFly2 + TP2_DFLASH=off fails closed BEFORE --restart
    stops any running container; matched fp8/bf16 with TP2_DFLASH=off and SPECULATOR=off stay allowed."""
    config = {"model_type": "hy_v4_flash", "num_hidden_layers": 42,
              "mlp_layer_types": ["dense"] + ["sparse"] * 41, "dfly_num_hidden_layers": 5}
    base = (f"SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR={spec}\nVISION=off\nAUDIO=off\n"
            "CORE_VIEW=original\nATTENTION_PLACEMENT=context\n")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(tmp_path, config, "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC", base + keys,
                                   physical_gpus=(0, 1), extra_args=("--wip", "kv"), encoder_plan=planned,
                                   deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
                                   restart=True)
    assert result.returncode == 2, result.stderr
    assert refusal in result.stderr and "nothing was stopped" in result.stderr, result.stderr
    for line in result.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line
        assert "serve-hy4f --snapshot" not in line, line


@pytest.mark.parametrize("kv, swa", [("fp8", "fp8"), ("bf16", "bf16")])
def test_hy4_flash_fp8_and_bf16_keep_allowing_tp2_dflash_off(tmp_path, kv, swa):
    """Matched fp8/fp8 and bf16/bf16 on 2x RTX with DFly2 + TP2_DFLASH=off stay accepted unchanged."""
    config = {"model_type": "hy_v4_flash", "num_hidden_layers": 42,
              "mlp_layer_types": ["dense"] + ["sparse"] * 41, "dfly_num_hidden_layers": 5}
    keys = (f"SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=dfly2\nTP2_DFLASH=off\n"
            f"VISION=off\nAUDIO=off\nCORE_VIEW=original\nMLA_KV_CACHE={kv}\nSWA_KV_CACHE={swa}\n")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(tmp_path, config, "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC", keys,
                                   physical_gpus=(0, 1), extra_args=("--wip", "kv"), encoder_plan=planned,
                                   deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1})
    assert result.returncode == 0, result.stderr
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-hy4f --snapshot" in line))
    assert serve[serve.index("--mla-kv-cache") + 1] == kv
    assert serve[serve.index("--swa-kv-cache") + 1] == swa
    assert serve[serve.index("--tp2-dflash") + 1] == "false"


@pytest.mark.parametrize("family, rtx, keys, with_dfly, extra_env, needle", [
    # Single-GPU ATTENTION_PLACEMENT=context refused pre-stop (integer KV via --resolve-settings-only + fp8).
    ("hy4_flash", 1, "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nATTENTION_PLACEMENT=context\nSPECULATOR=off\n", False, None, "requires two coordinator GPUs"),
    ("hy4_flash", 1, "MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\nATTENTION_PLACEMENT=context\nSPECULATOR=off\n", False, None, "ATTENTION_PLACEMENT=context"),
    ("hy4", 1, "MLA_KV_CACHE=i8\nATTENTION_PLACEMENT=context\nSPECULATOR=off\n", False, None, "requires two coordinator GPUs"),
    ("hy4", 1, "MLA_KV_CACHE=fp8\nATTENTION_PLACEMENT=context\nSPECULATOR=off\n", False, None, "ATTENTION_PLACEMENT=context"),
    # Excessive DECODE_ROWS refused pre-stop (integer KV via --resolve-settings-only + fp8).
    ("hy4_flash", 2, "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nDECODE_ROWS=256\nSPECULATOR=off\n", False, None, "256"),
    ("hy4_flash", 2, "MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\nDECODE_ROWS=8\nCONCURRENCY=16\nSPECULATOR=off\n", False, None, "lane member count"),
    ("hy4_flash", 2, "MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\nDECODE_ROWS=256\nSPECULATOR=off\n", False, None, "DECODE_ROWS=256"),
    ("hy4", 2, "MLA_KV_CACHE=i8\nDECODE_ROWS=256\nSPECULATOR=off\n", False, None, "256"),
    ("hy4", 2, "MLA_KV_CACHE=i4:i8\nDECODE_ROWS=8\nCONCURRENCY=16\nSPECULATOR=off\n", False, None, "lane member count"),
    ("hy4", 2, "MLA_KV_CACHE=fp8\nDECODE_ROWS=256\nSPECULATOR=off\n", False, None, "DECODE_ROWS=256"),
    # Active SPECULATOR=dfly2 refuses missing bundled DFly2 or missing drafter programs pre-stop.
    ("hy4_flash", 2, "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nSPECULATOR=dfly2\n", False, None, "bundled DFly2"),
    ("hy4_flash", 2, "MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\nSPECULATOR=dfly2\n", False, None, "bundled DFly2"),
    ("hy4_flash", 2, "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nSPECULATOR=dfly2\n", True, {"STUB_HY4F_MISSING_DRAFT_PROGRAMS": "1"}, "hy4f2_draft_attention_i8"),
    ("hy4", 2, "MLA_KV_CACHE=i8\nSPECULATOR=dfly2\n", False, None, "bundled DFly2"),
    ("hy4", 2, "MLA_KV_CACHE=fp8\nSPECULATOR=dfly2\n", False, None, "bundled DFly2"),
    ("hy4", 2, "MLA_KV_CACHE=i8\nSPECULATOR=dfly2\n", True, {"STUB_HY4_MISSING_DRAFT_PROGRAMS": "1"}, "hy42_draft_attention_i8"),
])
def test_hy4_and_hy4_flash_pre_stop_settings_refusals_stop_nothing_under_restart(
    tmp_path, family, rtx, keys, with_dfly, extra_env, needle
):
    """Single-GPU ATTENTION_PLACEMENT=context, excessive/invalid DECODE_ROWS, and missing bundled
    DFly2 config or drafter programs all exit non-zero BEFORE --restart stops any container."""
    base_cfg, model, _ = _KV_LANES[family]
    config = dict(base_cfg)
    if with_dfly:
        config["dfly_num_hidden_layers"] = 5
    full = (f"SPARK_COUNT=0\nRTX_GPUS={rtx}\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\n"
            f"CORE_VIEW=original\n{keys}")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(
        tmp_path, config, model, full, physical_gpus=(0,) if rtx == 1 else (0, 1),
        extra_args=("--wip", "kv"), encoder_plan=planned,
        deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
        restart=True, extra_env=extra_env,
    )
    assert result.returncode == 2, result.stderr
    assert needle in result.stderr and "nothing was stopped" in result.stderr, result.stderr
    for line in result.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line
        assert "serve-hy4 --snapshot" not in line and "serve-hy4f --snapshot" not in line, line


@pytest.mark.parametrize("family, rtx, keys, expected_flag", [
    ("hy4_flash", 1, "", None),
    ("hy4_flash", 1, "DECODE_ROWS=auto\n", None),
    ("hy4_flash", 1, "DECODE_ROWS=64\n", "--decode-rows 64"),
    ("hy4_flash", 1, "DECODE_ROWS=128\n", "--decode-rows 128"),
    ("hy4_flash", 2, "DECODE_ROWS=128\n", "--decode-rows 128"),
    ("hy4", 1, "", None),
    ("hy4", 1, "DECODE_ROWS=64\n", "--decode-rows 64"),
    ("hy4", 1, "DECODE_ROWS=128\n", "--decode-rows 128"),
    ("hy4", 2, "DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_track_b_hy4_decode_rows_are_forwarded_from_global_key(tmp_path, family, rtx, keys, expected_flag):
    """Track B Hy4/Hy4-flash forward explicit DECODE_ROWS up to 128 on 1 or 2 RTX; auto omits it."""
    config, model, _ = _KV_LANES[family]
    subcmd = "serve-hy4f" if family == "hy4_flash" else "serve-hy4"
    full = (f"SPARK_COUNT=0\nRTX_GPUS={rtx}\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"CORE_VIEW=original\nCONCURRENCY=16\n{keys}")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(
        tmp_path, config, model, full, physical_gpus=(0,) if rtx == 1 else (0, 1),
        extra_args=("--wip", "kv"), encoder_plan=planned,
        deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if f"{subcmd} --snapshot" in line)
    if expected_flag is None:
        assert "--decode-rows" not in launch, launch
    else:
        assert expected_flag in launch and launch.count("--decode-rows") == 1, launch
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


@pytest.mark.parametrize("topology", ["min", "max"])
@pytest.mark.parametrize("keys,expected_flag", [
    ("", None),
    ("DECODE_ROWS=auto\n", None),
    ("DECODE_ROWS=64\n", "--decode-rows 64"),
    ("DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_track_b_ernie_decode_rows_are_forwarded_from_global_key(tmp_path, topology, keys, expected_flag):
    """Track B ERNIE 5.5 Flash forwards explicit DECODE_ROWS up to 128 on 1 or 2 RTX."""
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    example = ROOT / f"examples/configs/ernie55-flash-exl3-k4-mc-{topology}.config"
    full = _real_planner_keys(example.read_text(), drop=("DECODE_ROWS",)) + keys + "ADDR=127.0.0.1:8000\n"
    result = _family_launch_result(tmp_path, config, "test/ernie", full, root_launcher=True)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-ernie55f --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    if expected_flag is None:
        assert "--decode-rows" not in serve, serve
        if "DECODE_ROWS=auto" in keys:
            assert "--decode-rows auto" in plan, plan
        else:
            assert "--decode-rows" not in plan, plan
    else:
        assert expected_flag in serve and expected_flag in plan, (serve, plan)
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


@pytest.mark.parametrize("family, kv_keys, missing_env", [
    ("hy4_flash", "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", {"STUB_HY4F_MISSING_DRAFT_PROGRAMS": "1"}),
    ("hy4", "MLA_KV_CACHE=i8\n", {"STUB_HY4_MISSING_DRAFT_PROGRAMS": "1"}),
])
def test_hy4_and_hy4_flash_speculator_off_succeeds_without_drafter_package_or_programs(
    tmp_path, family, kv_keys, missing_env
):
    """When SPECULATOR=off, integer KV succeeds without bundled DFly2 config or drafter programs."""
    config, model, _ = _KV_LANES[family]
    assert "dfly_num_hidden_layers" not in config
    keys = (f"SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"CORE_VIEW=original\n{kv_keys}")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(
        tmp_path, config, model, keys, physical_gpus=(0, 1), extra_args=("--wip", "kv"),
        encoder_plan=planned, deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
        extra_env=missing_env,
    )
    assert result.returncode == 0, result.stderr
    early = shlex.split(next(line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line))
    assert early[early.index("--speculator") + 1] == "off", early


@pytest.mark.parametrize("family, kv_keys, k8_patch, needle", [
    ("hy4_flash", "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", {"dfly_num_hidden_layers": None}, "bundled DFly2"),
    ("hy4_flash", "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n", {"dfly_context_local_window": 512}, "shared full recall"),
    ("hy4", "MLA_KV_CACHE=i8\n", {"dfly_num_hidden_layers": None}, "bundled DFly2"),
    ("hy4", "MLA_KV_CACHE=i8\n", {"dfly_context_local_window": 512}, "shared full recall"),
])
def test_hy4_and_hy4_flash_selected_compact_view_invalid_dfly2_stops_nothing_under_restart(
    tmp_path, family, kv_keys, k8_patch, needle
):
    """When root config.json has valid DFly2 but selected CORE_VIEW=k8-compact lacks or
    invalidates DFly2, active SPECULATOR=dfly2 refuses pre-stop without tearing down running
    containers, while SPECULATOR=off still succeeds."""
    base_cfg, model, _ = _KV_LANES[family]
    root_cfg = {**base_cfg, "dfly_num_hidden_layers": 5}
    k8_cfg = dict(root_cfg)
    for k, v in k8_patch.items():
        if v is None:
            k8_cfg.pop(k, None)
        else:
            k8_cfg[k] = v

    # Build a checkpoint_source with valid root config.json and mismatched config.k8.json.
    ckpt_src = tmp_path / "ckpt-src"
    ckpt_src.mkdir()
    (ckpt_src / "config.json").write_text(json.dumps(root_cfg))
    (ckpt_src / "config.k8.json").write_text(json.dumps(k8_cfg))

    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    base = (f"SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\n"
            f"CORE_VIEW=k8-compact\n{kv_keys}")
    refused = _family_launch_result(
        tmp_path / "refused", root_cfg, model, base + "SPECULATOR=dfly2\n",
        physical_gpus=(0, 1), extra_args=("--wip", "kv"), encoder_plan=planned,
        deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
        restart=True, checkpoint_source=ckpt_src,
    )
    assert refused.returncode == 2, refused.stderr
    assert needle in refused.stderr and "nothing was stopped" in refused.stderr, refused.stderr
    for line in refused.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not ("cuteafd plan" in line and "--deployment" in line), line
        assert "serve-hy4 --snapshot" not in line and "serve-hy4f --snapshot" not in line, line

    # SPECULATOR=off succeeds on the exact same mismatched compact view.
    accepted = _family_launch_result(
        tmp_path / "spec-off", root_cfg, model, base + "SPECULATOR=off\n",
        physical_gpus=(0, 1), extra_args=("--wip", "kv"), encoder_plan=planned,
        deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
        checkpoint_source=ckpt_src,
    )
    assert accepted.returncode == 0, accepted.stderr


@pytest.mark.parametrize("speculator, exp_flag", [("auto", "dfly2"), ("dfly2", "dfly2"), ("off", "off")])
def test_hy4_flash_early_kv_check_passes_resolved_speculator(tmp_path, speculator, exp_flag):
    """Pre-stop Hy4-flash KV check forwards the resolved drafter state (dfly2 vs off) so drafter
    programs are checked before --restart stops anything iff drafter is ON."""
    config = {"model_type": "hy_v4_flash", "num_hidden_layers": 42,
              "mlp_layer_types": ["dense"] + ["sparse"] * 41, "dfly_num_hidden_layers": 5}
    base = (f"SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR={speculator}\nVISION=off\nAUDIO=off\n"
            "CORE_VIEW=original\nMLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(tmp_path, config, "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC", base,
                                   physical_gpus=(0, 1), extra_args=("--wip", "kv"), encoder_plan=planned,
                                   deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1})
    assert result.returncode == 0, result.stderr
    early = shlex.split(next(line for line in result.stderr.splitlines() if "/run/cuteafd-kv-check.config" in line))
    assert early[early.index("--speculator") + 1] == exp_flag, early


@pytest.mark.parametrize("extra,resolved_settings,expected_error", [
    ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\n",
     {"coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"}},
     "the deployment plan sizes i8 MLA KV records, not MLA_KV_CACHE=fp8"),
    ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n",
     {"coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"},
      "mla_kv_cache": {"value": "fp8", "provenance": "explicit"}},
     "the deployment plan sizes fp8 MLA KV records, not MLA_KV_CACHE=i8"),
    ("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\n",
     {"coordinator_weight_budget_gib": {"value": 96.0, "provenance": "auto"},
      "mla_kv_cache": {"value": "i4:i8", "provenance": "explicit"},
      "swa_kv_cache": {"value": "fp8", "provenance": "explicit"}},
     "the deployment plan sizes fp8 SWA KV records, not SWA_KV_CACHE=i8"),
])
def test_hy4_flash_serve_never_starts_with_a_record_its_plan_did_not_size(tmp_path, extra, resolved_settings, expected_error):
    """Mirroring GLM Flash / Kimi: if the deployment plan's resolved_settings names a different
    MLA or SWA KV record than requested, run-family.sh refuses before starting serve-hy4f."""
    config, model, _ = _KV_LANES["hy4_flash"]
    base = ("SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            "CORE_VIEW=original\n")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(
        tmp_path, config, model, base + extra, physical_gpus=(0, 1), extra_args=("--wip", "kv"),
        encoder_plan=planned,
        deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1, "resolved_settings": resolved_settings},
    )
    assert result.returncode != 0
    assert expected_error in result.stderr, result.stderr
    assert "serve-hy4f --snapshot" not in result.stderr, result.stderr


@pytest.mark.parametrize("kv, extra_keys", [
    ("fp8", "ATTENTION_PLACEMENT=heads\n"),
    ("bf16", "ATTENTION_PLACEMENT=heads\n"),
    ("fp8", "TP2_DFLASH=off\n"),
    ("bf16", "TP2_DFLASH=off\n"),
])
def test_hy4_fp8_and_bf16_keep_allowing_heads_and_tp2_dflash_off(tmp_path, kv, extra_keys):
    """Everything dev already allowed with fp8/bf16 on 2x RTX (heads, TP2_DFLASH=off) still works."""
    config = {"model_type": "hy_v4_vl", "dfly_num_hidden_layers": 5,
              "text_config": {"model_type": "hy_v4_vl_text", "num_hidden_layers": 78,
                              "mlp_layer_types": ["dense"] + ["sparse"] * 77}}
    keys = (f"SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=dfly2\n"
            f"VISION=off\nAUDIO=off\nCORE_VIEW=original\nMLA_KV_CACHE={kv}\n{extra_keys}")
    planned = {"placement_supported": True, "fits": True, "spark_ranks": 0, "encoder": None,
               "encoder_plan_hash": "ab" * 32}
    result = _family_launch_result(
        tmp_path, config, "wrldsuksgo2mars/Hy4-EXL3-K4-MC", keys,
        physical_gpus=(0, 1), extra_args=("--wip", "hy4kv"),
        encoder_plan=planned, deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
    )
    assert result.returncode == 0, result.stderr
    assert not any("/run/cuteafd-kv-check.config" in line for line in result.stderr.splitlines())
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-hy4 --snapshot" in line))
    assert serve[serve.index("--mla-kv-cache") + 1] == kv


@pytest.mark.parametrize("requested, planned", [("i8", None), ("i8", "i4"), ("i4:i8", "i8"), ("fp8", "i8")])
def test_hy4_serve_never_starts_with_a_record_its_plan_did_not_size(tmp_path, requested, planned):
    """A Hy4 deployment plan that sizes another record fails before serve-hy4 starts."""
    settings = {"coordinator_weight_budget_gib": {"value": 96, "provenance": "auto"}}
    if planned:
        settings["mla_kv_cache"] = {"value": planned, "provenance": "explicit"}
    result = _kv_lane_launch(
        tmp_path, "hy4", f"MLA_KV_CACHE={requested}\n",
        deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1, "resolved_settings": settings},
    )
    assert result.returncode != 0
    assert (f"the deployment plan sizes {planned or 'fp8'} MLA KV records, not MLA_KV_CACHE={requested}"
            in result.stderr), result.stderr
    assert not any("serve-hy4 --snapshot" in line or line.startswith("docker run -d") for line in result.stderr.splitlines())


@pytest.mark.parametrize("value", ["i8:i8", "i4:i8", "i8:fp8", "fp8:i8"])
def test_glm_flash_mla_kv_cache_names_no_rope_storage(tmp_path, value):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/model", f"MLA_KV_CACHE={value}\n")
    assert result.returncode == 2, result.stderr
    assert "NoPE" in result.stderr or "is not a glm5_flash KV cache format" in result.stderr


@pytest.mark.parametrize("family", ["glm5", "glm5_flash"])
def test_glm_drafter_context_slots_and_batch_are_independent(tmp_path, family):
    config = ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
              if family == "glm5" else SPLIT_CONFIGS["glm5_flash"])
    model = "test/model" if family == "glm5" else "zai-org/GLM-5.3-Flash"
    result = _family_launch_result(tmp_path, config, model,
                                  f"SPECULATOR=dflash2\nSPECULATOR_MODEL_ID={model}\n"
                                  "DRAFT_CONTEXT_SLOTS=20\nDRAFT_SEQUENCES=16\nSPECULATOR_FP8=on\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    for argument in ("--draft-context-slots 20", "--draft-sequences 16", "--draft-fp8 true"):
        assert argument in launch


def test_invalid_glm_drafter_quantization_rejects_before_starting_containers(tmp_path):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "zai-org/GLM-5.3-Flash",
                                  "SPECULATOR=dflash2\nSPECULATOR_MODEL_ID=zai-org/GLM-5.3-Flash\nSPECULATOR_FP8=bogus\n")
    assert result.returncode == 2, result.stderr
    assert "SPECULATOR_FP8 must be auto, on or off" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("mode", ["bf16", "bf16-decode"])
@pytest.mark.parametrize("store, geometry, ranks, hidden", [("fp8", "mimo", 4, 4096), ("mxfp4", "mimop", 6, 6144),
                                                        ("mxfp4", "mimof", 2, 4096), ("mxfp4", "mimof", 4, 4096)])
def test_mimo_expert_input_preflights_every_rank_before_serving(tmp_path, mode, store, geometry, ranks, hidden):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1],
              "hidden_size": hidden, "quantization_config": {"store_dtype": store}}
    keys = f"EXPERT_INPUT={mode}\nSPARK_COUNT={ranks}\nSPARK_EXPERT_DOCKER_INFERENCE=spark:test\n"
    keys += "".join(f"SPARK_{r}_HOST=h{r}\nSPARK_{r}_LANE_A=10.0.0.{r + 1}\n" for r in range(ranks))
    result = _family_launch_result(tmp_path, config, "test/mimo", keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    checks = [line for line in lines if "docker run --rm -i --entrypoint python3" in line]
    assert len(checks) == ranks
    for rank, check in enumerate(checks):
        assert f"ssh h{rank} " in check and f"- {geometry} tp{ranks} 4096" in check
    assert max(lines.index(check) for check in checks) < next(i for i, line in enumerate(lines) if "docker run -d" in line)
    assert f"--expert-input {mode}" in result.stderr


def test_mimo_unavailable_bf16_package_keeps_existing_containers(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo",
                                  "EXPERT_INPUT=bf16-decode\nSPARK_EXPERT_DOCKER_INFERENCE=spark:test\n",
                                  preflight_error=True, restart=True)
    assert result.returncode == 2 and "cannot serve EXPERT_INPUT=bf16-decode" in result.stderr
    assert "CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES=mimo" in result.stderr
    assert "docker rm" not in result.stderr and "docker run -d" not in result.stderr
    assert "nest drop-caches" not in result.stderr


@pytest.mark.parametrize("keys, error", [("EXPERT_INPUT=garbage\n", "must be fp8"),
                                        ("EXPERT_INPUT=bf16-decode\nSPARK_COUNT=0\n", "requires Spark experts")])
def test_mimo_expert_input_rejects_invalid_modes_before_launch(tmp_path, keys, error):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", keys)
    assert result.returncode == 2 and error in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


def test_expert_input_is_opt_in_and_mimo_only(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    for mode in ("", "fp8"):
        text = _family_launch_lines(tmp_path / (mode or "default"), config, "test/mimo",
                                   f"EXPERT_INPUT={mode}\n")
        assert '"python3"' not in text
        serve_line = next(line for line in text.splitlines() if "serve-mimo" in line)
        assert ("--expert-input fp8" in serve_line) == bool(mode)
    other = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
             "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path / "other", other, "test/glm", "EXPERT_INPUT=bf16-decode\n")
    assert result.returncode == 2 and "applies to MiMo" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("key", ["SPECULATOR_FP8"])
@pytest.mark.parametrize("value, expected", [(None, "true"), ("", "true"), ("auto", "true"),
                                            ("on", "true"), ("off", "false")])
def test_mimo_drafter_precision_preserves_auto_and_forwards_explicit_conversion(tmp_path, key, value, expected):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    keys = "SPECULATOR=dflash2\n"
    if value is not None:
        keys += f"{key}={value}\n"
    result = _family_launch_result(tmp_path, config, "test/mimo", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    if expected is None:
        assert "--draft-fp8" not in launch
        assert ("--draft-representation checkpoint" in launch) == (value == "auto")
    else:
        assert f"--draft-fp8 {expected}" in launch


def test_mimo_drafter_context_override_reaches_serving(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo",
                                  "SPECULATOR=dflash2\nDRAFT_CONTEXT_SLOTS=25\nDRAFT_SEQUENCES=8\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--draft-context-slots 25" in launch
    assert "--draft-sequences 8" in launch


def test_mimo_prefix_budget_matches_serving_and_encoder_plan(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
              "moe_layer_freq": [0, 1], "vision_config": {}}
    config["vision_config"] = {"model_type": "test"}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": {"kind": "off"}, "replicas": []}}
    result = _family_launch_result(tmp_path, config, "test/mimo",
                                  "SPECULATOR=off\nVISION=auto\nPREFIX_CACHE_ENTRIES=24\nPREFIX_CACHE_MARK_MIB=512\n",
                                  encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    planner = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line and "--deployment" in line)
    for command in [launch, planner]:
        assert "--prefix-cache-entries 24" in command
        assert "--prefix-cache-mark-mib 512" in command


@pytest.mark.parametrize("policy, expected", [(None, None), ("auto", None), ("checkpoint", "checkpoint")])
def test_mimo_weight_policy_is_resolved_by_runtime_and_explicit_checkpoint_is_forwarded(tmp_path, policy, expected):
    config = {"model_type": "mimo_v2", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    keys = "" if policy is None else f"MIMO_WEIGHT_POLICY={policy}\n"
    result = _family_launch_result(tmp_path, config, "arbitrary/local-mimo", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--fp8-head" not in launch and "--fp8-o-proj" not in launch
    if expected is None:
        assert "--weight-policy" not in launch
    else:
        assert f"--weight-policy {expected}" in launch


@pytest.mark.parametrize("quota", [None, "4MiB", "0"])
@pytest.mark.parametrize("vision", ["off", "auto"])
@pytest.mark.parametrize("checkpoint,serve", [("mimo_flash", "serve-mimo"), ("qwen4", "serve-qwen4"),
                                              ("glmf", "serve-glmf")])
def test_embedding_cache_quota_is_explicit_only(tmp_path, quota, vision, checkpoint, serve):
    config = (SPLIT_CONFIGS[checkpoint] if checkpoint != "glmf" else
              {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
               "layer_types": ["linear_attention", "deepseek_sparse_attention"]})
    keys = f"VISION={vision}\nSPECULATOR=off\n" + ("" if quota is None else f"MEDIA_CACHE_BYTES={quota}\n")
    model = "zai-org/GLM-5.3-Flash" if checkpoint == "glmf" else f"test/{checkpoint}"
    result = _family_launch_result(tmp_path, config, model, keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if f"cuteafd {serve}" in line)
    if quota is None or vision == "off":
        assert "--media-cache-bytes" not in launch
    else:
        assert f"--media-cache-bytes {quota}" in launch


@pytest.mark.parametrize("source_kind", ["hf", "hub_snapshot", "external_snapshot"])
def test_glm_vision_template_override_is_explicit_and_coordinator_only(tmp_path, source_kind):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2, "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    source = "test/model"
    expected = source
    if source_kind == "hub_snapshot":
        source = str(tmp_path / "hf/hub/models--test--model/snapshots/abc")
        expected = source
    elif source_kind == "external_snapshot":
        source = str(tmp_path / "vendor")
        Path(source).mkdir()
        expected = source
    result = _family_launch_result(tmp_path, config, "test/model",
                                  f"SPECULATOR=off\nVISION=auto\nCHAT_TEMPLATE_FROM={source}\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert f"--chat-template-from {expected}" in launch
    if source_kind == "external_snapshot":
        assert f"-v {source}:{source}:ro" in launch
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    assert "--chat-template-from" not in worker
    if source_kind != "hub_snapshot":
        assert source not in worker


def test_text_only_glm_ignores_template_override(tmp_path):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2, "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/model",
                                  "SPECULATOR=off\nVISION=off\nCHAT_TEMPLATE_FROM=missing/vendor\n")
    assert result.returncode == 0, result.stderr
    assert "--chat-template-from" not in result.stderr and "missing/vendor" not in result.stderr


@pytest.mark.parametrize("source", ["../vendor", "vendor/../flash", "vendor/..", "missing/vendor"])
def test_glm_template_override_invalid_source_refused_before_workers(tmp_path, source):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2, "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/model",
                                  f"SPECULATOR=off\nVISION=auto\nCHAT_TEMPLATE_FROM={source}\n")
    assert result.returncode == 2, result.stderr
    assert "CHAT_TEMPLATE_FROM" in result.stderr or "missing snapshot" in result.stderr
    assert "cuteafd expertd-native" not in result.stderr and "cuteafd serve-glmf" not in result.stderr


def test_site_hub_fallback_binds_the_resolved_snapshot(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/model",
                                   "RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
                                   with_nest=False,
                                   extra_env={"CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "absent-namespace")})
    assert result.returncode == 0, result.stderr
    snapshot = tmp_path / "hf" / "hub" / "models--test--model" / "snapshots" / "abc"
    launches = [line for line in result.stderr.splitlines() if "docker run -d" in line]
    assert launches, result.stderr
    for line in launches:
        hub = tmp_path / "hf" / "hub"
        if line.startswith("docker "):
            assert f"-v {hub}:{hub}:ro" in line, line
        else:
            assert "RELEASE_HUB_MOUNTS" in line, line
        assert "/mnt/sparknest" not in line, line


def test_namespace_mount_when_the_site_hub_is_present(tmp_path: Path) -> None:
    namespace = _namespace(tmp_path)
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/model",
                                   "RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
                                   extra_env={"CUTEAFD_NAMESPACE_ROOT": str(namespace)}, execute_workers=True)
    assert result.returncode == 0, result.stderr
    launches = [line for line in result.stderr.splitlines() if line.startswith("docker run -d")]
    assert launches, result.stderr
    for line in launches:
        assert f"-v {namespace}:{namespace}:ro" in line, line


@pytest.mark.parametrize("key, option", [("MIMO_FP8_HEAD", "--fp8-head"), ("MIMO_FP8_O_PROJ", "--fp8-o-proj")])
@pytest.mark.parametrize("value, expected", [("auto", None), ("on", "true"), ("off", "false")])
def test_mimo_explicit_target_format_overrides_are_forwarded(tmp_path, key, option, value, expected):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", f"{key}={value}\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    if expected is None:
        assert option not in launch
    else:
        assert f"{option} {expected}" in launch


@pytest.mark.parametrize("key", ["MIMO_WEIGHT_POLICY", "MIMO_FP8_HEAD", "MIMO_FP8_O_PROJ"])
def test_invalid_mimo_weight_policy_rejects_before_services(tmp_path, key):
    config = {"model_type": "mimo_v2", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", f"{key}=bogus\n")
    assert result.returncode != 0
    assert "must be" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


def test_mimo_invalid_drafter_precision_rejects_before_launch(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", "SPECULATOR=dflash2\nSPECULATOR_FP8=garbage\n")
    assert result.returncode == 2 and "must be auto, on or off" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


SPLIT_CONFIGS = {
    "qwen4": {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
               "mtp_num_hidden_layers": 1, "layer_types": ["linear_attention", "full_attention"]}},
    "glm5_flash": {"model_type": "glm5_next", "num_hidden_layers": 2,
                   "mlp_layer_types": ["sparse"] * 2,
                   "layer_types": ["linear_attention", "deepseek_sparse_attention"]},
    "mimo_flash": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
    "mimo_pro": {"model_type": "mimo_v2", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
}


@pytest.mark.parametrize("family_config", [
    SPLIT_CONFIGS["mimo_flash"], SPLIT_CONFIGS["mimo_pro"], SPLIT_CONFIGS["qwen4"],
    SPLIT_CONFIGS["glm5_flash"], {"model_type": "glm_moe_dsa", "num_hidden_layers": 4,
                                "first_k_dense_replace": 3}, {"model_type": "deepseek_v4"},
])
def test_prefill_scoring_uses_ordinary_launch(tmp_path, family_config):
    result = _family_launch_result(tmp_path, family_config, "test/model", "SPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    assert "--full-prefill-logits" not in result.stderr


@pytest.mark.parametrize("checkpoint", ["qwen4"])
@pytest.mark.parametrize("keys", ["RTX_GPUS=2\n", "COORDINATOR_GPUS=0,1\n", "COORDINATOR_SPLIT=heads\n"])
def test_qwen_explicit_pair_checks_admitted_expert_world(
        tmp_path: Path, checkpoint: str, keys: str) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS[checkpoint], "test/model", keys)
    assert result.returncode == 0, result.stderr
    planner = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert "--rtx 2" in planner and "--attention-placement layers" in planner
    server = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--split-device 1" in server and "--peers" in server
    assert "Spark-free local TP2" not in result.stderr


@pytest.mark.parametrize("keys", ["RTX_GPUS=2\n", "COORDINATOR_GPUS=0,1\n", "COORDINATOR_SPLIT=heads\n"])
def test_qwen_tower_only_pair_reaches_typed_planner_refusal(tmp_path: Path, keys: str) -> None:
    placement = {"kind": {"kind": "spark", "rank": 2}, "replicas": []}
    result = _family_launch_result(tmp_path,
        {**SPLIT_CONFIGS["qwen4"], "vision_config": {"depth": 2}}, "test/model",
        keys + "SPARK_COUNT=3\nSPECULATOR=off\nVISION=spark:2\nAUDIO=off\n",
        encoder_plan={"placement_supported": False, "fits": False, "spark_expert_world": 0,
                      "spark_roles": [dict(rank=2, experts=False, layers=[], encoder=placement,
                                           audio_encoder=None, drafter=None)],
                      "encoder": placement,
                      "hints": ["vision-only Spark workers are not supported; set VISION=rtx or RTX_EXPERT_LAYERS"]})
    assert result.returncode != 0, result.stderr
    planner = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert "--rtx 2" in planner and "--attention-placement layers" in planner
    assert "vision-only Spark workers are not supported" in result.stderr
    assert "invalid deployment specification" in result.stderr
    assert "Qwen dual requires a Spark-free" not in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("checkpoint", ["qwen4"])
def test_auto_qwen_pair_supports_spark_fallback(tmp_path: Path, checkpoint: str) -> None:
    model = "zai-org/GLM-5.3-Flash" if checkpoint == "glm5_flash" else "test/model"
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS[checkpoint], model, "")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    assert _coordinator_gpus(launch) == [0, 1] and "--split-device 1" in launch
    assert "--peers" in launch
    assert "auto selected GPU 0 alone" not in result.stderr


@pytest.mark.parametrize("keys,physical_gpus,ranks,dual", [
    ("", (0, 1), 0, True),
    ("RTX_GPUS=2\n", (0, 1), 0, True),
    ("RTX_GPUS=1\n", (0, 1), 0, False),
    ("COORDINATOR_SPLIT=off\n", (0, 1), 0, False),
    ("", (0,), 0, False),
    ("", (0, 1), 1, True),
])
def test_qwen_default_matches_spark_free_coordinator_layout(tmp_path: Path, keys: str,
                                                           physical_gpus: tuple[int, ...],
                                                           ranks: int, dual: bool) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  keys + f"SPARK_COUNT={ranks}\nSPECULATOR=off\n",
                                  physical_gpus=physical_gpus)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert ("--split-device" in launch) == dual
    assert ("CUTEAFD_ATTENTION_PLACEMENT=layers" in launch) == dual
    assert ("--local-experts" in launch) == (ranks == 0)
    # The planner's fixed depth: one 4096-row unit without Sparks, three of the reserve with.
    assert f"--prefill-rows {4096 if ranks == 0 else 2752}" in launch
    assert f"--prefill-waves {1 if ranks == 0 else 3}" in launch
    if dual:
        assert "--rtx-expert-layers all" not in launch
        preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
        assert "--attention-placement layers" in preflight
        assert "--rtx-expert-layers all" not in preflight


@pytest.mark.parametrize("rows,waves", [(512, 1), (1024, 2), (2048, 2), (4096, 2)])
def test_qwen_prefill_shape_reaches_plan_and_server(tmp_path, rows, waves):
    keys = ("RTX_GPUS=1\nSPARK_COUNT=4\nSPECULATOR=off\n"
            f"PREFILL_ROWS={rows}\nPREFILL_WAVES={waves}\n")
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model", keys)
    assert result.returncode == 0, result.stderr
    planner = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    server = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    for command in (planner, server):
        assert f"--prefill-rows {rows}" in command
        assert f"--prefill-waves {waves}" in command
    assert "--split-device" not in server


@pytest.mark.parametrize("keys", ["RTX_GPUS=2\n", "COORDINATOR_GPUS=1,0\n", "COORDINATOR_SPLIT=heads\n"])
def test_qwen_explicit_spark_free_dual_passes_both_owners(tmp_path: Path, keys: str) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  keys + "SPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--device 0 --split-device 1" in launch and "--local-experts" in launch
    assert _coordinator_gpus(launch) == ([1, 0] if "1,0" in keys else [0, 1])
    assert "has no head split yet" not in result.stderr



@pytest.mark.parametrize("onboard", ["auto", "all", "0"])
def test_qwen_dual_forwards_shared_onboard_policy(tmp_path: Path, onboard: str) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  f"RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nRTX_EXPERT_LAYERS={onboard}\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    if onboard != "auto":
        assert f"--rtx-expert-layers {onboard}" in launch
    else:
        assert "--rtx-expert-layers all" not in launch
    assert "CUTEAFD_ATTENTION_PLACEMENT=layers" in launch


@pytest.mark.parametrize("family", ["qwen4", "glm5_flash", "mimo_flash", "mimo_pro"])
@pytest.mark.parametrize("owners", ["0,1", "1,0"])
@pytest.mark.parametrize("encoder_owner", [0, 1])
def test_dual_maps_encoder_owner_to_visible_device(tmp_path: Path, family: str,
                                                 owners: str, encoder_owner: int) -> None:
    config = {**SPLIT_CONFIGS[family], "vision_config": {"depth": 24}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 0,
            "encoder_plan_hash": "ab" * 32,
            "encoder": {"kind": {"kind": "rtx", "gpu": encoder_owner}, "replicas": []}}
    keys = (f"COORDINATOR_GPUS={owners}\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n"
            "SPECULATOR=off\nVISION=auto\nAUDIO=off\n")
    result = _family_launch_result(tmp_path, config, "test/model", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    serve = {"qwen4": "serve-qwen4", "glm5_flash": "serve-glmf",
             "mimo_flash": "serve-mimo", "mimo_pro": "serve-mimo"}[family]
    launch = next(line for line in result.stderr.splitlines() if f"cuteafd {serve}" in line)
    # CUDA ordinals are logical: the plan's owner index reaches serving unchanged,
    # and the container lists the GPUs primary first.
    assert f"--vision rtx:{encoder_owner}" in launch
    assert _coordinator_gpus(launch) == [int(x) for x in owners.split(",")]


@pytest.mark.parametrize("family", ["mimo_flash", "mimo_pro"])
@pytest.mark.parametrize("owners", ["0,1", "1,0"])
@pytest.mark.parametrize("encoder_owner", [0, 1])
def test_dual_maps_audio_encoder_owner_to_visible_device(tmp_path: Path, family: str,
                                                       owners: str, encoder_owner: int) -> None:
    config = {**SPLIT_CONFIGS[family], "model_type": "mimo_v2",
              "hidden_size": 4096 if family == "mimo_flash" else 6144,
              "audio_config": {"audio_channels": 20}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 0,
            "encoder_plan_hash": "ab" * 32, "encoder": None,
            "audio_encoder": {"kind": {"kind": "rtx", "gpu": encoder_owner}, "replicas": []}}
    result = _family_launch_result(tmp_path, config, "test/model",
                                  f"COORDINATOR_GPUS={owners}\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n"
                                  "SPECULATOR=off\nVISION=off\nAUDIO=auto\n", encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    assert f"--audio rtx:{encoder_owner}" in launch
    assert _coordinator_gpus(launch) == [int(x) for x in owners.split(",")]


def test_qwen_dual_rejects_attention_head_sharding(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nATTENTION_PLACEMENT=heads\n")
    assert result.returncode != 0
    assert "head-split attention is not implemented" in result.stderr


def test_split_off_explicitly_uses_the_first_gpu(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  "RTX_GPUS=2\nCOORDINATOR_GPUS=1,0\nCOORDINATOR_SPLIT=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert _coordinator_gpus(launch) == [1] and "--split-device" not in launch


@pytest.mark.parametrize("keys", ["RTX_GPUS=2\n", "COORDINATOR_GPUS=1,0\n", "COORDINATOR_SPLIT=heads\n"])
def test_glm_flash_explicit_split_passes_both_gpus(tmp_path: Path, keys: str) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "zai-org/GLM-5.3-Flash", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    assert "--device 0 --split-device 1" in launch
    assert _coordinator_gpus(launch) == ([1, 0] if "1,0" in keys else [0, 1])


@pytest.mark.parametrize("checkpoint", ["mimo_flash", "mimo_pro"])
def test_both_mimo_model_types_keep_their_supported_split(tmp_path: Path, checkpoint: str) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS[checkpoint], "test/model",
                                  "COORDINATOR_GPUS=1,0\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--device 0 --split-device 1" in launch and _coordinator_gpus(launch) == [1, 0]


def test_auto_uses_one_gpu_when_only_one_exists(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["mimo_pro"], "test/model", "", physical_gpus=(0,))
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert _coordinator_gpus(launch) == [0] and "--split-device" not in launch


def test_split_off_needs_only_the_first_physical_gpu(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  "RTX_GPUS=2\nCOORDINATOR_SPLIT=off\n", physical_gpus=(0,))
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert _coordinator_gpus(launch) == [0] and "--split-device" not in launch


@pytest.mark.parametrize("keys", ["RTX_GPUS=2\n", "COORDINATOR_GPUS=0,1\n",
                                 "COORDINATOR_SPLIT=heads\n"])
def test_explicit_split_requires_two_physical_gpus(tmp_path: Path, keys: str) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["mimo_pro"], "test/model", keys,
                                  physical_gpus=(0,))
    assert result.returncode == 2, result.stderr
    assert "physical" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


def test_speculator_uses_canonical_depth_and_validates_family(tmp_path: Path) -> None:
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 3, "moe_layer_freq": [0, 1, 1]}
    new = _family_launch_lines(tmp_path / "a", config, "XiaomiMiMo/MiMo-V2-Flash", "SPECULATOR=mtp\nSPECULATOR_DEPTH=2\n")
    launch = [line for line in new.splitlines() if "cuteafd serve-mimo" in line]
    assert launch and "--mtp 2" in launch[0]
    assert "deprecated" not in new
    bad = _family_launch_lines(tmp_path / "b", config, "XiaomiMiMo/MiMo-V2-Flash", "SPECULATOR=dspark\n")
    assert "does not apply to mimo_v2" in bad


@pytest.mark.parametrize("host, expected", [("", "auto"), ("HOST_CACHE_BYTES=0\n", "0"),
                                           ("HOST_CACHE_BYTES=16GiB\n", "16GiB")])
def test_mimo_port_flags_preserve_explicit_host_budget(tmp_path: Path, host: str, expected: str) -> None:
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 3, "moe_layer_freq": [0, 1, 1]}
    keys = ("MIMO_PREFIX_DRAFT=on\n"
            "MIMO_SNAPSHOT_WAIT=on\nMIMO_PREFILL_CHUNK_S=4\nHTTP_QUEUE_DEPTH=32\nHTTP_QUEUE_WAIT_MS=1234\n") + host
    result = _family_launch_result(tmp_path, config, "XiaomiMiMo/MiMo-V2-Flash", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    for flag in ("--mimo-prefix-draft",
                 "--mimo-snapshot-wait", "--prefill-chunk-s 4", "--http-queue-depth 32", "--http-queue-wait-ms 1234"):
        assert flag in launch
    assert "--host-cache-bytes " + expected in launch


def test_qwen_launches_with_the_prefix_cache_keys(tmp_path: Path) -> None:
    config = {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
                                                         "layer_types": ["linear_attention", "full_attention"]}}
    keys = "PREFIX_CACHE_ENTRIES=8\nHOST_CACHE_BYTES=16GiB\nPOOL_TOKENS=65536\n"
    text = _family_launch_lines(tmp_path / "a", config, "Qwen/Qwen3.8-Flash-Next", keys)
    launch = [l for l in text.splitlines() if "cuteafd serve-qwen4" in l]
    assert launch, text
    for flag in ("--prefix-cache-entries 8", "--host-cache-bytes 16GiB", "--pool-tokens 65536"):
        assert flag in launch[0], flag
    default = _family_launch_lines(tmp_path / "b", config, "Qwen/Qwen3.8-Flash-Next", "")
    launch = [l for l in default.splitlines() if "cuteafd serve-qwen4" in l]
    assert "--prefix-cache-entries 20" in launch[0]
    assert "--host-cache-bytes auto" in launch[0] and "--pool-tokens 0" in launch[0]


@pytest.mark.parametrize("setting, expected", [("", "0"), ("auto", "0"), ("73728", "73728")])
def test_qwen_pool_defaults_to_free_memory_admission(tmp_path: Path, setting: str, expected: str) -> None:
    config = {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
                                                         "layer_types": ["linear_attention", "full_attention"]}}
    result = _family_launch_result(tmp_path, config, "Qwen/Qwen3.8-Flash-Next",
                                  "POOL_TOKENS=" + setting + "\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--pool-tokens " + expected in launch


def test_deepseek_v4_launches_with_the_prefix_cache_keys(tmp_path: Path) -> None:
    config = {"model_type": "deepseek_v4"}
    keys = "PREFIX_CACHE_ENTRIES=12\nHOST_CACHE_BYTES=32GiB\nPOOL_TOKENS=524288\nSPECULATOR=dspark\n"
    text = _family_launch_lines(tmp_path / "a", config, "deepseek-ai/DeepSeek-V4-Flash-0731", keys)
    launch = [l for l in text.splitlines() if "cuteafd serve-dsv4" in l]
    assert launch, text
    for flag in ("--prefix-cache-entries 12", "--host-cache-bytes 32GiB", "--pool-tokens 524288", "--dspark"):
        assert flag in launch[0], flag
    default = _family_launch_lines(tmp_path / "b", config, "deepseek-ai/DeepSeek-V4-Flash-0731", "")
    launch = [l for l in default.splitlines() if "cuteafd serve-dsv4" in l]
    assert "--prefix-cache-entries 20" in launch[0]
    # The pool defaults to auto (planner admission), as the release cards ran.
    assert "--host-cache-bytes auto" in launch[0] and "--pool-tokens 0" in launch[0]


@pytest.mark.parametrize("draft_kv", ["bf16", "fp8"])
def test_glm_flash_drafts_with_its_default_speculator(tmp_path: Path, draft_kv: str) -> None:
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    model = "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8"
    default = "incoai/GLM-5.3-Flash-DFlash2"
    dspark = "RedHatAI/GLM-5.3-Flash-speculator.dspark-preview"
    keys = f"DRAFT_KV_CACHE={draft_kv}\n"

    def launch(sub: str, extra: str, drafters: tuple[str, ...] = (default, dspark)) -> tuple[str, list[str]]:
        hf = tmp_path / sub / "hf"
        for name in drafters:
            _snapshot(hf, name, {"speculators_model_type": "dspark"} if name == dspark else {})
        text = _family_launch_lines(tmp_path / sub, config, model, keys + extra)
        lines = [l for l in text.splitlines() if "cuteafd serve-glmf" in l]
        for line in lines:
            command = shlex.split(line)
            assert command.count("--draft-kv-cache") == 1
            assert command[command.index("--draft-kv-cache") + 1] == draft_kv
        return text, lines

    snap = lambda sub, name: f"--draft {tmp_path}/{sub}/hf/hub/models--{name.replace('/', '--')}/snapshots/abc"
    text, lines = launch("a", "")
    assert lines and snap("a", default) in lines[0], text
    assert "drafts with dflash2" in text
    text, lines = launch("b", "SPECULATOR=off\n")
    assert lines and "--draft" not in shlex.split(lines[0]), text
    text, lines = launch("c", f"SPECULATOR=dspark\nSPECULATOR_MODEL_ID={dspark}\n")
    assert lines and snap("c", dspark) in lines[0], text
    text, lines = launch("d", "", ())
    assert lines and "--draft" not in shlex.split(lines[0]) and "hf download " + default in text, text


def test_glmf_pool_defaults_to_the_planned_pool(tmp_path: Path) -> None:
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    for keys, flag in (("", "--pool-tokens 0"), ("POOL_TOKENS=auto\n", "--pool-tokens 0"),
                       ("POOL_TOKENS=65536\n", "--pool-tokens 65536")):
        result = _family_launch_result(tmp_path / str(len(keys)), config, "test/glmf",
                                       keys)
        assert result.returncode == 0, result.stderr
        launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
        assert flag in launch, launch
    dsv4 = _family_launch_lines(tmp_path / "dsv4", {"model_type": "deepseek_v4"},
                               "deepseek-ai/DeepSeek-V4-Flash-0731", "POOL_TOKENS=auto\n")
    assert "cuteafd serve-dsv4" in dsv4
    assert "--pool-tokens 0" in dsv4


@pytest.mark.parametrize("family_config", [*SPLIT_CONFIGS.values(),
    {"model_type": "deepseek_v4"},
    {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}])
def test_gpu_memory_cap_is_forwarded_only_to_the_coordinator(tmp_path, family_config):
    model = "zai-org/GLM-5.3-Flash" if family_config.get("model_type") == "glm5_next" else "test/model"
    result = _family_launch_result(tmp_path, family_config, model,
                                  "GPU_MEMORY_CAP=32.5GiB\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "--gpu-memory-cap" in line and " serve-" in line)
    assert "cuteafd --gpu-memory-cap 32.5GiB serve-" in launch
    for line in result.stderr.splitlines():
        if "expertd-native" in line:
            assert "--gpu-memory-cap" not in line


@pytest.mark.parametrize("budget", ["0", "-1", "NaN", "inf", "90%", "32TiB", "0.0000001GiB", "32 GiB"])
def test_gpu_memory_cap_rejects_invalid_values_before_side_effects(tmp_path, budget):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  f"GPU_MEMORY_CAP={budget}\n")
    assert result.returncode != 0
    assert "GPU_MEMORY_CAP must be" in result.stderr
    assert "docker " not in result.stderr and "ssh " not in result.stderr and "nest " not in result.stderr


def test_qwen_backend_preflight_charges_physical_usage_against_the_ceiling(tmp_path):
    result = _family_launch_result(tmp_path,
        {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}}, "test/model",
        "GPU_MEMORY_CAP=32GiB\n", preferred_ranks=1,
        gpu_free_mib=90 * 1024, gpu_total_mib=96 * 1024)
    assert result.returncode == 0, result.stderr
    preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert f"--gpu-memory-cap {26 << 30}" in preflight
    assert "--coordinator-weight-budget-gib" not in preflight
    launch = next(line for line in result.stderr.splitlines() if "serve-qwen4" in line)
    assert "--gpu-memory-cap 32GiB" in launch and "--peers" in launch
    assert "--coordinator-weight-budget-gib 26" in launch


def test_memory_keys_are_accepted_for_cleanup_and_native_launchers(tmp_path):
    config = tmp_path / "budget.config"
    config.write_text("GPU_MEMORY_CAP=32GiB\nSPARK_RESERVE=3GiB\nKV_MAX_TOKENS=4194304\n")
    result = subprocess.run(["bash", "-c", 'source "$1"; release_load_config "$2" stop; '
        'release_memory_args out release_memory_variable; printf "%s " "${out[@]}"',
        "bash", str(ROOT / "scripts/lib/release-common.sh"), str(config)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["--gpu-memory-cap", "32GiB", "--spark-reserve", "3GiB",
                                     "--kv-max-tokens", "4194304"]
    assert "release_memory_args" in (ROOT / "scripts/launch/run-family.sh").read_text()


@pytest.mark.parametrize("keys,expected", [
    ("", "fp8"), ("SPECULATOR=dflash2\n", "fp8"),
    ("SPECULATOR_FP8=auto\n", "fp8"), ("SPECULATOR_FP8=off\n", "bf16"),
    ("SPECULATOR=off\n", "off"), ("SPECULATOR=mtp\n", "mtp"),
])
@pytest.mark.parametrize("draft_kv", ["bf16", "fp8"])
@pytest.mark.parametrize("model", ["XiaomiMiMo/MiMo-V2.6-Flash-MOPD", "community/MiMo-MC", "renamed/copy"])
def test_flash_mopd_defaults_to_its_bundled_drafter(tmp_path: Path, keys: str, expected: str, draft_kv: str, model: str) -> None:
    config = {"model_type": "mimo_v2", "hidden_size": 4096, "num_hidden_layers": 2,
              "moe_layer_freq": [0, 1], "quantization_config": {"store_dtype": "mxfp4"}}
    result = _family_launch_result(tmp_path, config, model, keys + f"DRAFT_KV_CACHE={draft_kv}\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    command = shlex.split(launch)
    assert command.count("--draft-kv-cache") == 1
    assert command[command.index("--draft-kv-cache") + 1] == draft_kv
    assert "--fp8-head" not in launch and "--fp8-o-proj" not in launch
    if expected in ("off", "mtp"):
        assert "--draft" not in command
        assert ("--mtp 1" in launch) == (expected == "mtp")
    else:
        assert f"--draft {tmp_path}/hf/hub/models--{model.replace('/', '--')}/snapshots/abc" in launch
        if expected == "checkpoint":
            assert "--draft-representation checkpoint" in launch and "--draft-fp8" not in launch
        else:
            assert f"--draft-fp8 {'true' if expected == 'fp8' else 'false'}" in launch


def test_flash_mopd_external_drafter_does_not_inherit_bundled_precision(tmp_path: Path) -> None:
    _snapshot(tmp_path / "hf", "test/external-draft", {})
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2", "num_hidden_layers": 2,
                                  "moe_layer_freq": [0, 1]}, "XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
                                  "SPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/external-draft\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "models--test--external-draft/snapshots/abc" in launch
    assert "--draft-fp8 true" in launch


def test_family_config_reads_share_the_stop_key_grammar() -> None:
    import re

    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    # Include old spellings read by key(), plus the two generated projection loops.
    keys = set(re.findall(r'\bget ([A-Z][A-Z_0-9]+)', launcher))
    for new, old in re.findall(r'\bkey ([A-Z][A-Z_0-9]+) ([A-Z][A-Z_0-9]+)', launcher):
        if new != "NEW":
            keys.update((new, old))
    keys.update(("MIMO_FP8_HEAD", "MIMO_FP8_O_PROJ", "QWEN_FP8_DECODE", "QWEN_FP8_HEAD"))
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; shift; for key; do release_known_key "$key" || exit 1; done',
         "bash", str(ROOT / "scripts/lib/release-common.sh"), *sorted(keys)],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert 'release_known_key "$key"' in launcher


def test_family_launcher_rejects_unknown_keys_before_launching(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "test/mimo", "SPECULATOR_TYPO=off\n")
    assert result.returncode != 0
    assert "unknown configuration key: SPECULATOR_TYPO" in result.stderr
    assert "docker " not in result.stderr


@pytest.mark.parametrize("backend,preferred,local", [("auto", 0, True), ("auto", 4, False),
                                                     ("spark", 0, False), ("local", 4, True)])
def test_qwen_preferred_experts_use_the_planner_before_launch(tmp_path: Path, backend: str,
                                                             preferred: int, local: bool) -> None:
    result = _family_launch_result(tmp_path, {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}}, "test/model",
                                  f"EXPERT_BACKEND={backend}\n", preferred_ranks=preferred)
    if preferred == 0:
        assert result.returncode == 0, result.stderr
        launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
        assert "--local-experts" in launch
        assert "cuteafd expertd-native" not in result.stderr
    else:
        assert result.returncode != 0
        assert "planner requested more Spark ranks than configured" in result.stderr
        assert "cuteafd serve-qwen4" not in result.stderr


def test_qwen_preferred_local_allows_native_mtp(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}}, "test/model",
                                  "SPARK_COUNT=0\nSPECULATOR=mtp\nSPECULATOR_DEPTH=3\n", preferred_ranks=0)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--mtp 3" in launch and "--local-experts" in launch


@pytest.mark.parametrize("keys,depth", [("", 3), ("SPECULATOR=mtp\n", 3),
                                      ("SPECULATOR_DEPTH=2\n", 2),
                                      ("SPECULATOR=off\n", None)])
def test_qwen_local_mtp_default_preserves_overrides(tmp_path: Path, keys: str, depth: int | None) -> None:
    result = _family_launch_result(tmp_path, {**SPLIT_CONFIGS["qwen4"],
                                            "quantization_config": {"quant_method": "exl3"}},
                                  "test/model", "EXPERT_BACKEND=local\n" + keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--local-experts" in launch
    if depth is None:
        assert "--mtp " not in launch
    else:
        assert f"--mtp {depth}" in launch


@pytest.mark.parametrize("method", ["exl3", "modelopt"])
@pytest.mark.parametrize("inventory,world,tower", [(0, 0, False), (3, 0, False), (3, 0, True), (2, 2, False)])
@pytest.mark.parametrize("override", [None, "auto", "mtp", "off"])
def test_qwen_auto_mtp_is_independent_of_admitted_world(tmp_path, method, inventory, world, tower, override):
    quant = {"quant_method": method}
    if method == "modelopt":
        quant["config_groups"] = {"experts": {"weights": {"num_bits": 4}}}
    config = {**SPLIT_CONFIGS["qwen4"], "quantization_config": quant}
    placement = {"kind": {"kind": "spark", "rank": 2}, "replicas": []}
    roles = ([dict(rank=2, experts=False, layers=[], encoder=placement, audio_encoder=None, drafter=None)]
             if tower else [dict(rank=i, experts=True, layers=[1], encoder=None, audio_encoder=None, drafter=None)
                            for i in range(world)])
    keys = f"RTX_GPUS=1\nSPARK_COUNT={inventory}\nAUDIO=off\n"
    keys += "VISION=spark:2\n" if tower else "VISION=off\n"
    if tower:
        config["vision_config"] = {"depth": 2}
    if override is not None:
        keys += f"SPECULATOR={override}\n"
    result = _family_launch_result(tmp_path, config, "test/model", keys,
        extra_args=("--wip", "qwen-auto-policy"),
        encoder_plan={"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
            "spark_expert_world": world, "spark_roles": roles, "encoder": placement if tower else None})
    plan = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd plan " in line)
    assert plan[plan.index("--speculator") + 1] == (override or "auto")
    assert result.returncode == 0, result.stderr
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd serve-qwen4 --snapshot" in line)
    expected = override != "off"
    assert ("--mtp" in serve) == expected, serve
    if expected:
        assert serve[serve.index("--mtp") + 1] == "3"
    assert ("--local-experts" in serve) == (world == 0)


def test_qwen_explicit_speculator_must_match_deployment(tmp_path):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
        "SPARK_COUNT=0\nSPECULATOR=off\n", deployment_overrides={"speculator": "mtp"})
    assert result.returncode != 0 and "deployment changed resolved speculator" in result.stderr


@pytest.mark.parametrize("value", [None, "auto", "bogus"])
def test_glmf_missing_resolved_replay_records_is_an_error(tmp_path, value):
    result = _family_launch_result(tmp_path, GLMF_VISION, "test/model",
        "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        deployment_overrides={"replay_records": value})
    assert result.returncode != 0 and "does not name resolved replay records" in result.stderr
    assert "cuteafd serve-glmf --snapshot" not in result.stderr


def test_qwen_spark_mtp_keeps_the_draft_layer_on_coordinator(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {**SPLIT_CONFIGS["qwen4"],
                                            "quantization_config": {"quant_method": "exl3"}},
                                  "test/model", "EXPERT_BACKEND=spark\nSPECULATOR=mtp\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--mtp 3" in launch and "--peers " in launch and "--local-experts" not in launch
    assert "expertd-native" in result.stderr


@pytest.mark.parametrize("method,mtp_layers", [("exl3", 0), ("exl3", 2), ("fp8", 1), ("nvfp4", 1)])
def test_qwen_native_mtp_default_follows_checkpoint_presence(tmp_path: Path, method: str, mtp_layers: int) -> None:
    config = {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": method},
              "text_config": {**SPLIT_CONFIGS["qwen4"]["text_config"], "mtp_num_hidden_layers": mtp_layers}}
    result = _family_launch_result(tmp_path, config, "test/model", "EXPERT_BACKEND=local\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--local-experts" in launch
    assert ("--mtp 3" in launch) == (mtp_layers > 0)


@pytest.mark.parametrize("method", ["fp8", "nvfp4"])
def test_qwen_explicit_mtp_uses_uniform_default_depth(tmp_path: Path, method: str) -> None:
    config = {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": method}}
    result = _family_launch_result(tmp_path, config, "test/model", "EXPERT_BACKEND=local\nSPECULATOR=mtp\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--local-experts" in launch and "--mtp 3" in launch


@pytest.mark.parametrize("restart,admitted_mib", [(False, 12000), (True, 96000)])
def test_qwen_restart_admission_credits_only_its_own_gpu_memory(tmp_path: Path, restart: bool,
                                                              admitted_mib: int) -> None:
    result = _family_launch_result(tmp_path, {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}},
                                  "test/model", "INSTANCE=own\nSPARK_COUNT=0\n", preferred_ranks=0, restart=restart,
                                  gpu_free_mib=12000, container_pids=(123,),
                                  gpu_allocations=((123, 84000), (456, 2000)))
    assert result.returncode == 0, result.stderr
    preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert f"--gpu-memory-cap {admitted_mib << 20}" in preflight


def test_spark_admission_inherits_release_readiness_bound(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model", "",
                                  preferred_ranks=1,
                                  extra_env={"CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS": "2400"})
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS=2400" in launch


def test_qwen_other_formats_skip_the_local_qualification_preflight(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
                                  "", preferred_ranks=1)
    assert result.returncode == 0, result.stderr
    assert "cuteafd plan" in result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--peers" in launch and "--local-experts" not in launch


@pytest.mark.parametrize("previous_peers,cleanup", [(None, False), ("10.0.0.1:19555", True),
                                                   ("10.0.0.9:19555", False)])
def test_qwen_local_restart_releases_only_its_previous_workers(tmp_path: Path, previous_peers: str | None,
                                                             cleanup: bool) -> None:
    result = _family_launch_result(tmp_path, {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}},
                                  "test/model", "INSTANCE=own\nSPARK_COUNT=0\n", preferred_ranks=0, restart=True,
                                  previous_peers=previous_peers)
    assert result.returncode == 0, result.stderr
    assert ("docker rm -f cuteafd-spark-expert-h0-19555" in result.stderr) == cleanup
    assert "filter name=^cuteafd-spark-expert-" not in result.stderr

@pytest.mark.parametrize("mode,kind", [("auto", "spark"), ("spark", "spark"), ("spark:0", "spark"),
                                        ("rtx", "rtx"), ("rtx:0", "rtx"), ("off", "off"), (None, "spark")])
def test_mimo_encoder_plan_hash_and_selected_rank(tmp_path, mode, kind):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1], "vision_config": {"depth": 28}}
    placement = {"kind": kind}
    if kind == "spark": placement["rank"] = 0
    if kind == "rtx": placement["gpu"] = 0
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": placement, "replicas": []}}
    vision_key = f"VISION={mode}\n" if mode is not None else ""
    result = _family_launch_result(tmp_path, config, "test/mimo", f"{vision_key}RTX_GPUS=1\nSPECULATOR=off\n", encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert ("--encoder-listen" in worker) == (kind == "spark")
    assert ("--vision-peers 10.0.0.1:19442" in launch) == (kind == "spark")
    assert f"--vision {kind}" in launch
    if kind == "spark":
        assert f"--encoder-plan-hash {'ab' * 32}" in worker
        assert f"--encoder-plan-hash {'ab' * 32}" in launch
        assert "--encoder-revision abc" in worker and "--encoder-revision abc" in launch
    if kind == "off":
        assert "cuteafd plan" in result.stderr
    else:
        preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
        assert f"--vision {mode or 'auto'}" in preflight


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("concurrency", [None, 8, 16])
@pytest.mark.parametrize("gpu_total_mib", [32768, 98304])
def test_mimo_warm_marks_reach_startup_layout(tmp_path, warm, concurrency, gpu_total_mib):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
              "moe_layer_freq": [0, 1], "vision_config": {"depth": 28}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32,
            "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []}}
    keys = "VISION=rtx\nAUDIO=off\nRTX_GPUS=1\nSPECULATOR=off\nMAX_CONTEXT_TOKENS=131072\n"
    if concurrency is not None:
        keys += f"CONCURRENCY={concurrency}\n"
    keys += f"MIMO_PREFIX_DRAFT={'on' if warm else 'off'}\n"
    result = _family_launch_result(tmp_path, config, "test/mimo", keys, encoder_plan=plan,
                                   gpu_total_mib=gpu_total_mib)
    assert result.returncode == 0, result.stderr
    preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    assert ("--mimo-prefix-draft" in preflight) == warm
    assert ("--mimo-prefix-draft" in launch) == warm
    effective = concurrency if concurrency is not None else (8 if gpu_total_mib <= 32768 else 16)
    assert f"--concurrency {effective}" in preflight
    assert f"--max-sequences {effective}" in launch
    assert "unbound variable" not in result.stderr
    assert "--max-context-tokens 131072" in preflight
    assert "--prefill-rows" not in shlex.split(preflight)
    assert "--prefill-rows 2752" in launch
    assert "--prefill-waves 3 --prefill-span-rows 16384" in launch
    assert "--expert-input fp8" in preflight


@pytest.mark.parametrize("ingress", ["fp8", "bf16", "bf16-decode"])
def test_mimo_media_plan_keeps_ingress_onboarding_and_graph_contract(tmp_path, ingress):
    config = {"model_type": "mimo_v2", "hidden_size": 4096, "num_hidden_layers": 2,
              "moe_layer_freq": [0, 1], "vision_config": {"depth": 28}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 2,
            "encoder_plan_hash": "ab" * 32,
            "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []}}
    keys = (f"EXPERT_INPUT={ingress}\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\n"
            "VISION=rtx\nAUDIO=off\nRTX_GPUS=1\nSPECULATOR=off\n"
            "MAX_CONTEXT_TOKENS=262144\nDECODE_GRAPHS=on\n")
    result = _family_launch_result(tmp_path, config, "test/mimo", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    assert f"--expert-input {ingress}" in preflight and f"--expert-input {ingress}" in launch
    assert "--rtx-expert-layers 0" in preflight and "--onboard 0" in launch
    assert "--max-context-tokens 262144" in preflight and "--max-context-tokens 262144" in launch
    assert "--decode-graphs on" in preflight and "--decode-graphs true" in launch
    assert "--full-prefill-logits" not in preflight and "--full-prefill-logits" not in launch


@pytest.mark.parametrize("graphs", [None, "on", "off"])
def test_mimo_graph_default_and_overrides_match_plan_and_serve(tmp_path, graphs):
    config = {"model_type": "mimo_v2", "hidden_size": 4096, "num_hidden_layers": 2,
              "moe_layer_freq": [0, 1]}
    keys = "VISION=off\nAUDIO=off\nRTX_GPUS=1\nSPECULATOR=off\n"
    if graphs is not None:
        keys += f"DECODE_GRAPHS={graphs}\n"
    result = _family_launch_result(tmp_path, config, "test/mimo", keys)
    assert result.returncode == 0, result.stderr
    preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    expected = graphs or "on"
    assert f"--decode-graphs {expected}" in preflight
    assert f"--decode-graphs {'true' if expected == 'on' else 'false'}" in launch


@pytest.mark.parametrize("backend", ["mimo_audio_fp32_v1/cuda13000/cufft12000/cublas13.0.0/cute_aot_sm121/exportbad",
                                     "mimo_audio_fp32_v1/invalid", "unknown-backend"])
def test_audio_ready_rejects_malformed_backend_identity(tmp_path, backend):
    config = {"model_type": "mimo_v2", "hidden_size": 4096, "num_hidden_layers": 2,
              "moe_layer_freq": [0, 1], "audio_token_id": 151669, "audio_config": {"audio_channels": 20}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32,
            "encoder": {"kind": {"kind": "off"}, "replicas": []},
            "audio_encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []}}
    result = _family_launch_result(tmp_path, config, "test/mimo", "VISION=off\nAUDIO=auto\nRTX_GPUS=1\nSPECULATOR=off\n",
                                  encoder_plan=plan, extra_env={"STUB_AUDIO_BACKEND": backend})
    assert result.returncode != 0
    assert "invalid ready audio backend identity" in result.stderr
    assert "serve-mimo --snapshot" not in result.stderr


@pytest.mark.parametrize("vision_kind,audio_kind", [("off", "spark"), ("spark", "spark"), ("rtx", "spark"), ("spark", "rtx"), ("rtx", "rtx")])
def test_mimo_audio_independent_planner_peers_backend_and_rtx_fallback(tmp_path, vision_kind, audio_kind):
    config = {"model_type": "mimo_v2", "hidden_size": 4096, "num_hidden_layers": 2, "moe_layer_freq": [0, 1],
              "vision_config": {"depth": 28}, "audio_token_id": 151669, "audio_config": {"audio_channels": 20}}
    def placement(kind):
        return {"kind": {"kind": kind, **({"rank": 0} if kind == "spark" else {"gpu": 0} if kind == "rtx" else {})}, "replicas": []}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": placement(vision_kind), "audio_encoder": placement(audio_kind)}
    result = _family_launch_result(tmp_path, config, "test/mimo", f"VISION={vision_kind}\nAUDIO=auto\nRTX_GPUS=1\nSPECULATOR=off\n", encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert f"--audio {audio_kind}:0" in launch
    assert ("--audio-encoder-listen 0.0.0.0:19443" in worker) == (audio_kind == "spark")
    assert ("--encoder-listen 0.0.0.0:19442" in worker) == (vision_kind == "spark")
    assert ("--audio-peers 10.0.0.1:19443" in launch) == (audio_kind == "spark")
    assert ("--vision-peers 10.0.0.1:19442" in launch) == (vision_kind == "spark")
    if audio_kind == "spark":
        assert f"--audio-encoder-plan-hash {'ab' * 32}" in worker
        assert f"--audio-encoder-plan-hash {'ab' * 32}" in launch
        assert "--audio-encoder-revision abc" in launch
        assert "--audio-encoder-backend mimo_audio_fp32_v1/cuda13000/cufft12000/cublas13.0.0/cute_aot_sm121/export" + "cd" * 32 in launch
    else:
        assert "--audio-encoder-backend" not in launch


@pytest.mark.parametrize("mode,kind", [(None, "spark"), ("off", "off"), ("auto", "spark"),
                                      ("spark:0", "spark"), ("rtx:0", "rtx")])
def test_glmf_encoder_defaults_auto_and_forwards_remote_identity(tmp_path, mode, kind):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
    placement = {"kind": kind}
    if kind == "spark": placement["rank"] = 0
    if kind == "rtx": placement["gpu"] = 0
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": placement, "replicas": []}}
    keys = "RTX_GPUS=1\nSPECULATOR=off\n" + (f"VISION={mode}\n" if mode else "")
    result = _family_launch_result(tmp_path, config, "zai-org/GLM-5.3-Flash", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert f"--vision {kind}" in launch
    assert ("--encoder-listen" in result.stderr) == (kind == "spark")
    assert ("--vision-peers 10.0.0.1:19442" in launch) == (kind == "spark")
    if kind == "spark":
        assert f"--encoder-plan-hash {'ab' * 32}" in launch and "--encoder-revision abc" in launch
    assert "cuteafd plan" in result.stderr
    if kind != "off":
        preflight = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
        assert f"--vision {mode or 'auto'}" in preflight


@pytest.mark.parametrize("rtx, speculator, configured, split", [
    (2, "dflash2", None, True), (2, "dflash2", "off", False),
    (2, "dflash2", "on", True), (1, "dflash2", None, False),
    (2, "off", None, False), (2, "dspark", None, False),
    (1, "dflash2", "on", None), (2, "dspark", "on", None),
    (2, "dflash2", "auto", None),
])
def test_glmf_tp2_dflash_plan_and_serve_use_same_placement(tmp_path, rtx, speculator, configured, split):
    # An opposite mocked planner choice cannot override the launcher decision.
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1, "tp2_dflash": not split}
    keys = f"RTX_GPUS={rtx}\nSPECULATOR={speculator}\nVISION=off\nAUDIO=off\n"
    if speculator != "off":
        keys += "SPECULATOR_MODEL_ID=test/tp2-dflash\n"
    if configured is not None:
        keys += f"TP2_DFLASH={configured}\n"
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/tp2-dflash", keys, encoder_plan=plan)
    if split is None:
        assert result.returncode != 0 and "TP2_DFLASH " in result.stderr, result.stderr
        return
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    planner = shlex.split(next(line for line in lines if "cuteafd plan" in line and "--deployment" in line))
    server = shlex.split(next(line for line in lines if "cuteafd serve-glmf" in line))
    assert planner[planner.index("--tp2-dflash") + 1] == server[server.index("--tp2-dflash") + 1] == str(split).lower()
    if speculator != "off":
        assert planner[planner.index("--drafter-snapshot") + 1] == server[server.index("--draft") + 1]


@pytest.mark.parametrize("selected", [False, True])
def test_kimi_tp2_dflash_omission_forwards_structural_planner_choice(tmp_path, selected):
    config = {"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear",
              "num_hidden_layers": 93, "first_k_dense_replace": 1, "moe_layer_freq": 1}}
    result = _family_launch_result(tmp_path, config, "test/structural-draft",
        "RTX_GPUS=2\nSPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/structural-draft\nVISION=off\nAUDIO=off\n",
        encoder_plan={"tp2_dflash": selected})
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plans = [shlex.split(line) for line in lines if "cuteafd plan " in line and "--deployment" in line]
    assert plans and all("--tp2-dflash" not in plan for plan in plans)
    server = next(line for line in lines if "cuteafd serve-kimi" in line)
    assert f"--tp2-dflash {str(selected).lower()}" in server


@pytest.mark.parametrize("precision,mode", [("off", "w8a16"), ("on", "wide"), ("auto", "w8a8")])
def test_glmf_plan_uses_served_drafter_precision_and_rows(tmp_path, precision, mode):
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1, "tp2_dflash": True}
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/tp2-dflash",
        "RTX_GPUS=2\nSPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/tp2-dflash\nVISION=off\nAUDIO=off\n"
        f"SPECULATOR_FP8={precision}\nGLM5_FLASH_DRAFT_LINEAR={mode}\n"
        "DRAFT_KV_CACHE=bf16\nDRAFT_CONTEXT_SLOTS=19\nDRAFT_SEQUENCES=12\n", encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    planner = shlex.split(next(line for line in lines if "cuteafd plan" in line and "--deployment" in line))
    server = shlex.split(next(line for line in lines if "cuteafd serve-glmf" in line))
    for flag in ("--draft-kv-cache", "--draft-context-slots", "--draft-sequences"):
        assert planner[planner.index(flag) + 1] == server[server.index(flag) + 1]
    assert "--draft-linear" not in planner
    assert (server[server.index("--draft-linear") + 1] if "--draft-linear" in server else "w8a16") == mode
    assert ("--draft-fp8" in planner) == ("--draft-fp8" in server)
    if "--draft-fp8" in server:
        assert planner[planner.index("--draft-fp8") + 1] == server[server.index("--draft-fp8") + 1]


@pytest.mark.parametrize("vision", [None, "auto"])
def test_glmf_auto_vision_serves_text_when_the_plan_turns_vision_off(tmp_path, vision):
    """VISION=auto (the default) follows the encoder plan: when `cuteafd plan` resolves automatic
    vision to off (a checkpoint whose own chat template cannot mark images, with no
    CHAT_TEMPLATE_FROM), the launch is text only: serve-glmf gets --vision off and no encoder
    identity, and no worker starts an encoder. The plan is asked for auto, without a template source."""
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1, "encoder_plan_hash": "ab" * 32,
            "vision": "off", "encoder": {"kind": {"kind": "off"}, "replicas": []}}
    keys = "RTX_GPUS=1\nSPECULATOR=off\n" + (f"VISION={vision}\n" if vision else "")
    result = _family_launch_result(tmp_path, config, "zai-org/GLM-5.3-Flash", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    planner = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line) + " "
    launch = next(line for line in lines if "cuteafd serve-glmf" in line) + " "
    worker = next(line for line in lines if "cuteafd expertd-native" in line)
    assert " --vision auto " in planner and "--chat-template-from" not in planner, planner
    assert " --vision off " in launch and launch.count(" --vision ") == 1, launch
    for flag in ("--vision-peers", "--encoder-plan-hash", "--encoder-revision", "--chat-template-from"):
        assert flag not in launch, (flag, launch)
    assert "--encoder" not in worker, worker


@pytest.mark.parametrize("vision,kind", [(None, "spark"), ("auto", "spark"), ("auto", "rtx"), ("spark:0", "spark"),
                                         ("rtx:0", "rtx")])
def test_glmf_encoder_placement_plan_gets_the_template_source_serving_gets(tmp_path, vision, kind):
    """With CHAT_TEMPLATE_FROM the plan is told the template source serve-glmf gets (once each), so
    automatic vision stays on for a checkpoint whose own template cannot mark images; the launch is
    the placement the plan chose, as before."""
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
    placement = {"kind": kind, **({"rank": 0} if kind == "spark" else {"gpu": 0})}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": placement, "replicas": []}}
    keys = ("RTX_GPUS=1\nSPECULATOR=off\nCHAT_TEMPLATE_FROM=test/model\n"
            + (f"VISION={vision}\n" if vision else ""))
    result = _family_launch_result(tmp_path, config, "test/model", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    planner = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line) + " "
    launch = next(line for line in lines if "cuteafd serve-glmf" in line) + " "
    for command in [planner, launch]:
        assert " --chat-template-from test/model " in command and command.count("--chat-template-from") == 1, command
    assert f" --vision {vision or 'auto'} " in planner, planner
    assert f" --vision {kind}:0 " in launch, launch
    assert ("--vision-peers 10.0.0.1:19442" in launch) == (kind == "spark")


def test_glmf_text_launch_gives_the_plan_no_template_source(tmp_path):
    """VISION=off ignores CHAT_TEMPLATE_FROM on both commands, as before."""
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
    result = _family_launch_result(tmp_path, config, "test/model",
                                   "RTX_GPUS=1\nSPECULATOR=off\nVISION=off\n"
                                   "CHAT_TEMPLATE_FROM=test/model\n")
    assert result.returncode == 0, result.stderr
    assert "cuteafd plan" in result.stderr and "--chat-template-from" not in result.stderr


@pytest.mark.parametrize("keys,expected_plan,expected_serve", [
    ("", None, None),
    ("DECODE_ROWS=64\n", "--decode-rows 64", "--decode-rows 64"),
    ("DECODE_ROWS=128\n", "--decode-rows 128", "--decode-rows 128"),
])
def test_glmf_encoder_placement_plans_the_decode_rows_serving_takes(tmp_path, keys, expected_plan, expected_serve):
    """The encoder placement plan charges what serving admits: DECODE_ROWS reaches both
    `cuteafd plan --deployment` and `cuteafd serve-glmf` identically."""
    config = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []}}
    result = _family_launch_result(tmp_path, config, "zai-org/GLM-5.3-Flash",
                                   "RTX_GPUS=1\nSPECULATOR=off\nVISION=rtx\nPOOL_TOKENS=262144\n" + keys,
                                   encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    planner = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    launch = next(line for line in lines if "cuteafd serve-glmf" in line)
    assert "--vision rtx" in planner and "--pool-tokens 262144" in planner, planner
    for command, expected in [(planner, expected_plan), (launch, expected_serve)]:
        if expected is None:
            assert "--decode-rows" not in command, command
        else:
            assert expected in command and command.count("--decode-rows") == 1, command


GLMF_VISION = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
               "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
GLMF_RTX_ENCODER_PLAN = {"placement_supported": True, "fits": True, "spark_ranks": 1, "encoder_plan_hash": "ab" * 32,
                         "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []}}


@pytest.mark.parametrize("keys,serve,plan", [
    # The resolved logical-capacity default reaches both commands explicitly.
    ("", {"--max-sequences": "16", "--prefix-cache-entries": "20"},
     {"--concurrency": "16", "--prefix-cache-entries": "20"}),
    # C1 without entries: one active state slot and no retained marks.
    ("CONCURRENCY=1\nPREFIX_CACHE_ENTRIES=0\n", {"--max-sequences": "1", "--prefix-cache-entries": "0"},
     {"--concurrency": "1", "--prefix-cache-entries": "0"}),
    ("CONCURRENCY=8\nPREFIX_CACHE_ENTRIES=20\nPREFIX_CACHE_MARK_MIB=2048\nGLM5_FLASH_REPLAY_RECORDS=own\n",
     {"--max-sequences": "8", "--prefix-cache-entries": "20", "--prefix-cache-mark-mib": "2048"},
     {"--concurrency": "8", "--prefix-cache-entries": "20",
      "--prefix-cache-mark-mib": "2048"}),
    ("CONCURRENCY=16\nPREFIX_CACHE_ENTRIES=6\nPREFIX_CACHE_MARK_MIB=1971\nGLM5_FLASH_REPLAY_RECORDS=shared\n",
     {"--max-sequences": "16", "--prefix-cache-entries": "6", "--prefix-cache-mark-mib": "1971",
      "--replay-records": "shared"},
     {"--concurrency": "16", "--prefix-cache-entries": "6",
      "--prefix-cache-mark-mib": "1971", "--replay-records": "shared"}),
    # The launcher forwards the global ceiling and its derived retention unchanged.
    ("CONCURRENCY=64\n", {"--max-sequences": "64", "--prefix-cache-entries": "80"},
     {"--concurrency": "64", "--prefix-cache-entries": "80"}),
])
def test_glmf_encoder_placement_plans_the_prefix_knobs_serving_takes(tmp_path, keys, serve, plan):
    """The planner and server derive state and mark lanes from the same explicit concurrency."""
    result = _family_launch_result(tmp_path, GLMF_VISION, "zai-org/GLM-5.3-Flash",
                                   "RTX_GPUS=1\nSPECULATOR=off\nVISION=rtx\nGLM5_FLASH_REPLAY_RECORDS=own\n" + keys,
                                   encoder_plan=GLMF_RTX_ENCODER_PLAN)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    commands = {"plan": next(line for line in lines if "cuteafd plan" in line and "--deployment" in line) + " ",
                "serve": next(line for line in lines if "cuteafd serve-glmf" in line) + " "}
    flags = ("--max-sequences", "--concurrency", "--state-slots", "--mark-lanes", "--prefix-cache-entries",
             "--prefix-cache-mark-mib", "--replay-records")
    for name, expected in [("plan", plan), ("serve", serve)]:
        command = commands[name]
        for flag in flags:
            if name == "plan" and flag == "--replay-records":
                assert "--config" in command and flag not in command
            elif flag in expected:
                assert f" {flag} {expected[flag]} " in command and command.count(f" {flag} ") == 1, (flag, command)
            else:
                assert f" {flag} " not in command, (flag, command)


@pytest.mark.parametrize("split,fixed,local,wide", [
    (False, False, False, True), (True, False, False, True),
    (False, True, False, True), (False, False, True, True),
    (False, False, False, False),
])
def test_glmf_auto_defaults_and_encoder_plan_agree(tmp_path, split, fixed, local, wide):
    config = {**GLMF_VISION, "moe_intermediate_size": 2048, "intermediate_size": 12288}
    stems = ["mhc_post_pre", "mla_producer", "o", "sparse_mla_decode", "index_producer",
             "index_topk_decode", "ffn_i2048", "ffn_i12288", "kda", "kda_w8",
             "index_producer_c", "kda_commit_c"]
    manifest = {"programs": [{"name": "glmf_" + n + "_m128"} for n in stems]} if wide else None
    keys = (f"RTX_GPUS={2 if split else 1}\nSPECULATOR=off\nVISION=rtx\n"
            "DECODE_ROWS=auto\nGLM5_FLASH_INDEX_CACHE=auto\nGLM5_FLASH_REPLAY_RECORDS=auto\n")
    if fixed: keys += "POOL_TOKENS=262144\n"
    if local: keys += "SPARK_COUNT=0\nEXPERT_BACKEND=local\n"
    else: keys += f"SPARK_COUNT={4 if split else 2}\n"
    result = _family_launch_result(tmp_path, config, "zai-org/GLM-5.3-Flash", keys,
                                  program_manifest=manifest, encoder_plan=GLMF_RTX_ENCODER_PLAN)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    planner = next(line for line in lines if "cuteafd plan" in line)
    serve = next(line for line in lines if "cuteafd serve-glmf" in line)
    for command in (planner, serve):
        assert "--decode-rows 128" not in command, command
        assert "--prefix-marks pool" not in command
    assert ("--index-cache compact" in serve) == (not split), serve
    assert "--index-cache" not in planner and "--replay-records" not in planner, planner
    assert ("--replay-records shared" in serve) == (not split and not fixed and not local), serve
    assert result.stderr.count("GLM5_FLASH_INDEX_CACHE=auto ->") == 1
    assert result.stderr.count("GLM5_FLASH_REPLAY_RECORDS=auto ->") == 1
    assert serve.count("--host-cache-bytes") == 1 and "--host-cache-bytes auto" in serve


@pytest.mark.parametrize("index,state,missing", [
    ("keys", "f32", None), ("keys", "bf16", None),
    ("compact", "bf16", None), ("compact", "bf16-tile", None),
    ("compact", "f32", "kda_commit_c"),
])
def test_glmf_auto_rows_keep_64_even_with_wide_programs(tmp_path, index, state, missing):
    config = {**GLMF_VISION, "moe_intermediate_size": 2048, "intermediate_size": 12288}
    stems = ["mhc_post_pre", "mla_producer", "o", "sparse_mla_decode", "index_producer",
             "index_topk_decode", "ffn_i2048", "ffn_i12288"]
    stems += ["kda" if state == "f32" else "kda_s16"]
    if index == "compact": stems += ["index_producer_c"]
    stems += ["kda_commit" + ("_c" if index == "compact" else "") + ("_s16" if state != "f32" else "")]
    manifest = {"programs": [{"name": "glmf_" + n + "_m128"} for n in stems if n != missing]}
    keys = (f"RTX_GPUS=1\nSPECULATOR=off\nVISION=rtx\nSPARK_COUNT=2\n"
            f"GLM5_FLASH_INDEX_CACHE={index}\nGLM5_FLASH_KDA_STATE={state}\n"
            "GLM5_FLASH_KDA_FP8=off\nDECODE_ROWS=auto\n")
    result = _family_launch_result(tmp_path, config, "zai-org/GLM-5.3-Flash", keys,
                                  program_manifest=manifest, encoder_plan=GLMF_RTX_ENCODER_PLAN)
    assert result.returncode == 0, result.stderr
    for line in result.stderr.splitlines():
        if "cuteafd plan" in line or "cuteafd serve-glmf" in line:
            assert "--decode-rows 128" not in line, line


@pytest.mark.parametrize("fp8", ["auto", "off"])
def test_glmf_draft_defaults_apply_only_to_the_fp8_drafter(tmp_path, fp8):
    _snapshot(tmp_path / "hf", "incoai/GLM-5.3-Flash-DFlash2", {})
    result = _family_launch_result(tmp_path, _GLMF, "zai-org/GLM-5.3-Flash",
                                  f"RTX_GPUS=1\nSPECULATOR_FP8={fp8}\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    assert "--draft-head" not in serve
    assert ("--draft-linear w8a8" in serve) == (fp8 != "off")


@pytest.mark.parametrize("concurrency", [1, 8, 16, 32, 64])
def test_glmf_plan_counts_follow_serve_glmf_formulas(tmp_path, concurrency):
    """Only boot concurrency is forwarded; native serve derives state/mark capacity.

    Rust's planner_and_serving_share_draft_head_capacity_and_charge exercises
    the real planner, serve capacity and prefix-mark functions for these counts.
    """
    result = _family_launch_result(tmp_path, _GLMF, "zai-org/GLM-5.3-Flash",
                                  f"RTX_GPUS=1\nSPECULATOR=off\nCONCURRENCY={concurrency}\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    argv = shlex.split(serve)
    assert argv[argv.index("--max-sequences") + 1] == str(concurrency)
    assert not {"--state-slots", "--mark-lanes", "--slots"}.intersection(argv)


@pytest.mark.parametrize("value", ["0", "eight", "-4"])
def test_glmf_encoder_placement_refuses_a_bad_sequence_count(tmp_path, value):
    result = _family_launch_result(tmp_path, GLMF_VISION, "zai-org/GLM-5.3-Flash",
                                   f"RTX_GPUS=1\nSPECULATOR=off\nVISION=rtx\nCONCURRENCY={value}\n",
                                   encoder_plan=GLMF_RTX_ENCODER_PLAN)
    assert result.returncode == 2 and "CONCURRENCY must be an integer in 1..=64" in result.stderr, result.stderr
    assert not any("cuteafd serve-glmf" in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("family_config,serve", [
    ({"model_type": "deepseek_v4"}, "serve-dsv4"),
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "serve-glm"),
])
def test_towerless_families_default_to_auto_and_start_no_tower(tmp_path, family_config, serve):
    # VISION defaults to auto for every family, as the release configs set it. DeepSeek V4
    # and GLM 5.3 have no tower: no encoder plan runs and nothing is placed.
    result = _family_launch_result(tmp_path, family_config, "test/model", "SPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if f"cuteafd {serve}" in line)
    assert "--vision auto" in launch
    assert "cuteafd plan" in result.stderr
    assert "--encoder-listen" not in result.stderr and "--vision-peers" not in launch


@pytest.mark.parametrize("config,model,serve", [
    ({"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
     "test/mimo", "serve-mimo"),
    ({"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
      "layer_types": ["linear_attention", "deepseek_sparse_attention"]},
     "zai-org/GLM-5.3-Flash", "serve-glmf"),
    ({"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
      "layer_types": ["linear_attention", "full_attention"]}}, "test/qwen", "serve-qwen4"),
])
def test_text_only_qualified_family_auto_default_does_not_start_a_tower(tmp_path, config, model, serve):
    result = _family_launch_result(tmp_path, config, model, "SPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if f"cuteafd {serve}" in line)
    assert "--vision auto" in launch
    assert "cuteafd plan" in result.stderr and "--encoder-listen" not in result.stderr


_GLMF = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
         "layer_types": ["linear_attention", "deepseek_sparse_attention"]}


@pytest.mark.parametrize("slot", ["../x", "-s", "a b", ""])
def test_invalid_wip_slot_fails_before_any_container(tmp_path, slot):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "",
                                   extra_args=("--wip", slot))
    assert result.returncode != 0
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


def test_restart_removes_only_own_worker_port(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf",
                                   "EXPERT_PORT=19555\nINSTANCE=own\n", restart=True)
    assert result.returncode == 0, result.stderr
    assert "docker rm -f cuteafd-spark-expert-h0-19555" in result.stderr
    assert "docker ps -aq --filter" not in result.stderr
    assert "docker rm -f cuteafd-spark-expert-h0-19441" not in result.stderr
    assert "docker rm -f cuteafd-spark-expert-wip" not in result.stderr


def test_restart_all_sweeps_workers_and_keeps_the_wip_container(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "",
                                   restart=True, extra_args=("--all",))
    assert result.returncode == 0, result.stderr
    cleanup = next(line for line in result.stderr.splitlines()
                   if line.startswith("ssh h0 ") and 'docker ps -a --format' in line)
    pattern = re.search(r'--filter "?name=([^")\s]+)', cleanup).group(1)
    assert re.search(pattern, "cuteafd-spark-expert-h0-19441")
    assert not re.search(pattern, "cuteafd-spark-expert-wip")
    # Numeric WIP_INSTANCE suffixes can match the worker regex: exclude the
    # entire persistent WIP namespace explicitly before deleting names.
    assert 'grep -vE "^cuteafd-spark-expert-wip($|-)"' in cleanup


def test_rdma_device_map_reaches_the_workers_and_the_coordinator(tmp_path):
    device_map = "10.0.0.9=mlx5_bond_0,10.0.0.1=rocep1s0f1"
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "",
                                   extra_env={"CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP": device_map})
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    worker = next(line for line in lines if "docker run -d --name cuteafd-spark-expert-" in line)
    coordinator = next(line for line in lines if "cuteafd serve-glmf" in line)
    assert f"-e CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP={device_map}" in worker, worker
    assert f"-e CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP={device_map}" in coordinator, coordinator


def test_rdma_device_map_is_not_set_unless_given(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "",
                                   extra_env={"CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP": ""})
    assert result.returncode == 0, result.stderr
    assert "CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP" not in result.stderr


def test_invalid_rdma_device_map_fails_before_workers_launch(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "",
                                   extra_env={"CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP": "10.0.0.1=dev x"})
    assert result.returncode == 2
    assert "local-ip=device" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("with_nest", [False, True])
def test_spark_launch_preserves_page_cache(tmp_path, with_nest):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "", with_nest=with_nest)
    assert result.returncode == 0, result.stderr
    assert "drop_caches" not in result.stderr
    assert "drop-caches" not in result.stderr


def test_serving_source_has_no_page_cache_drop():
    source = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert "drop-caches" not in source
    assert "drop_caches" not in source


@pytest.mark.parametrize("keys,mode", [("", None), ("RDMA_BOND_BALANCE=off\n", None),
                                      ("RDMA_BOND_BALANCE=labels\n", "labels"),
                                      ("RDMA_BOND_BALANCE=probe\n", "probe")])
def test_rdma_bond_balance_reaches_only_the_coordinator(tmp_path, keys, mode):
    """The flow-label switch is the coordinator's: forwarded only when not off. Workers get
    nothing; they connect with whatever label each coordinator connection asks for."""
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if "cuteafd serve-glmf" in line)
    assert ("CUTEAFD_RDMA_BOND_BALANCE" in launch) == (mode is not None), launch
    if mode:
        assert f"-e CUTEAFD_RDMA_BOND_BALANCE={mode}" in launch, launch
    workers = [line for line in lines if "docker run -d --name cuteafd-spark-expert-" in line]
    assert workers and not any("CUTEAFD_RDMA_BOND_BALANCE" in line for line in workers)


def test_rdma_bond_balance_rejects_unknown_modes_before_launch(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf",
                                   "RDMA_BOND_BALANCE=yes\n")
    assert result.returncode == 2 and "RDMA_BOND_BALANCE must be off, labels or probe" in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())
@pytest.mark.parametrize("mode,kind", [("auto", "spark"), ("spark:0", "spark"),
                                        ("rtx:0", "rtx"), ("off", "off"), (None, "spark")])
def test_qwen_encoder_explicit_placement_and_default_auto(tmp_path, mode, kind):
    config = {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
              "layer_types": ["linear_attention", "full_attention"]}, "vision_config": {"depth": 27}}
    placement = {"kind": kind}
    if kind == "spark": placement["rank"] = 0
    if kind == "rtx": placement["gpu"] = 0
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": placement, "replicas": []}}
    vision_key = f"VISION={mode}\n" if mode is not None else ""
    result = _family_launch_result(tmp_path, config, "test/qwen", f"{vision_key}RTX_GPUS=1\nSPECULATOR=off\n", encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    assert f"--vision {kind}" in launch
    assert ("--encoder-listen" in worker) == (kind == "spark")
    assert ("--vision-peers 10.0.0.1:19442" in launch) == (kind == "spark")
    if kind == "spark":
        assert f"--encoder-plan-hash {'ab' * 32}" in worker
        assert f"--encoder-plan-hash {'ab' * 32}" in launch
        assert "--encoder-max-tokens 1024" in worker
        assert "--encoder-revision abc" in worker and "--encoder-revision abc" in launch
    if kind == "off":
        assert "cuteafd plan" in result.stderr


@pytest.mark.parametrize("width", [4096, 6144])
@pytest.mark.parametrize("mode,kind", [(None, "spark"), ("off", "off"), ("auto", "spark")])
def test_qualified_mimo_audio_default_and_explicit_off(tmp_path, width, mode, kind):
    config = {"model_type": "mimo_v2", "hidden_size": width, "num_hidden_layers": 2,
              "moe_layer_freq": [0, 1], "audio_config": {"audio_channels": 20}}
    placement = {"kind": {"kind": "spark", "rank": 0}, "replicas": []}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": None, "audio_encoder": placement}
    keys = "VISION=off\nRTX_GPUS=1\nSPECULATOR=off\n" + (f"AUDIO={mode}\n" if mode else "")
    result = _family_launch_result(tmp_path, config, "test/mimo", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    expected = "spark:0" if kind == "spark" else "off"
    assert f"--audio {expected}" in launch
    assert ("--audio-peers" in launch) == (kind == "spark")


@pytest.mark.parametrize("tower,reason", [(False, "no tower"), (True, "no device headroom")])
def test_mimo_audio_auto_without_admitted_owner_serves_text(tmp_path, tower, reason):
    config = {"model_type": "mimo_v2", "hidden_size": 4096, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    if tower:
        config["audio_config"] = {"audio_channels": 20}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1,
            "encoder_plan_hash": "ab" * 32, "encoder": None,
            "audio_encoder": {"kind": {"kind": "off"}, "replicas": [], "reason": reason, "shortfall": 1}}
    result = _family_launch_result(tmp_path, config, "test/mimo", "VISION=off\nAUDIO=auto\nRTX_GPUS=1\nSPECULATOR=off\n", encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--audio off" in launch and "--audio-peers" not in launch
    assert ("audio auto disabled" in result.stderr) == tower


@pytest.mark.parametrize("declaration,want", [
    ({"model_type": "mimo_v2", "audio_config": {"audio_channels": 20}}, "auto"),
    ({"model_type": "muse_spark", "audio_config": {"model_type": "muse_spark_audio"}}, "auto"),
    ({"model_type": "mimo_v2", "audio_config": {"model_type": "unknown_audio"}}, "auto"),
    ({"model_type": "qwen4_exp", "audio_config": {}}, "auto"),
    ({"model_type": "mimo_v2", "audio_config": "invalid"}, "auto"),
    ({"model_type": "mimo_v2", "audio_config": None}, "off"),
    ({"model_type": "mimo_v2"}, "off"),
])
def test_release_audio_default_resolves_per_snapshot(tmp_path, declaration, want):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps(declaration))
    # The shell preserves declarations; the planner validates types, geometry and headers.
    config = tmp_path / "release.config"
    config.write_text("SPARK_COUNT=4\n" + "".join(f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i+1}\nSPARK_{i}_LANE_B=10.0.1.{i+1}\n" for i in range(4)))
    script = f'source "{ROOT}/scripts/lib/release-common.sh"; release_load_config "$1"; test "$AUDIO" = auto; release_resolve_audio_mode "$AUDIO" "$2"'
    result = subprocess.run(["bash", "-c", script, "bash", str(config), str(snapshot)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == want
    result = subprocess.run(["bash", "-c", f'source "{ROOT}/scripts/lib/release-common.sh"; release_resolve_audio_mode off "$1"', "bash", str(snapshot)], capture_output=True, text=True)
    assert result.stdout.strip() == "off"


@pytest.mark.parametrize("mode", ["spark:0", "rtx"])
def test_explicit_audio_without_tower_refuses(tmp_path, mode):
    config = {"model_type": "mimo_v2", "hidden_size": 4096, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", f"VISION=off\nAUDIO={mode}\nRTX_GPUS=1\nSPECULATOR=off\n")
    assert result.returncode != 0
    assert "cuteafd serve-mimo" not in result.stderr


@pytest.mark.parametrize("family", ["glm5", "glm5_flash", "qwen4", "mimo_flash", "mimo_pro", "deepseek_v4"])
@pytest.mark.parametrize("context", [None, 65536])
def test_generic_family_checkpoint_context_default_and_override(tmp_path, family, context):
    config = SPLIT_CONFIGS.get(family, {"model_type": "glm_moe_dsa" if family == "glm5" else "deepseek_v4", "num_hidden_layers": 2, "first_k_dense_replace": 1})
    keys = "SPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if context is not None:
        keys += f"MAX_CONTEXT_TOKENS={context}\n"
    result = _family_launch_result(tmp_path, config, "test/model", keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    if context is None:
        assert "--max-context-tokens auto" in launch
    else:
        assert f"--max-context-tokens {context}" in launch


def test_pre_108_wip_seal_serves_with_hub_under_hf_home(tmp_path):
    """#111: binaries sealed before #108 resolve drafter snapshots under HF_HOME (falling
    back to a root-only default otherwise). Every planner and serving container the
    launcher starts sets HF_HOME to the namespace HF home, so such a seal plans and
    serves instead of being reported unsupported. Measured on wip-glmf65final:final1
    (9968af44, no #108 ancestry): its `cuteafd plan` refused Spark count 2 without
    HF_HOME and fit with HF_HOME=/hf."""
    _snapshot(tmp_path / "hf", "incoai/GLM-5.3-Flash-DFlash2", {"architectures": ["DFlash2DraftModel"]})
    namespace = _namespace(tmp_path)
    family_config, model = GLMF_TWO_LAYER, "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8"
    result = _family_launch_result(tmp_path, family_config, model, "VISION=off\nAUDIO=off\n",
                                   extra_args=("--wip", "pre108"),
                                   extra_env={"CUTEAFD_NAMESPACE_ROOT": str(namespace)})
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plans = [line for line in lines if "cuteafd plan" in line]
    coordinator = [line for line in lines if "serve-glmf --snapshot" in line]
    assert plans and coordinator
    for line in plans + coordinator:
        assert f"HF_HOME={namespace}/hf-home" in line and f"{namespace}:{namespace}:ro" in line, line
        assert "/root/" not in line, line
    # The default drafter is passed as the same resolved host snapshot path.
    assert f"--draft {tmp_path}/hf/hub/models--incoai--GLM-5.3-Flash-DFlash2/snapshots/" in coordinator[0]
    worker = result.stderr.split("release_serving_docker_args ()", 1)[1]
    assert f"HF_HOME={namespace}/hf-home" in worker and "RELEASE_HUB_MOUNTS" in worker


@pytest.mark.parametrize("wip", [False, True])
@pytest.mark.parametrize("family", ["glm5", "glm5_flash"])
@pytest.mark.parametrize("mode", [None, "layers"])
def test_glm_qualified_layers_release_and_wip_preserve_auto_default(tmp_path, wip, family, mode):
    config = ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
              if family == "glm5" else SPLIT_CONFIGS["glm5_flash"])
    keys = "RTX_GPUS=2\nVISION=off\nAUDIO=off\nSPECULATOR=off\n"
    if mode is not None:
        keys += f"ATTENTION_PLACEMENT={mode}\n"
    result = _family_launch_result(tmp_path, config, "test/model", keys,
                                  extra_args=("--wip", "slot-test") if wip else ())
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-" in line)
    assert f"CUTEAFD_ATTENTION_PLACEMENT={mode or 'auto'}" in launch
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert f"--attention-placement {mode or 'auto'}" in plan
    assert "under qualification" not in result.stderr
    assert ("layers explicitly selected; auto remains context on two GPUs" in result.stderr) == (mode == "layers")


@pytest.mark.parametrize("wip", [False, True])
def test_deepseek_v4_layers_is_unsupported_in_release_and_wip(tmp_path, wip):
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/dsv4",
                                  "ATTENTION_PLACEMENT=layers\n",
                                  extra_args=("--wip", "slot-test") if wip else ())
    assert result.returncode != 0
    assert "deepseek_v4 cannot run attention placement layers: executor not implemented" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,expected", [
    ("SPECULATOR=off\n", "off"),
    ("SPECULATOR=dspark\n", "dspark"),
])
def test_family_plan_charges_the_speculator_this_launch_serves(tmp_path, keys, expected):
    # A launch with SPECULATOR=off must not be planned as if it carried the family's
    # default drafter (V4 would otherwise charge an unused MTP stage and refuse layouts).
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/dsv4", keys)
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert f"--speculator {expected}" in plan


@pytest.mark.parametrize("value,enabled", [("dspark", True), ("off", False)])
def test_v41_uses_canonical_speculator(tmp_path: Path, value: str, enabled: bool) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash", f"MODEL_REVISION=\nSPECULATOR={value}\nVISION=off\nRTX_GPUS=1\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-native" in line and "docker run -d" in line)
    assert ("--dspark" in launch) == enabled


@pytest.mark.parametrize("keys,error", [("DSPARK=on\n", "unknown configuration key: DSPARK"),
    ("SPECULATOR=mtp\n", "SPECULATOR must be dspark or off for DeepSeek V4.1")])
def test_v41_rejects_noncanonical_speculator(tmp_path: Path, keys: str, error: str) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash", keys)
    assert result.returncode == 2, result.stderr
    assert error in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("value,expected", [("48", "48"), ("60", "60"), ("all", "all")])
def test_expert_onboarding_forwards_exact_pins_above_forty(tmp_path, value, expected):
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 63, "first_k_dense_replace": 3,
    }, "test/glm", f"RTX_EXPERT_LAYERS={value}\nSPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glm " in line)
    assert f"--rtx-expert-layers {expected}" in launch


def test_expert_onboarding_rejects_more_than_checkpoint_routed_layers(tmp_path):
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 63, "first_k_dense_replace": 3,
    }, "test/glm", "RTX_EXPERT_LAYERS=61\nSPECULATOR=off\n")
    assert result.returncode == 2
    assert "checkpoint has 60 routed layers" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("value", [None, "off", "on"])
def test_console_assets_serve_checkout_pages_only_for_wip(tmp_path: Path, value) -> None:
    keys = "SPARK_COUNT=0\n" + (f"CONSOLE_ASSETS={value}\n" if value else "")
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B", keys,
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line)
    pages = ("CUTEAFD_CONSOLE_PAGE=/run/cuteafd-assets/cuteafd-api/console.html",
             "CUTEAFD_CONSOLE_ASSETS=/run/cuteafd-assets/cuteafd-api",
             "CUTEAFD_BENCH_PAGE=/run/cuteafd-assets/cuteafd-bench/bench.html",
             "CUTEAFD_USAGE_PAGE=/run/cuteafd-assets/cuteafd-usage/usage.html")
    if value == "on":
        for crate in ("cuteafd-api", "cuteafd-bench", "cuteafd-usage"):
            assert f"rust/crates/{crate}/assets,dst=/run/cuteafd-assets/{crate},readonly" in launch
        assert all(page in launch for page in pages)
    else:
        assert "/run/cuteafd-assets" not in launch and "CUTEAFD_CONSOLE_PAGE" not in launch


def test_console_assets_refuse_release_images(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "XiaomiMiMo/MiMo-V2-Flash", "CONSOLE_ASSETS=on\n")
    assert result.returncode != 0
    assert "CONSOLE_ASSETS=on serves pages from a checkout and needs --wip SLOT" in result.stderr
    assert "docker run -d" not in result.stderr


def test_console_assets_rejects_unknown_value(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        "SPARK_COUNT=0\nCONSOLE_ASSETS=maybe\n", extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode != 0
    assert "CONSOLE_ASSETS must be on or off" in result.stderr


def test_worker_env_survives_the_remote_worker_shell(tmp_path: Path) -> None:
    # Shared worker env reaches the ssh remote command as shell-quoted words.
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 3, "moe_layer_freq": [0, 1, 1]}
    result = _family_launch_result(tmp_path, config, "XiaomiMiMo/MiMo-V2-Flash", "SPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    workers = [line for line in result.stderr.splitlines() if "expertd-native" in line]
    assert workers and all("CUTEAFD_THERMAL=" in worker for worker in workers)


@pytest.mark.parametrize("family", ["glm5_flash", "glm5", "mimo_v2", "deepseek_v4", "qwen4", "deepseek_v41"])
@pytest.mark.parametrize("budget", ["", "96", "90"])
def test_launcher_plans_against_cuda_total_not_nvml_total(tmp_path, family, budget):
    config = ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
              if family == "glm5" else {"model_type": "deepseek_v4"} if family == "deepseek_v4"
              else {"model_type": "deepseek_v41"} if family == "deepseek_v41"
              else SPLIT_CONFIGS["mimo_flash" if family == "mimo_v2" else family])
    total = 101_973_491_712
    # The mocked launch still checks the host API port; avoid live servers on 8000.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        api_port = listener.getsockname()[1]
    result = _family_launch_result(tmp_path, config,
        "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/model",
        f"ADDR=127.0.0.1:{api_port}\nGPU_MEMORY_CAP={budget + 'GiB' if budget else ''}\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
        + ("SPARK_COUNT=4\n" + "".join(f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(4))
           if family == "deepseek_v41" else ""),
        gpu_total_mib=97887, gpu_free_mib=97887, cuda_total_bytes=total,
        extra_args=("--wip", "capacity-test") if family == "deepseek_v41" else ())
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    args = plan.split()
    expected = min(total, int(float(budget) * 2**30) if budget else total)
    assert int(args[args.index("--gpu-memory-cap") + 1]) == expected
    assert expected < 97887 << 20


@pytest.mark.parametrize("restart", [False, True])
def test_qwen_external_occupancy_is_nvml_used_subtracted_from_cuda_capacity(tmp_path, restart):
    total = 101_973_491_712
    result = _family_launch_result(tmp_path,
        {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}},
        "test/model", "INSTANCE=own\nSPARK_COUNT=0\n", preferred_ranks=0, restart=restart,
        gpu_total_mib=97887, gpu_free_mib=12000, cuda_total_bytes=total,
        container_pids=(123,), gpu_allocations=((123, 84000), (456, 2000)))
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line).split()
    used = (97887 - 12000 - (84000 if restart else 0)) * 2**20
    assert int(plan[plan.index("--gpu-memory-cap") + 1]) == total - used


def test_namespace_root_and_push_endpoint_reach_both_serving_roles(tmp_path):
    root = tmp_path / "namespace"
    hf = root / "hf-home"
    model = "zai-org/GLM-5.3-Flash"
    _snapshot(hf, model, GLMF_TWO_LAYER)
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, model,
        "SPECULATOR=off\nVISION=off\nAUDIO=off\n",
        extra_env={"CUTEAFD_NAMESPACE_ROOT": str(root), "CUTEAFD_PUSH_SOCKET": "@isolated-push"})
    assert result.returncode == 0, result.stderr
    for line in result.stderr.splitlines():
        if "docker run" in line and ("cuteafd plan" in line or "serve-glmf --snapshot" in line):
            assert f"{root}:{root}:ro" in line
            assert f"HF_HOME={hf}" in line
            assert f"{hf}/hub/models--zai-org--GLM-5.3-Flash/snapshots/abc" in line
    assert result.stderr.count("CUTEAFD_PUSH_SOCKET=@isolated-push") >= 2
    assert f"release_hub_mounts {root} 0 {hf} hub/models--zai-org--GLM-5.3-Flash/snapshots/abc" in result.stderr
    assert '--snapshot "$RELEASE_HUB_SNAPSHOT"' in result.stderr


@pytest.mark.parametrize("format", ["native", "fp8", "exlr8"])
def test_push_group_appends_coordinator_suffix_before_one_finish_and_upload(format: str) -> None:
    source = (ROOT / f"rust/crates/cuteafd-daemon/src/shared/memory/push_{format}.rs").read_text()
    plan = source.split("fn checked_plan(", 1)[1].split("pub(crate) fn prepare(", 1)[0]
    prepare = source.split("pub(crate) fn prepare(", 1)[1]
    assert "let sparks = assignments.len();" in plan
    assert "offers[sparks..]" in plan
    assert plan.count("builder.finish()?") == 1
    assert plan.index("plan.append(") < plan.index("(coordinator.append)") < plan.index("builder.finish()?")
    assert "offers.len()" not in plan.split("let mut plans", 1)[1]
    assert prepare.count("checked_plan(") == 1
    # One create opens the hub group(s) and uploads the whole checked plan.
    assert prepare.count(".create(ranks, &checked.plan)?") == 1
    assert prepare.count(".create(") == 1
    assert "builder.finish(" not in prepare
    assert prepare.index("checked_plan(") < prepare.index(".create(")


@pytest.mark.parametrize("model_type,model", [
    ("mimo_v2_flash", "XiaomiMiMo/MiMo-V2-Flash"),
    ("mimo_v2", "XiaomiMiMo/MiMo-V2.6-Pro-MOPD"),
])
@pytest.mark.parametrize("value", [None, "bf16", "i8", "fp8"])
def test_mimo_swa_record_format_reaches_serve_and_plan(tmp_path, value, model_type, model):
    config = {"model_type": model_type, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    keys = "SPECULATOR=off\n" + (f"SWA_KV_CACHE={value}\n" if value else "")
    result = _family_launch_result(tmp_path, config, model, keys)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-mimo" in line)
    expected = value or "i8"
    assert _kv_flag(launch, "--swa-kv-cache") == expected
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    assert plans and all(_kv_flag(line, "--swa-kv-cache") == expected for line in plans)


@pytest.mark.parametrize("value", ["int8", "i4", "i8:i8"])
def test_mimo_swa_refuses_values_without_a_layout(tmp_path, value):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", f"SPECULATOR=off\nSWA_KV_CACHE={value}\n")
    assert result.returncode == 2, result.stderr
    assert f"SWA_KV_CACHE={value} is not a mimo_v2 KV cache format (supported: i8, bf16, fp8)" in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("kv", [None, "bf16", "fp8", "i8", "i8:i4", "i4"])
def test_dense_prefill_scoring_needs_no_launch_option(tmp_path, kv):
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        "SPARK_COUNT=0\nSPECULATOR=off\n" + (f"GQA_KV_CACHE={kv}\n" if kv else ""),
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line)
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan " in line]
    preflights = [line for line in plans if "--resolve-settings-only" in line]
    assert len(preflights) == (1 if kv not in (None, "i8") else 0)
    if preflights:
        assert "/run/cuteafd-p3d-kv-check.config" in preflights[0]
    plan = next(line for line in plans if "--resolve-settings-only" not in line)
    assert "--full-prefill-logits" not in launch
    assert "--full-prefill-logits" not in plan
    expected_kv = kv or "i8"
    assert f"--gqa-kv-cache {expected_kv}" in launch
    assert f"--gqa-kv-cache {expected_kv}" in plan


def test_dense_qwen_forwards_speculation_trace(tmp_path: Path) -> None:
    # Dense Qwen writes the trace through the shared Qwen scheduler; the card's
    # --trace sets SPECULATION_TRACE, which the launcher must mount and pass on.
    trace = tmp_path / "trace" / "speculation-trace.jsonl"
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        f"SPARK_COUNT=0\nSPECULATION_TRACE={trace}\n",
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line)
    assert f"CUTEAFD_SPECULATION_TRACE={trace}" in launch
    assert f"{trace.parent}:{trace.parent}" in launch



@pytest.mark.parametrize("dry_run", [False, True])
def test_glmf_max_root_launcher_auto_vision_uses_planned_peer(tmp_path: Path, dry_run: bool) -> None:
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 0,
            "encoder_plan_hash": "ab" * 32,
            "encoder": {"kind": {"kind": "rtx", "gpu": 1}, "replicas": []}}
    result = _family_launch_result(tmp_path, GLMF_VISION,
        "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6",
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=auto\nPOOL_TOKENS=auto\n",
        encoder_plan=plan, root_launcher=True, extra_args=("--dry-run",) if dry_run else ())
    assert result.returncode == 0, result.stderr
    if dry_run:
        assert "serve-glmf --snapshot" not in result.stderr
        assert "docker run -d" not in result.stderr
    else:
        serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf --snapshot" in line)
        assert "--vision rtx:1" in serve
        assert "--split-device 1" in serve
        assert "--local-experts" in serve


@pytest.mark.parametrize("template_kind", ["id", "snapshot"])
def test_site_hub_launch_mounts_symlinked_main_draft_and_template(tmp_path, template_kind):
    hf = tmp_path / "hf"
    _snapshot(hf, "incoai/GLM-5.3-Flash-DFlash2", {})
    _snapshot(hf, "vendor/template", {})
    template = "vendor/template"
    if template_kind == "snapshot":
        template = str(hf / "hub/models--vendor--template/snapshots/abc")
    result = _family_launch_result(tmp_path, GLMF_TWO_LAYER, "test/model",
        f"CHAT_TEMPLATE_FROM={template}\nVISION=auto\nAUDIO=off\n",
        extra_env={"CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "absent")},
        execute_workers=True)
    assert result.returncode == 0, result.stderr
    hub = hf / "hub"
    commands = [shlex.split(line) for line in result.stderr.splitlines()
                if line.startswith("docker ") and "--resolve-settings-only" not in line and ("cuteafd plan" in line or "cuteafd serve-glmf" in line or "cuteafd expertd-native" in line)]
    assert len(commands) == 3, result.stderr
    for command in commands:
        assert f"{hub}:{hub}:ro" in command
        assert f"HF_HOME={hf}" in command
    for command in commands:
        if "serve-glmf" in command:
            assert "--draft" in command
        if "expertd-native" not in command:
            assert command[command.index("--chat-template-from") + 1] == template


def test_missing_remote_site_snapshot_fails_before_worker_docker(tmp_path):
    remote_hf = tmp_path / "missing-remote-hf"
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/model",
        "SPECULATOR=off\nVISION=off\nAUDIO=off\n",
        extra_env={"CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "absent"),
                   "STUB_REMOTE_HF_HOME": str(remote_hf)}, execute_workers=True)
    assert result.returncode != 0
    assert "missing snapshot" in result.stderr
    assert not remote_hf.exists()
    assert not any(line.startswith("docker run -d") and "expertd-native" in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("budget,expected_gib", [("", 96.0), ("32", 32.0)])
def test_dry_run_total_capacity_ignores_foreign_gpu_memory_and_preserves_live_launch(
    tmp_path: Path, budget: str, expected_gib: float,
) -> None:
    config = {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}}
    keys = f"SPARK_COUNT=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\nGPU_MEMORY_CAP={budget + 'GiB' if budget else ''}\n"
    total_mib = 96 * 1024
    busy_free_mib = 12 * 1024

    # 1. Opt-in --dry-run --total-capacity succeeds while foreign processes hold 84 GiB,
    # never queries memory.free, and resolves the plan cap to total capacity or the explicit cap.
    opt_in_dir = tmp_path / f"opt-in-{budget or 'total'}"
    opt_in_smi_log = tmp_path / f"opt-in-{budget or 'total'}-smi.log"
    opt_in = _family_launch_result(
        opt_in_dir, config, "test/qwen", keys, preferred_ranks=1,
        gpu_total_mib=total_mib, gpu_free_mib=busy_free_mib,
        gpu_allocations=((999, 84 * 1024),), plan_rtx_bytes=24 << 30,
        root_launcher=True, extra_args=("--dry-run", "--total-capacity"),
        extra_env={"FAKE_NVIDIA_SMI_LOG": str(opt_in_smi_log)},
    )
    assert opt_in.returncode == 0, opt_in.stderr
    assert "docker run -d" not in opt_in.stderr
    assert "memory.free" not in opt_in_smi_log.read_text()
    plan_argv = shlex.split(next(line for line in opt_in.stderr.splitlines() if "cuteafd plan" in line))
    assert int(plan_argv[plan_argv.index("--gpu-memory-cap") + 1]) == int(expected_gib * 2**30)
    deployment = json.loads(next(line for line in opt_in.stdout.splitlines() if line.startswith("{")))
    assert deployment["resolved_settings"]["coordinator_weight_budget_gib"]["value"] == expected_gib
    assert "--coordinator-weight-budget-gib" not in plan_argv

    # 2. Plain --dry-run without --total-capacity still queries live memory.free and fails
    # when foreign memory leaves less free VRAM than the deployment requires.
    plain_dir = tmp_path / f"plain-dry-{budget or 'total'}"
    plain_smi_log = tmp_path / f"plain-dry-{budget or 'total'}-smi.log"
    plain_dry = _family_launch_result(
        plain_dir, config, "test/qwen", keys, preferred_ranks=1,
        gpu_total_mib=total_mib, gpu_free_mib=busy_free_mib,
        gpu_allocations=((999, 84 * 1024),), plan_rtx_bytes=24 << 30,
        root_launcher=True, extra_args=("--dry-run",),
        extra_env={"FAKE_NVIDIA_SMI_LOG": str(plain_smi_log)},
    )
    assert plain_dry.returncode == 2
    assert "memory.free" in plain_smi_log.read_text()
    assert "coordinator GPU cannot hold this deployment" in plain_dry.stderr

    # 3. Real launch path rejects --total-capacity and continues querying live memory.free.
    rejected = _family_launch_result(
        tmp_path / f"rejected-{budget or 'total'}", config, "test/qwen", keys,
        preferred_ranks=1, root_launcher=True, extra_args=("--total-capacity",),
    )
    assert rejected.returncode == 2
    assert "--total-capacity requires --dry-run" in rejected.stderr

    live_dir = tmp_path / f"live-{budget or 'total'}"
    live_smi_log = tmp_path / f"live-{budget or 'total'}-smi.log"
    live = _family_launch_result(
        live_dir, config, "test/qwen", keys, preferred_ranks=1,
        gpu_total_mib=total_mib, gpu_free_mib=90 * 1024,
        gpu_allocations=((999, 6 * 1024),), plan_rtx_bytes=24 << 30,
        root_launcher=True, extra_env={"FAKE_NVIDIA_SMI_LOG": str(live_smi_log)},
    )
    assert live.returncode == 0, live.stderr
    assert "memory.free" in live_smi_log.read_text()
    live_plan = shlex.split(next(line for line in live.stderr.splitlines() if "cuteafd plan" in line))
    assert int(live_plan[live_plan.index("--gpu-memory-cap") + 1]) == int((expected_gib - 6.0) * 2**30)



def capture_step5_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                      programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise shipped config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # Fake only hardware and execution. The planner reads the actual snapshot,
    # drafter and exporter metadata, not a canned deployment response.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/step5-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "step5", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 262144, deployment
    assert deployment["prefill_unit_rows"] == 2752 and deployment["prefill_waves"] == 3, deployment
    assert deployment["prefill_span_rows"] == 8256, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr


@pytest.mark.parametrize("family,command", [("glm5", "serve-glm"), ("mimo_v2", "serve-mimo"), ("kimi_k3", "serve-kimi"),
                                           ("glm5_flash", "serve-glmf")])
@pytest.mark.parametrize("value,expected", [(None, None), ("off", "false"), ("on", "true")])
def test_tp2_dflash_explicit_boolean_reaches_plan_and_serve(tmp_path, family, command, value, expected):
    if expected is None:
        expected = "true"
    config = {"model_type": family, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    if family == "glm5":
        config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    if family == "kimi_k3":
        config = {"model_type": family, "text_config": {"model_type": "kimi_linear",
                  "num_hidden_layers": 93, "first_k_dense_replace": 1, "moe_layer_freq": 1}}
    if family == "glm5_flash":
        config = GLMF_TWO_LAYER
    keys = "RTX_GPUS=2\nSPECULATOR=dflash2\nVISION=off\nAUDIO=off\n"
    if family in {"glm5", "kimi_k3", "glm5_flash"}:
        keys += "SPECULATOR_MODEL_ID=test/tp2-dflash\n"
    if value is not None:
        keys += f"TP2_DFLASH={value}\n"
    automatic = family == "kimi_k3" and value is None
    result = _family_launch_result(tmp_path, config, "test/tp2-dflash", keys,
        encoder_plan={"tp2_dflash": True} if automatic else None)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if f"cuteafd {command} --snapshot" in line)
    plans = [line for line in lines if "cuteafd plan " in line and "--resolve-settings-only" not in line]
    assert f"--tp2-dflash {expected}" in serve
    if automatic:
        assert plans and all("--tp2-dflash" not in shlex.split(line) for line in plans)
    else:
        assert plans and all(f"--tp2-dflash {expected}" in line for line in plans)


def test_glm5_tp2_dflash_and_ml4_dspark_dispatch(tmp_path):
    glm5_cfg = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    # GLM 5.3 2x RTX + dflash2 forwards snapshot, fp8, slots, sequences and --tp2-dflash to plan and serve.
    result = _family_launch_result(tmp_path / "glm5-ok", glm5_cfg, "test/glm53",
        "RTX_GPUS=2\nSPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/glm53\n"
        "SPECULATOR_FP8=off\nDRAFT_CONTEXT_SLOTS=12\nDRAFT_SEQUENCES=8\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "cuteafd serve-glm --snapshot" in line)
    plans = [line for line in lines if "cuteafd plan " in line and "--resolve-settings-only" not in line]
    assert "--tp2-dflash true" in serve
    assert "--draft-fp8 false" in serve
    assert "--draft-context-slots 12" in serve
    assert "--draft-sequences 8" in serve
    assert plans and all("--tp2-dflash true" in line and "--drafter-snapshot " in line
        and "--draft-fp8 false" in line and "--draft-context-slots 12" in line
        and "--draft-sequences 8" in line for line in plans), plans
    # TP2_DFLASH=auto is refused for GLM 5.3; explicit on on 1 RTX is refused.
    for idx, (bad_keys, expected_err) in enumerate([
        ("RTX_GPUS=2\nSPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/glm53\nTP2_DFLASH=auto\n", "TP2_DFLASH must be on or off"),
        ("RTX_GPUS=1\nSPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/glm53\nTP2_DFLASH=on\n", "TP2_DFLASH requires"),
    ]):
        bad = _family_launch_result(tmp_path / f"glm5-bad-{idx}", glm5_cfg, "test/glm53", bad_keys + "VISION=off\nAUDIO=off\n")
        assert bad.returncode == 2, bad.stderr
        assert expected_err in bad.stderr
    # ML4 (mistral_large4) ships bundled dspark: TP2_DFLASH defaults on on 2 RTX, honors explicit off, refuses 1 RTX.
    ml4_cfg = {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
               "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}}
    ml4_ok = _family_launch_result(tmp_path / "ml4-ok", ml4_cfg, "test/ml4",
        "RTX_GPUS=2\nSPECULATOR=dspark\nVISION=off\nAUDIO=off\n")
    assert ml4_ok.returncode == 0, ml4_ok.stderr
    ml4_serve = next(line for line in ml4_ok.stderr.splitlines() if "cuteafd serve-glm --snapshot" in line)
    ml4_plans = [line for line in ml4_ok.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line]
    assert "--tp2-dflash true" in ml4_serve and "--dspark" in ml4_serve
    assert ml4_plans and all("--tp2-dflash true" in line for line in ml4_plans), ml4_plans
    ml4_off = _family_launch_result(tmp_path / "ml4-off", ml4_cfg, "test/ml4",
        "RTX_GPUS=2\nSPECULATOR=dspark\nTP2_DFLASH=off\nVISION=off\nAUDIO=off\n")
    assert ml4_off.returncode == 0, ml4_off.stderr
    ml4_off_serve = next(line for line in ml4_off.stderr.splitlines() if "cuteafd serve-glm --snapshot" in line)
    ml4_off_plans = [line for line in ml4_off.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line]
    assert "--tp2-dflash false" in ml4_off_serve and "--dspark" in ml4_off_serve
    assert ml4_off_plans and all("--tp2-dflash false" in line for line in ml4_off_plans), ml4_off_plans
    ml4_bad = _family_launch_result(tmp_path / "ml4-bad", ml4_cfg, "test/ml4",
        "RTX_GPUS=1\nSPECULATOR=dspark\nTP2_DFLASH=on\nVISION=off\nAUDIO=off\n")
    assert ml4_bad.returncode == 2, ml4_bad.stderr
    assert "TP2_DFLASH requires" in ml4_bad.stderr


@pytest.mark.parametrize("keys", ["RTX_GPUS=1\nSPECULATOR=dflash2\n",
                                  "RTX_GPUS=2\nSPECULATOR=off\n",
                                  "RTX_GPUS=2\nCOORDINATOR_SPLIT=off\nSPECULATOR=dflash2\n"])
def test_tp2_dflash_rejects_inapplicable_launch(tmp_path, keys):
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2", "num_hidden_layers": 2},
                                  "test/tp2-dflash", keys + "TP2_DFLASH=on\n")
    assert result.returncode == 2, result.stderr
    assert "TP2_DFLASH requires" in result.stderr

@pytest.mark.parametrize("family", ["deepseek_v4", "deepseek_v41", "step5", "kimi_k3"])
@pytest.mark.parametrize("fits", [True, False])
def test_zero_spark_is_admitted_by_planner_not_family(tmp_path, family, fits):
    config = {"model_type": family}
    if family == "kimi_k3":
        config["num_hidden_layers"] = 2
    elif family == "step5":
        config.update(num_hidden_layers=92, moe_layer_list=list(range(3, 91)))
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/model"
    keys = "MODEL_REVISION=\nSPARK_COUNT=0\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    result = _family_launch_result(tmp_path, config, model, keys,
        extra_args=("--wip", "zero-spark"),
        encoder_plan={"placement_supported": fits, "fits": fits, "hints": ["does not fit"]})
    assert (result.returncode == 0) == fits, result.stderr
    assert " plan " in result.stderr
    assert "cuteafd expertd-native" not in result.stderr
    if not fits:
        assert "does not fit" in result.stderr and "docker run -d" not in result.stderr


@pytest.mark.parametrize("media", ["off", "spark:0", "spark:2"])
@pytest.mark.parametrize("family", ["mimo_v2", "deepseek_v41"])
def test_expertless_deployment_starts_only_assigned_media(tmp_path, media, family):
    config = {"model_type": family, "vision_config": {"depth": 2}}
    if family == "mimo_v2":
        config["moe_layer_freq"] = [0, 1]
        config["num_hidden_layers"] = 2
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/model"
    rank = int(media.split(":")[1]) if media != "off" else 0
    placement = {"kind": {"kind": "spark", "rank": rank} if media != "off" else {"kind": "off"}, "replicas": []}
    ranks = 1 if media != "off" else 0
    roles = [dict(rank=rank, experts=False, layers=[], encoder=placement, audio_encoder=None, drafter=None)] if ranks else []
    result = _family_launch_result(tmp_path, config, model,
        f"MODEL_REVISION=\nSPARK_COUNT=3\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\nSPARK_2_HOST=h2\nSPARK_2_LANE_A=10.0.0.3\nRTX_GPUS=1\nSPECULATOR=off\nVISION={media}\nAUDIO=off\n",
        extra_args=("--wip", "media-only"), execute_workers=True,
        encoder_plan={"placement_supported": True, "fits": True, "spark_expert_world": 0,
                      "spark_roles": roles, "encoder": placement, "encoder_plan_hash": "ab" * 32})
    assert result.returncode == 0, result.stderr
    workers = [line for line in result.stderr.splitlines() if line.startswith("docker run -d") and "cuteafd expertd-native" in line]
    assert len(workers) == ranks, result.stderr
    if ranks:
        worker = workers[0]
        assert "--encoder-only" in worker and "--encoder-listen" in worker
        assert "--world" not in worker and "--listen 0.0.0.0:19441" not in worker
        assert "--spark-tp" not in worker
    else:
        assert "docker run -d --name cuteafd-spark-expert" not in result.stderr
    coordinator = next(line for line in result.stderr.splitlines()
                       if "docker run -d" in line and "--max-output-tokens" in line)
    if family == "mimo_v2":
        assert "--local-experts" in coordinator
    assert "127.0.0.1:1,127.0.0.1:2" not in coordinator
    for unused in set(range(3)) - ({rank} if ranks else set()):
        assert f"cuteafd-spark-expert-h{unused}-19441" not in result.stderr


@pytest.mark.parametrize("role,world,diagnostic", [
    (dict(rank=3, experts=False, encoder={"kind": {"kind": "spark", "rank": 3}}), 0, "inconsistent Spark roles"),
    (dict(rank=1, experts=True), 1, "inconsistent Spark roles"),
    (dict(rank=0, experts=False, drafter={"kind": {"kind": "spark", "rank": 0}}), 0, "unsupported Spark drafter role"),
])
def test_spark_roles_reject_unlaunchable_rank_contracts(tmp_path, role, world, diagnostic):
    result = _family_launch_result(tmp_path,
        {"model_type": "mimo_v2", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}, "test/model",
        "SPARK_COUNT=3\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        encoder_plan={"placement_supported": True, "fits": True, "spark_expert_world": world,
                      "spark_roles": [dict(layers=[], encoder=None, audio_encoder=None, drafter=None) | role]})
    assert result.returncode != 0 and diagnostic in result.stderr, result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("family", ["mimo_v2", "deepseek_v41"])
def test_expert_world_excludes_rank_two_media_worker(tmp_path, family):
    config = {"model_type": family, "vision_config": {"depth": 2}}
    if family == "mimo_v2":
        config.update(num_hidden_layers=2, moe_layer_freq=[0, 1])
    placement = {"kind": {"kind": "spark", "rank": 2}, "replicas": []}
    roles = [dict(rank=i, experts=i < 2, layers=[], encoder=placement if i == 2 else None,
                  audio_encoder=None, drafter=None) for i in range(3)]
    budgets = [108 << 30, 108 << 30, 96 << 30]
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/model"
    result = _family_launch_result(tmp_path, config, model,
        "MODEL_REVISION=\nSPARK_COUNT=3\nRTX_GPUS=1\nSPECULATOR=off\nVISION=spark:2\nAUDIO=off\n",
        extra_args=("--wip", "mixed-roles"), execute_workers=True,
        encoder_plan={"placement_supported": True, "fits": True, "spark_expert_world": 2,
                      "spark_roles": roles, "encoder": placement, "encoder_plan_hash": "ab" * 32},
        deployment_overrides={"memory_layout": {"devices": [
            dict(kind="rtx", index=0, items=[dict(category="weights", bytes=8 << 30)]),
            *[dict(kind="spark", index=i, worker_budget_bytes=budget) for i, budget in enumerate(budgets)],
            dict(kind="spark", index=7, worker_budget_bytes=1)]}})
    assert result.returncode == 0, result.stderr
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if line.startswith("docker run -d") and "cuteafd expertd-native" in line]
    assert len(workers) == 3, result.stderr
    by_rank = {int(worker[worker.index("--rank") + 1]): worker for worker in workers}
    assert set(by_rank) == {0, 1, 2}
    for rank, worker in by_rank.items():
        assert worker[worker.index("--device-budget-bytes") + 1] == str(budgets[rank])
        if rank < 2:
            assert worker[worker.index("--world") + 1] == "2"
            assert "--encoder-only" not in worker and "--listen" in worker
        else:
            assert "--encoder-only" in worker and "--encoder-listen" in worker
            assert not {"--world", "--listen", "--spark-tp", "--spark-ep"} & set(worker)
    coordinator = next(shlex.split(line) for line in result.stderr.splitlines()
                       if "docker run -d" in line and "--max-output-tokens" in line)
    assert coordinator[coordinator.index("--peers") + 1] == "10.0.0.1:19441,10.0.0.2:19441"


def test_serialized_stub_log_keeps_concurrent_long_and_multiline_records_intact(tmp_path):
    """Concurrent multi-write printf records (>4 KiB lines + multiline declare -f) never interleave."""
    stub_log = serialized_stub_log(tmp_path / "stub-stderr.lock")
    for name in ("ssh", "docker"):
        stub = tmp_path / name
        stub.write_text("#!/usr/bin/env bash\n" + stub_log)
        stub.chmod(0o755)
    ssh_payload = "\n".join(f'    line_{i:03d}="declare -f body {i}";' for i in range(120))
    docker_args = [
        "run", "-d", "--name", "cuteafd-spark-expert-h0-19441",
        *[f"-v=/very/long/path/directory/num_{i}:/opt/dst_{i}:ro" for i in range(100)],
        "cuteafd", "expertd-native", "--rank", "0", "--world", "2",
    ]
    assert len(" ".join(docker_args)) > 4096
    stderr_path = tmp_path / "launch.stderr"
    for _ in range(10):
        with stderr_path.open("wb") as err:
            procs = [
                *[subprocess.Popen([str(tmp_path / "ssh"), f"h{rank}", ssh_payload], stderr=err) for rank in range(3)],
                *[subprocess.Popen([str(tmp_path / "docker"), *docker_args], stderr=err) for _ in range(3)],
            ]
            for proc in procs:
                assert proc.wait(timeout=30) == 0
        lines = stderr_path.read_text().splitlines()
        dockers = [line for line in lines if line.startswith("docker run -d") and "cuteafd expertd-native" in line]
        assert len(dockers) == 3, f"interleaved docker lines: {len(dockers)} != 3"
        assert all(line.endswith("--world 2 ") for line in dockers)


@pytest.mark.parametrize("vision_ranks", [(0,), (2,), (0, 2), (2, 0)])
def test_glmf_expertless_vision_handoff_preserves_physical_ranks(tmp_path, vision_ranks):
    placement = {"kind": {"kind": "spark", "rank": vision_ranks[0]},
                 "replicas": list(vision_ranks[1:])}
    roles = [dict(rank=rank, experts=False, layers=[], encoder=placement,
                  audio_encoder=None, drafter=None) for rank in sorted(vision_ranks)]
    result = _family_launch_result(tmp_path, GLMF_VISION, "test/model",
        "RTX_GPUS=1\nSPARK_COUNT=3\nSPECULATOR=off\nVISION=auto\nAUDIO=off\n",
        extra_args=("--wip", "tower-ranks"), execute_workers=True,
        encoder_plan={"placement_supported": True, "fits": True, "spark_expert_world": 0,
                      "spark_roles": roles, "encoder": placement, "encoder_plan_hash": "ab" * 32})
    assert result.returncode == 0, result.stderr
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "cuteafd serve-glmf --snapshot" in line)
    assert serve[serve.index("--vision-peer-ranks") + 1] == ",".join(map(str, vision_ranks))
    assert serve[serve.index("--vision-peers") + 1] == ",".join(
        f"10.0.0.{rank + 1}:19442" for rank in vision_ranks)
    assert serve[serve.index("--vision") + 1] == f"spark:{vision_ranks[0]}"
    assert "--local-experts" in serve
    assert "--peers" not in serve
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if line.startswith("docker run -d") and "cuteafd expertd-native" in line]
    assert {int(worker[worker.index("--rank") + 1]) for worker in workers} == set(vision_ranks)
    assert all("--encoder-only" in worker and "--world" not in worker for worker in workers)


@pytest.mark.parametrize("case,spark_count,expert_world,vision_rank,explicit_replay,expect_shared", [
    ("zero_inventory", 0, 0, None, None, False),
    ("nonzero_inventory_expert_world_zero", 3, 0, None, None, False),
    ("sparse_tower_only_vision_rank2", 3, 0, 2, None, False),
    ("admitted_spark_experts", 2, 2, None, None, True),
    ("explicit_own_override", 2, 2, None, "own", False),
    ("explicit_shared_override", 2, 2, None, "shared", True),
])
def test_glmf_auto_replay_records_follow_admitted_expert_world(
    tmp_path, case, spark_count, expert_world, vision_rank, explicit_replay, expect_shared,
):
    placement = (
        {"kind": {"kind": "spark", "rank": vision_rank}, "replicas": []}
        if vision_rank is not None
        else {"kind": {"kind": "off"}, "replicas": []}
    )
    roles = []
    if expert_world > 0:
        roles = [
            dict(rank=i, experts=True, layers=[1], encoder=None, audio_encoder=None, drafter=None)
            for i in range(expert_world)
        ]
    elif vision_rank is not None:
        roles = [
            dict(rank=vision_rank, experts=False, layers=[], encoder=placement, audio_encoder=None, drafter=None)
        ]
    keys = f"RTX_GPUS=1\nSPARK_COUNT={spark_count}\nSPECULATOR=off\n"
    keys += "VISION=auto\nAUDIO=off\n" if vision_rank is not None else "VISION=off\nAUDIO=off\n"
    if spark_count == 0:
        keys += "EXPERT_BACKEND=local\n"
    if explicit_replay is not None:
        keys += f"GLM5_FLASH_REPLAY_RECORDS={explicit_replay}\n"
    result = _family_launch_result(
        tmp_path,
        GLMF_VISION,
        "zai-org/GLM-5.3-Flash",
        keys,
        extra_args=("--wip", f"glmf-replay-{case}"),
        execute_workers=vision_rank is not None,
        encoder_plan={
            "placement_supported": True,
            "fits": True,
            "spark_expert_world": expert_world,
            "spark_roles": roles,
            "encoder": placement if vision_rank is not None else None,
            "encoder_plan_hash": "ab" * 32,
        },
    )
    assert result.returncode == 0, result.stderr
    planner = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if "cuteafd serve-glmf --snapshot" in line)
    assert "--replay-records" not in planner
    assert f"GLM5_FLASH_REPLAY_RECORDS={'auto' if explicit_replay is None else 'config'} -> {'shared' if expect_shared else 'own'}" in result.stderr
    assert ("--replay-records" in serve and serve[serve.index("--replay-records") + 1] == "shared") == expect_shared
    assert ("--local-experts" in serve) == (expert_world == 0)
    if vision_rank is not None:
        assert serve[serve.index("--vision") + 1] == f"spark:{vision_rank}"
        assert serve[serve.index("--vision-peer-ranks") + 1] == str(vision_rank)
        assert "--peers" not in serve



@pytest.mark.parametrize("attention", ["auto", "layers"])
def test_dense_qwen_two_rtx_uses_native_layer_owners(tmp_path, attention):
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        f"SPARK_COUNT=0\nSPECULATOR=off\nRTX_GPUS=2\nCOORDINATOR_GPUS=0,1\nATTENTION_PLACEMENT={attention}\n",
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line)
    assert "--device 0 --split-device 1" in launch
    assert "--decode-graphs true" in launch and "CUTEAFD_QWEN35_GRAPHS" not in launch
    assert "cuteafd expertd-native" not in result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line)
    assert "--rtx 2" in plan and "--attention-placement layers" in plan


@pytest.mark.parametrize("attention", ["heads", "context"])
def test_dense_qwen_sharded_modes_name_unbuilt_native_exports(tmp_path, attention):
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        f"SPARK_COUNT=0\nSPECULATOR=off\nRTX_GPUS=2\nCOORDINATOR_GPUS=0,1\nATTENTION_PLACEMENT={attention}\n",
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode != 0
    assert "unbuilt" in result.stderr and "exports" in result.stderr and "2133" in result.stderr
    assert "serve-qwen35 --snapshot" not in result.stderr


@pytest.mark.parametrize("family", ["deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "mimo_v2",
                                    "qwen4", "qwen3_5", "kimi_k3", "step5", "muse_spark", "minimax_m3"])
def test_nondefault_config_handoff_matches_composed_serving_values(tmp_path, family):
    from test_serve_launch_new_families import KIMI, STEP5, MUSE
    configs = {"deepseek_v41": {"model_type": "deepseek_v41"}, "deepseek_v4": {"model_type": "deepseek_v4"},
        "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "glm5_flash": SPLIT_CONFIGS["glm5_flash"], "mimo_v2": SPLIT_CONFIGS["mimo_flash"],
        "qwen4": SPLIT_CONFIGS["qwen4"], "qwen3_5": DENSE_CONFIG, "kimi_k3": KIMI, "step5": STEP5,
        "muse_spark": MUSE, "minimax_m3": {"model_type": "minimax_m3_vl", "text_config": {
            "num_hidden_layers": 60, "moe_layer_freq": [0] * 3 + [1] * 57}}}
    local = family == "qwen3_5"
    keys = ("SPECULATOR=off\nVISION=off\nAUDIO=off\nRTX_GPUS=1\nPOOL_TOKENS=65536\n"
            "MAX_CONTEXT_TOKENS=65536\nCONCURRENCY=4\nHOST_CACHE_BYTES=2GiB\n")
    count = 0 if local else 4 if family == "deepseek_v41" else 6
    keys += f"SPARK_COUNT={count}\n"
    if local:
        keys += "EXPERT_BACKEND=local\n"
    else:
        prefill = "PREFILL_BATCH_TOKENS" if family == "deepseek_v41" else "PREFILL_ROWS"
        keys += f"{prefill}=1024\nRTX_EXPERT_LAYERS=0\n"
    kv_key = {"kimi_k3": "MLA_KV_CACHE"}.get(family, "GQA_KV_CACHE")
    has_kv = family in ("mimo_v2", "qwen4", "qwen3_5", "kimi_k3", "step5", "muse_spark")
    if has_kv:
        keys += f"{kv_key}=bf16\n"
    if family == "step5":
        # Step-5 sliding-window layers store the GQA format today: both keys name it.
        keys += "SWA_KV_CACHE=bf16\n"
    result = _family_launch_result(tmp_path, configs[family], "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/nondefaults",
        keys, physical_gpus=(0,), root_launcher=True, extra_args=("--wip", "nondefaults"),
        encoder_plan={"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32, "spark_ranks": count},
        extra_env={"STUB_SPARK_ROLES": f"tp{count}"})
    assert result.returncode == 0, result.stderr
    plan = next(shlex.split(line) for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if line.startswith("docker run -d") and " serve-" in line)
    def value(argv, flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    for flag in ("--pool-tokens", "--max-context-tokens", "--host-cache-bytes"):
        assert value(plan, flag) == value(serve, flag), (family, flag, plan, serve)
    assert value(plan, "--concurrency") == value(serve, "--concurrency" if family == "deepseek_v41" else "--max-sequences") == "4"
    if has_kv:
        flag = "--" + kv_key.lower().replace("_", "-")
        assert value(plan, flag) == value(serve, flag) == "bf16", (family, plan, serve)
    if family != "deepseek_v41":
        # The planner's config side channel cannot re-ingest unrelated serving choices.
        mount = next(item for item in plan if item.endswith(":/run/cuteafd-plan.config:ro"))
        text = Path(mount.rsplit(":", 2)[0]).read_text()
        for key in ("MLA_KV_CACHE", "GQA_KV_CACHE", "SWA_KV_CACHE", "PREFILL_ROWS", "RTX_EXPERT_LAYERS", "MAX_CONTEXT_TOKENS", "EXLR8_MANIFEST", "EXLR8_PREFILL_ACTIVATIONS"):
            assert not any(line.startswith(key + "=") for line in text.splitlines()), (family, key, text)


def test_glmf_default_query_does_not_apply_unresolved_split_config(tmp_path):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf-query",
        "RTX_GPUS=2\nCOORDINATOR_SPLIT=off\nGLM5_FLASH_REPLAY_RECORDS=shared\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    query = next(shlex.split(line) for line in result.stderr.splitlines() if "--resolve-settings-only" in line)
    assert "--config" not in query, query
    assert "--checkpoint-model-id" in query, query
    plan = next(shlex.split(line) for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    assert plan[plan.index("--rtx") + 1] == "1", plan
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if line.startswith("docker run -d") and "serve-glmf" in line)
    assert "--split-device" not in serve
    assert serve[serve.index("--replay-records") + 1] == "shared"


def test_spark_probe_is_bounded_by_selected_count_and_restart_stops_first(tmp_path):
    result = _family_launch_result(tmp_path, {"model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "first_k_dense_replace": 3}, "test/measured",
        "SPARK_COUNT=2\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n", restart=True)
    assert result.returncode == 0, result.stderr
    probes = [line for line in result.stderr.splitlines() if "python3 -I -" in line]
    assert len(probes) == 2 and all('h2 ' not in line for line in probes)
    for rank in range(2):
        stop = result.stderr.index(f"cuteafd-spark-expert-h{rank}-")
        probe_at = next(result.stderr.index(line) for line in probes if f"h{rank} " in line)
        assert stop < probe_at
@pytest.mark.parametrize("prewarm,donor,lag", [("on", "off", "0"), ("off", "on", "0"), ("off", "on", "16")])
def test_graph_cache_experiment_flags_are_cli_only(tmp_path, prewarm, donor, lag):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    result = _family_launch_result(tmp_path, config, "test/glm",
        f"GRAPH_PREWARM={prewarm}\nGRAPH_DONOR_ALWAYS={donor}\nGRAPH_DONOR_COLD_LAG={lag}\n")
    assert result.returncode == 0, result.stderr
    serve = shlex.split(next(line for line in result.stderr.splitlines()
        if "serve-glm" in line and "--snapshot" in line))
    assert ("--graph-no-prewarm" in serve) == (prewarm == "off")
    assert ("--graph-donor-always" in serve) == (donor == "on")
    assert "CUTEAFD_GRAPH_PREWARM" not in result.stderr
    assert "CUTEAFD_GRAPH_DONOR_ALWAYS" not in result.stderr
    assert ("--graph-donor-cold-lag" in serve) == (lag != "0")
    if lag != "0":
        assert serve[serve.index("--graph-donor-cold-lag") + 1] == lag
    assert "CUTEAFD_GRAPH_DONOR_COLD_LAG" not in result.stderr


@pytest.mark.parametrize("family", ["glmf", "inkling2"])
@pytest.mark.parametrize("overrides,donate,lag", [
    ("", False, None),
    ("GRAPH_DONOR_ALWAYS=off\n", False, None),
    ("GRAPH_DONOR_ALWAYS=on\nGRAPH_DONOR_COLD_LAG=16\n", True, "16"),
])
def test_graph_donors_are_opt_in_on_exact_row_families(tmp_path, family, overrides, donate, lag):
    if family == "inkling2":
        config = {"model_type": "inkling2", "text_config": {"num_hidden_layers": 48}}
        keys = "SPARK_COUNT=4\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    else:
        config = SPLIT_CONFIGS["glm5_flash"]
        keys = "RTX_GPUS=2\n"
    result = _family_launch_result(tmp_path, config, f"test/{family}", keys + overrides)
    assert result.returncode == 0, result.stderr
    serve = shlex.split(next(line for line in result.stderr.splitlines()
        if f"serve-{family}" in line and "--snapshot" in line))
    assert ("--graph-donor-always" in serve) == donate
    assert ("--graph-donor-cold-lag" in serve) == (lag is not None)
    if lag is not None:
        assert serve[serve.index("--graph-donor-cold-lag") + 1] == lag


@pytest.mark.parametrize("lag,donor,error", [
    ("16", "off", "requires GRAPH_DONOR_ALWAYS=on"),
    ("-1", "on", "must be a non-negative integer"),
    ("1.5", "on", "must be a non-negative integer"),
    ("cold", "on", "must be a non-negative integer"),
])
def test_graph_donor_cold_lag_refuses_invalid_launch(tmp_path, lag, donor, error):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    result = _family_launch_result(tmp_path, config, "test/glm",
        f"GRAPH_DONOR_ALWAYS={donor}\nGRAPH_DONOR_COLD_LAG={lag}\n")
    assert result.returncode == 2, result.stderr
    assert error in result.stderr
    assert "serve-glm --snapshot" not in result.stderr


def test_glmf_refuses_removed_graph_mode_key(tmp_path):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", "RTX_GPUS=2\nGRAPH_EXACT_ROWS=on\n")
    assert result.returncode == 2, result.stderr
    assert "serve-glmf" not in result.stderr


@pytest.mark.parametrize("config,model,extra,command", [
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "test/glm", "", "serve-glm"),
    ({"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
      "layer_types": ["linear_attention", "deepseek_sparse_attention"]}, "test/glmf", "RTX_GPUS=2\n", "serve-glmf"),
])
def test_graph_prewarm_off_is_accepted_on_every_family_and_layout(tmp_path, config, model, extra, command):
    result = _family_launch_result(tmp_path, config, model, f"{extra}GRAPH_PREWARM=off\n")
    assert result.returncode == 0, result.stderr
    serve = shlex.split(next(line for line in result.stderr.splitlines()
        if command in line and "--snapshot" in line))
    assert "--graph-no-prewarm" in serve


def test_graph_prewarm_rejects_other_values(tmp_path):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    result = _family_launch_result(tmp_path, config, "test/glm", "GRAPH_PREWARM=lazy\n")
    assert result.returncode == 2, result.stderr
    assert "GRAPH_PREWARM must be on or off" in result.stderr


@pytest.mark.parametrize("precision,flag", [("on", "true"), ("off", "false")])
@pytest.mark.parametrize("kv", ["bf16", "fp8"])
def test_kimi_draft_weights_and_kv_are_independent(tmp_path, precision, flag, kv):
    config = {"model_type":"kimi_k31","text_config":{"model_type":"kimi_linear", "num_hidden_layers":93,
        "first_k_dense_replace":1,"moe_layer_freq":1}}
    result = _family_launch_result(tmp_path, config, "test/kimi",
        f"SPECULATOR=dspark\nSPECULATOR_MODEL_ID=test/draft\nSPECULATOR_FP8={precision}\nDRAFT_KV_CACHE={kv}\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-kimi" in line)
    assert f"--draft-fp8 {flag}" in serve and f"--draft-kv-cache {kv}" in serve
    assert shlex.split(serve).count("--draft-fp8") == 1, serve
    plans = [line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--resolve-settings-only" not in line]
    assert plans
    assert all("SPECULATOR_FP8" in line or "--config" in line for line in plans)


def test_kimi_shared_speculation_trace_reaches_coordinator(tmp_path):
    config = {"model_type":"kimi_k31","text_config":{"model_type":"kimi_linear", "num_hidden_layers":93,
        "first_k_dense_replace":1,"moe_layer_freq":1}}
    trace = tmp_path / "speculation.jsonl"
    result = _family_launch_result(tmp_path, config, "test/kimi",
        f"SPECULATOR=off\nSPECULATION_TRACE={trace}\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-kimi" in line)
    assert f"CUTEAFD_SPECULATION_TRACE={trace}" in serve


@pytest.mark.parametrize("layout,enabled", [("RTX_GPUS=2\n", True), ("RTX_GPUS=1\n", True),
    ("RTX_GPUS=2\nCORE_VIEW=k6-compact\n", True), ("RTX_GPUS=2\nSPECULATOR=off\n", False),
    ("RTX_GPUS=2\nDRAFT_KV_CACHE=fp8\n", True), ("RTX_GPUS=2\nMLA_KV_CACHE=bf16\n", False),
    ("RTX_GPUS=2\nCOORDINATOR_SPLIT=off\n", True)])
def test_k31_qualified_default_tracks_physical_tp_and_kv(tmp_path, layout, enabled):
    config = {"model_type": "kimi_k31", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
        "first_k_dense_replace": 1, "moe_layer_freq": 1}}
    result = _family_launch_result(tmp_path, config, "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC",
        layout + "VISION=off\nAUDIO=off\n", physical_gpus=(0, 1))
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-kimi" in line)
    assert ("--draft " in launch) == enabled, launch
    if enabled:
        assert "--draft-kv-cache fp8" in launch
        assert "--draft-fp8 true" in launch


@pytest.mark.parametrize("window", ["0", "2048"])
def test_kimi_shared_context_window_reaches_serving_and_planning(tmp_path, window):
    config = {"model_type":"kimi_k31","text_config":{"model_type":"kimi_linear", "num_hidden_layers":93,
        "first_k_dense_replace":1,"moe_layer_freq":1}}
    result = _family_launch_result(tmp_path, config, "test/kimi",
        f"SPECULATOR=dspark\nSPECULATOR_MODEL_ID=test/draft\nDRAFT_CONTEXT_WINDOW={window}\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-kimi" in line)
    assert ("--draft-context-window" in serve) == (window != "0")
    if window != "0":
        assert f"--draft-context-window {window}" in serve
    assert "CUTEAFD_DRAFT_CONTEXT_WINDOW" not in serve


@pytest.mark.parametrize("window", ["-1", "1.5", "native"])
def test_kimi_context_window_refuses_invalid_tokens(tmp_path, window):
    config = {"model_type":"kimi_k31","text_config":{"model_type":"kimi_linear", "num_hidden_layers":93,
        "first_k_dense_replace":1,"moe_layer_freq":1}}
    result = _family_launch_result(tmp_path, config, "test/kimi",
        f"SPECULATOR=dspark\nSPECULATOR_MODEL_ID=test/draft\nDRAFT_CONTEXT_WINDOW={window}\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 2
    assert "DRAFT_CONTEXT_WINDOW must be a nonnegative integer" in result.stderr


def test_other_family_refuses_unimplemented_context_window(tmp_path):
    result = _family_launch_result(tmp_path, {"model_type":"glm_moe_dsa", "num_hidden_layers":4,
        "first_k_dense_replace":3}, "test/glm", "DRAFT_CONTEXT_WINDOW=2048\n")
    assert result.returncode == 2
    assert "DRAFT_CONTEXT_WINDOW currently requires Kimi block DSpark" in result.stderr


@pytest.mark.parametrize("extra,want_dspark,want_graphs", [
    ("", False, "true"),
    ("SPECULATOR=auto\n", False, "true"),
    ("SPECULATOR=dspark\n", True, "true"),
    ("SPECULATOR=off\nDECODE_GRAPHS=off\n", False, "false"),
])
def test_inkling2_mini_tp1_launch_dispatch(tmp_path, extra, want_dspark, want_graphs):
    config = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    result = _family_launch_result(
        tmp_path, config, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\n" + extra,
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-inkling2-mini" in line)
    assert _kv_flag(serve, "--gqa-kv-cache") == "i8"
    assert _kv_flag(serve, "--swa-kv-cache") == "i8"
    assert f"--decode-graphs {want_graphs}" in serve
    assert "CUTEAFD_INKLING2_MINI_GRAPHS" not in result.stderr
    if want_dspark:
        assert "--dspark" in serve and "--dspark=false" not in serve
        assert "--draft-kv-cache fp8" in serve
    else:
        assert "--dspark=false" in serve
        if "SPECULATOR=off" not in extra:
            assert "--draft " in serve and "4f9088ea66c21f2b99ed657d1941c306b03e84d2" in serve
        else:
            assert "--draft " not in serve


def test_inkling2_mini_refuses_non_heads_attention_placement(tmp_path):
    config = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    result = _family_launch_result(
        tmp_path, config, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nATTENTION_PLACEMENT=layers\nVISION=off\nAUDIO=off\n",
    )
    assert result.returncode == 2
    assert "inkling2_mini attention placement is TP1-only (heads)" in result.stderr


@pytest.mark.parametrize("kv", ["bf16", "i8"])
def test_inkling2_mini_external_dflash_dispatch(tmp_path, kv):
    config = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    result = _family_launch_result(tmp_path, config, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\n"
        f"SPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/draft\nDRAFT_KV_CACHE={kv}\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-inkling2-mini" in line)
    assert "--dspark=false" in serve and "--draft " in serve and f"--draft-kv-cache {kv}" in serve


@pytest.mark.parametrize("keys,expected_flag", [
    ("", None),
    ("DECODE_ROWS=auto\n", None),
    ("DECODE_ROWS=64\n", "--decode-rows 64"),
    ("DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_inkling2_mini_decode_rows_are_forwarded_from_global_key(tmp_path, keys, expected_flag):
    config = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    result = _family_launch_result(
        tmp_path, config, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\n" + keys,
        extra_args=("--wip", "inkmini-test"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-inkling2-mini" in line)
    if expected_flag is None:
        assert "--decode-rows" not in serve, serve
    else:
        assert expected_flag in serve and serve.count("--decode-rows") == 1, serve


def test_inkling2_mini_refuses_decode_rows_above_128(tmp_path):
    config = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    result = _family_launch_result(
        tmp_path, config, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\nCONCURRENCY=32\nDECODE_ROWS=256\n",
        extra_args=("--wip", "inkmini-test"),
    )
    assert result.returncode != 0
    assert "inkling2_mini_*_m256" in result.stderr


# Graphs charge the topology's working set at every prefill shape: the automatic ones
# (max 2048 x 1, min three 2752-row reserve units) and explicit pins, host tier off or on.
@pytest.mark.parametrize("topology,rtx,sparks,extra,rows,waves,graphs", [
    ("max", 2, 0, "", 2048, 1, True),
    ("max", 2, 0, "ATTENTION_PLACEMENT=context\n", 2048, 1, True),
    ("max", 2, 0, "PREFILL_ROWS=128\nHOST_CACHE_BYTES=0\nCONSOLE_TEXT=off\n", 128, 1, True),
    ("max", 2, 0, "PREFILL_ROWS=1024\n", 1024, 1, True),
    ("max", 2, 0, "PREFILL_ROWS=2048\nDECODE_GRAPHS=off\n", 2048, 1, False),
    ("min", 1, 2, "", 2752, 3, True),
    ("min", 1, 2, "DECODE_GRAPHS=off\n", 2752, 3, False),
    ("min", 1, 2, "PREFILL_ROWS=1024\nDECODE_GRAPHS=off\n", 1024, 3, False),
    ("min", 1, 2, "PREFILL_ROWS=2752\nPREFILL_WAVES=1\nDECODE_GRAPHS=off\n", 2752, 1, False),
    ("min", 1, 2, "PREFILL_ROWS=128\nPREFILL_WAVES=1\nHOST_CACHE_BYTES=0\n", 128, 1, True),
    ("min", 1, 2, "PREFILL_ROWS=128\nPREFILL_WAVES=1\n", 128, 1, True),
    ("min", 1, 2, "PREFILL_ROWS=2752\nPREFILL_WAVES=1\n", 2752, 1, True),
])
def test_ernie_public_k8_dispatch(tmp_path, topology, rtx, sparks, extra, rows, waves, graphs):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    example = ROOT / f"examples/configs/ernie55-flash-exl3-k4-mc-{topology}.config"
    key = tmp_path / "api-key"
    key.write_text("fixture-key\n")
    keys = _real_planner_keys(example.read_text()) + extra + f"API_KEY_FILE={key}\n"
    result = _family_launch_result(tmp_path, config, "test/ernie", keys, root_launcher=True)
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    for flag, value in [("--core-view", "k8-compact"), ("--mla-kv-cache", "i8"),
                        ("--draft-kv-cache", "fp8"),
                        ("--host-cache-bytes", "0" if "HOST_CACHE_BYTES=0" in extra else "auto")]:
        assert _kv_flag(serve, flag) == _kv_flag(plan, flag) == value
    mode = "context" if "ATTENTION_PLACEMENT=context" in extra else "auto"
    assert _kv_flag(plan, "--attention-placement") == mode
    assert f"CUTEAFD_ATTENTION_PLACEMENT={mode}" in serve
    assert "cuteafd --graph-no-prewarm serve-ernie55f --snapshot" in serve
    flags = ("true", "on") if graphs else ("false", "off")
    assert f"--decode-graphs {flags[0]}" in serve and f"--decode-graphs {flags[1]}" in plan
    assert "--dspark=true" in serve and "--speculator dspark" in plan
    assert "--rtx-expert-layers auto" in serve
    capacity = int(_kv_flag(plan, "--gpu-memory-cap")) if "--gpu-memory-cap" in plan else 96 << 30
    assert float(_kv_flag(serve, "--coordinator-weight-budget-gib")) * 2**30 == capacity
    assert "--gateway" not in serve and "--listen 0.0.0.0:8000" in serve
    assert "--api-key-file /run/cuteafd-api-key" in serve
    # The serve command takes the planner's admitted unit and waves.
    assert f"--prefill-rows {rows}" in serve and f"--prefill-waves {waves}" in serve
    assert ("--prefill-waves 1" in plan) == ("PREFILL_WAVES=1" in extra)
    assert f"--rtx {rtx}" in plan and f"--spark-ranks {sparks}" in plan
    assert ("--split-device 1" in serve) == (rtx == 2)
    assert ("cuteafd expertd-native" in result.stderr) == (sparks > 0)
    assert f"CUTEAFD_CONSOLE_TEXT={'false' if 'CONSOLE_TEXT=off' in extra else 'true'}" in serve


@pytest.mark.parametrize("topology,rtx,sparks,layers", [("min", 1, 2, 19), ("max", 2, 0, 42)])
@pytest.mark.parametrize("extra,graphs", [
    # The shipping default: graphs with retained host under the layout's working set.
    ("", "true"),
    ("DECODE_GRAPHS=off\n", "false"),
    # An explicit reserve with a fixed pool and layers.
    ("GPU_GRAPH_RESERVE=1480589312\nPOOL_TOKENS=2097152\nRTX_EXPERT_LAYERS={layers}\n", "true"),
])
def test_ernie_public_retained_host_dispatch(tmp_path, topology, rtx, sparks, layers, extra, graphs):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    example = ROOT / f"examples/configs/ernie55-flash-exl3-k4-mc-{topology}.config"
    keys = _real_planner_keys(example.read_text(), drop=("HOST_CACHE_BYTES", "POOL_TOKENS")) + extra.format(layers=layers) + "ADDR=127.0.0.1:8000\n"
    result = _family_launch_result(tmp_path, config, "test/ernie", keys, root_launcher=True)
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    # HOST_CACHE_BYTES defaults to auto for serving and the plan alike.
    assert _kv_flag(serve, "--host-cache-bytes") == _kv_flag(plan, "--host-cache-bytes") == "auto"
    assert f"--decode-graphs {graphs}" in serve
    if "GPU_GRAPH_RESERVE" not in extra:
        assert "--rtx-expert-layers auto" in serve and "--pool-tokens" not in serve
        assert "CUTEAFD_GPU_GRAPH_RESERVE" not in result.stderr
    else:
        assert f"--rtx-expert-layers {layers}" in serve and "--pool-tokens 2097152" in serve
        assert "CUTEAFD_GPU_GRAPH_RESERVE=1480589312" in result.stderr


@pytest.mark.parametrize("extra,message", [
    ("ATTENTION_PLACEMENT=heads\n", "ERNIE attention placement"),
    ("ATTENTION_PLACEMENT=context\n", "ERNIE attention placement context requires two RTX GPUs"),
    ("SPECULATOR_MODEL_ID=test/draft\n", "only its bundled dSpark"),
    ("SPARK_COUNT=9\n", "ERNIE supports 0–8 Spark ranks"),
    ("PREFILL_WAVES=5\nDECODE_GRAPHS=off\n", "PREFILL_WAVES must be 1 to 4"),
])
def test_ernie_public_launch_refuses_unqualified_settings(tmp_path, extra, message):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        "ADDR=127.0.0.1:8000\nCORE_VIEW=k8-compact\nRTX_GPUS=1\nSPARK_COUNT=2\n" + extra)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert "serve-ernie55f --snapshot" not in result.stderr


@pytest.mark.parametrize("extra", [
    "CORE_VIEW=original\n",
    "CORE_VIEW=k6-compact\n",
    "CORE_VIEW=fp8-compact\n",
    "CORE_VIEW=k8-compact\nMLA_KV_CACHE=bf16\n",
    "CORE_VIEW=k8-compact\nMLA_KV_CACHE=i8\n",
    "CORE_VIEW=k8-compact\nSPECULATOR=off\n",
    "CORE_VIEW=k8-compact\nDECODE_ROWS=32\n",
])
def test_ernie_public_launch_admits_envelope_fallback_without_explicit_reserve(tmp_path, extra):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        "ADDR=127.0.0.1:8000\nRTX_GPUS=1\nSPARK_COUNT=2\n" + extra)
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    assert "--decode-graphs true" in serve


@pytest.mark.parametrize("setting,record", [
    ("", "i8"), ("fp8", "fp8"), ("bf16", "bf16"), ("i8:bf16", "i8"),
    ("i4", "i4"), ("i8:i8", "i8:i8"), ("i4:i8", "i4:i8"),
])
def test_ernie_mla_default_and_explicit_records_reach_plan_and_serve(tmp_path, setting, record):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    extra = f"MLA_KV_CACHE={setting}\n" if setting else ""
    result = _family_launch_result(tmp_path, config, "test/ernie",
        "ADDR=127.0.0.1:8000\nCORE_VIEW=k8-compact\nRTX_GPUS=1\nSPARK_COUNT=2\n" + extra)
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(serve, "--mla-kv-cache") == _kv_flag(plan, "--mla-kv-cache") == record
    assert _kv_flag(serve, "--draft-kv-cache") == _kv_flag(plan, "--draft-kv-cache") == "fp8"


@pytest.mark.parametrize("sparks", [1, 3, 4, 6, 8])
def test_ernie_extra_tp1_spark_worlds(tmp_path, sparks):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        f"ADDR=127.0.0.1:8000\nCORE_VIEW=k8-compact\nRTX_GPUS=1\nSPARK_COUNT={sparks}\n")
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    assert f"--spark-ranks {sparks}" in plan and "--rtx 1" in plan
    assert _kv_flag(serve, "--peers").count(",") == sparks - 1
    assert _kv_flag(serve, "--decode-graphs") == "false" and _kv_flag(plan, "--decode-graphs") == "off"



@pytest.mark.parametrize("sparks", [1, 4, 8])
def test_ernie_tp2_with_spark_worlds(tmp_path, sparks):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        f"ADDR=127.0.0.1:8000\nCORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT={sparks}\nRTX_EXPERT_LAYERS=19\n")
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    assert f"--spark-ranks {sparks}" in plan and "--rtx 2" in plan
    assert "--split-device 1" in serve
    assert _kv_flag(serve, "--peers").count(",") == sparks - 1
    assert _kv_flag(serve, "--decode-graphs") == "false" and _kv_flag(plan, "--decode-graphs") == "off"


@pytest.mark.parametrize("placement,flag", [("on", "true"), ("off", "false")])
def test_ernie_whole_draft_placement_forwarded_to_both_paths(tmp_path, placement, flag):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        "ADDR=127.0.0.1:8000\nCORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT=4\nDECODE_GRAPHS=off\n"
        f"TP2_DFLASH={placement}\n")
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    assert "--dspark=true" in serve
    assert _kv_flag(plan, "--tp2-dflash") == _kv_flag(serve, "--tp2-dflash") == flag


@pytest.mark.parametrize("sparks,extra,expected", [
    (0, "TP2_DFLASH=off\n", "false"),
    (0, "TP2_DFLASH=on\n", "true"),
])
def test_ernie_whole_lead_graph_default(tmp_path, sparks, extra, expected):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        f"ADDR=127.0.0.1:8000\nCORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT={sparks}\n" + extra)
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(serve, "--decode-graphs") == expected
    assert _kv_flag(plan, "--decode-graphs") == ("on" if expected == "true" else "off")


@pytest.mark.parametrize("addr", ["", "ADDR=0.0.0.0:8000\n", "ADDR=[::]:8000\n"])
def test_ernie_non_loopback_without_key_refuses_before_plan(tmp_path, addr):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        "CORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT=0\n" + addr)
    assert result.returncode == 2 and "ERNIE non-loopback ADDR requires API_KEY_FILE" in result.stderr, result.stderr
    assert "cuteafd plan" not in result.stderr and "serve-ernie55f --snapshot" not in result.stderr


@pytest.mark.parametrize("addr", ["127.0.0.1:8000", "[::1]:8000"])
def test_ernie_explicit_loopback_without_key(tmp_path, addr):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        f"CORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT=0\nADDR={addr}\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    assert "--api-key-file" not in serve
    assert addr in serve


LFM3_FIXTURE_CONFIG = {
    "architectures": ["Lfm3ForCausalLM"],
    "model_type": "lfm3",
    "hidden_size": 2048,
    "intermediate_size": 7680,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "conv_L_cache": 7,
    "conv_bias": False,
    "sliding_window": 256,
    "max_position_embeddings": 131072,
    "vocab_size": 128000,
    "norm_eps": 1e-5,
    "tie_word_embeddings": True,
    "use_sandwich_norm": True,
    "layer_types": (["conv", "conv", "sliding_attention", "conv", "conv", "full_attention"] * 4),
    "rope_parameters": {
        "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_type": "default", "rope_theta": 100000.0, "partial_rotary_factor": 1.0},
    },
    "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
}


@pytest.mark.parametrize("topology,rtx", [("min", 1), ("max", 2)])
def test_lfm3_draft_configs_dispatch_through_run_family(tmp_path, topology, rtx):
    example = ROOT / f"examples/configs/lfm3-1.7b-nvfp4-{topology}.config"
    keys = "\n".join(
        line for line in example.read_text().splitlines()
        if line and not line.startswith("#") and not line.startswith(("MODEL_ID=", "MODEL_REVISION=", "COORDINATOR_DOCKER_INFERENCE="))
    ) + "\n"
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4", keys,
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(serve, "--gqa-kv-cache") == _kv_flag(plan, "--gqa-kv-cache") == "fp8"
    assert _kv_flag(serve, "--swa-kv-cache") == _kv_flag(plan, "--swa-kv-cache") == "fp8"
    assert _kv_flag(serve, "--host-cache-bytes") == _kv_flag(plan, "--host-cache-bytes") == "auto"
    assert "--embedding-placement gpu" in serve
    assert "--vision off" in serve and "--audio off" in serve
    assert "--decode-graphs true" in serve and "--decode-graphs on" in plan
    assert "--prefill-rows 4096" in serve and "--prefill-waves 1" in serve
    assert f"--rtx {rtx}" in plan and "--spark-ranks 0" in plan
    assert ("--split-device 1" in serve) == (rtx == 2)
    assert "cuteafd expertd-native" not in result.stderr


@pytest.mark.parametrize("extra,serve_checks,plan_checks,env_checks", [
    (
        "GQA_KV_CACHE=i8:i4\nSWA_KV_CACHE=bf16\n",
        ["--gqa-kv-cache i8:i4", "--swa-kv-cache bf16"],
        ["--gqa-kv-cache i8:i4", "--swa-kv-cache bf16"],
        [],
    ),
    (
        "DECODE_ROWS=32\nGRAPH_PREWARM=off\nPREFILL_PACKING=unrestricted\nPREFILL_ROWS=2048\nPREFIX_CACHE_MARK_MIB=256\n",
        ["--decode-rows 32", "--graph-no-prewarm", "--prefill-packing unrestricted", "--prefill-rows 2048", "--prefix-cache-mark-mib 256"],
        ["--decode-rows 32", "--prefill-rows 2048", "--prefix-cache-mark-mib 256"],
        [],
    ),
    (
        "GPU_GRAPH_RESERVE=512MiB\nGPU_GRAPH_RESERVE_EXTRA=64MiB\nDECODE_GRAPHS=off\nHOST_CACHE_BYTES=0\n",
        ["--decode-graphs false"],
        ["--decode-graphs off", "--host-cache-bytes 0"],
        ["CUTEAFD_GPU_GRAPH_RESERVE=512MiB", "CUTEAFD_GPU_GRAPH_RESERVE_EXTRA=64MiB"],
    ),
    # Exact packing runs each prompt alone; the descriptor's one-wave limit
    # refuses a wave pin in the typed shared prefill shape, not the launcher.
    (
        "PREFILL_PACKING=exact\nPREFILL_WAVES=2\nATTENTION_PRECISION=bf16\n",
        ["--prefill-packing exact", "--prefill-waves 2", "--attention-precision bf16"],
        ["--prefill-waves 2"],
        [],
    ),
])
def test_lfm3_launch_overrides_forward_to_plan_and_serve(tmp_path, extra, serve_checks, plan_checks, env_checks):
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n" + extra,
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    for token in serve_checks:
        assert token in serve, (token, serve)
    for token in plan_checks:
        assert token in plan, (token, plan)
    for token in env_checks:
        assert token in result.stderr, (token, result.stderr)


@pytest.mark.parametrize("base,extra,message", [
    ("RTX_GPUS=1\n", "SPARK_COUNT=1\n", "LFM3 is RTX-only and has no Spark layout"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\n", "EXPERT_BACKEND=spark\n", "LFM3 is RTX-only and has no Spark layout"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "ATTENTION_PLACEMENT=context\n", "LFM3 supports heads attention only"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "ATTENTION_PLACEMENT=layers\n", "LFM3 supports heads attention only"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "SWA_KV_CACHE=i4\n", "is not a lfm3 windowed KV cache format"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "MLA_KV_CACHE=fp8\n", "MLA_KV_CACHE does not apply to lfm3"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "DRAFT_KV_CACHE=fp8\n", "DRAFT_KV_CACHE does not apply to lfm3"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "ATTENTION_PRECISION=fp8\n", "LFM3 has no FP8 attention tier"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "DECODE_LANES=2\n", "LFM3 supports one decode lane"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "SPECULATOR=dspark\n", "SPECULATOR=dspark does not apply to lfm3"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "VISION=spark\n", "LFM3 has no bundled media execution owner"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "AUDIO=rtx\n", "LFM3 has no bundled media execution owner"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "EMBEDDING=host\n", "lfm3 serves GPU token embeddings only"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "PREFIX_PARTIAL=on\n", "LFM3 requires exact prefix frontiers"),
])
def test_lfm3_launch_refuses_unsupported_settings(tmp_path, base, extra, message):
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        base + extra,
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert "serve-lfm3 --snapshot" not in result.stderr


ERGO_FIXTURE_CONFIG = {
    "model_type": "ergo",
    "architectures": ["ErgoForCausalLM"],
    "hidden_size": 8192,
    "num_hidden_layers": 64,
    "num_dense_blocks": 1,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 4096,
    "first_dense_intermediate_size": 32768,
    "moe_intermediate_size": 4096,
    "shared_intermediate_size": 8192,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 512,
    "max_position_embeddings": 1048576,
    "vocab_size": 262144,
    "quantization_config": {"quant_method": "mxfp4"},
}


@pytest.mark.parametrize("variant,core_view", [("mxfp4", "original"), ("exl3-k4-mc", "k8-compact")])
@pytest.mark.parametrize("topology,rtx", [("min", 1), ("max", 2)])
def test_ergo_draft_configs_dispatch_through_run_family(tmp_path, variant, core_view, topology, rtx):
    example = ROOT / f"examples/configs/ergo-{variant}-{topology}.config"
    keys = _real_planner_keys(example.read_text())
    result = _family_launch_result(tmp_path, ERGO_FIXTURE_CONFIG, "test/ergo", keys, root_launcher=True)
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ergo --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(serve, "--core-view") == _kv_flag(plan, "--core-view") == core_view
    assert _kv_flag(serve, "--gqa-kv-cache") == _kv_flag(plan, "--gqa-kv-cache") == "fp8"
    assert _kv_flag(serve, "--swa-kv-cache") == _kv_flag(plan, "--swa-kv-cache") == "fp8"
    assert _kv_flag(serve, "--host-cache-bytes") == _kv_flag(plan, "--host-cache-bytes") == "auto"
    assert "--rtx-expert-layers auto" in serve and "--prefix-partial off" in serve
    assert "--decode-graphs true" in serve and "--decode-graphs on" in plan
    assert "--graph-no-prewarm" not in serve
    assert "--embedding-placement" not in serve and "--embedding-placement" not in plan
    assert "--listen 127.0.0.1:8000" in serve
    assert "--prefill-rows 2752" in serve and "--prefill-waves 3" in serve and "--prefill-span-rows 8256" in serve
    assert f"--rtx {rtx}" in plan and "--spark-ranks 6" in plan
    assert ("--split-device 1" in serve) == (rtx == 2)
    assert "cuteafd expertd-native" in result.stderr


ERGO_GATE_CARDS = json.loads((ROOT / "scripts/bench/kits/gate/matrix-ergo.json").read_text())["entries"]


@pytest.mark.parametrize("card", ERGO_GATE_CARDS, ids=lambda card: card["name"])
def test_ergo_gate_cards_dispatch_their_layout_through_run_family(tmp_path, card):
    # Each Ergo gate card (config + card overrides) reaches serve-ergo and one
    # expertd-native worker per card Spark with the card's RTX count and core view.
    values = {}
    for line in (ROOT / card["config"]).read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value.replace("REPLACE-ME-spark-", "spark-")
    values.update(card["set"])
    keys = "".join(f"{key}={value}\n" for key, value in values.items()
                   if key not in ("MODEL_ID", "MODEL_REVISION")) + "MODEL_REVISION=\n"
    result = _family_launch_result(tmp_path, ERGO_FIXTURE_CONFIG, "test/ergo", keys, root_launcher=True)
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ergo --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    rtx = len(card["gpus"])
    assert f"--rtx {rtx}" in plan and f"--spark-ranks {len(card['sparks'])}" in plan
    assert ("--split-device 1" in serve) == (rtx == 2)
    assert f"--listen {values['ADDR']}" in serve
    assert _kv_flag(serve, "--core-view") == _kv_flag(plan, "--core-view") == values.get("CORE_VIEW", "original")
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert len(workers) == len(card["sparks"])
    assert all(f"--world {len(card['sparks'])}" in line for line in workers)


@pytest.mark.parametrize("extra,serve_checks,plan_checks,env_checks", [
    (
        "GQA_KV_CACHE=i8\nSWA_KV_CACHE=bf16\nCORE_VIEW=fp8-compact\n",
        ["--gqa-kv-cache i8", "--swa-kv-cache bf16", "--core-view fp8-compact"],
        ["--gqa-kv-cache i8", "--swa-kv-cache bf16", "--core-view fp8-compact"],
        [],
    ),
    (
        "DECODE_ROWS=32\nGRAPH_PREWARM=off\nPREFILL_PACKING=unrestricted\nPREFILL_WAVES=2\nPREFILL_ROWS=2048\n",
        ["--decode-rows 32", "--graph-no-prewarm", "--prefill-packing unrestricted", "--prefill-waves 2", "--prefill-rows 2048"],
        ["--decode-rows 32", "--prefill-waves 2", "--prefill-rows 2048"],
        [],
    ),
    (
        # Strict C1 == C4: exact packing keeps the multi-wave depth-three units.
        "PREFILL_PACKING=exact\nPREFILL_WAVES=3\n",
        ["--prefill-packing exact", "--prefill-waves 3"],
        ["--prefill-waves 3"],
        [],
    ),
    (
        "EMBEDDING=host\nGPU_GRAPH_RESERVE=512MiB\nGPU_GRAPH_RESERVE_EXTRA=64MiB\nDECODE_GRAPHS=off\n",
        ["--embedding-placement host", "--decode-graphs false"],
        ["--embedding-placement host", "--decode-graphs off"],
        ["CUTEAFD_GPU_GRAPH_RESERVE=512MiB", "CUTEAFD_GPU_GRAPH_RESERVE_EXTRA=64MiB"],
    ),
    (
        "EMBEDDING=gpu\nCORE_VIEW=k6-compact\nHOST_CACHE_BYTES=0\n",
        ["--embedding-placement gpu", "--core-view k6-compact", "--host-cache-bytes 0"],
        ["--embedding-placement gpu", "--core-view k6-compact", "--host-cache-bytes 0"],
        [],
    ),
])
def test_ergo_launch_overrides_forward_to_plan_and_serve(tmp_path, extra, serve_checks, plan_checks, env_checks):
    result = _family_launch_result(
        tmp_path, ERGO_FIXTURE_CONFIG, "test/ergo",
        "RTX_GPUS=2\nSPARK_COUNT=6\n" + extra,
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ergo --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    for token in serve_checks:
        assert token in serve, (token, serve)
    for token in plan_checks:
        assert token in plan, (token, plan)
    for token in env_checks:
        assert token in result.stderr, (token, result.stderr)


@pytest.mark.parametrize("extra,message", [
    ("ATTENTION_PLACEMENT=context\n", "Ergo attention placement"),
    ("ATTENTION_PLACEMENT=layers\n", "Ergo attention placement"),
    ("GQA_KV_CACHE=i4\n", "is not a ergo KV cache format"),
    ("GQA_KV_CACHE=i8:i4\n", "is not a ergo KV cache format"),
    ("SWA_KV_CACHE=i4\n", "is not a ergo KV cache format"),
    ("MLA_KV_CACHE=fp8\n", "MLA_KV_CACHE does not apply to ergo"),
    ("DRAFT_KV_CACHE=fp8\n", "DRAFT_KV_CACHE does not apply to ergo"),
    ("PREFILL_WAVES=4\n", "Ergo PREFILL_WAVES must be 1 to 3"),
    ("DECODE_LANES=2\n", "Ergo supports one decode lane"),
    ("SPECULATOR=dspark\n", "SPECULATOR=dspark does not apply to ergo"),
    ("VISION=spark\n", "Ergo has no media execution owner"),
    ("AUDIO=spark\n", "Ergo has no media execution owner"),
    ("PREFIX_PARTIAL=on\n", "Ergo requires exact prefix frontiers"),
    ("SPARK_COUNT=9\n", "Ergo supports 0–8 Spark ranks"),
])
def test_ergo_launch_refuses_unsupported_settings(tmp_path, extra, message):
    result = _family_launch_result(
        tmp_path, ERGO_FIXTURE_CONFIG, "test/ergo",
        "RTX_GPUS=1\nSPARK_COUNT=6\n" + extra,
    )
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert "serve-ergo --snapshot" not in result.stderr


def _qwen4_moe_config() -> dict:
    return json.loads((ROOT / "rust/crates/cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json").read_text())


@pytest.mark.parametrize("rtx,sparks,extra,expect_local,expect_split", [
    (1, 0, "EXPERT_BACKEND=local\n", True, False),
    (2, 0, "EXPERT_BACKEND=local\nATTENTION_PLACEMENT=layers\n", True, True),
    (1, 1, "EXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\n", False, False),
    (1, 2, "EXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\n", False, False),
    (1, 4, "EXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\n", False, False),
    (1, 6, "EXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\n", False, False),
    (1, 8, "EXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\n", False, False),
    (2, 6, "EXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\nATTENTION_PLACEMENT=layers\n", False, True),
])
def test_qwen4_moe_dispatch_topologies_and_zero_onboard_sparks(
    tmp_path, rtx, sparks, extra, expect_local, expect_split
):
    config = _qwen4_moe_config()
    spark_lines = "".join(
        f"SPARK_{rank}_HOST=spark-{rank}\nSPARK_{rank}_LANE_A=192.0.2.{rank + 1}\n"
        for rank in range(sparks)
    )
    keys = f"RTX_GPUS={rtx}\nSPARK_COUNT={sparks}\n" + spark_lines + extra
    result = _family_launch_result(
        tmp_path, config, "Qwen/Qwen4-35B-A3B-FP8", keys, root_launcher=True
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert f"--rtx {rtx}" in plan
    assert _kv_flag(plan, "--core-view") == "original"
    assert _kv_flag(serve, "--core-view") == "original"
    assert _kv_flag(serve, "--gqa-kv-cache") == "fp8"
    assert _kv_flag(serve, "--pool-tokens") == "0"
    assert _kv_flag(serve, "--decode-graphs") == "true"
    assert _kv_flag(serve, "--prefill-rows") == ("2752" if sparks > 0 else "4096")
    assert _kv_flag(serve, "--prefill-waves") == ("3" if sparks > 0 else "1")
    assert "--mtp" not in serve
    assert ("--local-experts" in serve) == expect_local
    assert ("--split-device 1" in serve) == expect_split
    if sparks > 0:
        assert f"--spark-ranks {sparks}" in plan
        assert _kv_flag(serve, "--rtx-expert-layers") == "0"
        assert _kv_flag(serve, "--peers").count(",") == sparks - 1
        worker_lines = [line for line in result.stderr.splitlines() if "expertd-native --snapshot" in line]
        assert len(worker_lines) == sparks
        assert all("--core-view original" in line for line in worker_lines)
    else:
        assert "expertd-native --snapshot" not in result.stderr


@pytest.mark.parametrize("core_view", ["original", "k8-compact", "k6-compact", "fp8-compact"])
def test_qwen4_moe_dispatch_routes_native_and_future_mc_core_views(tmp_path, core_view):
    config = _qwen4_moe_config()
    keys = (
        f"CORE_VIEW={core_view}\nRTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\n"
        "SPARK_0_HOST=spark-0\nSPARK_0_LANE_A=192.0.2.1\n"
        "SPARK_1_HOST=spark-1\nSPARK_1_LANE_A=192.0.2.2\n"
    )
    result = _family_launch_result(
        tmp_path, config, "Qwen/Qwen4-35B-A3B-FP8", keys, root_launcher=True
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    workers = [line for line in result.stderr.splitlines() if "expertd-native --snapshot" in line]
    assert _kv_flag(plan, "--core-view") == core_view
    assert _kv_flag(serve, "--core-view") == core_view
    assert len(workers) == 2 and all(f"--core-view {core_view}" in line for line in workers)


@pytest.mark.parametrize("kv_layout", ["fp8", "bf16", "i8", "i8:i4", "i4"])
def test_qwen4_moe_dispatch_forwards_gqa_kv_and_single_gpu_layers_placement(tmp_path, kv_layout):
    config = _qwen4_moe_config()
    keys = f"RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nATTENTION_PLACEMENT=layers\nGQA_KV_CACHE={kv_layout}\n"
    result = _family_launch_result(
        tmp_path, config, "Qwen/Qwen4-35B-A3B-FP8", keys, root_launcher=True
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(plan, "--attention-placement") == "layers"
    assert _kv_flag(plan, "--gqa-kv-cache") == kv_layout
    assert _kv_flag(serve, "--gqa-kv-cache") == kv_layout


def test_qwen4_moe_dispatch_allows_opt_in_mtp_and_refuses_unsupported_settings(tmp_path):
    config = _qwen4_moe_config()
    # Explicit MTP opt-in forwards --mtp with resolved depth.
    ok = _family_launch_result(
        tmp_path / "mtp", config, "Qwen/Qwen4-35B-A3B-FP8",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=mtp\nSPECULATOR_DEPTH=2\n",
        root_launcher=True,
    )
    assert ok.returncode == 0, ok.stderr
    serve = next(line for line in ok.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(serve, "--mtp") == "2"

    # Refusals must fail before starting any coordinator or worker.
    refusals = [
        ("ATTENTION_PLACEMENT=heads\n", "Qwen4 MoE attention placement"),
        ("ATTENTION_PLACEMENT=context\n", "Qwen4 MoE attention placement"),
        ("VISION=rtx\n", "explicit media placement requires a supported bundled vision/audio checkpoint"),
        ("AUDIO=rtx\n", "Qwen4 MoE has no bundled audio tower"),
        ("EMBEDDING=host\n", "Qwen4 MoE requires device token embedding"),
        ("EXPERT_BACKEND=spark\nSPARK_COUNT=9\n", "Qwen4 MoE supports 0–8 Spark ranks"),
        ("SPECULATOR=dspark\n", "SPECULATOR=dspark does not apply to qwen4_moe"),
        ("SPECULATOR=dflash2\n", "SPECULATOR=dflash2 does not apply to qwen4_moe"),
        ("MLA_KV_CACHE=fp8\n", "MLA_KV_CACHE"),
        ("SWA_KV_CACHE=fp8\n", "SWA_KV_CACHE"),
        ("DRAFT_KV_CACHE=fp8\n", "DRAFT_KV_CACHE"),
        ("QWEN_FP8_DECODE=on\n", "unused configuration key: QWEN_FP8_DECODE"),
    ]
    for index, (bad_keys, message) in enumerate(refusals):
        res = _family_launch_result(
            tmp_path / f"bad-{index}", config, "Qwen/Qwen4-35B-A3B-FP8",
            "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n" + bad_keys,
            root_launcher=True,
        )
        assert res.returncode == 2 and message in res.stderr, (bad_keys, res.returncode, res.stderr)
        assert "serve-qwen4 --snapshot" not in res.stderr


def test_qwen4_moe_dispatch_vision_rtx_spark_peer_ranks_zero_cache_and_cap_guard(tmp_path):
    config = _qwen4_moe_config()
    config["vision_config"] = {"model_type": "qwen4_moe_vision", "depth": 27, "out_hidden_size": 2048}

    # 1. Local RTX vision with MEDIA_CACHE_BYTES=0 forwards --vision rtx:0 and --media-cache-bytes 0.
    rtx_plan = {
        "placement_supported": True,
        "fits": True,
        "spark_ranks": 0,
        "max_image_tokens": 1024,
        "encoder_plan_hash": "ab" * 32,
        "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []},
    }
    res_rtx = _family_launch_result(
        tmp_path / "rtx", config, "Qwen/Qwen4-35B-A3B-FP8",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=rtx:0\nMEDIA_CACHE_BYTES=0\n",
        encoder_plan=rtx_plan, root_launcher=True,
    )
    assert res_rtx.returncode == 0, res_rtx.stderr
    serve_rtx = next(line for line in res_rtx.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(serve_rtx, "--vision") == "rtx:0"
    assert _kv_flag(serve_rtx, "--media-cache-bytes") == "0"
    assert "--vision-peers" not in serve_rtx

    # 2. Nonzero Spark vision rank (rank 2 of 4) forwards --vision spark:2, --vision-peer-ranks 2,
    #    exact --encoder-max-tokens 1024 on rank 2 only, and never falls back to 4096.
    spark_plan = {
        "placement_supported": True,
        "fits": True,
        "spark_ranks": 4,
        "max_image_tokens": 1024,
        "encoder_plan_hash": "cd" * 32,
        "encoder": {"kind": {"kind": "spark", "rank": 2}, "replicas": []},
    }
    spark_lines = "".join(
        f"SPARK_{r}_HOST=spark-{r}\nSPARK_{r}_LANE_A=192.0.2.{r + 1}\n" for r in range(4)
    )
    res_spark = _family_launch_result(
        tmp_path / "spark", config, "Qwen/Qwen4-35B-A3B-FP8",
        "RTX_GPUS=1\nSPARK_COUNT=4\nEXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\nVISION=spark:2\n" + spark_lines,
        encoder_plan=spark_plan, root_launcher=True,
    )
    assert res_spark.returncode == 0, res_spark.stderr
    serve_spark = next(line for line in res_spark.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    workers = [line for line in res_spark.stderr.splitlines() if "expertd-native --snapshot" in line]
    assert _kv_flag(serve_spark, "--vision") == "spark:2"
    assert _kv_flag(serve_spark, "--vision-peers") == "192.0.2.3:19442"
    assert _kv_flag(serve_spark, "--vision-peer-ranks") == "2"
    assert _kv_flag(serve_spark, "--encoder-plan-hash") == "cd" * 32
    assert len(workers) == 4
    encoder_workers = [w for w in workers if "--encoder-listen" in w]
    assert len(encoder_workers) == 1
    assert "--rank 2 " in encoder_workers[0]
    assert "--encoder-max-tokens 1024" in encoder_workers[0]

    # 3. Missing or wrong max_image_tokens in qwen4_moe encoder plan MUST fail closed (no 4096 fallback).
    for label, bad_cap in [("missing", None), ("wrong_4096", 4096)]:
        bad_plan = dict(rtx_plan)
        if bad_cap is None:
            bad_plan.pop("max_image_tokens")
        else:
            bad_plan["max_image_tokens"] = bad_cap
        res_bad = _family_launch_result(
            tmp_path / f"bad-cap-{label}", config, "Qwen/Qwen4-35B-A3B-FP8",
            "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=rtx:0\n",
            encoder_plan=bad_plan, root_launcher=True,
        )
        assert res_bad.returncode != 0 and "max_image_tokens=1024" in res_bad.stderr, (label, res_bad.returncode, res_bad.stderr)
        assert "serve-qwen4 --snapshot" not in res_bad.stderr


@pytest.mark.parametrize("example_name,expect_rtx,expect_sparks", [
    ("qwen4-35b-a3b-fp8-min.config", 1, 0),
    ("qwen4-35b-a3b-fp8-max.config", 2, 0),
    ("qwen4-35b-a3b-fp8-1rtx-6spark.config", 1, 6),
])
def test_qwen4_moe_draft_example_configs_launch_through_shared_sandbox(
    tmp_path, example_name, expect_rtx, expect_sparks
):
    config = _qwen4_moe_config()
    raw = (ROOT / "examples/configs" / example_name).read_text().replace("REPLACE-ME-spark-", "spark-")
    keys = "\n".join(
        line for line in raw.splitlines()
        if line and not line.startswith("#") and not line.startswith(("MODEL_ID=", "MODEL_REVISION="))
    ) + "\n"
    result = _family_launch_result(
        tmp_path, config, "Qwen/Qwen4-35B-A3B-FP8", keys, root_launcher=True
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    # Sweep every draft profile through the actual launcher preflight argv.
    # This tests option forwarding, not admission of unqualified topologies.
    assert _kv_flag(plan, "--decode-graphs") == "off"
    assert _kv_flag(serve, "--decode-graphs") == "false"
    assert f"--rtx {expect_rtx}" in plan
    assert ("--split-device 1" in serve) == (expect_rtx == 2)
    assert ("--local-experts" in serve) == (expect_sparks == 0)
    if expect_sparks > 0:
        assert _kv_flag(serve, "--rtx-expert-layers") == "0"
        assert _kv_flag(serve, "--peers").count(",") == expect_sparks - 1
    # Existing dense Qwen4 Flash Next (qwen4_exp) still detects as qwen4 and refuses non-original CORE_VIEW.
    flash_cfg = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text", "num_hidden_layers": 2, "mtp_num_hidden_layers": 1,
            "layer_types": ["linear_attention", "full_attention"],
        },
    }
    bad_view = _family_launch_result(
        tmp_path / "flash-next-view", flash_cfg, "nvidia/Qwen3.8-Flash-Next-NVFP4",
        "CORE_VIEW=k8-compact\nRTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n",
        root_launcher=True,
    )
    assert bad_view.returncode == 2 and "CORE_VIEW=k8-compact is unsupported for qwen4" in bad_view.stderr


@pytest.mark.parametrize("graphs,buckets,expected_flag,expect_err", [
    ("on", None, None, None),
    ("on", "off", "off", None),
    ("on", "auto", "auto", None),
    ("on", "on", "on", None),
    ("off", "off", "off", None),
    ("off", "auto", "auto", None),
    ("off", "on", None, "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("on", "bogus", None, "DECODE_GRAPH_BUCKETS must be auto, on, or off"),
])
def test_glm_flash_decode_graph_buckets_dispatch_and_fail_closed(tmp_path, graphs, buckets, expected_flag, expect_err):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    keys = f"SPARK_COUNT=1\nRTX_GPUS=1\nDECODE_GRAPHS={graphs}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(tmp_path, config, "test/glmf-buckets", keys)
    if expect_err is not None:
        assert result.returncode != 0
        assert expect_err in result.stderr, result.stderr
        assert "serve-glmf --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-glmf --snapshot" in line)
    if expected_flag is None:
        assert "--decode-graph-buckets" not in serve
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == expected_flag


@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "auto", None),
    ("on", "off", None),
    ("off", "auto", None),
    ("off", "off", None),
    ("on", "on", None),
    ("off", "on", "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("on", "bogus", "DECODE_GRAPH_BUCKETS must be auto, on, or off"),
])
def test_v41_decode_graph_buckets_qualified_forwards_explicit_values(tmp_path, graphs, buckets, expect_err):
    # V4.1 is qualified (#383): unset reaches serve-native as its auto default (buckets on
    # when every live symbol is present); explicit values are forwarded, `on` failing closed there.
    keys = (
        "MODEL_REVISION=\nSPECULATOR=off\nVISION=off\nRTX_GPUS=1\nRTX_EXPERT_LAYERS=0\n"
        f"DECODE_GRAPHS={graphs}\n"
        "SPARK_COUNT=2\nSPARK_1_HOST=h1\nSPARK_1_LANE_A=10.0.0.2\n"
    )
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(
        tmp_path, {"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash", keys
    )
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert "docker run -d" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-native" in line and "docker run -d" in line)
    if buckets is None:
        assert "--decode-graph-buckets" not in serve
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == buckets


@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "auto", None),
    ("on", "off", None),
    ("on", "on", None),
    ("off", "auto", None),
    ("off", "off", None),
    ("off", "on", "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("on", "bogus", "DECODE_GRAPH_BUCKETS must be auto, on, or off"),
])
def test_minimax_decode_graph_buckets_qualified_forwards_explicit_values(tmp_path, graphs, buckets, expect_err):
    # MiniMax is qualified (#321): unset reaches serve-minimax as its auto default (buckets on
    # when every twin is present); explicit values are forwarded, `on` failing closed there.
    config = {"model_type": "minimax_m3_vl", "text_config": {
        "num_hidden_layers": 60, "moe_layer_freq": [0] * 3 + [1] * 57}}
    keys = f"DECODE_GRAPHS={graphs}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(tmp_path, config, "test/minimax-buckets", keys)
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert " serve-minimax " not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if " serve-minimax " in line and "docker run -d" in line)
    if buckets is None:
        assert "--decode-graph-buckets" not in serve
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == buckets


@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "auto", None),
    ("on", "off", None),
    ("on", "on", None),
    ("off", "auto", None),
    ("off", "off", None),
    ("off", "on", "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("on", "bogus", "DECODE_GRAPH_BUCKETS must be auto, on, or off"),
])
def test_v4_decode_graph_buckets_qualified_forwards_explicit_values(tmp_path, graphs, buckets, expect_err):
    # DeepSeek V4 is qualified (#317): unset reaches serve-dsv4 as its auto default (buckets on
    # when every twin is present); explicit values are forwarded, `on` failing closed there.
    keys = f"RTX_GPUS=1\nDECODE_GRAPHS={graphs}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/model", keys)
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert not any("serve-dsv4" in line for line in result.stderr.splitlines())
        return
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-dsv4" in line)
    for command in (plan, serve):
        if buckets is None:
            assert "--decode-graph-buckets" not in command
        else:
            assert _kv_flag(command, "--decode-graph-buckets") == buckets


@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "auto", None),
    ("on", "off", None),
    ("off", "auto", None),
    ("off", "off", None),
    ("on", "on", "DECODE_GRAPH_BUCKETS=on is not yet qualified for mimo_v2"),
    ("off", "on", "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("on", "bogus", "DECODE_GRAPH_BUCKETS must be auto, on, or off"),
])
def test_unqualified_family_decode_graph_buckets_generalized_fail_closed(tmp_path, graphs, buckets, expect_err):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    keys = f"SPARK_COUNT=1\nRTX_GPUS=1\nDECODE_GRAPHS={graphs}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(tmp_path, config, "test/mimo-buckets", keys)
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert "serve-mimo --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--decode-graph-buckets" not in serve


@pytest.mark.parametrize("config,model_name", [
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "test/glm53-buckets"),
    ({"model_type": "mistral_large4", "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}}, "test/ml4-buckets"),
])
@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "auto", None),
    ("on", "off", None),
    ("on", "on", None),
    ("off", "auto", None),
    ("off", "off", None),
    ("off", "on", "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("on", "bogus", "DECODE_GRAPH_BUCKETS must be auto, on, or off"),
])
def test_glm5_and_ml4_decode_graph_buckets_qualified_forwards_explicit_values(tmp_path, config, model_name, graphs, buckets, expect_err):
    # GLM 5.3 and Mistral Large 4 (glm5) are qualified (#315): unset reaches serve-glm as its auto
    # default (buckets on when every *_live twin/ABI is present); explicit values are forwarded.
    keys = f"SPARK_COUNT=1\nRTX_GPUS=1\nDECODE_GRAPHS={graphs}\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(tmp_path, config, model_name, keys)
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert "serve-glm --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    plan = next(
        line for line in result.stderr.splitlines()
        if "cuteafd plan " in line and "--resolve-settings-only" not in line
    )
    serve = next(line for line in result.stderr.splitlines() if "serve-glm --snapshot" in line)
    if buckets is None:
        assert "--decode-graph-buckets" not in serve
        assert "--decode-graph-buckets" not in plan
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == buckets
        assert _kv_flag(plan, "--decode-graph-buckets") == buckets
