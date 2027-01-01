"""The per-family starting configs in examples/configs/ (current serving recipes).

Each one parses through the real launcher's dry-run or argv path (CPU only:
docker, ssh, nvidia-smi and nest are stubs that print their argv), and its
speculator and pool keys match the launcher's bare default for that family, so
a user who drops them gets the same launch and the two cannot drift apart.
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "configs"
STARTING = re.compile(r"^(?P<model>[a-z0-9.-]+)-(?P<profile>min|max)\.config$")
# Qualification configs for families without a release card yet (#273, #274), checked by test_serve_launch_new_families.py.
NEW_PUBLICATIONS = {f"{model}-{size}.config" for model in
                    ("glm53-flash-exl3-k4-mc-mul1",
                     "glm53-flash-exl3-k325-mc",
                     "glm53-exl3-k4-mc", "step5-exl3-k4-mc", "muse-spark-exl3-k4-mc") for size in ("min", "max")}
QUALIFICATION = {*(f"nemochonk-{model}-mxfp4-{size}.config" for model in ("nano", "flash") for size in ("min", "max")),
                 "nemochonk-nano-mxfp4-2rtx.config",
                 "nemochonk-nano-fitq2-2.8bpw-min.config", "nemochonk-nano-fitq2-2.8bpw-max.config",
                 "glm53-flash-fitq2-4bpw-auto-min.config", "glm53-flash-fitq2-4bpw-auto-max.config",
                 "lfm3-1.7b-nvfp4-min.config", "lfm3-1.7b-nvfp4-max.config",
                 "ernie55-flash-exl3-k4-mc-min.config", "ernie55-flash-exl3-k4-mc-max.config",
                 "ergo-mxfp4-min.config", "ergo-mxfp4-max.config",
                 "ergo-exl3-k4-mc-min.config", "ergo-exl3-k4-mc-max.config",
                 "qwen4-35b-a3b-fp8-min.config", "qwen4-35b-a3b-fp8-max.config",
                 "qwen4-35b-a3b-fp8-1rtx-1spark.config", "qwen4-35b-a3b-fp8-1rtx-6spark.config",
                 "qwen4-35b-a3b-fitq2-k3-cal-v5-min.config", "qwen4-35b-a3b-fitq2-k3-cal-v5-max.config",
                 "inkling2-mxfp8-min.config", "inkling2-mxfp8-max.config",
                 "inkling2-nvfp4-min.config", "inkling2-exl3-min.config", "inkling2-exl3-max.config",
                 "inkling2-mini-1x-rtx.config", "inkling2-mini-bms-qual.config",
                 *(f"hy4.1-flash-fitq2-4bpw-{size}.config" for size in ("min", "max", "1rtx-1spark")),
                 "hy4.1-flash-fitq2-k4-min.config",
                 *(f"ling33-fitq2-{bits}bpw-{size}.config" for bits in (2, 4) for size in ("min", "max")),
                 "glm54-fitq2-2bpw-min.config", "glm54-fitq2-2bpw-max.config",
                 "glm54-fitq2-3.25bpw-1rtx-4spark.config",
                 "glm54-fitq2-3.25bpw-max.config",
                 "glm54-fitq2-k4-max.config", "glm54-fitq2-k4-1rtx-4spark.config",
                 "hy4-exl3-k4-mc-min.config", "hy4-exl3-k4-mc-max.config",
                 "hy4-exl3-k4-mc-k8-max.config", "hy4-exl3-k4-mc-k6-max.config",
                 "hy4-exl3-k4-mc-fp8-max.config",
                 "kimi-k31-exl3-k2-mc-min.config", "kimi-k31-exl3-k2-mc-max.config",
                 "minimax-m31-flash-nvfp4-min.config", "minimax-m31-flash-nvfp4-max.config", "kimi-k3-exl3-k6-min.config", "kimi-k3-exl3-k6-max.config", "step5-fp8-max.config",
                 *(f"muse-glimmer-1.5-30b-{variant}-{size}.config"
                   for variant in ("bf16", "fitq2-k6") for size in ("min", "max"))} | NEW_PUBLICATIONS
V4_PREP = {"qwen35-9b-bf16-min.config",
           "qwen38-27b-bf16-min.config", "qwen38-27b-fp8-min.config"}
FP8_EXAMPLES = {"glm53-flash-exl3-k325-mc-fp8-max.config"}
PRIVATE = ("raptor", "ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "10.55.", "/home/", "/mnt/",
           "sparknest")

# One stub config.json per checkpoint the starting configs name: the keys the
# launcher reads from the snapshot (family, routed layers, quantization, MTP,
# dSpark, towers). Real snapshots are not needed.
GLM5 = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
GLMF = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 2}}
DSV4 = {"model_type": "deepseek_v4", "dspark_block_size": 5}
QWEN = {"model_type": "qwen4_exp", "vision_config": {"depth": 2},
        "text_config": {"num_hidden_layers": 2, "mtp_num_hidden_layers": 1,
                        "layer_types": ["linear_attention", "full_attention"]}}
MIMO = {"model_type": "mimo_v2", "num_hidden_layers": 2, "moe_layer_freq": [0, 1],
        "quantization_config": {"store_dtype": "mxfp4"}, "vision_config": {"depth": 2}}
NVFP4_GROUPS = {"config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}
CHECKPOINTS = {
    "deepseek-ai/DeepSeek-V4.1-Flash": {"model_type": "deepseek_v41"},
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": {"model_type": "deepseek_v41"},
    **{f"Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-{size}": {"model_type": "deepseek_v41", "quantization_config": {
        "quant_method": "exl3"}} for size in ("v3-2.9bpw", "2xRTX-PRO-6000")},
    "nvidia/DeepSeek-V4.1-Flash-NVFP4": {"model_type": "deepseek_v41",
                                         "quantization_config": {"moe_quant_algo": "NVFP4"}},
    "deepseek-ai/DeepSeek-V4-Flash-0731": DSV4,
    "wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1": {**DSV4, "quantization_config": {"quant_method": "exl3"}},
    "zai-org/GLM-5.3-Flash": GLMF,
    "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6": {**GLMF, "quantization_config": {
        "quant_method": "exl3", "bits": 4.0, "core_bits": 6.0, "head_bits": 6.0, "mtp_bits": 4.0}},
    "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1": {**GLMF, "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}},
    "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC": {**GLMF, "quantization_config": {"quant_method": "exl3"}},
    "wrldsuksgo2mars/GLM-5.3-Flash-FITQp-K4-MC": {**GLMF, "quantization_config": {"quant_method": "exl3", "codebook": "fitq"}},
    "XiaomiMiMo/MiMo-V2.6-Flash-MOPD": {**MIMO, "hidden_size": 4096},
    "XiaomiMiMo/MiMo-V2.6-Pro-MOPD": {**MIMO, "hidden_size": 6144},
    "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1": {**QWEN, "quantization_config": {"quant_method": "exl3"}},
    "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1": {**QWEN, "quantization_config": {"quant_method": "exl3"}},
    "nvidia/Qwen3.8-Flash-Next-NVFP4": {**QWEN, "quantization_config": {"quant_method": "modelopt", **NVFP4_GROUPS}},
    "Qwen/Qwen3.5-9B": {"model_type": "qwen3_5", "text_config": {
        "hidden_size": 4096, "num_hidden_layers": 32,
        "layer_types": ["linear_attention"] * 31 + ["full_attention"]}},
    "Qwen/Qwen3.8-27B": {"model_type": "qwen3_5", "text_config": {
        "hidden_size": 5120, "num_hidden_layers": 32,
        "layer_types": ["linear_attention"] * 31 + ["full_attention"]}},
    "Qwen/Qwen3.8-27B-FP8": {"model_type": "qwen3_5", "text_config": {
        "hidden_size": 5120, "num_hidden_layers": 32,
        "layer_types": ["linear_attention"] * 31 + ["full_attention"]}},
    "RadixArk/Qwen3.8-27B-DSpark": {"speculators_model_type": "dspark"},
    "stepfun-ai/Step-5-Preview": {"model_type": "step3p5", "num_hidden_layers": 8},
    "wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6": {"model_type": "kimi_k3", "num_hidden_layers": 8},
    "wrldsuksgo2mars/Mistral-Large-4-EXL3-K4": {"model_type": "mistral_large4", "text_config": {
        "model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}},
    # Drafters the starting configs name.
    "incoai/Inkling-2-Mini-DFlash2": {"architectures": ["DFlash2DraftModel"]},
    "incoai/GLM-5.3-DFlash2": {"architectures": ["DFlash2DraftModel"]},
    "incoai/GLM-5.3-Flash-DFlash2": {"architectures": ["DFlash2DraftModel"]},
}
FAMILY_DOCS = {"deepseek_v41": "deepseek_v41", "deepseek_v4": "deepseek_v4", "glm5": "glm5",
               "glm5_flash": "glm5_flash", "mimo_v2": "mimo_v2", "qwen4": "qwen4",
               "kimi_k3": "kimi_k3", "qwen3_5": "qwen3_5", "step5": "step5", "lfm3": "lfm3"}
# Launcher keys that select the speculator and the KV pool.
SPECULATOR_KEYS = ("SPECULATOR", "SPECULATOR_MODEL_ID", "SPECULATOR_DEPTH")
POOL_KEYS = ("POOL_TOKENS",)
# The one named exception (decided 2026-10-10): the V4.1 cards ran with
# POOL_TOKENS=auto, so the V4.1 examples pin it, while the V4.1 loader leaves the key
# empty when absent (run-family.sh's V4.1 section then resolves auto). Roadmap step S5 moves V4.1 onto
# run-family.sh, where the defaults are unified and this exception goes away.
POOL_EXCEPTIONS = {("deepseek_v41", "POOL_TOKENS"): "auto"}


def starting_configs() -> list[Path]:
    return sorted(p for p in EXAMPLES.glob("*.config") if p.name not in QUALIFICATION | V4_PREP | FP8_EXAMPLES)


def keys(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if re.match(r"^[A-Z_0-9]+=", line))


def family_of(path: Path) -> str:
    config = CHECKPOINTS[keys(path)["MODEL_ID"]]
    out = subprocess.run(["python3", str(ROOT / "scripts" / "lib" / "checkpoint-family.py"), "/dev/stdin"],
                         input=json.dumps(config), capture_output=True, text=True, check=True)
    return out.stdout.split()[0]


def _hub(tmp_path: Path) -> Path:
    hf = tmp_path / "hf"
    for model, config in CHECKPOINTS.items():
        root = hf / "hub" / f"models--{model.replace('/', '--')}"
        (root / "refs").mkdir(parents=True)
        (root / "refs" / "main").write_text("a" * 40)
        (root / "snapshots" / "abc").mkdir(parents=True)
        (root / "snapshots" / ("a" * 40)).symlink_to(root / "snapshots" / "abc")
        (root / "snapshots" / "abc" / "config.json").write_text(json.dumps(config))
    draft = hf / "hub/models--RadixArk--Qwen3.8-27B-DSpark/snapshots"
    (draft / "85ef153be924f17ce4bf62726954eeaa4a73e854").symlink_to(draft / "abc")
    mini = hf / "hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots"
    (mini / "4f9088ea66c21f2b99ed657d1941c306b03e84d2").symlink_to(mini / "abc")
    return hf


def _pin_snapshots(hf: Path, config: dict[str, str]) -> None:
    """Expose each pinned revision as the stub snapshot."""
    revision = config.get("MODEL_REVISION")
    if revision:
        root = hf / "hub" / f"models--{config['MODEL_ID'].replace('/', '--')}" / "snapshots"
        if not (root / revision).exists():
            (root / revision).symlink_to(root / "abc")


def _stubs(tmp_path: Path) -> Path:
    from launcher_sandbox import DOCKER_STARTED_CONTAINER, fake_nvidia_smi, serialized_stub_log, stub_cuda_python
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Every tool prints its argv to stderr (serialized across parallel workers); the coordinator stub reports ready.
    log = '#!/usr/bin/env bash\n' + serialized_stub_log(tmp_path / "stub-stderr.lock")
    for tool in ("docker", "ssh", "nest"):
        body = log
        if tool == "docker":
            body += DOCKER_STARTED_CONTAINER
            body += 'case "$*" in *"PROGRAMS.json"*) exit 1 ;; esac\n'
            # The launcher makes this file for one check, then deletes it.
            body += ('for arg in "$@"; do case "$arg" in *:/run/cuteafd-*-kv-check.config:ro) file="${arg%%:*}"; '
                     '[[ ! -f "$file" ]] || echo "kv check file: $file" >&2 ;; esac; done\n')
        if tool == "ssh":
            body += 'case "$*" in *"python3 -I -"*) echo ' + repr(json.dumps({"bytes": 124211863552, "boot_id": "fixture", "age_seconds": 0, "cached": False})) + '; exit 0 ;; esac\n'
            body += 'case "$*" in *"docker logs"*) echo "worker ready" ;; esac\n'
        (bin_dir / tool).write_text(body)
        (bin_dir / tool).chmod(0o755)
    (bin_dir / "curl").write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' \'{"data":[{"id":"test/model"}]}\'\n')
    (bin_dir / "curl").chmod(0o755)
    fake_nvidia_smi(bin_dir)
    stub_cuda_python(bin_dir, 98304 * 2**20)
    return bin_dir


def _with_real_hosts(config: Path, tmp_path: Path) -> Path:
    """Substitute template REPLACE-ME-spark-N hostnames with real-looking test hosts
    before invoking release_load_config / run.sh (which refuse placeholder hosts)."""
    text = config.read_text().replace("REPLACE-ME-spark-", "spark-")
    staged = tmp_path / f"real-{config.name}"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(text)
    return staged


def _family_launch(tmp_path: Path, config: Path) -> subprocess.CompletedProcess[str]:
    """run.sh --config CONFIG for a non-V4.1 family: dispatch to the real run-family.sh. Its settings, folders
    and fake programs follow the same rules as test_run_family_dispatch.py's launches."""
    from test_run_family_dispatch import _check_launch, _launch_environment
    config = _with_real_hosts(config, tmp_path)
    hf = _hub(tmp_path)
    _pin_snapshots(hf, keys(config))
    bin_dir = _stubs(tmp_path)
    # The encoder plan the coordinator image would print: Spark-first vision with Spark
    # ranks; with local experts the automatic KV target keeps the tower off (the cards).
    count = int(keys(config).get("SPARK_COUNT", sum(key.endswith("_HOST") for key in keys(config))))
    plan = {**(SPARK_PLAN if count else LOCAL_PLAN), "spark_ranks": count}
    if plan is not None:
        # The encoder plan the coordinator image would print for this layout.
        docker = bin_dir / "docker"
        described = subprocess.check_output(["python3", str(ROOT / "scripts/lib/checkpoint-family.py"),
            str(hf / "hub" / f"models--{keys(config)['MODEL_ID'].replace('/', '--')}" / "snapshots/abc/config.json")], text=True).split()
        family, _, first, last = described
        stub = tmp_path / "deployment.py"
        from inspect import getsource
        from launcher_sandbox import fake_resolved_settings
        stub.write_text(getsource(fake_resolved_settings) + "\n" + """import json, sys
args = sys.argv[1:]
def value(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default
report = json.loads(REPORT)
family, first, last = FAMILY, FIRST, LAST
if "--resolve-settings-only" in args:
    print(json.dumps(dict(speculator="dflash2", default_drafter="incoai/GLM-5.3-Flash-DFlash2")))
    sys.exit(0)
if family == "glm5_flash":
    # Launch coverage uses a whole-drafter plan, not a synthetic memory-fit decision.
    report["tp2_dflash"] = value("--tp2-dflash", "false") == "true"
    requested = value("--replay-records", "own")
    report["replay_records"] = ("shared" if int(value("--rtx", "1")) == 1
        and int(value("--pool-tokens", "0")) == 0 and report["spark_ranks"] > 0 else "own") if requested == "auto" else requested
selected = value("--speculator", "off")
if family == "qwen4" and selected == "auto":
    # Both Qwen4 starting checkpoints qualify; dense Qwen is a separate family.
    selected = "mtp" if report["spark_ranks"] == 0 else "off"
print(json.dumps(dict(report, resolved_settings=fake_resolved_settings(args, family, report["spark_ranks"]), spark_expert_world=report["spark_ranks"],
    spark_roles=[dict(rank=i, experts=True, layers=[], encoder=report.get("encoder") if i == 0 else None,
                      audio_encoder=None, drafter=None) for i in range(report["spark_ranks"])], version=1, family=family, executable=True, report=report,
    launch=dict(family=family, first_expert_layer=first, last_expert_layer=last),
    spark_admission="coordinator_authoritative", decode_lanes=1, decode_rows=64,
    peers=value("--deployment-peers", "").split(",")[:report["spark_ranks"]],
    speculator=selected, prefill_rows=int(value("--prefill-rows", "4096")) or 4096,
    # Match DeviceLayout's allocation ceiling, independently of host-inclusive capacity.
    memory_layout=dict(devices=[dict(kind="rtx", index=i, items=[dict(category="weights", bytes=8 << 30)])
                                for i in range(int(value("--rtx", "1")))] +
                               [dict(kind="spark", index=i, capacity_bytes=int(value("--spark-memory-cap", str(108 << 30))),
                                     worker_budget_bytes=int(value("--spark-memory-cap", str(108 << 30))),
                                     items=[], kv_tokens=0) for i in range(report["spark_ranks"])]))))
""".replace("REPORT", repr(json.dumps(plan))).replace("FAMILY", repr(family))
            .replace("FIRST", first).replace("LAST", "None" if last == "-1" else last))
        docker.write_text(docker.read_text() + f'case "$*" in *"cuteafd plan"*) exec python3 "{stub}" "$@" ;; esac\n')
    from launcher_sandbox import fake_gpus
    env = _launch_environment(tmp_path, {"HF_HOME": str(hf), "FAKE_GPUS": json.dumps(fake_gpus(2)),
                                         "PATH": f"{bin_dir}:{os.environ['PATH']}"})
    _check_launch(env, tmp_path)
    return subprocess.run(["bash", str(ROOT / "run.sh"), "--config", str(config)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("name", ["CUTEAFD_CACHE_ROOT", "PEERSWARM_CACHES"])
def test_a_launch_makes_and_deletes_files_only_in_its_own_cache(tmp_path: Path, monkeypatch, name: str) -> None:
    from test_run_family_dispatch import LAUNCH_CACHE, _files
    launch, outside = tmp_path / "launch", tmp_path / "outside-cache"
    own = launch / "home" / LAUNCH_CACHE / "run-config"
    # Even with the wrong cache, this can only change files in this test's own folder.
    for folder in (own, outside / "run-config"):
        assert folder.resolve().is_relative_to(tmp_path.resolve()), "refusing to launch: this could change files outside the test"
    (outside / "run-config").mkdir(parents=True)
    (outside / "run-config/old-file").write_text("a made-up file")
    launch.mkdir()
    # With a non-default KV format, the launcher makes a file for the planner's check, then deletes it.
    config = launch / "kv-check.config"
    config.write_text((EXAMPLES / "qwen38-nvfp4-min.config").read_text() + "GQA_KV_CACHE=bf16\n")
    monkeypatch.setenv(name, str(outside))
    before = _files(outside, folders=True)
    result = _family_launch(launch, config)
    assert _files(outside, folders=True) == before, f"the launch changed the outside {name} folder"
    assert result.returncode == 0, result.stderr
    made = [Path(line.removeprefix("kv check file: ")) for line in result.stderr.splitlines() if line.startswith("kv check file: ")]
    assert len(made) == 1 and made[0].parent.resolve() == own.resolve(), f"it didn't make one file in its own cache: {made}"
    assert own.is_dir() and not made[0].exists(), "it didn't delete its file"


def _strip(config: Path, tmp_path: Path, drop: tuple[str, ...]) -> Path:
    """The example without the named keys: what a user gets from the launcher's bare defaults."""
    lines = [line.replace("REPLACE-ME-spark-", "spark-") for line in config.read_text().splitlines()
             if not any(line.startswith(f"{key}=") for key in drop)]
    bare = tmp_path / f"bare-{config.name}"
    bare.write_text("\n".join(lines) + "\n")
    return bare


def _coordinator(result: subprocess.CompletedProcess[str]) -> str:
    assert result.returncode == 0, result.stderr
    return next(line for line in result.stderr.splitlines() if " --snapshot " in line and " serve-" in line)


# Encoder plans for families with towers: Spark-first vision on rank 0, or off.
SPARK_PLAN = {"placement_supported": True, "fits": True, "spark_ranks": 2, "encoder_plan_hash": "ab" * 32,
              "prefill_unit_rows": 4096, "prefill_waves": 1, "prefill_span_rows": 4096,
              "prefill_reserve_rows": 8192,
              "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []},
              "audio_encoder": {"kind": {"kind": "off"}, "replicas": []}}
LOCAL_PLAN = {**SPARK_PLAN, "spark_ranks": 0, "encoder": {"kind": {"kind": "off"}, "replicas": []}}


def test_one_starting_config_per_release_card() -> None:
    names = {p.name for p in starting_configs()}
    expected = {f"{model}-{profile}.config" for model in (
        "v41-flash-1214", "deepseek-v4-flash-mxfp4", "deepseek-v4-pro-exl3",
        "glm53-flash-fp8",
        "mimo-v26-flash-mxfp4", "mimo-v26-pro-mxfp4") for profile in ("min", "max")}
    # Mia 2.9bpw 1x RTX retired for v10 (#1625); 2x RTX PRO 6000 max stays.
    # Qwen fits one RTX: the 2x RTX column is n/a, so only min exists.
    expected |= {"v41-flash-1214-exl3-max.config", "qwen38-exl3-min.config", "qwen38-nvfp4-min.config"}
    assert names == expected
    for path in starting_configs():
        assert STARTING.match(path.name), path.name


def test_release_smoke_matrix_covers_owned_columns_with_current_defaults() -> None:
    matrix = json.loads((ROOT / "scripts/bench/release-smoke.example.json").read_text())
    assert matrix["profile"] == "smoke"
    entries = matrix["entries"]
    assert len(entries) == 12
    assert len({entry["name"] for entry in entries}) == len(entries)
    defaults = matrix["defaults"]["set"]
    stale = {"CONCURRENCY", "MAX_CONTEXT_TOKENS", "HOST_CACHE_BYTES", "BENCH_SIMULATED",
             "TP2_ATTENTION", "TP2_QUERY_PROJECTION", "TP2_OUTPUT_PROJECTION", "TP2_DSPARK_EXPERTS"}
    assert not stale.intersection(defaults)
    models = {}
    ports = set()
    for entry in entries:
        values = {**keys(ROOT / entry["config"]), **defaults, **entry["set"]}
        assert not stale.intersection(entry["set"])
        assert values["POOL_TOKENS"] == "auto"
        if entry["family"] != "deepseek_v41":
            assert not any(re.fullmatch(r"SPARK_\d+_LANE_B", key) for key in values)
        else:
            for rank in range(len(entry["sparks"])):
                assert values[f"SPARK_{rank}_LANE_B"].startswith("10.55.1.")
        assert int(values["RTX_GPUS"]) == len(entry["gpus"])
        assert values["COORDINATOR_GPUS"] == ",".join(map(str, entry["gpus"]))
        assert int(values["SPARK_COUNT"]) == len(entry["sparks"])
        assert len(entry["gpus"]) == (1 if entry["name"].endswith("-min") else 2)
        for rank, host in enumerate(entry["sparks"]):
            assert values[f"SPARK_{rank}_HOST"] == host
            assert values[f"SPARK_{rank}_LANE_A"].startswith("10.55.0.")
        if entry["name"] in {
            "qwen38-exl3-min", "qwen38-exl3-max", "qwen38-nvfp4-max"
        }:
            assert not entry["sparks"]
            assert values["EXPERT_BACKEND"] == "local"
        if entry["name"] == "qwen38-nvfp4-min":
            assert entry["sparks"] == ["ostrich", "dodo"]
            assert values["EXPERT_BACKEND"] == "spark"
        for key in ("ADDR", "EXPERT_PORT"):
            assert values[key] not in ports
            ports.add(values[key])
        models.setdefault(values["MODEL_ID"], set()).add(len(entry["gpus"]))
    assert len(models) == 6
    assert models["wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1"] == {1, 2}
    assert all(columns == {1, 2} for columns in models.values())


def test_v4_flash_max_keeps_all_experts_on_the_rtx_pair() -> None:
    config = keys(EXAMPLES / "deepseek-v4-flash-mxfp4-max.config")
    assert config["RTX_GPUS"] == "2" and config["SPARK_COUNT"] == "0"
    assert config["EXPERT_BACKEND"] == "auto"
    assert not any(re.fullmatch(r"SPARK_\d+_(HOST|LANE_A|LANE_B)", key) for key in config)
    for path in ("scripts/tests/fixtures/retired-release-example-cards.json",
                 "scripts/tests/fixtures/retired-gate-cards.json"):
        matrix = json.loads((ROOT / path).read_text())
        entry = next(entry for entry in matrix["entries"] if entry["name"] == "v4-flash-max")
        assert entry["gpus"] == [0, 1] and entry["sparks"] == []
        assert entry["set"]["SPARK_COUNT"] == "0"
        assert not any(re.fullmatch(r"SPARK_\d+_(HOST|LANE_A|LANE_B)", key) for key in entry["set"])



def test_v41_max_uses_six_sparks() -> None:
    pool = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"]
    config = keys(ROOT / "examples/configs/v41-flash-1214-max.config")
    assert config["RTX_GPUS"] == "2" and config["SPARK_COUNT"] == "6"
    for rank in range(6):
        assert config[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}"
        assert config[f"SPARK_{rank}_LANE_A"] == f"192.0.2.{rank + 1}"
    gate = json.loads((ROOT / GATE_KIT).read_text())
    maximum = next(entry for entry in gate["entries"] if entry["name"] == "v41-flash-1214-max")
    assert maximum["gpus"] == [0, 1] and maximum["sparks"] == pool
    assert maximum["set"]["SPARK_COUNT"] == "6"
    assert [maximum["set"][f"SPARK_{rank}_HOST"] for rank in range(6)] == pool


def test_v3_release_matrix_covers_shipped_quants_reference_layouts_and_real_5090() -> None:
    matrix = json.loads((ROOT / "scripts/bench/release-smoke-v3.json").read_text())
    assert matrix["profile"] == "smoke"
    assert matrix["build"] == "REPLACE-ME-v3-rc"
    defaults = matrix["defaults"]["set"]
    assert all("REPLACE-ME-v3-rc" in defaults[key] for key in
               ("COORDINATOR_DOCKER_INFERENCE", "SPARK_EXPERT_DOCKER_INFERENCE"))
    entries = {entry["name"]: entry for entry in matrix["entries"]}
    assert len(entries) == len(matrix["entries"]) == 10
    columns = {}
    ports = set()
    for name, entry in entries.items():
        values = {**keys(ROOT / entry["config"]), **defaults, **entry["set"]}
        assert values["MODEL_ID"] in CHECKPOINTS
        assert entry["family"] in FAMILY_DOCS
        assert "BENCH_SIMULATED" not in values
        assert int(values["RTX_GPUS"]) == len(entry["gpus"])
        assert values["COORDINATOR_GPUS"] == ",".join(map(str, entry["gpus"]))
        assert int(values["SPARK_COUNT"]) == len(entry["sparks"])
        assert values["SPECULATOR"] in {"dspark", "dflash2", "mtp"}
        assert values["POOL_TOKENS"] in {"auto", "2097152"}
        for rank, host in enumerate(entry["sparks"]):
            assert host == values[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}"
            assert values[f"SPARK_{rank}_LANE_A"] == f"192.0.2.{rank + 1}"
        for key in ("ADDR", "EXPERT_PORT"):
            assert values[key] not in ports
            ports.add(values[key])
        if name.endswith(("-min", "-max")):
            columns.setdefault(values["MODEL_ID"], set()).add(name.rsplit("-", 1)[1])
        if name.endswith("-5090"):
            assert values["BENCH_HARDWARE_CLASS"] == "5090"
            assert len(entry["gpus"]) == 1
            assert "BENCH_SIMULATED" not in entry["set"]
    # v3 publishes one column per remaining checkpoint. The DeepSeek V4.1 1017,
    # GLM 5.3 EXL3 K4-v1, GLM Flash K3.25-Core-FP8 and GLM/GLM Flash NVFP4 cards
    # left with their deleted configs (#637, Decision #306).
    assert len(columns) == 6
    assert {model: sorted(sides) for model, sides in columns.items() if len(sides) == 2} == {}
    assert len([name for name in entries if name.endswith("-5090")]) == 4
    assert not entries["qwen38-exl3-min"]["sparks"]
    assert entries["qwen38-exl3-min"]["set"]["EXPERT_BACKEND"] == "local"
    assert not any("reference-all-spark" in name or "reference-half" in name for name in entries)
    text = json.dumps(matrix)
    assert not any(private in text for private in PRIVATE)

    retired = {entry["name"]: entry for entry in matrix["retired"]}
    assert set(retired) == {"glm53f-tr3-min", "glm53f-tr3-5090"}
    for entry in retired.values():
        assert not (ROOT / entry["config"]).exists()
        report = json.loads((ROOT / entry["report"] / "report.json").read_text())
        assert entry["release"] == report["server"]["build"]["release"] == "v3.0.0-rc4"


@pytest.mark.parametrize("gpu_name,expected", [
    ("NVIDIA GeForce RTX 5090", 0),
    ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 1),
])
def test_v3_5090_precheck_requires_real_hardware(tmp_path: Path, gpu_name: str, expected: int) -> None:
    matrix = json.loads((ROOT / "scripts/bench/release-smoke-v3.json").read_text())
    probe = tmp_path / "nvidia-smi"
    probe.write_text(f"#!/bin/sh\nprintf '%s\\n' '{gpu_name}'\n")
    probe.chmod(0o755)
    for entry in matrix["entries"]:
        if not entry["name"].endswith("-5090"):
            continue
        hook = entry["precheck"]
        assert hook["required"]
        result = subprocess.run(hook["argv"], env={**minimal_env(), "PATH": f"{tmp_path}:{os.environ['PATH']}"},
                                timeout=max(hook["timeout_s"], 120), check=False)
        assert result.returncode == expected, entry["name"]


def test_published_matrix_pins_current_reports() -> None:
    matrix = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    readme = (ROOT / "README.md").read_text()
    results = readme.split("<!-- results:begin -->", 1)[1].split("<!-- results:end -->", 1)[0]
    main_table_header = "<tr><th>Model · quant</th><th>1× RTX</th><th>2× RTX</th></tr>"
    main, retired_results = results.split(main_table_header, 1)[1].split("### Retired", 1)
    identities = set()
    assert matrix["cells"]
    for row in matrix["cells"]:
        identity = row["family"], row["checkpoint"]
        assert all(identity) and identity not in identities
        identities.add(identity)
        assert set(row) == {"family", "checkpoint", "1rtx", "2rtx"}
        current = []
        for column in ("1rtx", "2rtx"):
            cell = row[column]
            assert cell["status"] in {"current", "held", "pending", "na"}
            if cell["status"] != "current":
                assert cell.get("reason", "").strip() and "report" not in cell
                continue
            assert not cell.get("reason")
            directory = Path(cell["report"])
            assert not directory.is_absolute() and ".." not in directory.parts
            assert len(directory.parts) == 3 and directory.parts[:2] == ("benchmarks", row["family"])
            report = json.loads((ROOT / directory / "report.json").read_text())
            server = report["server"]
            snapshot = server.get("configuration", {}).get("snapshot") or ""
            repo = next((part.removeprefix("models--").replace("--", "/")
                         for part in Path(snapshot).parts if part.startswith("models--")), server["model"])
            assert (server["family"], repo) == identity
            assert report["profile"] in {"smoke", "share"}
            settings = {s["name"]: s.get("value") for s in server["configuration"].get("settings", [])}
            assert settings.get("simulated") != "5090" and settings.get("hardware.class") != "5090", \
                "a 5090-class card never fills a PRO column"
            gpus = server["hardware"]["gpus"]
            used = [gpu for gpu in gpus if gpu.get("used")] or gpus
            assert len(used) == int(column[0])
            assert report.get("baseline")
            assert f'href="{directory.as_posix()}/card.svg"' in main
            assert (ROOT / directory / "card.svg").is_file()
            current.append(cell)
        if not current:
            assert row["checkpoint"] in main, "Unmeasured checkpoints remain visible"
            for column in ("1rtx", "2rtx"):
                assert html.escape(row[column]["reason"]).replace("&#x27;", "&#39;") in main
    retired_names = set()
    for entry in matrix["retired"]:
        assert entry["name"] and entry["name"] not in retired_names
        retired_names.add(entry["name"])
        assert_archived_config(entry)
        report = json.loads((ROOT / entry["report"] / "report.json").read_text())
        assert report["profile"] == "smoke" and report.get("baseline")
        assert_retired_release(entry, report)
        row = next(line for line in retired_results.splitlines() if f'href="{entry["report"]}/card.svg"' in line)
        assert f'>{entry["release"]}</td>' in row
        build = report["server"]["build"]
        label = build["release"] or build["commit"][:12] + ("+dirty" if build.get("dirty") else "")
        assert f'build {label}; commit {build["commit"]};' in row
        assert f'href="{entry["report"]}/card.svg"' in retired_results
    assert all("5090" not in row for row in matrix["cells"]), "the 5090 column is retired"


# Recipes whose checkpoint left the nest (or HF): their retired cards keep the
# report and the config path as history, but the config itself is deleted (#637, Decision #306, #1007).
DELETED_CONFIGS = {f"{model}-{size}.config" for model in (
    "deepseek-v41-mxfp4", "v41-flash-strided",
    "glm53-flash-tr3", "glm53-exl3", "glm53-exl3-k6core", "glm53-flash-exl3", "muse-spark-exl3",
    "step5-exl3-k6core", "glm53-exlr8", "glm53-flash-exlr8-k4", "glm53-nvfp4", "glm53-flash-nvfp4",
    "step5-nvfp4", "glm53-flash-exl3-k4-mc", "glm53-flash-exl3-k4-mc-k6", "glm53-flash-exl3-k4-mc-fitq",
    "glm53-flash-fitqp-k4-mc", "qwen4-35b-a3b-fitqp-k4-mc",
    "mistral-large4-exl3-k4") for size in ("min", "max")} | {
    "glm53-flash-exl3-k4-mc-fp8-max.config",
    "qwen4-35b-a3b-fitqp-k4-mc-1rtx-1spark.config",
    "qwen4-35b-a3b-fitqp-k4-mc-1rtx-2spark.config",
    "qwen4-35b-a3b-fitqp-k4-mc-2rtx-4spark.config",
    "kimi-k31-exlr8-k1p5-max.config",
    "kimi-k31-mc-exlr8-k1p5-min.config", "kimi-k31-mc-exlr8-k1p5-max.config",
    "hy4-flash-exl3-k4-mc-min.config", "hy4-flash-exl3-k4-mc-max.config",
    "hy4-flash-exl3-k4-mc-k8-max.config", "hy4-flash-exl3-k4-mc-k6-max.config",
    "hy4-flash-exl3-k4-mc-fp8-max.config", "hy4-flash-exl3-k4-mc-1rtx-1spark.config",
    "hy4-flash-exl3-k4-mc-1rtx-4spark.config",
    "v41-flash-1214-exl3-min.config",
    "glm53-flash-exl3-k4-mc-mul1-k6-min.config",
    "glm53-flash-exl3-k4-mc-mul1-k6-max.config",
}


def assert_archived_config(entry: dict) -> None:
    path = ROOT / entry["config"]
    if path.name in DELETED_CONFIGS:
        assert not path.exists(), "Retired checkpoint recipes must not remain launchable"
    else:
        assert path.is_file()


def assert_retired_release(entry: dict, report: dict) -> None:
    label = entry["release"]
    build = report["server"]["build"]
    final = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", label)
    if final:
        tag = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", f"refs/tags/{label}^{{commit}}"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        actual = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)(?:-rc\d+)?", build["release"])
        assert actual and actual.group(1, 2) == final.group(1, 2)
        assert tag == build["commit"] or re.fullmatch(re.escape(label) + r"-rc\d+", build["release"])
    else:
        assert re.fullmatch(r"v\d+ dev \d{4}-\d{2}-\d{2}", label)
        assert not build["release"] and label.endswith(report["created"][:10])
    assert entry["release_note"].strip()


def test_v5_smoke_card_inventory() -> None:
    smoke = json.loads((ROOT / "scripts/bench/release-smoke-v5.json").read_text())
    names, ports, cards = set(), set(), set()
    for entry in smoke["entries"]:
        name = entry["name"]
        assert name not in names
        names.add(name)
        assert_archived_config(entry)
        values = {**keys(ROOT / entry["config"]), **smoke["defaults"]["set"], **entry["set"]}
        assert re.fullmatch(r"[a-f0-9]{40}", values["MODEL_REVISION"])
        family = entry["family"]
        if family == "deepseek_v41":
            assert "EXPERT_BACKEND" not in values
        else:
            assert not any(re.fullmatch(r"SPARK_\d+_LANE_B", key) for key in values)
        if family == "qwen3_5":
            assert "EXPERT_PORT" not in values
        card_ports = [values["ADDR"].rsplit(":", 1)[1]]
        if "EXPERT_PORT" in values:
            card_ports.append(values["EXPERT_PORT"])
        for port in card_ports:
            assert port not in ports
            ports.add(port)
        assert len(entry["gpus"]) == int(values["RTX_GPUS"])
        assert values["COORDINATOR_GPUS"] == ",".join(map(str, entry["gpus"]))
        assert len(entry["sparks"]) == int(values["SPARK_COUNT"])
        for rank, host in enumerate(entry["sparks"]):
            assert host == values[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}"
        assert "nvfp4" not in name and "nospec" not in name and "reference" not in name
        assert entry.get("baseline", True), "All cards retain baseline quick quality"
        assert values.get("CORE_VIEW", "original") == "original", "Release cards use the checkpoint's default core"
        column = "5090" if name.endswith("-5090") else f"{len(entry['gpus'])}rtx"
        identity = (entry["family"], values["MODEL_ID"], column)
        assert identity not in cards
        cards.add(identity)
        if column == "5090":
            assert values["GPU_MEMORY_CAP"] == "31.8GiB"
            assert values["BENCH_HARDWARE_CLASS"] == values["BENCH_SIMULATED"] == "5090"
            assert len(entry["sparks"]) == 4
            assert entry["precheck"] == {
                "argv": ["sh", "-c", "nvidia-smi --query-gpu=name --format=csv,noheader --id=1 | grep -q 'RTX PRO 6000'"],
                "timeout_s": 30,
                "required": True,
            }
    # Seven v5 cards left with their deleted checkpoints (#637: GLM and GLM Flash EXLR8,
    # GLM Flash K3.25-Core-FP8), six V4.1 1017 / StridedPLE cards (Decision #306),
    # two Mistral Large 4 cards (#1370), and two GLM Flash MCG K4 cards (#1618).
    assert len(cards) == 20
    assert len({(family, model) for family, model, _ in cards}) == 13
    assert sum(column == "5090" for _, _, column in cards) == 3
    assert not names.intersection(entry["name"] for entry in smoke["retired"])


V6 = "scripts/bench/release-smoke-v6.json"
V6_COMPACT = "scripts/bench/release-smoke-v6-mc-compact.json"
V7 = "scripts/bench/release-smoke-v7.json"
V7_COMPACT = "scripts/bench/release-smoke-v7-mc-compact.json"
V10 = "scripts/bench/release-smoke-v10.json"
V10_SUPPLEMENTAL = "scripts/bench/release-smoke-v10-supplemental.json"

MC_CHECKPOINTS = {
    "wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC",
    "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC",
    "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC",
    "wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC",
    "wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC",
    "wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC",
}


def _effective(entry: dict, matrix: dict) -> dict[str, str]:
    return {**keys(ROOT / entry["config"]), **matrix["defaults"]["set"], **entry["set"]}


@pytest.mark.parametrize("matrix_path", [V6, V6_COMPACT, V7, V7_COMPACT, V10, V10_SUPPLEMENTAL])
def test_versioned_smoke_entries_use_a_matched_image_pair(matrix_path: str) -> None:
    matrix = json.loads((ROOT / matrix_path).read_text())
    tag = matrix["build"]
    for entry in matrix["entries"]:
        values = _effective(entry, matrix)
        assert values["COORDINATOR_DOCKER_INFERENCE"] == f"ghcr.io/tpurtell/cuteafd-coordinator:{tag}", entry["name"]
        spark_image = "SPARK_EXPERT_DOCKER_INFERENCE"
        assert spark_image not in matrix["defaults"]["set"]
        if entry["sparks"]:
            assert values[spark_image] == f"ghcr.io/tpurtell/cuteafd-spark-expert:{tag}", entry["name"]
        else:
            assert spark_image not in entry["set"], entry["name"]
            if entry["family"] == "qwen3_5":
                assert spark_image not in values, entry["name"]


GATE_KIT = "scripts/bench/kits/gate/matrix-gate.json"
# Each family's shipped drafter.
GATE_SPECULATOR_DEFAULTS = {"deepseek_v41": "dspark", "deepseek_v4": "dspark",
                            "glm5": "dflash2", "glm5_flash": "dflash2",
                            "mimo_v2": "dflash2", "qwen4": "mtp", "step5": "mtp",
                            "muse_spark": "dflash2", "minimax_m3": "dspark",
                            "hy4_flash": "dfly2", "hy4": "dfly2",
                            "inkling2_mini": "dflash2", "kimi_k3": "dspark"}


def test_gate_kit_cards_resolve_each_family_default_speculator() -> None:
    matrix = json.loads((ROOT / GATE_KIT).read_text())
    names = set()
    kimi = set()
    for entry in matrix["entries"]:
        assert entry["name"] not in names, entry["name"]
        names.add(entry["name"])
        values = {**keys(ROOT / entry["config"]), **entry.get("set", {})}
        if entry["family"] == "kimi_k3":
            kimi.add(values["MODEL_ID"])
        declared = values.get("SPECULATOR", "auto")
        expected = GATE_SPECULATOR_DEFAULTS[entry["family"]]
        assert declared != "off", f"{entry['name']}: cards run the family's shipped drafter"
        assert (expected if declared == "auto" else declared) == expected, entry["name"]
        assert "SPECULATOR_MODEL_ID" not in entry.get("set", {}), entry["name"]
    # Kimi K3 Core-K6 is retired (#1351); Kimi K3.1 Pro carries the family's cards.
    assert kimi == {"wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC"}


def test_v6_smoke_matrix_retires_the_5090_column() -> None:
    smoke = json.loads((ROOT / V6).read_text())
    names, ports, cards = set(), set(), set()
    for entry in smoke["entries"]:
        name = entry["name"]
        assert name not in names, name
        names.add(name)
        assert "5090" not in name
        assert (ROOT / entry["config"]).is_file()
        values = _effective(entry, smoke)
        assert re.fullmatch(r"[a-f0-9]{40}", values["MODEL_REVISION"]), entry["name"]
        assert not {"BENCH_HARDWARE_CLASS", "BENCH_SIMULATED", "GPU_MEMORY_CAP"}.intersection(values)
        assert not any("5090" in value for value in values.values()), entry["name"]
        assert len(entry["gpus"]) == int(values["RTX_GPUS"])
        assert values["COORDINATOR_GPUS"] == ",".join(map(str, entry["gpus"]))
        assert len(entry["sparks"]) == int(values["SPARK_COUNT"])
        for rank, host in enumerate(entry["sparks"]):
            assert host == values[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}"
        if entry["sparks"]:
            assert "REPLACE-ME-v6-rc" in values["SPARK_EXPERT_DOCKER_INFERENCE"], entry["name"]
        for key in ("ADDR", "EXPERT_PORT"):
            if key in values:
                assert values[key] not in ports, (entry["name"], key)
                ports.add(values[key])
        column = f"{len(entry['gpus'])}rtx"
        identity = (entry["family"], values["MODEL_ID"], column)
        assert identity not in cards, identity
        cards.add(identity)
    # The GLM 5.3 EXLR8 1x and GLM Flash EXLR8 2x cards (#637), the four V4.1
    # 1017 / StridedPLE cards (Decision #306), the two Mistral Large 4 cards
    # (#1370), the two GLM Flash MCG K4 cards (#1618), and the two Hy4-flash EXL3
    # cards (#1621) left with their deleted checkpoints.
    assert len(names) == len(smoke["entries"]) == 25
    # The approved v6 families and their columns (V4.1 moved to 1214 post-v7; Hy4-flash EXL3 retired #1621).
    assert {(family, column) for family, _, column in cards} >= {
        ("kimi_k3", "1rtx"), ("kimi_k3", "2rtx"),
        ("glm5_flash", "1rtx"), ("glm5_flash", "2rtx"),
        ("mimo_v2", "1rtx"), ("mimo_v2", "2rtx"),
        ("qwen4", "1rtx"), ("qwen3_5", "1rtx"),
        ("muse_spark", "1rtx"), ("muse_spark", "2rtx"),
        ("step5", "1rtx"), ("step5", "2rtx"),
        ("minimax_m3", "1rtx"), ("minimax_m3", "2rtx"),
        ("inkling2", "1rtx"), ("inkling2", "2rtx"),
    }
    assert not names.intersection(entry["name"] for entry in smoke["retired"])


def test_v6_mc_main_cards_use_the_original_core_except_kimi_1x() -> None:
    smoke = json.loads((ROOT / V6).read_text())
    seen = set()
    for entry in smoke["entries"]:
        values = _effective(entry, smoke)
        if values["MODEL_ID"] not in MC_CHECKPOINTS:
            continue
        seen.add(values["MODEL_ID"])
        view = values.get("CORE_VIEW", "original")
        if entry["name"] == "kimi-k31-mc-k6-compact-min":
            assert entry["gpus"] == [1] and view == "k6-compact"
        else:
            assert view == "original", entry["name"]
    assert seen == MC_CHECKPOINTS
    entries = {entry["name"]: entry for entry in smoke["entries"]}
    for name in ("kimi-k31-mc-original-max", "kimi-k31-mc-k6-compact-min", "minimax-m31-flash-min"):
        assert "SPECULATOR" not in entries[name]["set"], name
    # Qwen3.5-9B has no shipped drafter, so its explicit off is the default.
    assert entries["qwen35-9b-bf16-min"]["set"]["SPECULATOR"] == "off"


def test_v6_compact_mode_matrix_covers_every_mc_family() -> None:
    compact = json.loads((ROOT / V6_COMPACT).read_text())
    assert len(compact["entries"]) == 18
    views: dict[str, set] = {}
    ports: dict[str, set] = {}
    for entry in compact["entries"]:
        values = _effective(entry, compact)
        assert entry["gpus"] == [0, 1]
        assert re.fullmatch(r"[a-f0-9]{40}", values["MODEL_REVISION"])
        views.setdefault(values["MODEL_ID"], set()).add(values["CORE_VIEW"])
        for key in ("ADDR", "EXPERT_PORT"):
            if key in values:
                assert values[key] not in ports.setdefault(key, set()), (entry["name"], key)
                ports[key].add(values[key])
    assert set(views) == MC_CHECKPOINTS
    assert all(found == {"k8-compact", "k6-compact", "fp8-compact"} for found in views.values())
    # The compact rows run the same shipped drafter as their original max base.
    assert not any("SPECULATOR" in entry["set"] for entry in compact["entries"])
    # A cell is either an active entry or a blocked placeholder, never both.
    blocked = compact.get("unsupported", [])
    active = {(entry["family"], _effective(entry, compact)["MODEL_ID"],
               _effective(entry, compact)["CORE_VIEW"]) for entry in compact["entries"]}
    placeholders = {(entry["family"], entry["checkpoint"], entry["core_view"]) for entry in blocked}
    assert not active & placeholders


V7_RETIREMENTS = {
    "v41-flash-min", "v41-flash-max", "v4-flash-min", "glm53-exlr8-min",
    "glmf-exlr8-k4-max", "inkling2-nvfp4-min", "inkling2-mxfp8-max",
    "qwen35-9b-bf16-min", "qwen38-27b-bf16-min", "qwen38-27b-fp8-min",
}
HY4_MC = "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC"
HY4_FULL_MC = "wrldsuksgo2mars/Hy4-EXL3-K4-MC"
GLMF_MUL1 = "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1"
GLMF_FITQ2_4BPW_AUTO = "wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto"
V7_MC = MC_CHECKPOINTS | {HY4_FULL_MC, GLMF_MUL1}
# TJ 2026-12-29 (#1625): all supplemental MC compact-view comparisons are retired for v10.
V7_COMPARED: set[str] = set()
ERNIE_MC = "wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC"
ERGO_MXFP4 = "Amazon-FMR/Ergo"
ERGO_MC = "wrldsuksgo2mars/Ergo-EXL3-K4-MC"
LFM3_NVFP4 = "LiquidAI/LFM3-1.7B-NVFP4"
QWEN4_MOE_FP8 = "Qwen/Qwen4-35B-A3B-FP8"
QWEN4_MOE_FITQ2_K3_CAL_V5 = "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5"
GLMF_FITQP = "wrldsuksgo2mars/GLM-5.3-Flash-FITQp-K4-MC"
V41_FLASH_1214 = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
V41_FLASH_1214_EXL3_MIN = "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
V41_FLASH_1214_EXL3_MAX = "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000"
V41_FITQ2_260 = "Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw"
V41_FITQ2_325 = "AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw"
GLM54_FITQ2_325 = "wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw"
GLM54_FITQ2_2 = "wrldsuksgo2mars/GLM-5.4-FITQ2-2bpw"
GLM54_FITQ2_K4 = "wrldsuksgo2mars/GLM-5.4-FITQ2-K4"
LING33_FITQ2_4 = "wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw"
LING33_FITQ2_2 = "wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw"
HY41_FITQ2_4 = "wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5"
HY41_FITQ2_K4 = "wrldsuksgo2mars/Hy4.1-flash-FITQ2-K4"
NEMOCHONK_FLASH = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
NEMOCHONK_NANO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
NEMOCHONK_NANO_FITQ2_280 = "wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto"
NEMOCHONK_FLASH_NO_ZEROS = "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros"
NEMOCHONK_FLASH_275 = "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw"
MUSE_GLIMMER_K6 = "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6"
HY4_FLASH_RETIRED = {
    "hy4-flash-exl3-k4-mc-min", "hy4-flash-exl3-k4-mc-max",
    "hy4-flash-exl3-k4-mc-k8-max", "hy4-flash-exl3-k4-mc-k6-max",
    "hy4-flash-exl3-k4-mc-fp8-max", "hy4-flash-exl3-k4-mc-1rtx-1spark",
    "hy4-flash-exl3-k4-mc-1rtx-4spark",
}
V10_RETIREMENTS = {
    "v41-flash-1214-exl3-min",
    "glmf-mc-mul1-k6-min", "glmf-mc-mul1-k6-max",
    "ergo-mxfp4-min", "ergo-mxfp4-max",
}
V9_RETIREMENTS = {
    *HY4_FLASH_RETIRED,
    "kimi-k3-max",
    "glmf-mc-k8-compact-min", "glmf-mc-k8-compact-max",
    "glmf-k325-mc-k8-compact-min", "glmf-k325-mc-k8-compact-max",
    "v41-flash-strided-min", "v41-flash-strided-max",
    "glmf-mc-fitq-k8-compact-min", "glmf-mc-fitq-k8-compact-max",
    "glm53-flash-fitqp-k4-mc-min", "glm53-flash-fitqp-k4-mc-max",
    "qwen4-35b-a3b-fitqp-k4-mc-min", "qwen4-35b-a3b-fitqp-k4-mc-max",
    "kimi-k31-exlr8-k1p5-max", "kimi-k31-mc-exlr8-k1p5-min", "kimi-k31-mc-exlr8-k1p5-max",
    "ml4-exl3-min", "ml4-exl3-max",
}
V9_RETIRED_CELLS = {
    ("hy4_flash", HY4_MC),
    ("glm5_flash", "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC"),
    ("glm5_flash", "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC"),
    ("glm5_flash", GLMF_MUL1),
    ("deepseek_v41", "wrldsuksgo2mars/DeepSeek-V4.1-Flash-1017-StridedPLE"),
    ("glm5_flash", "wrldsuksgo2mars/GLM-5.3-Flash-FITQp-K4-MC"),
    ("qwen4_moe", "wrldsuksgo2mars/Qwen4-35B-A3B-FITQp-K4-MC"),
    ("mistral_large4", "wrldsuksgo2mars/Mistral-Large-4-EXL3-K4"),
    ("ergo", ERGO_MXFP4),
}
# Published or scheduled after v7 from their own card runs; the v7 smoke matrices do not schedule them.
POST_V7 = {
    ("deepseek_v41", V41_FLASH_1214),
    ("deepseek_v41", V41_FLASH_1214_EXL3_MAX),
    ("deepseek_v41", V41_FITQ2_260),
    ("deepseek_v41", V41_FITQ2_325),
    ("glm5_flash", GLMF_FITQ2_4BPW_AUTO),
    ("glm54", GLM54_FITQ2_325),
    ("ling33", LING33_FITQ2_4),
    ("ling33", LING33_FITQ2_2),
    ("hy4_flash", HY41_FITQ2_4),
    ("nemochonk", NEMOCHONK_FLASH),
    ("nemochonk", NEMOCHONK_NANO),
    ("nemochonk", NEMOCHONK_NANO_FITQ2_280),
    ("nemochonk", NEMOCHONK_FLASH_NO_ZEROS),
    ("ernie55_flash", ERNIE_MC), ("lfm3", LFM3_NVFP4),
    ("ergo", ERGO_MC),
    ("qwen4_moe", QWEN4_MOE_FP8),
    ("qwen4_moe", QWEN4_MOE_FITQ2_K3_CAL_V5),
    ("muse_glimmer", MUSE_GLIMMER_K6),
}


def test_v7_release_cards_match_live_and_retired_inventory():
    v6 = json.loads((ROOT / V6).read_text())
    v7 = json.loads((ROOT / V7).read_text())
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    assert published["retired"][:len(v7["retired"])] == v7["retired"]
    post_v7_removed = published["retired"][len(v7["retired"]):]
    assert {entry["name"] for entry in post_v7_removed} == V9_RETIREMENTS | V10_RETIREMENTS
    for entry in post_v7_removed:
        assert_archived_config(entry)
        report = json.loads((ROOT / entry["report"] / "report.json").read_text())
        assert report["profile"] == "smoke" and report.get("baseline")
        assert_retired_release(entry, report)
    assert [(e["name"], e["report"]) for e in v7["retired"][:len(v6["retired"])]] == [
        (e["name"], e["report"]) for e in v6["retired"]]
    removed = v7["retired"][len(v6["retired"]):]
    assert {entry["name"] for entry in removed} == V7_RETIREMENTS
    for entry in removed:
        assert entry["release_note"] == "retired for v7 (TJ 2026-11-24)"
        assert_archived_config(entry)
        assert (ROOT / entry["report"] / "report.json").is_file()
    cards = set()
    names = set()
    endpoints = set()
    for entry in v7["entries"]:
        values = _effective(entry, v7)
        assert entry["name"] not in names | V7_RETIREMENTS
        names.add(entry["name"])
        assert len(entry["gpus"]) == int(values["RTX_GPUS"])
        assert ",".join(map(str, entry["gpus"])) == values["COORDINATOR_GPUS"]
        assert len(entry["sparks"]) == int(values["SPARK_COUNT"])
        assert re.fullmatch(r"[a-f0-9]{40}", values["MODEL_REVISION"])
        assert not {"BENCH_SIMULATED", "BENCH_HARDWARE_CLASS", "GPU_MEMORY_CAP"}.intersection(values)
        for rank, host in enumerate(entry["sparks"]):
            assert host == values[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}"
        for key in ("ADDR", "EXPERT_PORT"):
            if key in entry["set"]:
                assert (key, values[key]) not in endpoints
                endpoints.add((key, values[key]))
        if values["MODEL_ID"] in V7_MC:
            assert values["CORE_VIEW"] == "k8-compact", entry["name"]
        identity = (entry["family"], values["MODEL_ID"], len(entry["gpus"]), len(entry["sparks"]))
        assert identity not in cards
        cards.add(identity)
    # Kimi K3 Core-K6 left the current manifest with its weights (#1351); v6 stays as history.
    # #1484: qwen38-exl3-min switched from deleted PLE-FP8-v1 (historical v6/v9 card) to K4.25-v1.
    qwen4_retired = "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1"
    qwen4_active = "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1"
    qwen4_active_rev = "73a050c27b8c488c65acd6d1c74e45ff02be5fab"
    qwen_entry, = [e for e in v7["entries"] if e["name"] == "qwen38-exl3-min"]
    assert qwen_entry["set"]["MODEL_ID"] == qwen4_active
    assert qwen_entry["set"]["MODEL_REVISION"] == qwen4_active_rev
    assert keys(ROOT / qwen_entry["config"])["MODEL_ID"] == qwen4_active
    assert keys(ROOT / qwen_entry["config"])["MODEL_REVISION"] == qwen4_active_rev
    kept = {(e["family"],
             qwen4_active if e["name"] == "qwen38-exl3-min" and _effective(e, v6)["MODEL_ID"] == qwen4_retired
             else _effective(e, v6)["MODEL_ID"],
             len(e["gpus"]), len(e["sparks"]))
            for e in v6["entries"] if e["name"] not in V7_RETIREMENTS | {"kimi-k3-max"}}
    assert cards == kept | {
        ("inkling2_mini", "thinkingmachines/Inkling-2-Mini", 1, 0),
        ("glm5_flash", "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1", 1, 2),
        ("glm5_flash", "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1", 2, 0),
        ("hy4", HY4_FULL_MC, 1, 4),
        ("hy4", HY4_FULL_MC, 2, 6),
    }
    primary = {(f, m, g) for f, m, g, n in cards if (f, m) not in V9_RETIRED_CELLS}
    assert primary == {(row["family"], row["checkpoint"], g) for row in published["cells"]
                       if (row["family"], row["checkpoint"]) not in POST_V7
                       for g in (1, 2) if row[f"{g}rtx"]["status"] != "na"}
    # #1008: Hy4-flash 1x RTX + 1/4 Sparks supplemental layouts retired from the active published matrix;
    # #1625/#1741 replaces supplemental with the 4 locked v10 comparison cards (Hy4.1 K4 1x, GLM-5.4 2/K4 2x, NemoChonk 2.75bpw 2x).
    assert not any(row["checkpoint"] == HY4_MC for row in published["supplemental"])
    for report in (
        "benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-1rtx-1spark-hy4-flash-1rtx-1spark",
        "benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-4spark-hy4-flash-1rtx-4spark",
    ):
        assert (ROOT / report / "report.json").is_file(), report
    assert not any(row["checkpoint"] == HY4_MC for row in published["cells"])
    assert {f"examples/configs/{name}.config" for name in HY4_FLASH_RETIRED} <= {
        entry["config"] for entry in published["retired"]
    }
    hy4_full, = [row for row in published["cells"] if row["checkpoint"] == HY4_FULL_MC]
    assert hy4_full["1rtx"]["status"] == hy4_full["2rtx"]["status"] == "current"
    # #2675 / #2782: the K8-compact v7 smoke cards are published, each on its own report.
    for row in published["cells"] + published["supplemental"]:
        if row["checkpoint"] in V7_MC:
            for key in ("1rtx", "2rtx"):
                cell = row.get(key)
                if cell and cell["status"] == "current":
                    assert (ROOT / cell["report"] / "report.json").is_file(), cell["report"]


def test_v7_comparisons_change_only_view_and_endpoints_from_the_k8_max():
    main = json.loads((ROOT / V7).read_text())
    compact = json.loads((ROOT / V7_COMPACT).read_text())
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    compare = {"original", "k6-compact", "fp8-compact"}
    bases = {(e["family"], _effective(e, main)["MODEL_ID"]): e for e in main["entries"]
             if e["gpus"] == [0, 1] and _effective(e, main).get("CORE_VIEW") == "k8-compact"}
    names = {e["name"] for e in main["entries"]}
    ports = {(k, e["set"][k]) for e in main["entries"] for k in ("ADDR", "EXPERT_PORT") if k in e["set"]}
    compared = set()
    for entry in compact["entries"]:
        assert entry["name"] not in names
        names.add(entry["name"])
        values = _effective(entry, compact)
        view = values["CORE_VIEW"]
        identity = (entry["family"], values["MODEL_ID"])
        base = bases[identity]
        assert entry["gpus"] == base["gpus"] and entry["sparks"] == base["sparks"]
        for key in ("ADDR", "EXPERT_PORT"):
            if key in entry["set"]:
                assert (key, values[key]) not in ports
                ports.add((key, values[key]))
        ignore = {"ADDR", "EXPERT_PORT", "CORE_VIEW"}
        assert {k: v for k, v in values.items() if k not in ignore} == {
            k: v for k, v in _effective(base, main).items() if k not in ignore}
        assert (*identity, view) not in compared
        compared.add((*identity, view))
    kept = {identity for identity in bases if identity[1] in V7_COMPARED}
    assert {model for _, model in kept} == V7_COMPARED
    assert {model for _, model in bases} == V7_MC
    assert compared == {(*identity, view) for identity in kept for view in compare}
    # Retired comparisons keep their last card; none is still scheduled (#1625 retires all MC compact views).
    assert compact["entries"] == []
    retired_names = set()
    for entry in compact["retired"]:
        assert set(entry) == {"name", "config", "report", "release", "release_note"}
        assert entry["name"] not in names | retired_names
        retired_names.add(entry["name"])
        assert (ROOT / entry["config"]).is_file()
        report = json.loads((ROOT / entry["report"] / "report.json").read_text())
        assert report["profile"] == "smoke" and report.get("baseline")
        assert_retired_release(entry, report)
        settings = {s["name"]: s.get("value") for s in report["server"]["configuration"]["settings"]}
        stem = entry["name"].split("-mc-")[1].removesuffix("-max").removeprefix("mul1-").removesuffix("-view")
        assert stem == settings["core-view"], entry["name"]
        assert keys(ROOT / entry["config"])["MODEL_ID"] not in V7_COMPARED
    assert len(compact["retired"]) == 24
    # TJ 2026-12-13 (#719): the v7 and ERNIE max studies retired from the published matrix;
    # #1008 retired the v9 Ergo max and Qwen4 MoE MUL1 min studies as well.
    assert all((study["family"], study["checkpoint"]) in POST_V7 for study in published["mc_views"])
    assert published["mc_views"] == []


def test_ergo_gate_cards_match_the_matrix_rows():
    # TJ 2026-12-13 (#719) / #855: vendor MXFP4 min and max; EXL3-K4-MC K6 min and max;
    # the core-view comparison on the EXL3-K4-MC max layout (k6-compact base + original, k8, fp8).
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    matrix = json.loads((ROOT / "scripts/bench/kits/gate/matrix-ergo.json").read_text())
    entries = {entry["name"]: entry for entry in matrix["entries"]}
    assert set(entries) == {"ergo-mxfp4-min", "ergo-mxfp4-max", "ergo-mc-k6-compact-min", "ergo-mc-k6-compact-max",
                            "ergo-mc-original-max", "ergo-mc-k8-compact-max", "ergo-mc-fp8-compact-max"}
    revisions = {ERGO_MXFP4: "746d7568105afa62f08e88f7632cef007897e1be",
                 ERGO_MC: "d3406adb334406347a1360670d5501c3f89fb84d"}
    for name, entry in entries.items():
        assert entry["family"] == "ergo"
        values = {**keys(ROOT / entry["config"]), **entry["set"]}
        assert values["MODEL_REVISION"] == revisions[values["MODEL_ID"]] == keys(ROOT / entry["config"])["MODEL_REVISION"]
        assert entry["gpus"] == ([1] if name.endswith("-min") else [0, 1])
        assert values["COORDINATOR_GPUS"] == ",".join(map(str, entry["gpus"]))
        assert int(values["RTX_GPUS"]) == len(entry["gpus"])
        assert int(values["SPARK_COUNT"]) == len(entry["sparks"]) == 6
        assert values["EXPERT_BACKEND"] == "spark"
        assert values["ADDR"].startswith("127.0.0.1:")
        for rank, host in enumerate(entry["sparks"]):
            assert values[f"SPARK_{rank}_HOST"] == host
        view = name.removeprefix("ergo-mc-").removesuffix("-min").removesuffix("-max")
        if name.startswith("ergo-mc-"):
            assert values["MODEL_ID"] == ERGO_MC and values["CORE_VIEW"] == view
        else:
            assert values["MODEL_ID"] == ERGO_MXFP4 and "CORE_VIEW" not in values
    for key in ("ADDR", "EXPERT_PORT"):
        assert len({entry["set"][key] for entry in entries.values()}) == len(entries)
    base = {k: v for k, v in entries["ergo-mc-k6-compact-max"]["set"].items() if k not in ("ADDR", "EXPERT_PORT", "CORE_VIEW")}
    for view in ("original", "k8-compact", "fp8-compact"):
        entry = entries[f"ergo-mc-{view}-max"]
        assert entry["config"] == entries["ergo-mc-k6-compact-max"]["config"]
        assert {k: v for k, v in entry["set"].items() if k not in ("ADDR", "EXPERT_PORT", "CORE_VIEW")} == base
    rows = {row["checkpoint"]: row for row in published["cells"] if row["family"] == "ergo"}
    # #1625 (v10): Ergo MXFP4 cards retired to Retired; EXL3-K4-MC carries Ergo's active cards.
    assert set(rows) == {ERGO_MC}
    cards = {(ERGO_MC, "1rtx"): ("ergo-mc-k6-compact-min", "ergo-mc-k6-compact-min"),
             (ERGO_MC, "2rtx"): ("ergo-mc-k6-compact-max", "ergo-mc-k6-compact-max")}
    for (checkpoint, column), (gate_name, published_suffix) in cards.items():
        cell = rows[checkpoint][column]
        assert cell["status"] == "current" and cell["report"].endswith(f"-{column}-6spark-{published_suffix}")
        assert (ROOT / cell["report"] / "report.json").is_file()
        assert len(entries[gate_name]["gpus"]) == int(column[0])
    retired_names = {entry["name"] for entry in published["retired"]}
    assert {"ergo-mxfp4-min", "ergo-mxfp4-max"} <= retired_names
    # #1008: Ergo max mc_views study retired from the active published matrix; main K6 cards
    # remain current and the archived v9 view reports stay on disk under benchmarks/ergo/.
    assert not [study for study in published["mc_views"] if study["family"] == "ergo"]
    for view in ("original", "k8-compact", "fp8-compact"):
        archived = f"benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-{view}-max"
        assert (ROOT / archived / "report.json").is_file(), archived


def test_ernie_cards_pin_the_k8_main_cards_and_archive_core_view_study():
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    row, = [row for row in published["cells"] if (row["family"], row["checkpoint"]) == ("ernie55_flash", ERNIE_MC)]
    # TJ 2026-12-13 (#719) / #855 / #869: ERNIE max mc_views study retires for v9; main K6 cards
    # are current and the archived v8 view reports stay on disk under benchmarks/ernie55_flash/.
    assert not [study for study in published["mc_views"] if study["checkpoint"] == ERNIE_MC]
    layouts = {"1rtx": ("min", 1, 2), "2rtx": ("max", 2, 0)}
    archived_views = {
        "original": "benchmarks/ernie55_flash/2026-12-04-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-original-max",
        "k8-compact": "benchmarks/ernie55_flash/2026-12-04-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k8-compact-max",
        "fp8-compact": "benchmarks/ernie55_flash/2026-12-04-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-fp8-compact-max",
    }
    reports = {(column, "k6-compact"): row[column]["report"] for column in layouts}
    reports.update({("2rtx", view): directory for view, directory in archived_views.items()})
    for (column, view), directory in reports.items():
        assert row[column]["status"] == "current"
        size, gpus, sparks = layouts[column]
        config = keys(EXAMPLES / f"ernie55-flash-exl3-k4-mc-{size}.config")
        report = json.loads((ROOT / directory / "report.json").read_text())
        server = report["server"]
        settings = {s["name"]: s.get("value") for s in server["configuration"]["settings"]}
        assert report["profile"] == "smoke" and report["baseline"]["quality"]["status"] == "pass"
        assert Path(server["configuration"]["snapshot"]).name == config["MODEL_REVISION"]
        assert settings["core-view"] == view, directory
        assert (settings["mla-kv-cache"], settings["attention-placement"]) == ("i8", "layers")
        assert sum(gpu.get("used", False) for gpu in server["hardware"]["gpus"]) == gpus
        assert len(server["hardware"]["sparks"]) == sparks
        assert directory.endswith(f"-ernie55f-mc-{view}-{size}")
        # The split label follows the resolved attention placement, not split-device.
        layout = server["configuration"]["layout"]
        assert "head split" not in layout and ("(layer split)" in layout) == (gpus == 2)


def test_every_config_names_the_release_images_of_cuteafd_config() -> None:
    # build.sh takes the release version from the image tags in cuteafd.config, so that file is
    # the source and an example must not fall behind it. An example without a pin inherits it.
    images = ("COORDINATOR_DOCKER_INFERENCE", "SPARK_EXPERT_DOCKER_INFERENCE")
    release = {image: keys(ROOT / "cuteafd.config")[image] for image in images}
    assert len({value.rpartition(":")[2] for value in release.values()}) == 1, release
    stale = {(path.name, image): values[image] for path in sorted(EXAMPLES.glob("*.config"))
             for values in [keys(path)] for image in images if values.get(image, release[image]) != release[image]}
    assert not stale


@pytest.mark.parametrize("path", starting_configs(), ids=lambda p: p.name)
def test_starting_config_has_no_private_detail_and_names_the_release_pair(path: Path) -> None:
    text = path.read_text()
    for needle in PRIVATE:
        assert needle not in text.lower(), (path.name, needle)
    values = keys(path)
    cuteafd = keys(ROOT / "cuteafd.config")
    for image in ("COORDINATOR_DOCKER_INFERENCE", "SPARK_EXPERT_DOCKER_INFERENCE"):
        assert values[image] == cuteafd[image]
    sparks = int(values["SPARK_COUNT"])
    for rank in range(sparks):
        assert values[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}"
        assert values[f"SPARK_{rank}_LANE_A"] == f"192.0.2.{rank + 1}"
    assert not any(key.startswith(f"SPARK_{sparks}_") for key in values)
    assert values["RTX_GPUS"] == ("1" if path.name.endswith("-min.config") else "2")
    assert f"./run.sh --config examples/configs/{path.name} --dry-run" in text


@pytest.mark.parametrize("path", starting_configs(), ids=lambda p: p.name)
def test_family_doc_and_readme_link_every_starting_config(path: Path) -> None:
    doc = (ROOT / "docs" / "models" / f"{FAMILY_DOCS[family_of(path)]}.md").read_text()
    assert f"../../examples/configs/{path.name}" in doc
    assert f"({path.name})" in (EXAMPLES / "README.md").read_text()


V41 = [p for p in starting_configs() if CHECKPOINTS[keys(p)["MODEL_ID"]]["model_type"] == "deepseek_v41"]
FAMILY = [p for p in starting_configs() if p not in V41]


@pytest.mark.parametrize("entry", [entry for filename in ("release-smoke-v3.json", "release-smoke-v4.json")
                                     for entry in json.loads((ROOT / "scripts/bench" / filename).read_text())["entries"]],
                         ids=lambda entry: entry["name"])
def test_release_smoke_entry_passes_config_validation(entry: dict, tmp_path: Path) -> None:
    matrix = json.loads((ROOT / "scripts/bench/release-smoke-v3.json").read_text())
    values = {**keys(ROOT / entry["config"]), **matrix.get("defaults", {}).get("set", {}),
              **entry.get("set", {})}
    # These publication-only keys are stripped by bench smoke's write_config.
    for key in ("BENCH_SIMULATED", "BENCH_HARDWARE_CLASS"):
        values.pop(key, None)
    path = tmp_path / "entry.config"
    path.write_text("".join(f"{key}={str(value).replace('REPLACE-ME-spark-', 'spark-')}\n" for key, value in values.items()))
    hf = _hub(tmp_path)
    snapshot = hf / "hub" / f"models--{values['MODEL_ID'].replace('/', '--')}" / "snapshots/abc/config.json"
    checkpoint = json.loads(snapshot.read_text())
    if checkpoint["model_type"] == "glm5_next":
        # The reference-half entry names 22 of this checkpoint's 45 routed layers.
        checkpoint.update(num_hidden_layers=45, mlp_layer_types=["sparse"] * 45,
                          layer_types=["linear_attention"] * 45)
        snapshot.write_text(json.dumps(checkpoint))
    _pin_snapshots(hf, values)
    result = subprocess.run(
        ["bash", "-euc", 'source scripts/lib/release-common.sh; release_load_config "$1"',
         "test", str(path)], cwd=ROOT, env={**minimal_env(), "HF_HOME": str(hf)},
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("profile,rtx,gpus,sparks,tp_role", [
    ("min", "1", "0", 3, "tp3"),
    ("max", "2", "0,1", 6, "tp6"),
])
def test_v41_flash_1214_configs_pin_official_checkpoint_and_auto_placement(
    profile: str, rtx: str, gpus: str, sparks: int, tp_role: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#808: official 1214 min/max configs use bundled dSpark + Spark vision with auto Engram/host-cache."""
    import importlib.util

    name = f"v41-flash-1214-{profile}.config"
    path = EXAMPLES / name
    header = path.read_text()
    assert "Requires a WIP/release build with DeepSeek-V4.1-Flash-1214 support" in header
    release = keys(ROOT / "cuteafd.config")
    expected = {
        "MODEL_ID": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "MODEL_REVISION": "8108c1f477ea07125394e8be834696f6f9b13cfe",
        "SPECULATOR": "dspark",
        "POOL_TOKENS": "auto",
        "VISION": "spark",
        "RTX_GPUS": rtx,
        "COORDINATOR_GPUS": gpus,
        "SPARK_COUNT": str(sparks),
        "COORDINATOR_DOCKER_INFERENCE": release["COORDINATOR_DOCKER_INFERENCE"],
        "SPARK_EXPERT_DOCKER_INFERENCE": release["SPARK_EXPERT_DOCKER_INFERENCE"],
        **{f"SPARK_{rank}_HOST": f"REPLACE-ME-spark-{rank}" for rank in range(sparks)},
        **{f"SPARK_{rank}_LANE_A": f"192.0.2.{rank + 1}" for rank in range(sparks)},
    }
    values = keys(path)
    assert values == expected
    assert not {"ENGRAM_PLACEMENT", "HOST_CACHE_PLACEMENT", "MAPPED_SCALE_PRELOAD_GIB", "ENGRAM_WARM"} & set(values)
    # Decision #306: StridedPLE configs retired with the deleted 1017 checkpoint;
    # v8 cards stay in retired history and engine serving support stays intact.
    assert not (EXAMPLES / f"v41-flash-strided-{profile}.config").exists()
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    assert not any(row["checkpoint"] == "wrldsuksgo2mars/DeepSeek-V4.1-Flash-1017-StridedPLE"
                   for row in published["cells"])
    retired_entry = next(entry for entry in published["retired"] if entry["name"] == f"v41-flash-strided-{profile}")
    assert retired_entry["release"] == "v8.0.0"
    assert retired_entry["config"] == f"examples/configs/v41-flash-strided-{profile}.config"
    assert_archived_config(retired_entry)
    v41_row, = [row for row in published["cells"]
                if (row["family"], row["checkpoint"]) == ("deepseek_v41", V41_FLASH_1214)]
    assert v41_row["checkpoint"] == V41_FLASH_1214
    assert v41_row["1rtx"]["status"] == v41_row["2rtx"]["status"] == "current"
    gate = json.loads((ROOT / GATE_KIT).read_text())
    gate_entry = next(entry for entry in gate["entries"] if entry["name"] == f"v41-flash-1214-{profile}")
    assert gate_entry["config"] == f"examples/configs/{name}"
    assert gate_entry["set"]["MODEL_ID"] == V41_FLASH_1214
    assert gate_entry["set"]["MODEL_REVISION"] == "8108c1f477ea07125394e8be834696f6f9b13cfe"
    assert not any(entry["name"] == f"v41-flash-strided-{profile}" for entry in gate["entries"])
    # WIP AOT scope derivation resolves 1214 offline without any local config.json via V41_RELEASES.
    spec = importlib.util.spec_from_file_location("wip_aot_scopes_v41_1214", ROOT / "scripts/lib/wip_aot_scopes.py")
    wip_scopes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wip_scopes)
    empty_hf = tmp_path / "empty-hf"
    empty_hf.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "absent-ns"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert wip_scopes.checkpoint_snapshot(values) is None
    assert wip_scopes.checkpoint_config(values) is None
    assert wip_scopes.model_id_format(values["MODEL_ID"]) == "fp8"
    family, scopes = wip_scopes.config_scopes(values)
    assert family == "deepseek_v41"
    assert scopes["CUTEAFD_WIP_V41_AOT"] == "ON"
    assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == ""
    assert scopes["CUTEAFD_WIP_SPARK_TP_ROLES"] == tp_role


@pytest.mark.parametrize("path", V41, ids=lambda p: p.name)
def test_v41_starting_config_passes_the_native_config_validation(path: Path, tmp_path: Path) -> None:
    """run.sh --dry-run's config stage: release_load_config validates every key, the
    topology and the rails before any image or host is touched."""
    hf = _hub(tmp_path)
    _pin_snapshots(hf, keys(path))
    staged = _with_real_hosts(path, tmp_path)
    result = subprocess.run(
        ["bash", "-euc", 'source scripts/lib/release-common.sh; [[ "$(release_config_family "$1")" == deepseek_v41 ]]; '
         'release_load_config "$1"; printf "%s\\n" "$SPARK_COUNT" "$RTX_GPUS" "$POOL_TOKENS" "$SPECULATOR"',
         "test", str(staged)], cwd=ROOT, env={**minimal_env(), "HF_HOME": str(hf)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    count, gpus, pool, dspark = result.stdout.split()
    assert (count, gpus, pool, dspark) == (keys(path)["SPARK_COUNT"], keys(path)["RTX_GPUS"], "auto", "dspark")


ERGO_MC_MIN = EXAMPLES / "ergo-exl3-k4-mc-min.config"
ERGO_CHECKPOINT = {"model_type": "ergo", "num_hidden_layers": 4, "num_dense_blocks": 1}


def _config_family(config: Path, hf: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in minimal_env().items() if key != "CUTEAFD_NAMESPACE_ROOT"}
    # An absent namespace: the family comes from HF_HOME alone, whatever this host mounts.
    env.update(HF_HOME=str(hf), CUTEAFD_NAMESPACE_ROOT=str(hf / "no-namespace"))
    return subprocess.run(
        ["bash", "-euc", 'source scripts/lib/release-common.sh; release_config_family "$@"', "test",
         str(config), *overrides], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


def _ergo_mc_hub(tmp_path: Path, revision: str, files: tuple[str, ...]) -> Path:
    hf = tmp_path / "hf"
    snapshot = hf / "hub" / f"models--{ERGO_MC.replace('/', '--')}" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for name in files:
        (snapshot / name).write_text(json.dumps(ERGO_CHECKPOINT))
    return hf


def test_config_family_reads_the_pinned_snapshot_for_the_selected_core_view(tmp_path: Path) -> None:
    pinned = keys(ERGO_MC_MIN)["MODEL_REVISION"]
    hf = _ergo_mc_hub(tmp_path, pinned, ("config.json", "config.k6.json", "config.k8.json"))
    for overrides in ((), ("CORE_VIEW=original",), ("CORE_VIEW=k6-compact",), ("CORE_VIEW=k8-compact",)):
        result = _config_family(ERGO_MC_MIN, hf, *overrides)
        assert (result.returncode, result.stdout, result.stderr) == (0, "ergo\n", ""), overrides
    # A launch's --set MODEL_REVISION names the snapshot detection reads.
    other = "d" * 40
    _ergo_mc_hub(tmp_path, other, ("config.k6.json",))
    shutil.rmtree(hf / "hub" / f"models--{ERGO_MC.replace('/', '--')}" / "snapshots" / pinned)
    result = _config_family(ERGO_MC_MIN, hf, f"MODEL_REVISION={other}", "CONCURRENCY=4")
    assert (result.returncode, result.stdout) == (0, "ergo\n"), result.stderr


@pytest.mark.parametrize("last_line", ["# final comment", "CORE_VIEW=k8-compact"])
def test_config_family_overrides_follow_a_last_line_without_a_newline(tmp_path: Path, last_line: str) -> None:
    pinned, other = keys(ERGO_MC_MIN)["MODEL_REVISION"], "d" * 40
    hf = _ergo_mc_hub(tmp_path, other, ("config.json", "config.k8.json"))
    config = tmp_path / "unterminated.config"
    config.write_text(f"MODEL_ID={ERGO_MC}\nMODEL_REVISION={pinned}\n{last_line}")
    result = _config_family(config, hf, f"MODEL_REVISION={other}")
    assert (result.returncode, result.stdout, result.stderr) == (0, "ergo\n", "")
    # The file's own last line still counts: it is not joined to the separator.
    (hf / "hub" / f"models--{ERGO_MC.replace('/', '--')}" / "snapshots" / other / "config.json").unlink()
    result = _config_family(config, hf, f"MODEL_REVISION={other}")
    if last_line.startswith("CORE_VIEW="):
        assert (result.returncode, result.stdout) == (0, "ergo\n"), result.stderr
    else:
        assert result.returncode == 2 and "has no config.json for CORE_VIEW=original" in result.stderr


def test_config_family_matches_the_loader_on_an_explicit_empty_revision(tmp_path: Path) -> None:
    """release_load_config pins the default checkpoint only when MODEL_REVISION is omitted;
    an explicit empty value resolves refs/main from the cache."""
    hf = tmp_path / "hf"
    root = hf / "hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017"
    cached = "c" * 40
    (root / "snapshots" / cached).mkdir(parents=True)
    (root / "snapshots" / cached / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(cached)
    for text in ("MODEL_REVISION=\n", "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017\nMODEL_REVISION=\n"):
        config = tmp_path / "empty-revision.config"
        config.write_text(text)
        result = _config_family(config, hf)
        assert (result.returncode, result.stdout, result.stderr) == (0, "deepseek_v41\n", ""), text
        result = _config_family(config, hf, "MODEL_REVISION=")
        assert (result.returncode, result.stdout) == (0, "deepseek_v41\n"), result.stderr
    # Omitted, the release pin applies and its snapshot is not cached here.
    config.write_text("SPARK_COUNT=0\n")
    result = _config_family(config, hf)
    assert result.returncode == 2 and "@1bae0e1088993b9b82de08f59de5be5a34e42170 is not in the cache" in result.stderr
    # An override of the empty value pins it again.
    config.write_text("MODEL_REVISION=\n")
    result = _config_family(config, hf, "MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170")
    assert result.returncode == 2 and "model snapshot is missing" in result.stderr


def test_config_family_refuses_a_missing_pinned_snapshot(tmp_path: Path) -> None:
    """#604: a pinned snapshot gone from the cache named no family but DeepSeek V4.1, and the
    launch then refused CORE_VIEW=k6-compact for deepseek_v41."""
    pinned = keys(ERGO_MC_MIN)["MODEL_REVISION"]
    other = "d3406adb" + "0" * 32
    hf = _ergo_mc_hub(tmp_path, other, ("config.json", "config.k6.json"))
    expected = hf / "hub" / f"models--{ERGO_MC.replace('/', '--')}" / "snapshots" / pinned
    for overrides in ((), ("CORE_VIEW=k6-compact",)):
        result = _config_family(ERGO_MC_MIN, hf, *overrides)
        assert result.returncode == 2 and result.stdout == "", result.stderr
        assert result.stderr == (
            f"cuteafd release: model snapshot is missing: {ERGO_MC}@{pinned} is not in the cache "
            f"(looked for {expected}); fetch it with: nest hf download {ERGO_MC} --revision {pinned}\n")
        assert "deepseek_v41" not in result.stdout + result.stderr


def test_config_family_refuses_a_snapshot_without_the_selected_view(tmp_path: Path) -> None:
    pinned = keys(ERGO_MC_MIN)["MODEL_REVISION"]
    hf = _ergo_mc_hub(tmp_path, pinned, ("config.json",))
    result = _config_family(ERGO_MC_MIN, hf)
    assert result.returncode == 2 and result.stdout == "", result.stderr
    missing = hf / "hub" / f"models--{ERGO_MC.replace('/', '--')}" / "snapshots" / pinned / "config.k6.json"
    assert f"{ERGO_MC}@{pinned} has no config.k6.json for CORE_VIEW=k6-compact (looked for {missing})" in result.stderr
    assert f"nest hf download {ERGO_MC} --revision {pinned}" in result.stderr
    assert "deepseek_v41" not in result.stdout + result.stderr
    result = _config_family(ERGO_MC_MIN, hf, "CORE_VIEW=original")
    assert (result.returncode, result.stdout) == (0, "ergo\n"), result.stderr


def test_config_family_never_guesses_deepseek_v41(tmp_path: Path) -> None:
    hf = tmp_path / "hf"
    hf.mkdir()
    # No config file.
    result = _config_family(tmp_path / "absent.config", hf)
    assert result.returncode == 2 and result.stdout == ""
    assert result.stderr == f"cuteafd release: configuration file not found: {tmp_path / 'absent.config'}\n"
    # No MODEL_ID: the release default checkpoint at its pinned revision, which must be present.
    bare = tmp_path / "bare.config"
    bare.write_text("SPARK_COUNT=0\n")
    result = _config_family(bare, hf)
    assert result.returncode == 2 and result.stdout == "", result.stderr
    assert ("model snapshot is missing: deepseek-ai/DeepSeek-V4.1-Flash-1017@"
            "1bae0e1088993b9b82de08f59de5be5a34e42170") in result.stderr
    root = hf / "hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    result = _config_family(bare, hf)
    assert (result.returncode, result.stdout) == (0, "deepseek_v41\n"), result.stderr
    # No MODEL_REVISION and no local refs/main: offline, the revision cannot be resolved.
    unpinned = tmp_path / "unpinned.config"
    unpinned.write_text(f"MODEL_ID={ERGO_MC}\n")
    result = subprocess.run(
        ["bash", "-euc", 'source scripts/lib/release-common.sh; release_config_family "$1"', "test", str(unpinned)],
        cwd=ROOT, env={**minimal_env(), "HF_HOME": str(hf), "CUTEAFD_NAMESPACE_ROOT": str(hf / "no-namespace"),
                       "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and result.stdout == "", result.stderr
    assert f"cannot determine the family of {ERGO_MC}: MODEL_REVISION is empty" in result.stderr
    # An unrecognized checkpoint names its own problem instead of falling back.
    pinned = keys(ERGO_MC_MIN)["MODEL_REVISION"]
    snapshot = _ergo_mc_hub(tmp_path / "unknown", pinned, ())
    config = snapshot / "hub" / f"models--{ERGO_MC.replace('/', '--')}" / "snapshots" / pinned / "config.k6.json"
    config.write_text(json.dumps({"model_type": "not_a_family"}))
    result = _config_family(ERGO_MC_MIN, snapshot)
    assert result.returncode == 2 and result.stdout == "", result.stderr
    assert "unsupported model_type 'not_a_family'" in result.stderr
    assert f"cannot determine the family of {ERGO_MC}@{pinned} from {config}" in result.stderr


def _representative_family_configs(paths: list[Path]) -> list[Path]:
    """One starting config per (model_type, speculator) so launch-subprocess checks stay fast."""
    seen: set[tuple[str, str]] = set()
    picked: list[Path] = []
    for path in paths:
        values = keys(path)
        model_type = CHECKPOINTS[values["MODEL_ID"]].get("model_type", "")
        key = (model_type, values.get("SPECULATOR", ""))
        if key not in seen:
            seen.add(key)
            picked.append(path)
    return picked


FAMILY_REPRESENTATIVE = _representative_family_configs(FAMILY)


@pytest.mark.parametrize("path", FAMILY_REPRESENTATIVE, ids=lambda p: p.name)
def test_family_starting_config_launches_through_run_family(path: Path, tmp_path: Path, launcher_capture) -> None:
    """run.sh dispatches to run-family.sh, which validates every key and prints the argv
    it would start (docker/ssh are stubs)."""
    result = launcher_capture((str(path), path.read_text()), lambda: _family_launch(tmp_path, path))
    launch = _coordinator(result)
    values = keys(path)
    sparks = int(values["SPARK_COUNT"])
    assert ("--peers " in launch) == (sparks > 0)
    assert result.stderr.count("cuteafd expertd-native") == sparks
    assert "--pool-tokens 0" in launch
    expected = {"dspark": "--dspark", "dflash2": "--draft", "mtp": "--mtp"}[values["SPECULATOR"]]
    assert expected in [flag.split()[0] for flag in _speculation(launch)], launch
    if "SERVED_MODEL_ID" in values:
        assert f"--model-id {values['SERVED_MODEL_ID']}" in launch


def _speculation(launch: str) -> list[str]:
    """The speculator part of a coordinator argv: every --draft*/--mtp/--dspark flag
    with its value."""
    tokens, picked = launch.split(), []
    for index, token in enumerate(tokens):
        if token in ("--mtp", "--dspark") or token.startswith("--draft"):
            value = tokens[index + 1] if index + 1 < len(tokens) else ""
            picked.append(token if value.startswith("--") else f"{token} {value}")
    return picked


@pytest.mark.parametrize("path", FAMILY_REPRESENTATIVE, ids=lambda p: p.name)
def test_family_starting_config_matches_the_launcher_defaults(path: Path, tmp_path: Path, launcher_capture) -> None:
    """Dropping the speculator and pool keys gives the same launch: the example and
    run-family.sh's bare defaults cannot drift."""
    keep = _coordinator(launcher_capture((str(path), path.read_text()), lambda: _family_launch(tmp_path / "example", path)))
    bare = _strip(path, tmp_path, SPECULATOR_KEYS + POOL_KEYS)
    default = _coordinator(_family_launch(tmp_path / "bare", bare))
    # Separate sandbox roots now remain visible at their original container paths.
    assert _speculation(keep.replace(str(tmp_path / "example"), "<root>")) == _speculation(
        default.replace(str(tmp_path / "bare"), "<root>"))
    assert _speculation(keep), keep
    assert re.findall(r"--pool-tokens \S+", keep) == re.findall(r"--pool-tokens \S+", default)


@pytest.mark.parametrize("path", V41, ids=lambda p: p.name)
def test_v41_starting_config_matches_the_launcher_defaults(path: Path, tmp_path: Path) -> None:
    """V4.1 runs through the release loader (run-family.sh's V4.1 section): its speculator key matches the loader
    default, and POOL_TOKENS is the one named exception (see POOL_EXCEPTIONS)."""
    values = keys(path)
    result = subprocess.run(
        ["bash", "-euc", 'source scripts/lib/release-common.sh; release_load_config "$1"; '
         'printf "%s=%s\\n" SPECULATOR "$SPECULATOR" POOL_TOKENS "$POOL_TOKENS"',
         "test", str(_strip(path, tmp_path, SPECULATOR_KEYS + POOL_KEYS))],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    defaults = dict(line.split("=", 1) for line in result.stdout.splitlines())
    for key in SPECULATOR_KEYS + POOL_KEYS:
        if key not in values:
            continue
        if ("deepseek_v41", key) in POOL_EXCEPTIONS:
            assert values[key] == POOL_EXCEPTIONS[("deepseek_v41", key)]
            assert defaults[key] == "", "V4.1 now defaults POOL_TOKENS; drop the exception"
        else:
            assert values[key] == defaults[key], key


@pytest.mark.parametrize("name", sorted(NEW_PUBLICATIONS))
def test_new_publications_preserve_pinned_recipe_layouts(name: str) -> None:
    path = EXAMPLES / name
    values = keys(path)
    if name.startswith("glm53-flash-exl3-k4-mc-mul1-"):
        # The MCG K4 recipes these were cut from left with their checkpoint (#1618),
        # so the full inherited layout is pinned explicitly here instead of self-comparing.
        minimum = name.endswith("-min.config")
        promoted = keys(ROOT / "cuteafd.config")
        expected = {
            "SPECULATOR": "dflash2",
            "SPECULATOR_MODEL_ID": "incoai/GLM-5.3-Flash-DFlash2",
            "POOL_TOKENS": "auto",
            "EXPERT_BACKEND": "spark" if minimum else "local",
            "VISION": "auto",
            "AUDIO": "auto",
            "RTX_GPUS": "1" if minimum else "2",
            "COORDINATOR_GPUS": "0" if minimum else "0,1",
            "SPARK_COUNT": "2" if minimum else "0",
            "COORDINATOR_DOCKER_INFERENCE": promoted["COORDINATOR_DOCKER_INFERENCE"],
            "SPARK_EXPERT_DOCKER_INFERENCE": promoted["SPARK_EXPERT_DOCKER_INFERENCE"],
        }
        if minimum:
            expected.update(
                SPARK_0_HOST="REPLACE-ME-spark-0",
                SPARK_1_HOST="REPLACE-ME-spark-1",
                SPARK_0_LANE_A="192.0.2.1",
                SPARK_1_LANE_A="192.0.2.2",
            )
    elif name.startswith("glm53-flash-exl3-k325-mc-"):
        expected = keys(EXAMPLES / name.replace("k325-mc-", "k4-mc-mul1-"))
    else:
        # The K4-v1 / Core-K6 recipes these were cut from left with their checkpoints
        # (#637), so the inherited layout is pinned here instead.
        expected = dict(values)
        minimum = name.endswith("-min.config")
        step5 = name.startswith("step5-")
        assert values["RTX_GPUS"] == ("1" if minimum else "2")
        assert values["SPARK_COUNT"] == (("3" if step5 else "4") if minimum else "6")
        assert values["EXPERT_BACKEND"] == "spark" and values["POOL_TOKENS"] == "auto"
        assert values["SPECULATOR"] == ("mtp" if step5 else "dflash2")
    publication = next((model, revision, doc) for stem, model, revision, doc in [
        ("glm53-flash-exl3-k4-mc-mul1-", "GLM-5.3-Flash-EXL3-K4-MC-MUL1",
         "1bca67feffab2747e0e489e571185bc06336ee26", "glm5_flash"),
        ("glm53-flash-exl3-k325-mc-", "GLM-5.3-Flash-EXL3-K3.25-MC",
         "175fb98fab962a07f9ec77d51c0f7505eb0091b6", "glm5_flash"),
        ("glm53-exl3-k4-mc-", "GLM-5.3-EXL3-K4-MC", "2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e", "glm5"),
        ("step5-exl3-k4-mc-", "Step-5-Preview-EXL3-K4-MC", "aedda90d25bd02bb6520bcaf88e06e6c9bc932c4", "step5"),
        ("muse-spark-exl3-k4-mc-", "Muse-Spark-Open-EXL3-K4-MC", "cc5dc2537083177e3f02ea0b2d9dfc179d40425c", "muse_spark"),
    ] if name.startswith(stem))
    model, revision, family_doc = publication
    expected.update(MODEL_ID="wrldsuksgo2mars/" + model, MODEL_REVISION=revision,
                    CORE_VIEW="original")
    assert values == expected
    assert not any(needle in path.read_text().lower() for needle in PRIVATE)
    assert re.search(rf"\./run\.sh --config examples/configs/{re.escape(name)} (?:--wip SLOT )?--dry-run", path.read_text())
    doc = ROOT / "docs/models" / (family_doc + ".md")
    assert f"../../examples/configs/{name}" in doc.read_text()
    assert f"({name})" in (EXAMPLES / "README.md").read_text()
    assert all(view in path.read_text() for view in ("k8-compact", "k6-compact"))
    matrix = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    assert name not in json.dumps(matrix["cells"]), "Unbenchmarked publications are not release cards"


def test_retired_ml4_release_scope_derives_offline_without_snapshot(tmp_path: Path) -> None:
    """#1370: retiring ML4 configs keeps release-scope derivation working offline without the checkpoint."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("ml4_release_scope", ROOT / "scripts/build/release-scope.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    env, entries = rs.derive(
        ROOT,
        ROOT / "scripts/bench/release-smoke-v7.json",
        scope="mistral_large4",
        environ={"HF_HOME": str(tmp_path), "HF_HUB_OFFLINE": "1", "CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "ns")},
    )
    assert [e["name"] for e in entries] == ["ml4-exl3-export-min", "ml4-exl3-export-max"]
    assert env["CUTEAFD_RELEASE_ML4_AOT"] == "ON"
    assert "ml4:exl3-k45" in env["CUTEAFD_RELEASE_EXPERT_FAMILIES"].split(";")
    counts = set(env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"].split(";"))
    assert counts == {"ml4=5", "ml4=6"}


def test_retired_hy4_flash_release_scope_derives_offline_without_snapshot(tmp_path: Path) -> None:
    """#1621: retiring Hy4-flash EXL3 configs keeps release-scope derivation working offline without the checkpoint."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("hy4f_release_scope", ROOT / "scripts/build/release-scope.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    env, entries = rs.derive(
        ROOT,
        ROOT / "scripts/bench/release-smoke-v7.json",
        scope="hy4_flash",
        environ={"HF_HOME": str(tmp_path), "HF_HUB_OFFLINE": "1", "CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "ns")},
    )
    names = [e["name"] for e in entries]
    for expected in (
        "hy4-flash-exl3-export-min",
        "hy4-flash-exl3-export-max",
        "hy4-flash-exl3-export-1rtx-1spark",
        "hy4-flash-exl3-export-1rtx-4spark",
    ):
        assert expected in names
    assert env["CUTEAFD_RELEASE_HY4F_AOT"] == "ON"
    experts = set(env["CUTEAFD_RELEASE_EXPERT_FAMILIES"].split(";"))
    assert "hy4f:exl3-k45-mul1" in experts
    counts = set(env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"].split(";"))
    assert {"hy4f=1", "hy4f=4", "hy4f:fitq=1", "hy4f:fitq=2", "hy4f:fitq=4"} <= counts


def test_retired_mia_v41_exl3_release_scope_derives_offline_without_snapshot(tmp_path: Path) -> None:
    """#1625: retiring Mia 2.9bpw config keeps V4.1 EXL3 release-scope derivation working offline without snapshots."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("v41_exl3_release_scope", ROOT / "scripts/build/release-scope.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    env, entries = rs.derive(
        ROOT,
        ROOT / "scripts/bench/release-smoke-v7.json",
        scope="v41-flash-1214-exl3-export-min,v41-flash-1214-exl3-export-max",
        environ={"HF_HOME": str(tmp_path), "HF_HUB_OFFLINE": "1", "CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "ns")},
    )
    assert [e["name"] for e in entries] == ["v41-flash-1214-exl3-export-min", "v41-flash-1214-exl3-export-max"]
    experts = set(env["CUTEAFD_RELEASE_EXPERT_FAMILIES"].split(";"))
    assert {"v41:exl3-k2p53-mul1", "v41_dspark:exl3-k34-mul1"} <= experts
    assert set(env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"].split(";")) == {"v41:exl3=2"}


@pytest.mark.parametrize("profile,rtx,sparks", [("min", "1", "2"), ("max", "2", "0")])
def test_ernie_configs_keep_measured_graph_auto_fit_defaults(profile, rtx, sparks):
    name = f"ernie55-flash-exl3-k4-mc-{profile}.config"
    expected = {
        "MODEL_ID": "wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC",
        "MODEL_REVISION": "09ff8d43b2f40f687082bb4b6e5eb316bc7ee423",
        "CORE_VIEW": "k6-compact",
        "RTX_GPUS": rtx, "SPARK_COUNT": sparks,
        "VISION": "off", "AUDIO": "off", "POOL_TOKENS": "auto",
    }
    if sparks == "2":
        for rank in range(2):
            expected[f"SPARK_{rank}_HOST"] = f"REPLACE-ME-spark-{rank}"
            expected[f"SPARK_{rank}_LANE_A"] = f"192.0.2.{rank+1}"
    else:
        expected["EXPERT_BACKEND"] = "local"
    # Exact set: omitting KV/drafter/graph/onboard/host keys deliberately tests the
    # public FP8/dSpark/measured graph/auto-onboarding/retained-host defaults.
    assert keys(EXAMPLES / name) == expected
    assert name in QUALIFICATION


@pytest.mark.parametrize("variant,model,revision,core_view", [
    ("mxfp4", "Amazon-FMR/Ergo", "746d7568105afa62f08e88f7632cef007897e1be", None),
    ("exl3-k4-mc", "wrldsuksgo2mars/Ergo-EXL3-K4-MC", "d3406adb334406347a1360670d5501c3f89fb84d", "k6-compact"),
])
@pytest.mark.parametrize("profile,rtx", [("min", "1"), ("max", "2")])
def test_ergo_qualification_configs_keep_auto_fit_defaults(variant, model, revision, core_view, profile, rtx):
    name = f"ergo-{variant}-{profile}.config"
    path = EXAMPLES / name
    text = path.read_text()
    assert not any(private in text for private in PRIVATE), name
    expected = {
        "MODEL_ID": model,
        "RTX_GPUS": rtx,
        "SPARK_COUNT": "6",
        "EXPERT_BACKEND": "spark",
        "VISION": "off",
        "AUDIO": "off",
        "POOL_TOKENS": "auto",
    }
    if revision is not None:
        expected["MODEL_REVISION"] = revision
    if core_view is not None:
        expected["CORE_VIEW"] = core_view
    for rank in range(6):
        expected[f"SPARK_{rank}_HOST"] = f"REPLACE-ME-spark-{rank}"
        expected[f"SPARK_{rank}_LANE_A"] = f"192.0.2.{rank + 1}"
    assert keys(path) == expected
    assert name in QUALIFICATION


def test_qualification_configs_exist_and_are_listed() -> None:
    assert QUALIFICATION <= {p.name for p in EXAMPLES.glob("*.config")}
    readme = (EXAMPLES / "README.md").read_text()
    for name in QUALIFICATION:
        assert f"({name})" in readme


@pytest.mark.parametrize("profile,rtx,gpus,placement", [
    ("min", "1", "0", None),
    ("max", "2", "0,1", "heads"),
])
def test_lfm3_configs_are_rtx_only_and_exported_by_release_builds(profile, rtx, gpus, placement) -> None:
    name = f"lfm3-1.7b-nvfp4-{profile}.config"
    path = EXAMPLES / name
    text = path.read_text()
    assert not any(private in text.lower() for private in PRIVATE), name
    assert f"./run.sh --config examples/configs/{name} --dry-run" in text
    expected = {
        "MODEL_ID": "LiquidAI/LFM3-1.7B-NVFP4",
        "MODEL_REVISION": "cfe4b5eabe33e828256f760f72c0af600ceff0ad",
        "GQA_KV_CACHE": "fp8",
        "SWA_KV_CACHE": "fp8",
        "VISION": "off",
        "AUDIO": "off",
        "EMBEDDING": "gpu",
        "POOL_TOKENS": "auto",
        "HOST_CACHE_BYTES": "auto",
        "EXPERT_BACKEND": "local",
        "RTX_GPUS": rtx,
        "COORDINATOR_GPUS": gpus,
        "SPARK_COUNT": "0",
        "COORDINATOR_DOCKER_INFERENCE": keys(ROOT / "cuteafd.config")["COORDINATOR_DOCKER_INFERENCE"],
    }
    if placement is not None:
        expected["ATTENTION_PLACEMENT"] = placement
    if rtx == "2":
        expected["SPECULATOR"] = "off"  # One RTX follows the default, which drafts (#1581).
    values = keys(path)
    assert values == expected
    assert "SPARK_EXPERT_DOCKER_INFERENCE" not in values
    assert not any(k.startswith("SPARK_") and k != "SPARK_COUNT" for k in values)
    assert name in QUALIFICATION
    assert "docs/models/lfm3.md" in text and "calibrated W4A4" in text and "92.78%" in text
    # Release builds export LFM3 from export-only recipes; v9 schedules 1x RTX TP1 only.
    release = json.loads((ROOT / "scripts/bench/release-smoke-v7.json").read_text())
    exports = {entry["config"]: entry["family"] for entry in release["export_only_entries"]}
    assert exports[f"examples/configs/{name}"] == "lfm3"
    assert not any(entry["family"] == "lfm3" for entry in release["entries"])
    matrix = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    lfm3_row, = [row for row in matrix["cells"] if row["family"] == "lfm3"]
    assert lfm3_row["checkpoint"] == LFM3_NVFP4
    assert lfm3_row["1rtx"]["status"] == "current" and lfm3_row["2rtx"]["status"] == "na"


# Settings that the Qwen4 MoE configs leave at the launcher's default.
REPEATED_DEFAULTS = {"CORE_VIEW", "GQA_KV_CACHE", "EMBEDDING", "POOL_TOKENS", "HOST_CACHE_BYTES", "ATTENTION_PLACEMENT"}


def test_qwen4_moe_v9_matrix_rows_and_fp8_configs() -> None:
    # #1170 retired the v9 MUL1 cards.
    # wide-rotation FITQp-K4 retired 2026-12-20 (#1033, #1030, Ask #327).
    # #735 retired the 4 one-time v9 rtx_vs_spark comparison pairs from the active matrix;
    # #1008 retired the MUL1 1rtx mc_views comparison row from the active matrix.
    # The FITQp-K3 cards left with their checkpoint (TJ 2026-12-18).
    matrix = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    rows = [row for row in matrix["cells"] if row["family"] == "qwen4_moe"]
    assert [row["checkpoint"] for row in rows] == [QWEN4_MOE_FP8, QWEN4_MOE_FITQ2_K3_CAL_V5]
    for column, suffix in (("1rtx", "1rtx-qwen4-35b-a3b-fp8-min"), ("2rtx", "2rtx-qwen4-35b-a3b-fp8-max")):
        assert rows[0][column]["status"] == "current"
        assert rows[0][column]["report"].startswith("benchmarks/qwen4_moe/") and rows[0][column]["report"].endswith(suffix)
    assert rows[1]["1rtx"]["status"] == rows[1]["2rtx"]["status"] == "current"
    assert not [study for study in matrix["mc_views"] if study["family"] == "qwen4_moe"]
    assert "rtx_vs_spark" not in matrix
    readme = (EXAMPLES / "README.md").read_text()
    qual_section = readme.split("## Families under qualification", 1)[1]
    expected_profiles = {
        "qwen4-35b-a3b-fp8-min.config": ("1", "0", "local"),
        "qwen4-35b-a3b-fp8-max.config": ("2", "0", "local"),
        "qwen4-35b-a3b-fp8-1rtx-1spark.config": ("1", "1", "spark"),
        "qwen4-35b-a3b-fp8-1rtx-6spark.config": ("1", "6", "spark"),
    }
    for name, (rtx, sparks, backend) in expected_profiles.items():
        path = EXAMPLES / name
        assert path.is_file(), name
        text = path.read_text()
        assert f"({name})" in qual_section, name
        for token in PRIVATE:
            assert token not in text, f"{name} contains private token {token}"
        values = keys(path)
        assert values["MODEL_ID"] == "Qwen/Qwen4-35B-A3B-FP8"
        assert values["MODEL_REVISION"] == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
        assert not REPEATED_DEFAULTS & values.keys(), name
        # Off only where the planner's automatic native MTP needs it (`qwen4_moe_non_bms_layout_qualified`, #557).
        assert values.get("DECODE_GRAPHS") == (None if name == "qwen4-35b-a3b-fp8-min.config" else "off"), name
        # The default path: DFlash2 on the qualified 1 RTX layout, the planner's auto elsewhere (#551).
        assert "SPECULATOR" not in values, name
        assert values["VISION"] == "off" and values["AUDIO"] == "off"
        assert values["RTX_GPUS"] == rtx and values["SPARK_COUNT"] == sparks
        assert values["EXPERT_BACKEND"] == backend
        if sparks != "0":
            assert values["RTX_EXPERT_LAYERS"] == "0"
            for rank in range(int(sparks)):
                assert values[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}"
                assert values[f"SPARK_{rank}_LANE_A"] == f"192.0.2.{rank + 1}"


@pytest.mark.parametrize("variant,size,rtx,model_id,revision", [
    ("4bpw", "min", "1", "wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5", "9fc4ad8bd871cad85a1e91be9756dcb5ef7ba9f8"),
    ("4bpw", "max", "2", "wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5", "9fc4ad8bd871cad85a1e91be9756dcb5ef7ba9f8"),
    ("4bpw", "1rtx-1spark", "1", "wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5", "9fc4ad8bd871cad85a1e91be9756dcb5ef7ba9f8"),
    ("k4", "min", "1", "wrldsuksgo2mars/Hy4.1-flash-FITQ2-K4", "8ab5aa979c8e5c3a5dc2fa8e96fd5f84f189be0f"),
])
def test_hy41_flash_fitq2_configs_pin_the_published_package(variant, size, rtx, model_id, revision) -> None:
    """#1237 / #1602 / #1625: the packages are published; release-scope.py knows the same revisions."""
    name = f"hy4.1-flash-fitq2-{variant}-{size}.config"
    text, values = (EXAMPLES / name).read_text(), keys(EXAMPLES / name)
    assert (values["MODEL_ID"], values["MODEL_REVISION"], values["RTX_GPUS"], values["SPARK_COUNT"]) == (
        model_id, revision, rtx, "1" if size == "1rtx-1spark" else "0")
    assert values["EXPERT_BACKEND"] == ("spark" if size == "1rtx-1spark" else "local")
    assert f"('{values['MODEL_ID']}', '{revision}')" in (ROOT / "scripts/build/release-scope.py").read_text()
    # It carries its own Engram tables.
    assert not {"FAMILY", "ENGRAM_MODEL_ID", "ENGRAM_PLACEMENT", "EXL3_DECODE"} & values.keys()
    tested = {
        ("4bpw", "min"): "Tested with this layout, text and native fq6 vision",
        ("4bpw", "max"): "Tested with this layout, text and native fq6 vision",
        ("4bpw", "1rtx-1spark"): "This layout is not tested yet",
        ("k4", "min"): "Tested with this layout, text and native fq6 vision",
    }
    assert tested[(variant, size)] in " ".join(text.replace("#", " ").split())
    if variant == "4bpw":
        for flag in (
            "CUTEAFD_WIP_FITQ_DENSE_CODES=fq5p5",
            "CUTEAFD_WIP_VISION_ATTENTION_AOT=ON",
            "CUTEAFD_WIP_FITQ2_VISION_AOT=ON",
        ):
            assert flag in text, f"{name} missing {flag}"
    assert f"({name})" in (EXAMPLES / "README.md").read_text()
    guide = (ROOT / "docs/models/hy4_flash.md").read_text()
    assert f"examples/configs/{name}" in guide and revision in guide
    if variant == "4bpw":
        for snippet in (
            "CUTEAFD_WIP_FITQ_DENSE_CODES=fq5p5 CUTEAFD_WIP_VISION_ATTENTION_AOT=ON CUTEAFD_WIP_FITQ2_VISION_AOT=ON",
            "39 of 42 rows",
            "0.0198",
            "0.0244",
        ):
            assert snippet in guide, f"docs/models/hy4_flash.md missing {snippet!r}"
    assert not [token for token in PRIVATE if token in text]


def test_glm54_configs_pin_the_published_packages() -> None:
    """#1210 / #1625: the pins here and in release-scope.py are the same."""
    published = {
        "2bpw": "7ca84673ccba6d65e125d8b5fe0998dc9a3d120e",
        "3.25bpw": "7b071cf34c70d23d9783f1adf40b6d1cd6ce5970",
        "K4": "56c2f29778262b091d4d3301fa5a3486037de7a3"}
    release_scope = (ROOT / "scripts/build/release-scope.py").read_text()
    layouts = {
        "2bpw-min": ("1", "0", 2),
        "2bpw-max": ("2", "0,1", 4),
        "3.25bpw-1rtx-4spark": ("1", "0", 4),
        "3.25bpw-max": ("2", "0,1", 4),
        "k4-max": ("2", "0,1", 4), "k4-1rtx-4spark": ("1", "0", 4)}
    readme = (EXAMPLES / "README.md").read_text().split("## Families under qualification", 1)[1]
    guide = (ROOT / "docs/models/glm54.md").read_text()
    assert {path.name for path in EXAMPLES.glob("*.config") if "GLM-5.4" in keys(path)["MODEL_ID"]} == {
        f"glm54-fitq2-{size}.config" for size in layouts}
    for size, (rtx, gpus, sparks) in layouts.items():
        name = f"glm54-fitq2-{size}.config"
        text, values = (EXAMPLES / name).read_text(), keys(EXAMPLES / name)
        bits = size.split("-")[0].replace("k4", "K4")
        package, revision = f"wrldsuksgo2mars/GLM-5.4-FITQ2-{bits}", published[bits]
        assert f"('{package}', '{revision}')" in release_scope, name
        # Every other setting stays at its default: INT8 core and experts, BF16 replies, the KV format, the drafter.
        assert values == {
            "MODEL_ID": package, "MODEL_REVISION": revision, "SPECULATOR": "auto",
            "VISION": "auto", "AUDIO": "off", "POOL_TOKENS": "auto", "HOST_CACHE_BYTES": "auto",
            "EXPERT_BACKEND": "spark", "RTX_GPUS": rtx, "COORDINATOR_GPUS": gpus, "SPARK_COUNT": str(sparks),
            **{f"SPARK_{rank}_HOST": f"REPLACE-ME-spark-{rank}" for rank in range(sparks)},
            **{f"SPARK_{rank}_LANE_A": f"192.0.2.{rank + 1}" for rank in range(sparks)},
            "COORDINATOR_DOCKER_INFERENCE": keys(ROOT / "cuteafd.config")["COORDINATOR_DOCKER_INFERENCE"],
            "SPARK_EXPERT_DOCKER_INFERENCE": keys(ROOT / "cuteafd.config")["SPARK_EXPERT_DOCKER_INFERENCE"]}, name
        words = " ".join(text.replace("#", " ").split())
        if bits == "K4":
            label = "Tested with this layout"
        elif size == "2bpw-min":
            label = "Awaiting qualification"
        else:
            label = "Release images from v10.0.0 on serve this package"
        assert label in words, name
        assert revision in guide, name
        assert f"({name})" in readme and f"examples/configs/{name}" in guide, name
        assert not [token for token in PRIVATE if token in text], name


@pytest.mark.parametrize("profile,count,devices", [("min", "1", "0"), ("max", "2", "0,1")])
def test_qwen4_moe_cal_v5_qualification(profile, count, devices) -> None:
    name = f"qwen4-35b-a3b-fitq2-k3-cal-v5-{profile}.config"
    assert name in QUALIFICATION
    assert keys(EXAMPLES / name) == {
        "MODEL_ID": "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5",
        "MODEL_REVISION": "20df8664d80b3b835c69abedce838dc501358ecf",
        "RTX_GPUS": count, "COORDINATOR_GPUS": devices, "SPARK_COUNT": "0",
    }
    assert not list(EXAMPLES.glob("qwen4-35b-a3b-*mul1*.config"))
    assert f"({name})" in (EXAMPLES / "README.md").read_text()
    assert f"../../examples/configs/{name}" in (ROOT / "docs/models/qwen4_moe.md").read_text()


@pytest.mark.parametrize("config,count", [
    ({"model_type": "deepseek_v41", "text_config": {"num_hidden_layers": 40}}, 40),
    ({"model_type": "deepseek_v4", "n_layers": 61}, 61),
    ({"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 48}}, 48),
    ({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
      "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 40,
                      "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10}}, 40),
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 78, "first_k_dense_replace": 3}, 75),
    ({"model_type": "glm5_next", "num_hidden_layers": 4,
      "layer_types": ["linear_attention"] * 4,
      "mlp_layer_types": ["sparse", "dense", "sparse", "dense"]}, 2),
    ({"model_type": "mimo_v2", "num_hidden_layers": 5, "moe_layer_freq": [0, 1, 0, 1, 1]}, 3),
    ({"model_type": "mimo_v2_flash", "num_hidden_layers": 48}, 47),
])
@pytest.mark.parametrize("value", ["auto", "all", "0"])
def test_checkpoint_onboarding_accepts_auto_all_and_counts(tmp_path, config, count, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    result = subprocess.run(["python3", str(ROOT / "scripts/lib/checkpoint-family.py"),
                             "--onboard", value, str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    # `all` stays unresolved; the engine resolves it from the checkpoint itself.
    assert result.stdout.strip() == value
    # The checkpoint's own routed-layer count is a valid exact pin; one more is
    # refused with that count.
    exact = subprocess.run(["python3", str(ROOT / "scripts/lib/checkpoint-family.py"),
                            "--onboard", str(count), str(path)], capture_output=True, text=True)
    assert exact.returncode == 0, exact.stderr
    assert exact.stdout.strip() == str(count)
    over = subprocess.run(["python3", str(ROOT / "scripts/lib/checkpoint-family.py"),
                           "--onboard", str(count + 1), str(path)], capture_output=True, text=True)
    assert over.returncode != 0
    assert f"checkpoint has {count} routed layers" in over.stderr
    bounded = subprocess.run(["bash", "-c", 'source "$1"; release_onboard "$2" test/model pinned',
                              "test", str(ROOT / "scripts/lib/release-common.sh"), value],
                             env={**minimal_env(), "HF_HOME": str(tmp_path / "hf")},
                             capture_output=True, text=True)
    # With no cached checkpoint, validate grammar without inventing a family limit.
    assert bounded.returncode == 0, bounded.stderr
    assert bounded.stdout.strip() == value


@pytest.mark.parametrize("value", ["-1", "max", "50%", "101%", "NaN%", "inf%", "half", "5x", ""])
def test_checkpoint_onboarding_rejects_invalid_grammar(value):
    result = subprocess.run(["python3", str(ROOT / "scripts/lib/checkpoint-family.py"),
                             "--onboard", value], capture_output=True, text=True)
    assert result.returncode != 0
    assert "RTX_EXPERT_LAYERS must be" in result.stderr


@pytest.mark.parametrize("name", sorted(FP8_EXAMPLES))
def test_mc_fp8_example_declares_only_activation_extras(name: str, tmp_path: Path) -> None:
    values = keys(EXAMPLES / name)
    assert values["CORE_VIEW"] == "fp8-compact"
    # MLA/FFN W8A8 are the default; the example opts KDA in as well.
    assert values["FP8_PREFILL"] == "mla,ffn,kda-in,kda-o"
    assert "GLM5_FLASH_FFN_FP8_PREFILL" not in values
    assert values["RTX_GPUS"] == "2" and values["SPARK_COUNT"] == "0"
    assert "GLM5_FLASH_FP8_HEAD" not in values and "GLM5_FLASH_KDA_FP8" not in values
    assert re.fullmatch("[0-9a-f]{40}", values["MODEL_REVISION"])
    from test_run_family_dispatch import _family_launch_result, _snapshot
    _snapshot(tmp_path / "hf", values["SPECULATOR_MODEL_ID"], {"model_type": "glmf_dflash"}, "draft-revision")
    result = _family_launch_result(tmp_path, GLMF, values["MODEL_ID"],
        "".join(f"{k}={v}\n" for k, v in values.items() if k not in ("MODEL_ID", "MODEL_REVISION")),
        extra_args=("--wip", "mc-fp8-test"), encoder_plan=LOCAL_PLAN)
    launch = _coordinator(result)
    assert "--core-view fp8-compact" in launch
    assert "CUTEAFD_FP8_PREFILL=mla,ffn,kda-in,kda-o" in launch


@pytest.mark.parametrize("name", sorted(V4_PREP))
def test_v4_candidate_config_contract(name: str, tmp_path: Path) -> None:
    path = EXAMPLES / name
    values = keys(path)
    text = path.read_text()
    assert f"./run.sh --config examples/configs/{name}" in text and "--dry-run" in text
    assert re.fullmatch("[0-9a-f]{40}", values["MODEL_REVISION"])
    assert not any(needle in text.lower() for needle in PRIVATE)
    assert "EXLR8_DENSE_FROM" not in values
    assert values["SPARK_COUNT"] == "0" and values["RTX_GPUS"] == "1"
    speculator = "off" if name.startswith("qwen35-9b") else "dspark"
    assert values["SPECULATOR"] == speculator
    from test_run_family_dispatch import _family_launch_result, _snapshot
    _snapshot(tmp_path / "hf", "RadixArk/Qwen3.8-27B-DSpark",
              {"speculators_model_type": "dspark"}, "85ef153be924f17ce4bf62726954eeaa4a73e854")
    launch_values = {k: v for k, v in values.items() if k not in ("MODEL_ID", "MODEL_REVISION")}
    result = _family_launch_result(tmp_path, CHECKPOINTS[values["MODEL_ID"]], values["MODEL_ID"],
        "".join(f"{k}={v}\n" for k, v in launch_values.items()),
        extra_args=("--wip", "dense-test"), encoder_plan=LOCAL_PLAN)
    launch = _coordinator(result)
    assert "serve-qwen35" in launch
    assert ("--draft " in launch) == (speculator == "dspark")
    assert "--peers " not in launch


def test_v4_matrix_card_set_and_retired_pins() -> None:
    v3 = json.loads((ROOT / "scripts/bench/release-smoke-v3.json").read_text())
    v4 = json.loads((ROOT / "scripts/bench/release-smoke-v4.json").read_text())
    entries = {entry["name"]: entry for entry in v4["entries"]}
    assert len(entries) == len(v4["entries"])
    for entry in v3["entries"]:
        if entry["name"].endswith("-5090") and entry["name"] != "qwen38-nvfp4-5090":
            candidate = {**entries[entry["name"]], "set": dict(entries[entry["name"]]["set"])}
            candidate["set"].pop("SPARK_EXPERT_DOCKER_INFERENCE", None)
            assert candidate == entry
    assert entries["qwen38-exl3-5090"]["set"]["SPARK_COUNT"] == "1"
    for name, gpus, sparks in [
        ("v4-flash-reference-tp4", 1, 4),
        ("kimi-k3-min", 1, 6), ("kimi-k3-max", 2, 6), ("step5-fp8-max", 2, 6),
        ("qwen38-27b-bf16-min", 1, 0),
        ("qwen38-27b-fp8-min", 1, 0), ("qwen35-9b-bf16-min", 1, 0),
        ("qwen38-27b-bf16-min-nospec", 1, 0), ("qwen38-27b-fp8-min-nospec", 1, 0),
    ]:
        assert len(entries[name]["gpus"]) == gpus
        assert len(entries[name]["sparks"]) == sparks
        assert entries[name]["set"]["SPARK_COUNT"] == str(sparks)
    dense = [entry for entry in v4["entries"] if entry["family"] == "qwen3_5"]
    assert {entry["name"]: entry["set"]["SPECULATOR"] for entry in dense} == {
        "qwen35-9b-bf16-min": "off", "qwen38-27b-bf16-min": "dspark",
        "qwen38-27b-fp8-min": "dspark", "qwen38-27b-bf16-min-nospec": "off",
        "qwen38-27b-fp8-min-nospec": "off"}
    for quant in ("bf16", "fp8"):
        base = entries[f"qwen38-27b-{quant}-min"]
        nospec = entries[f"{base['name']}-nospec"]
        assert nospec == {**base, "name": f"{base['name']}-nospec", "set": {
            **base["set"], "SPECULATOR": "off", "ADDR": nospec["set"]["ADDR"]}}
    assert "SPARK_EXPERT_DOCKER_INFERENCE" not in v4["defaults"]["set"]
    for entry in v4["entries"]:
        assert ("SPARK_EXPERT_DOCKER_INFERENCE" in entry["set"]) == bool(entry["sparks"])
    for entry in dense:
        assert "EXPERT_PORT" not in entry["set"]
        assert sum(other.get("set", {}).get("ADDR") == entry["set"]["ADDR"]
                   for other in v4["entries"]) == 1
    assert not any(name.startswith("qwen38-nvfp4") for name in entries)
    ml4_retired = [entry for entry in v4["retired"] if entry["name"] in {"ml4-exl3-min", "ml4-exl3-max"}]
    assert {entry["name"] for entry in ml4_retired} == {"ml4-exl3-min", "ml4-exl3-max"}
    for entry in ml4_retired:
        assert entry["release_note"] == "Core-K6 checkpoint retired 2026-11-12; replaced by Mistral-Large-4-EXL3-K4"
        assert not (ROOT / entry["config"]).exists()
        assert entry["release"] == "v5.0.0-rc1"
        assert (ROOT / entry["report"] / "report.json").is_file()
    retired = [entry for entry in v4["retired"] if entry not in ml4_retired]
    assert len(retired) == 21
    assert "glm53-exl3-max" not in {entry["name"] for entry in retired}
    assert {"qwen38-nvfp4-" + size for size in ("min", "max", "5090")} <= {e["name"] for e in retired}
    published = {entry["name"]: entry for entry in
                 json.loads((ROOT / "benchmarks/current-matrix.json").read_text())["retired"]}
    assert all(published.get(entry["name"], {}).get("report") == entry["report"] for entry in retired)
    v6 = json.loads((ROOT / V6).read_text())
    for entry in v6["retired"]:
        assert published[entry["name"]]["report"] == entry["report"]
    assert {entry["name"] for entry in v6["retired"]} - {entry["name"] for entry in retired} == {
        "v41-flash-reference-tp4", "glm53f-exl3-5090", "v4-flash-reference-tp4",
        "glm53-exlr8-a8-max", "qwen38-27b-bf16-min-nospec", "qwen38-27b-fp8-min-nospec",
        "glm53-exl3-min", "glm53-exl3-max", "glm53-exl3-k6core-min",
        "glm53-exl3-k6core-max", "step5-exl3-k6core-min", "step5-exl3-k6core-max",
        "muse-spark-exl3-min", "muse-spark-exl3-max",
        "glm53f-exl3-k6-5090", "glm53f-exl3-k6-min", "glm53f-exl3-k6-max",
        # v6 retirements.
        "kimi-k3-min", "glm53-exlr8-max", "glmf-exlr8-k4-min",
        "glm53f-exl3-min", "glm53f-exl3-max",
    }
    reports = [(path, json.loads(path.read_text())) for path in (ROOT / "benchmarks").glob("*/*/report.json")]
    for entry in retired:
        assert_archived_config(entry)
        report = json.loads((ROOT / entry["report"] / "report.json").read_text())
        assert report["profile"] == "smoke" and report["baseline"]
        build = report["server"]["build"]
        expected = build["release"] or f"v3 dev {report['created'][:10]}"
        assert entry["release"] == expected and entry["release_note"]
        assert "nearest" not in entry["release_note"].lower()
        if entry["name"] == "glm53f-exl3-v1":
            candidates = [d for _, d in reports if d["profile"] == "smoke" and
                          d["server"]["model"] == "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-v1"]
        else:
            candidates = [d for p, d in reports if d["profile"] == "smoke" and p.parent.name.endswith("-" + entry["name"])]
        assert report["created"] == max(d["created"] for d in candidates)


def test_glmf_mc_retired_checkpoint_configs_removed_and_history_preserved() -> None:
    retired_model = "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC"
    for name in (
        "glm53-flash-exl3-k4-mc-min.config", "glm53-flash-exl3-k4-mc-max.config",
        "glm53-flash-exl3-k4-mc-k6-min.config", "glm53-flash-exl3-k4-mc-k6-max.config",
        "glm53-flash-exl3-k4-mc-fp8-max.config",
    ):
        assert not (EXAMPLES / name).exists(), name
    comparisons = json.loads((ROOT / "scripts/bench/release-smoke-v51-mc-core-comparison.json").read_text())
    assert not any(entry["family"] == "glm5_flash" for entry in comparisons["entries"])
    assert not any(entry["family"] == "glm5_flash" for entry in comparisons["unsupported"])
    release = json.loads((ROOT / "scripts/bench/release-smoke-v5.json").read_text())
    assert not any(entry["set"].get("MODEL_ID") == retired_model for entry in release["entries"])
    old_model = "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6"
    assert not any(entry["set"].get("MODEL_ID") == old_model for entry in release["entries"])
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    assert not any(row["checkpoint"] == old_model for row in published["cells"])
    # TJ 2026-12-29 (#1625): GLM-5.3-Flash moves to FITQ2-4bpw-auto; MUL1 cards move to Retired.
    assert not any(row["checkpoint"] == retired_model for row in published["cells"])
    assert {row["checkpoint"] for row in published["cells"] if row["family"] == "glm5_flash"} == {GLMF_FITQ2_4BPW_AUTO}
    assert {"glmf-mc-mul1-k6-min", "glmf-mc-mul1-k6-max"} <= {entry["name"] for entry in published["retired"]}
    for size in ("min", "max"):
        retired = next(entry for entry in published["retired"] if entry["name"] == f"glmf-mc-k8-compact-{size}")
        assert_archived_config(retired)
        report = json.loads((ROOT / retired["report"] / "report.json").read_text())
        settings = {item["name"]: item["value"] for item in report["server"]["configuration"]["settings"]}
        assert settings["core-view"] == "k8-compact", size
    for suffix in ("5090", "min", "max"):
        retired = next(entry for entry in published["retired"] if entry["name"] == f"glm53f-exl3-k6-{suffix}")
        assert retired["release_note"] == "replaced by K4 MC original"
        assert_archived_config(retired)


@pytest.mark.parametrize("family,model,revision,sparks", [
    ("glm5", "GLM-5.3-EXL3-K4-MC", "2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e", 4),
    ("step5", "Step-5-Preview-EXL3-K4-MC", "aedda90d25bd02bb6520bcaf88e06e6c9bc932c4", 3),
])
def test_glm53_step5_mc_rollout_pins_original_and_separates_comparisons(
    family: str, model: str, revision: str, sparks: int,
) -> None:
    repo = "wrldsuksgo2mars/" + model
    release = json.loads((ROOT / "scripts/bench/release-smoke-v5.json").read_text())
    comparisons = json.loads((ROOT / "scripts/bench/release-smoke-v51-mc-core-comparison.json").read_text())
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    entries = [entry for entry in release["entries"] if entry["set"].get("MODEL_ID") == repo]
    assert len(entries) == 2
    assert {tuple(entry["gpus"]) for entry in entries} == {(1,), (0, 1)}
    retired_configs = {entry["config"] for entry in published["retired"]}
    for entry in entries:
        assert entry["config"] not in retired_configs
        config = keys(ROOT / entry["config"])
        assert config["MODEL_ID"] == repo and config["MODEL_REVISION"] == revision
        assert config["CORE_VIEW"] == "original"
        values = {**config, **entry["set"]}
        assert values["MODEL_REVISION"] == revision
        assert values["CORE_VIEW"] == "original"
        assert len(entry["sparks"]) == (sparks if len(entry["gpus"]) == 1 else 6)
        assert values["SPECULATOR"] == ("dflash2" if family == "glm5" else "mtp")
    compact = [entry for entry in comparisons["entries"] if entry["family"] == family]
    assert {entry["set"]["CORE_VIEW"] for entry in compact} == {"k8-compact", "k6-compact"}
    for entry in compact:
        assert entry["config"] not in retired_configs
        assert keys(ROOT / entry["config"])["MODEL_ID"] == repo
        assert entry["set"]["MODEL_ID"] == repo
        assert entry["set"]["MODEL_REVISION"] == revision
        assert entry["gpus"] == [0, 1] and len(entry["sparks"]) == 6
        assert entry["name"] not in {entry["name"] for entry in release["entries"]}
    unsupported = [entry for entry in comparisons["unsupported"] if entry["family"] == family]
    assert len(unsupported) == 1
    assert unsupported[0]["core_view"] == "fp8-compact"
    assert unsupported[0]["status"] == "na" and unsupported[0]["reason"]
    rows = [row for row in published["cells"] if row["checkpoint"] == repo]
    assert len(rows) == 1
    assert all(rows[0][column]["status"] in {"pending", "current"} for column in ("1rtx", "2rtx"))
    retired_models = {"wrldsuksgo2mars/" + name for name in (
        "GLM-5.3-EXL3-K4-v1", "GLM-5.3-EXL3-K4-Core-K6", "Step-5-Preview-EXL3-K4-Core-K6",
    )}
    assert not retired_models.intersection(row["checkpoint"] for row in published["cells"])
    assert not retired_models.intersection(entry["set"].get("MODEL_ID") for entry in release["entries"])
    for page in ("docs/models/" + family + ".md", "docs/mc-checkpoints.md", "docs/options.md"):
        assert model in (ROOT / page).read_text()
        assert revision in (ROOT / page).read_text()


def test_kimi_k31_mc_cards_keep_original_primary_and_k6_supplementary() -> None:
    model = "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC"
    revision = "1455b31b0acc53f36df916864fb541d9f536b3f8"
    release = json.loads((ROOT / "scripts/bench/release-smoke-v5.json").read_text())
    comparisons = json.loads((ROOT / "scripts/bench/release-smoke-v51-mc-core-comparison.json").read_text())
    regular = [entry for entry in release["entries"] if entry["set"].get("MODEL_ID") == model]
    assert [entry["name"] for entry in regular] == ["kimi-k31-mc-original-max"]
    assert regular[0]["set"]["CORE_VIEW"] == "original"
    compact = [entry for entry in comparisons["entries"] if entry["set"].get("MODEL_ID") == model]
    assert compact and all(entry["set"]["CORE_VIEW"] == "k6-compact" for entry in compact)
    assert "kimi-k31-mc-k6-compact-max" in {entry["name"] for entry in compact}
    for entry in regular + compact:
        values = keys(ROOT / entry["config"]) | entry["set"]
        assert entry["family"] == "kimi_k3"
        assert values["MODEL_REVISION"] == revision
        assert values["SPECULATOR"] == "off"
        assert values["POOL_TOKENS"] == "auto"
        assert values["MLA_KV_CACHE"] == "fp8"
        assert len(entry["sparks"]) == 6
        assert len(entry["gpus"]) == int(values["RTX_GPUS"])
    unsupported = [entry for entry in comparisons["unsupported"] if entry.get("checkpoint") == model]
    assert {entry["core_view"] for entry in unsupported} == {"k8-compact", "fp8-compact"}
    assert all(entry["status"] == "na" and "#1796" in entry["reason"] for entry in unsupported)
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    row, = [row for row in published["cells"] if row["checkpoint"] == model]
    assert row["family"] == "kimi_k3"
    # #855/#869: v9 main cards are K6 compact on both columns.
    assert row["1rtx"]["status"] == row["2rtx"]["status"] == "current"
    assert row["1rtx"]["report"].endswith("-kimi-k31-mc-k6-compact-min")
    assert row["2rtx"]["report"].endswith("-kimi-k31-mc-k6-compact-max")
    # TJ 2026-11-28: the Kimi K3.1 comparison study is retired; its last cards stay pinned.
    assert not [entry for entry in published["mc_views"] if entry["checkpoint"] == model]
    v7_compact = json.loads((ROOT / V7_COMPACT).read_text())
    retired = {entry["name"]: entry["report"] for entry in v7_compact["retired"]}
    for view in ("k6-compact", "fp8-compact"):
        assert retired[f"kimi-k31-mc-{view}-max"].endswith(f"-kimi-k31-mc-{view}-max")
    # TJ 2026-12-13 (#719): old Kimi K3 Core-K6 retires for v9; its v8.0.0 max card moves to Retired.
    assert not any(row["checkpoint"] == "wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6" for row in published["cells"])
    kimi_retired = next(entry for entry in published["retired"] if entry["name"] == "kimi-k3-max")
    assert kimi_retired["release"] == "v8.0.0" and (ROOT / kimi_retired["config"]).is_file()


def test_v10_release_cards_and_supplemental_roster() -> None:
    """#1625: locked v10 release-smoke roster, retirements, and supplemental comparisons."""
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    v10 = json.loads((ROOT / V10).read_text())
    v10_supp = json.loads((ROOT / V10_SUPPLEMENTAL).read_text())
    v7_compact = json.loads((ROOT / V7_COMPACT).read_text())

    # 31 rows, 54 active main cards; 4 supplemental comparison cards; zero MC compact views.
    assert len(published["cells"]) == 31
    active_main = sum(
        row[col]["status"] != "na"
        for row in published["cells"] for col in ("1rtx", "2rtx")
    )
    assert active_main == 54
    assert len(v10["entries"]) == 54
    assert len(v10_supp["entries"]) == 4
    assert published["mc_views"] == []
    assert v7_compact["entries"] == []
    assert "rtx_vs_spark" not in published

    # Retired checkpoints must not appear in active main cells or v10 smoke matrices.
    retired_models = {
        V41_FLASH_1214_EXL3_MIN,
        GLMF_MUL1,
        "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC",
        ERGO_MXFP4,
        HY4_MC,
        "wrldsuksgo2mars/Mistral-Large-4-EXL3-K4",
    }
    for row in published["cells"] + published["supplemental"]:
        assert row["checkpoint"] not in retired_models, row["checkpoint"]
        assert "exlr8" not in row["checkpoint"].lower(), row["checkpoint"]
        assert row["family"] != "mistral_large4"
    assert not (EXAMPLES / "v41-flash-1214-exl3-min.config").exists()
    assert v10["retired"] == published["retired"]

    # DeepSeek V4.1: official + Mia 2x RTX only + FITQ2 2.60bpw + FITQ2 3.25bpw.
    assert [row["checkpoint"] for row in published["cells"] if row["family"] == "deepseek_v41"] == [
        V41_FLASH_1214, V41_FLASH_1214_EXL3_MAX, V41_FITQ2_260, V41_FITQ2_325,
    ]
    mia_max, = [row for row in published["cells"] if row["checkpoint"] == V41_FLASH_1214_EXL3_MAX]
    assert mia_max["1rtx"]["status"] == "na"
    assert mia_max["2rtx"]["status"] == "current" and mia_max["2rtx"]["report"].endswith("-v41-flash-1214-exl3-max")
    # #1658: every V4.1 entry drafts with dSpark, the FITQ 2.0 ones with the official checkpoint's (the default source).
    v10_by_name = {entry["name"]: entry for entry in v10["entries"]}
    for name in (
        "v41-flash-1214-fitq2-2.60bpw-min",
        "v41-flash-1214-fitq2-2.60bpw-max",
        "v41-flash-1214-fitq2-3.25bpw-min",
        "v41-flash-1214-fitq2-3.25bpw-max",
        "v41-flash-1214-min", "v41-flash-1214-max", "v41-flash-1214-exl3-max",
    ):
        assert v10_by_name[name]["set"]["SPECULATOR"] == "dspark", name
        assert _effective(v10_by_name[name], v10)["SPECULATOR"] == "dspark", name
    for cfg_name in ("v41-flash-1214-min.config", "v41-flash-1214-max.config"):
        assert keys(EXAMPLES / cfg_name)["SPECULATOR"] == "dspark", cfg_name

    # Ling-3.3 2bpw is 2x RTX only and MUST use examples/configs/ling33-fitq2-2bpw-min.config (0 Sparks, #53480).
    ling2_entry = next(e for e in v10["entries"] if e["name"] == "ling33-fitq2-2bpw-max")
    assert ling2_entry["config"] == "examples/configs/ling33-fitq2-2bpw-min.config"
    assert ling2_entry["gpus"] == [0, 1] and ling2_entry["sparks"] == []
    assert ling2_entry["set"]["RTX_GPUS"] == "2" and ling2_entry["set"]["SPARK_COUNT"] == "0"
    ling2_row, = [row for row in published["cells"] if row["checkpoint"] == LING33_FITQ2_2]
    assert ling2_row["1rtx"]["status"] == "na" and ling2_row["2rtx"]["status"] == "current"

    # Ask #464 / #1625: Hy4.1-flash 4bpw v10 cards pin cal-v5 (matching example configs).
    hy41_rev = "9fc4ad8bd871cad85a1e91be9756dcb5ef7ba9f8"
    for profile in ("min", "max"):
        entry = next(e for e in v10["entries"] if e["name"] == f"hy4.1-flash-fitq2-4bpw-{profile}")
        assert entry["set"]["MODEL_ID"] == HY41_FITQ2_4 == keys(ROOT / entry["config"])["MODEL_ID"]
        assert entry["set"]["MODEL_REVISION"] == hy41_rev == keys(ROOT / entry["config"])["MODEL_REVISION"]
    hy41_row, = [row for row in published["cells"] if row["checkpoint"] == HY41_FITQ2_4]
    assert hy41_row["family"] == "hy4_flash"
    assert hy41_row["1rtx"]["status"] == hy41_row["2rtx"]["status"] == "current"

    # #1740: NemoChonk-Nano-95B FITQ 2.0 2.8bpw-auto runs local on 1x and 2x RTX (0 Sparks, VISION=auto).
    nano_fitq_rev = "d9014ea143c2160c2828ef3272be6edfbad21106"
    for profile, gpus in (("min", [1]), ("max", [0, 1])):
        entry = v10_by_name[f"nemochonk-nano-fitq2-2.8bpw-{profile}"]
        assert entry["family"] == "nemochonk"
        assert entry["config"] == f"examples/configs/nemochonk-nano-fitq2-2.8bpw-{profile}.config"
        assert entry["gpus"] == gpus and entry["sparks"] == []
        cfg = keys(ROOT / entry["config"])
        assert entry["set"]["MODEL_ID"] == NEMOCHONK_NANO_FITQ2_280 == cfg["MODEL_ID"]
        assert entry["set"]["MODEL_REVISION"] == nano_fitq_rev == cfg["MODEL_REVISION"]
        assert entry["set"]["EXPERT_BACKEND"] == "local" == cfg["EXPERT_BACKEND"]
        assert entry["set"]["VISION"] == "auto" == cfg["VISION"]
    nano_fitq_row, = [row for row in published["cells"] if row["checkpoint"] == NEMOCHONK_NANO_FITQ2_280]
    assert nano_fitq_row["family"] == "nemochonk"
    assert nano_fitq_row["1rtx"]["status"] == nano_fitq_row["2rtx"]["status"] == "pending"

    # Exact TJ #53406 / #1741 supplemental comparisons:
    # - Hy4.1-flash K4 vs 4bpw: 1x RTX ONLY (NO 2x RTX supplemental)
    # - GLM-5.4 2bpw & K4 vs 3.25bpw: 2x RTX max ONLY
    # - NemoChonk-Flash 2.75bpw vs 3.4bpw-no-zeros: 2x RTX ONLY
    supp_spec = [
        (r["family"], r["checkpoint"], r["compare_to"], r["spark_ranks"], "1rtx" if "1rtx" in r else "2rtx")
        for r in published["supplemental"]
    ]
    assert supp_spec == [
        ("hy4_flash", HY41_FITQ2_K4, HY41_FITQ2_4, 0, "1rtx"),
        ("glm54", GLM54_FITQ2_2, GLM54_FITQ2_325, 4, "2rtx"),
        ("glm54", GLM54_FITQ2_K4, GLM54_FITQ2_325, 4, "2rtx"),
        ("nemochonk", NEMOCHONK_FLASH_275, NEMOCHONK_FLASH_NO_ZEROS, 0, "2rtx"),
    ]
    supp_smoke = [
        (e["family"], e["set"]["MODEL_ID"], len(e["gpus"]), len(e["sparks"]))
        for e in v10_supp["entries"]
    ]
    assert supp_smoke == [
        ("hy4_flash", HY41_FITQ2_K4, 1, 0),
        ("glm54", GLM54_FITQ2_2, 2, 4),
        ("glm54", GLM54_FITQ2_K4, 2, 4),
        ("nemochonk", NEMOCHONK_FLASH_275, 2, 0),
    ]

    # Unique names, ports, valid 40-hex revisions, zero private tokens across v10 main + supplemental.
    names, addrs, expert_ports = set(), set(), set()
    for matrix in (v10, v10_supp):
        for entry in matrix["entries"]:
            assert entry["name"] not in names, entry["name"]
            names.add(entry["name"])
            assert (ROOT / entry["config"]).is_file(), entry["config"]
            values = _effective(entry, matrix)
            assert re.fullmatch(r"[a-f0-9]{40}", values["MODEL_REVISION"]), entry["name"]
            assert len(entry["gpus"]) == int(values["RTX_GPUS"]), entry["name"]
            assert values["COORDINATOR_GPUS"] == ",".join(map(str, entry["gpus"])), entry["name"]
            assert len(entry["sparks"]) == int(values["SPARK_COUNT"]), entry["name"]
            for rank, host in enumerate(entry["sparks"]):
                assert host == values[f"SPARK_{rank}_HOST"] == f"REPLACE-ME-spark-{rank}", entry["name"]
                assert values[f"SPARK_{rank}_LANE_A"] == f"192.0.2.{rank + 1}", entry["name"]
            assert values["ADDR"] not in addrs, entry["name"]
            addrs.add(values["ADDR"])
            if entry["sparks"]:
                assert values["EXPERT_PORT"] not in expert_ports, entry["name"]
                expert_ports.add(values["EXPERT_PORT"])
            assert values["MODEL_ID"] not in retired_models, entry["name"]
            assert "exlr8" not in values["MODEL_ID"].lower(), entry["name"]
    for rel in (V10, V10_SUPPLEMENTAL, V7_COMPACT, "benchmarks/current-matrix.json"):
        raw = (ROOT / rel).read_text().lower()
        assert not [tok for tok in PRIVATE if tok in raw], rel


def test_v10_active_matrix_has_zero_pending_or_incomplete_cards() -> None:
    """#1625 / #1733: every active v10 main + supplemental card is published, complete, and thinking-off."""
    published = json.loads((ROOT / "benchmarks/current-matrix.json").read_text())
    required_files = (
        "card.png", "card.svg", "panel-baseline.svg", "panel-configuration.svg",
        "panel-hardware.svg", "panel-shared_prefix.svg", "report.json", "report.svg",
    )
    pending: list[str] = []
    incomplete: list[str] = []
    thinking_always_on: list[str] = []
    checked = 0
    for kind, rows in (("main", published["cells"]), ("supplemental", published["supplemental"])):
        for row in rows:
            for col in ("1rtx", "2rtx"):
                cell = row.get(col)
                if not cell or cell["status"] == "na":
                    continue
                label = f"{kind}:{row['family']}:{row['checkpoint']}:{col}"
                if cell["status"] != "current":
                    pending.append(f"{label} ({cell['status']}: {cell.get('reason', '')})")
                    continue
                checked += 1
                report_dir = ROOT / cell["report"]
                missing = [fn for fn in required_files if not (report_dir / fn).is_file()]
                if missing:
                    incomplete.append(f"{label}: missing {missing}")
                    continue
                report = json.loads((report_dir / "report.json").read_text())
                release = (report.get("server", {}).get("build", {}).get("release") or "")
                if not release.startswith("v10.0.0"):
                    incomplete.append(f"{label}: non-v10 build {release!r}")
                bad_panels = [
                    f"{p.get('id')}={p.get('status')}"
                    for p in report.get("panels", []) if p.get("status") != "done"
                ]
                if bad_panels:
                    incomplete.append(f"{label}: panels {bad_panels}")
                if "thinking always on" in (report_dir / "card.svg").read_text().lower():
                    thinking_always_on.append(f"{label} ({release})")
    pending_docs = [
        f"docs/models/{family}.md"
        for family in sorted({row["family"] for row in published["cells"]})
        if any(line.startswith("| v10 |") and "| pending |" in line
               for line in (ROOT / f"docs/models/{family}.md").read_text().splitlines())
    ]
    issues: list[str] = []
    if pending:
        issues.append(f"{len(pending)} pending/placeholder active v10 cells:\n  " + "\n  ".join(pending))
    if checked + len(pending) != 57:
        issues.append(f"expected 57 active v10 cells (52 main + 5 supplemental), got {checked + len(pending)}")
    if incomplete:
        issues.append(f"{len(incomplete)} incomplete active v10 cards:\n  " + "\n  ".join(incomplete))
    if thinking_always_on:
        issues.append(
            f"{len(thinking_always_on)} active v10 cards predate #1733 thinking_off:\n  "
            + "\n  ".join(thinking_always_on)
        )
    if pending_docs:
        issues.append(f"model docs with pending v10 changelog rows: {pending_docs}")
    assert not issues, "\n".join(issues)


def test_launcher_capture_cache_keys_include_complete_config(launcher_capture):
    calls = []
    def run():
        calls.append(1)
        return subprocess.CompletedProcess([], 0, "ok", "captured")
    first = launcher_capture({"family": "fixture", "keys": {"CTX": 1}}, run)
    assert launcher_capture({"keys": {"CTX": 1}, "family": "fixture"}, run) is first
    assert launcher_capture({"family": "fixture", "keys": {"CTX": 2}}, run) is not first
    assert len(calls) == 2


def test_script_environment_owns_private_repositories_and_build_roots(fake_repo, tmp_build_root, no_live_cache, sim_cluster):
    assert fake_repo != ROOT and (fake_repo / ".git").is_dir()
    assert (fake_repo / "run.sh").is_file() and (fake_repo / "wip.sh").is_file()
    assert Path.home() == no_live_cache
    assert Path(os.environ["CUTEAFD_TEST_BUILD_ROOT"]) == tmp_build_root
    host = json.loads(sim_cluster.env()["CUTEAFD_TEST_HOST"])
    assert host["gpu_count"] == 2 and host["spark_count"] == 6
    assert host["gpu_bytes"] == 101_973_491_712


def test_plain_config_fallback_respects_config_priority_and_compact_views(tmp_path):
    revision = keys(ERGO_MC_MIN)["MODEL_REVISION"]
    hf = _ergo_mc_hub(tmp_path, revision, ("params.json",))
    result = _config_family(ERGO_MC_MIN, hf, "CORE_VIEW=original")
    assert result.returncode == 0 and result.stdout == "ergo\n"
    result = _config_family(ERGO_MC_MIN, hf)
    assert result.returncode == 2 and "has no config.k6.json" in result.stderr
    snapshot = hf / "hub" / f"models--{ERGO_MC.replace('/', '--')}" / "snapshots" / revision
    (snapshot / "config.json").write_text(json.dumps(DSV4))
    result = _config_family(ERGO_MC_MIN, hf, "CORE_VIEW=original")
    assert result.returncode == 0 and result.stdout == "deepseek_v4\n"


@pytest.mark.parametrize("variant,model_id,revision", [
    ("bf16", "meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"),
    ("fitq2-k6", "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6", "dddc184f6f81df09d9f4a95923267e6333ba10c9"),
])
@pytest.mark.parametrize("profile,rtx,gpus,placement", [
    ("min", "1", "0", None),
    ("max", "2", "0,1", "heads"),
])
def test_muse_glimmer_configs_are_rtx_only_and_linked(
    variant, model_id, revision, profile, rtx, gpus, placement, tmp_path, monkeypatch,
) -> None:
    import importlib.util

    name = f"muse-glimmer-1.5-30b-{variant}-{profile}.config"
    path = EXAMPLES / name
    assert path.is_file(), name
    text = path.read_text()
    assert name in QUALIFICATION
    assert not any(private in text.lower() for private in PRIVATE), name
    assert f"./run.sh --config examples/configs/{name} --dry-run" in text
    assert "docs/models/muse_glimmer.md" in text
    expected = {
        "MODEL_ID": model_id,
        "GQA_KV_CACHE": "i8",
        "SWA_KV_CACHE": "i8",
        "SPECULATOR": "dflash2",
        "SPECULATOR_MODEL_ID": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
        "SPECULATOR_MODEL_REVISION": "29586efd3008f8df8f0c6fd573ec283e3cd85e43",
        "VISION": "auto",
        "AUDIO": "off",
        "EMBEDDING": "gpu",
        "POOL_TOKENS": "auto",
        "HOST_CACHE_BYTES": "auto",
        "EXPERT_BACKEND": "local",
        "RTX_GPUS": rtx,
        "COORDINATOR_GPUS": gpus,
        "SPARK_COUNT": "0",
        "COORDINATOR_DOCKER_INFERENCE": keys(ROOT / "cuteafd.config")["COORDINATOR_DOCKER_INFERENCE"],
    }
    if revision is not None:
        expected["MODEL_REVISION"] = revision
    else:
        expected["FAMILY"] = "muse_glimmer"
    if placement is not None:
        expected["ATTENTION_PLACEMENT"] = placement
    values = keys(path)
    assert values == expected
    assert "SPARK_EXPERT_DOCKER_INFERENCE" not in values
    assert not any(k.startswith("SPARK_") and k != "SPARK_COUNT" for k in values)

    doc = (ROOT / "docs/models/muse_glimmer.md").read_text()
    assert f"../../examples/configs/{name}" in doc
    assert "Muse-Glimmer-1.5-30B-NVFP4-assistant" in doc
    assert "no-speculator Gate 4 exemption" not in doc
    assert "docs/models/muse_glimmer.md" in (ROOT / "README.md").read_text()
    examples_readme = (EXAMPLES / "README.md").read_text().split("## Families under qualification", 1)[1]
    assert f"({name})" in examples_readme

    # Every key in the config must be accepted by the launcher's muse_glimmer allowlist.
    key_list = " ".join(f"[{k}]=1" for k in values)
    check = subprocess.run(
        ["bash", "-euc",
         "source scripts/lib/release-common.sh; source scripts/lib/family-keys.sh; "
         f"declare -A cfg_file=({key_list}); "
         "release_reject_unused_keys muse_glimmer $(_family_allowed_keys muse_glimmer)"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert check.returncode == 0, check.stderr

    # Offline WIP AOT scope derivation resolves every Muse-Glimmer config cleanly.
    spec = importlib.util.spec_from_file_location("wip_aot_scopes_glimmer", ROOT / "scripts/lib/wip_aot_scopes.py")
    wip_scopes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wip_scopes)
    empty_hf = tmp_path / "empty-hf"
    empty_hf.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "absent-ns"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    family, scopes = wip_scopes.config_scopes(values)
    assert family == "muse_glimmer"
    assert scopes["CUTEAFD_WIP_SPARK_TP_ROLES"] == ""

    # BF16 min/max configs launch cleanly through run-family.sh with the real 4bc2b405 config.
    if variant == "bf16":
        from test_run_family_dispatch import _family_launch_result
        glimmer_cfg = json.loads((ROOT / "rust/crates/cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json").read_text())
        body = "".join(f"{k}={v}\n" for k, v in values.items() if k not in ("MODEL_ID", "MODEL_REVISION"))
        result = _family_launch_result(
            tmp_path / f"launch-{profile}", glimmer_cfg, model_id, body,
            extra_args=("--wip", "glimmer-test"),
            encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0,
                          "encoder_plan_hash": "ab" * 32,
                          "encoder": {"kind": {"kind": "rtx", "gpu": 0}}},
        )
        assert result.returncode == 0, result.stderr
        serve = next(line for line in result.stderr.splitlines() if "serve-muse-glimmer --snapshot" in line)
        assert ("--split-device 1" in serve) == (rtx == "2")
        assert "--draft " in serve and "--draft-kv-cache fp8" in serve
        assert "--tp2-dflash false" in serve
        assert "--vision rtx:0" in serve and "--audio off" in serve
        assert "cuteafd expertd-native" not in result.stderr
