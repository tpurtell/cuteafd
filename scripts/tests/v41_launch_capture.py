"""Run a launcher end to end against process-boundary stubs and record what it starts.

The DeepSeek V4.1 equivalence gate (#82) compares the coordinator and Spark
container argv, mounts and environment of the launcher before and after V4.1
moved into scripts/launch/run-family.sh. docker, nvidia-smi, curl, ss and nest
are stubs; ssh runs the remote script locally (with that host's HOME), so the
Spark `docker run` calls are recorded exactly as each host would issue them.
Only `docker run -d` (a serving container) is recorded.

  python3 scripts/tests/v41_launch_capture.py --write   # refresh the goldens

The goldens in scripts/tests/fixtures/v41-launch/ were first recorded from the
pre-#82 run.sh (V4.1's private path, 0fe78133); test_v41_shared_launcher.py
compares today's launcher with them, minus the intended additions it names.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from inspect import getsource
from launcher_sandbox import copy_tree, copy_launcher_shared_inputs, fake_deployment_memory_layout, fake_resolved_settings

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "scripts" / "tests" / "fixtures" / "v41-launch"
REVISIONS = {"deepseek-ai/DeepSeek-V4.1-Flash": "dba1be0a40aa45a94ad051997016db3960a90277",
             "deepseek-ai/DeepSeek-V4.1-Flash-1017": "1bae0e1088993b9b82de08f59de5be5a34e42170",
             "nvidia/DeepSeek-V4.1-Flash-NVFP4": "3431dde3247c13b5957f682b1e3c6fcae2566079"}
CHECKPOINTS = {"deepseek-ai/DeepSeek-V4.1-Flash": {"model_type": "deepseek_v41"},
               "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"model_type": "deepseek_v41"},
               "nvidia/DeepSeek-V4.1-Flash-NVFP4": {"model_type": "deepseek_v41",
                                                    "quantization_config": {"moe_quant_algo": "NVFP4"}}}
GPU_UUIDS = ("GPU-00000000-0000-0000-0000-000000000000", "GPU-11111111-1111-1111-1111-111111111111")
GPU_PCI = ("00000000:01:00.0", "00000000:02:00.0")
HOSTS = ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa")
# The archived V4.1 gate cards, as
# wip-cards.py generates their configs for a WIP arm.
LEGACY_KIT_CARDS = ("v41-flash-max", "v41-flash-min", "v41-flash-ref-tp4")
KIT_CARDS = LEGACY_KIT_CARDS + ("v41-flash-sim5090",)
EXAMPLES = ("deepseek-v41-mxfp4-max", "deepseek-v41-mxfp4-min")
# These captures predate the shared launcher; later cards have direct contract tests.
CASES = EXAMPLES + LEGACY_KIT_CARDS
WIP_SLOT = "gate"

# Every stub logs its argv as one JSON line; behavior is keyed on the arguments.
STUB = r'''#!/usr/bin/env python3
import json, os, sys, subprocess
from pathlib import Path
tool = Path(sys.argv[0]).name
args = sys.argv[1:]
log = os.environ["CAPTURE_LOG"]
host = os.environ.get("CAPTURE_HOST", "raptor")
def record(kind, value):
    with open(log, "a") as stream:
        stream.write(json.dumps([kind, host, value]) + "\n")
if tool == "ssh":
    # OpenSSH: options, host, then one command string run by the remote shell.
    rest = list(args)
    while rest and rest[0].startswith("-"):
        rest = rest[2:] if rest[0] in ("-o", "-F", "-p", "-i", "-l") else rest[1:]
    target, command = rest[0], " ".join(rest[1:])
    if command == "python3 -I -":
        print(json.dumps({"bytes": 124211863552, "boot_id": "fixture", "age_seconds": 0, "cached": False}))
        sys.exit(0)
    home = Path(os.environ["CAPTURE_ROOT"]) / "hosts" / target
    env = dict(os.environ, HOME=str(home), CAPTURE_HOST=target)
    env.pop("HF_HOME", None)
    stdin = None if "bash -s" in command or "python3 -" in command or sys.stdin.isatty() else subprocess.DEVNULL
    sys.exit(subprocess.run(["bash", "-c", command], env=env, stdin=stdin).returncode)
if tool == "nvidia-smi":
    joined = " ".join(args)
    if "topo" in joined:
        print("\tGPU0\tGPU1\nGPU0\tX\tOK\nGPU1\tOK\tX")
    elif "query-compute-apps" in joined:
        pass
    elif "index,uuid,pci.bus_id,memory.total,memory.free" in joined:
        for i in range(2):
            print(f"{i}, {UUIDS[i]}, {PCI[i]}, 97887, 97000")
    elif "index,uuid,pci.bus_id" in joined:
        selector = next(a.split("=", 1)[1] for a in args if a.startswith("--id="))
        i = PCI.index(selector) if selector in PCI else int(selector)
        print(f"{i}, {UUIDS[i]}, {PCI[i]}")
    elif "memory.total" in joined:
        print(97887)
    elif "memory.free" in joined:
        print(97000)
    else:
        print("0\n1")
    sys.exit(0)
if tool == "curl":
    # The native API advertises the launched checkpoint's id.
    served = os.environ.get("CAPTURE_SERVED_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
    print(json.dumps({"object": "list", "data": [{"id": served}, {"id": "test/model"}]}))
    sys.exit(0)
if tool in ("ss", "nest"):
    sys.exit(0)
if tool == "id":
    print({"-u": "1000", "-g": "1000", "-G": "1000 44", "-un": "test-user" if os.environ.get("CAPTURE_RELEASE") else "tj"}[args[0]])
    sys.exit(0)
if tool == "hostname":
    print("coordinator" if os.environ.get("CAPTURE_RELEASE") else "raptor")
    sys.exit(0)
if tool == "timeout":
    # Readiness probes a worker port: report it open.
    if any("/dev/tcp" in a for a in args):
        sys.exit(0)
    sys.exit(subprocess.run(args[1:]).returncode)
if tool == "docker":
    if args[:2] == ["run", "-d"]:
        record("run", args)
        print("container-id")
        sys.exit(0)
    if args and args[0] == "run" and "plan" in args:
        record("plan", args)
        ranks = os.environ["CAPTURE_SPARKS"]
        explicit = "--spark-ranks" in args
        if explicit:
            ranks = args[args.index("--spark-ranks") + 1]
        rows = args[args.index("--prefill-rows") + 1] if "--prefill-rows" in args else "0"
        family = os.environ.get("CAPTURE_FAMILY", "deepseek_v41")
        # The planner's fixed depth: three units of the reserve with Sparks.
        waves = 3 if int(ranks) else 1
        default_rows = 2752 if waves == 3 else 4096
        response = {"spark_ranks": int(ranks), "prefill_unit_rows": int(rows) or default_rows,
                    "prefill_waves": waves, "prefill_span_rows": (int(rows) or default_rows) * waves,
                    "prefill_reserve_rows": 8192,
                    "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []},
                    "encoder_plan_hash": "ab" * 32, "placement_supported": True, "fits": True}
        if "--deployment" in args:
            def value(flag, default=None):
                return args[args.index(flag) + 1] if flag in args else default
            gpus = int(value("--rtx", "1"))
            default_lanes = ("2" if gpus >= 2 else "1") if family == "deepseek_v41" else "1"
            decode_lanes = int(value("--decode-lanes", default_lanes))
            if family != "deepseek_v41" and decode_lanes != 1:
                sys.exit("unsupported --decode-lanes for " + family)
            if family == "deepseek_v41" and int(value("--concurrency", "16")) == 1:
                decode_lanes = 1
            response["decode_lanes"] = decode_lanes
            raw_decode_rows = value("--decode-rows", "auto")
            default_rows = 64
            if family == "deepseek_v41" and gpus == 1 and decode_lanes == 1:
                default_rows = min(128, max(64, int(value("--concurrency", "16")) * (int(value("--draft-length", "7")) + 1)))
            decode_rows = default_rows if raw_decode_rows in (None, "", "auto") else int(raw_decode_rows)
            if decode_rows < 1:
                sys.exit("DECODE_ROWS must be auto or a positive integer")
            if family == "deepseek_v41" and decode_rows > 256:
                sys.exit("deepseek_v41 supports DECODE_ROWS up to 256")
            if family == "glm5_flash" and decode_rows > (128 if int(value("--rtx", "1")) == 1 else 64):
                sys.exit("glm5_flash missing wide decode programs")
            if family == "minimax_m3" and decode_rows > 128:
                sys.exit("minimax_m3 supports DECODE_ROWS up to 128")
            if family == "muse_spark" and decode_rows > 128:
                sys.exit("muse_spark supports DECODE_ROWS up to 128")
            if family not in ("deepseek_v41", "glm5_flash", "minimax_m3", "muse_spark") and decode_rows > 64:
                sys.exit("unsupported DECODE_ROWS for " + family)
            response["decode_rows"] = decode_rows
            tp = int(ranks)
            if family in {"step5", "kimi_k3", "glm5", "glm5_flash", "deepseek_v4", "qwen4", "mimo_v2"}:
                # Mirror the planner (prefill_waves::depth): a fixed three units
                # of the reserve with Sparks, one without (TJ 2026-10-28).
                waves = int(value("--prefill-waves", "0")) or (1 if int(ranks) == 0 else 3)
                if family == "mimo_v2":
                    waves = 3
                unit = int(value("--prefill-rows", "0")) or {1: 4096, 2: 4096, 3: 2752, 4: 2048}[waves]
                span = int(value("--prefill-span-rows", "0")) or unit * waves
                if family == "mimo_v2":
                    span = 16384
                response.update(prefill_unit_rows=unit, prefill_waves=waves, prefill_slots=waves, prefill_span_rows=span)
            report = dict(response)
            if family == "glm5_flash":
                # This launch-ABI fixture chooses whole; real fit is covered by planner tests.
                report["tp2_dflash"] = value("--tp2-dflash", "false") == "true"
                requested = value("--replay-records", "own")
                resolved = ("shared" if int(value("--rtx", "1")) == 1
                    and int(value("--pool-tokens", "0")) == 0 and int(ranks) > 0 else "own") if requested == "auto" else requested
                report["replay_records"] = response["replay_records"] = resolved
            if family == "mimo_v2":
                report["prefill_lanes"] = response["prefill_waves"]
            response.update(resolved_settings=fake_resolved_settings(args, family, ranks), spark_expert_world=int(ranks), spark_roles=[dict(rank=i, experts=True, layers=[], encoder=response.get("encoder") if i == 0 else None, audio_encoder=None, drafter=None) for i in range(int(ranks))], version=1, family=family, executable=True, wip_launchable=True,
                report=report, spark_admission="coordinator_authoritative",
                launch={"family": family, "first_expert_layer": int(os.environ.get("CAPTURE_FIRST_LAYER", "0")),
                        "last_expert_layer": json.loads(os.environ.get("CAPTURE_LAST_LAYER", "null"))},
                topology={"tp": tp},
                artifact_requirements={"spark_tp_role": f"tp{tp}" if family == "deepseek_v41" and tp not in (0, 4) else None},
                speculator=value("--speculator"),
                admission={"kv_pool_size": value("--kv-pool-size"), "memory_policy": {}},
                peers=value("--deployment-peers", "").split(",")[:int(ranks)],
                # DeviceLayout.worker_budget_bytes excludes host reserve and the report's weight ceiling.
                memory_layout=fake_deployment_memory_layout(value("--rtx", "1"), ranks, value("--spark-memory-cap")))
        print(json.dumps(response))
        sys.exit(0)
    if args and args[0] == "run" and "--entrypoint" in args and "python3" in args:
        # The NVFP4 role check reads the image's TP manifest.
        sys.exit(0)
    if args and args[0] == "run" and "serve-native" in args and "--help" in args:
        print("--console-secret-file")
        sys.exit(0)
    if args and args[0] == "run":
        record("other-run", args)
        sys.exit(0)
    if args and args[0] == "exec" and "python3" in args:
        sys.stdin.read()
        print("tp2;tp3;tp6")
        sys.exit(0)
    if args and args[0] == "exec":
        sys.exit(0)
    if args and args[0] in ("inspect", "container") or args[:2] == ["container", "inspect"]:
        joined = " ".join(args)
        if args[:2] == ["container", "inspect"] and "-wip" in args[-1]:
            if "State.Running" in joined:
                print("true")
            sys.exit(0)
        if "State.Status" in joined:
            print("running")
            sys.exit(0)
        if "Destination" in joined:
            sys.exit(1)
        sys.exit(1)
    if args[:2] == ["image", "inspect"]:
        joined = " ".join(args)
        if "{{.Id}}" in joined:
            print("sha256:" + "0" * 64)
        elif "spark_tp_roles" in joined:
            print("tp2;tp3;tp6")
        elif "sparkinfer.revision" in joined:
            print(os.environ["CAPTURE_SPARKINFER"])
        elif "image.revision" in joined:
            print("engine-revision")
        elif "console-gate" in joined:
            print("1")
        sys.exit(0)
    if args and args[0] == "cp":
        src, dst = args[1], args[2]
        dst = Path(dst)
        if src.endswith("/.cuteafd-wip/."):
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("cuteafd", "libcuteafd_native.so", "PROGRAMS.json"):
                (dst / name).write_text(name)
        elif src.endswith("release-entrypoint.sh"):
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "release-entrypoint.sh").write_text("#!/bin/sh\n")
        elif src.endswith("third_party/sparkinfer"):
            (dst / "sparkinfer").mkdir(parents=True, exist_ok=True)
        elif src.endswith("sparkinfer.lock.json"):
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "sparkinfer.lock.json").write_text("{}")
        elif src.endswith("verify-sparkinfer-source.py"):
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "verify-sparkinfer-source.py").write_text("print('ok')\n")
        sys.exit(0)
    if args and args[0] == "logs":
        print("native worker bootstrap ready")
        print("vision encoder ready")
        sys.exit(0)
    if args and args[0] in ("info", "top", "pull", "rm", "stop", "ps"):
        sys.exit(0)
    sys.exit(0)
sys.exit(0)
'''


def stub_text() -> str:
    return STUB.replace("import json, os, sys, subprocess", getsource(fake_deployment_memory_layout) + "\n" + getsource(fake_resolved_settings) + "\nimport json, os, sys, subprocess").replace("UUIDS[i]", f"{list(GPU_UUIDS)!r}[i]").replace("PCI[i]", f"{list(GPU_PCI)!r}[i]") \
        .replace("PCI.index(selector) if selector in PCI", f"{list(GPU_PCI)!r}.index(selector) if selector in {list(GPU_PCI)!r}")


def kit_config(name: str, directory: Path) -> Path:
    """The base.config wip-cards.py generates for a gate-kit V4.1 card on a WIP arm."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wip_cards", ROOT / "scripts" / "bench" / "wip-cards.py")
    cards = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cards)
    matrix = json.loads((ROOT / "scripts/tests/fixtures/retired-gate-cards.json").read_text())
    entry = next(e for e in matrix["entries"] if e["name"] == name)
    entry = {**entry, "config": str(ROOT / entry["config"])}
    key = directory / "api-key"
    key.write_text("k" * 64 + "\n")
    key.chmod(0o600)
    arm = {"instance": "cap", "slot": WIP_SLOT}
    job = cards.generate(entry, "cand", arm, directory / "state", key, {}, set(), None, 1)
    config = Path(job["entry"]["config"])
    return config


def example_config(name: str, directory: Path) -> Path:
    """An example config with its documentation hosts replaced by the pool's."""
    text = (ROOT / "examples" / "configs" / f"{name}.config").read_text()
    for rank, host in enumerate(HOSTS):
        text = text.replace(f"REPLACE-ME-spark-{rank}", host).replace(f"192.0.2.{rank + 1}", f"10.55.0.{rank + 1}")
    config = directory / f"{name}.config"
    config.write_text(text)
    return config


def append_config(config: Path, lines: str) -> Path:
    """Append KEY=VALUE lines to a config the capture is about to launch.

    The launcher exits 2 when a line names a key that family never reads
    (`unused configuration key`). `capture` raises RuntimeError with that stderr.
    V4.1 has no KV-precision choice, so every KV cache key (`MLA_KV_CACHE`, ...) is one.
    """
    text = config.read_text()
    if text and not text.endswith("\n"):
        text += "\n"
    config.write_text(text + (lines if lines.endswith("\n") else lines + "\n"))
    return config


def release_checkpoint(family: str, model: str) -> dict:
    """Header fixtures select launch paths; no tensor/runtime proof is simulated."""
    if family == "deepseek_v41":
        return CHECKPOINTS[model]
    if family == "deepseek_v4":
        config = {"model_type": "deepseek_v4", "num_hidden_layers": 61,
                  "first_k_dense_replace": 1, "num_nextn_predict_layers": 1}
    elif family == "glm5":
        config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 78, "first_k_dense_replace": 3}
    elif family == "glm5_flash":
        config = {"model_type": "glm5_next", "num_hidden_layers": 45,
                  "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 42,
                  "layer_types": ["linear_attention"] * 45}
    elif family == "mimo_v2":
        config = {"model_type": "mimo_v2", "num_hidden_layers": 70,
                  "hidden_size": 6144 if "Pro" in model else 4096,
                  "moe_layer_freq": [0] * 3 + [1] * 67,
                  "quantization_config": {"store_dtype": "mxfp4"}}
    elif family == "qwen4":
        config = {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 48,
                  "mtp_num_hidden_layers": 1, "layer_types": ["linear_attention"] * 48}}
    else:
        raise ValueError(family)
    if "EXL3" in model or "tr3" in model:
        config["quantization_config"] = {"quant_method": "exl3"}
    elif "NVFP4" in model:
        config["quantization_config"] = {"quant_method": "modelopt", "moe_quant_algo": "NVFP4",
            "config_groups": {"group_0": {"weights": {"num_bits": 4}}}}
    return config


def normalize(value: str, root: Path) -> str:
    # The capture seeds the host power governor's directory (see capture()); the
    # recorded state path is the one a real gpu-powerd host mounts.
    value = value.replace(str(root / "gpu-powerd"), "/run/gpu-powerd")
    return value.replace(str(root / "namespace"), "/mnt/sparknest").replace(str(root), "<root>")


# Sources the launchers never read from the captured tree.
LAUNCHER_TREE_SKIP = ("rust", "native", "third_party", "python", "docs", "benchmarks", "assets", "quantization",
                      "set", "target")
# Caches and state that must never be copied at any depth.
LAUNCHER_TREE_NEVER = (".git", "peerswarm.state", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
                       ".ruff_cache", "node_modules")


def launcher_tree_ignore(launcher_root: Path):
    """copytree ignore for the captured launcher tree: tracked top-level entries only.

    A host's main checkout carries untracked state beside the source (peerswarm.state with
    kache and every build, a quant .venv, agent dot-dirs, notes). Copying it per xdist worker
    built 30-42 GB templates on maxq (#661). When git cannot list the checkout, the name
    patterns alone still keep caches and state out.
    """
    root = Path(launcher_root).resolve()
    try:
        listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
        tracked = {entry.split(b"/", 1)[0].decode() for entry in listed.split(b"\0") if entry}
    except (OSError, subprocess.CalledProcessError):
        tracked = None
    names_ignored = shutil.ignore_patterns(*LAUNCHER_TREE_SKIP, *LAUNCHER_TREE_NEVER)

    def ignore(directory, names):
        ignored = set(names_ignored(directory, names))
        if tracked and Path(directory).resolve() == root:
            ignored.update(name for name in names if name not in tracked)
        return ignored
    return ignore


def capture(launcher_root: Path, case: str, *, release_entry: dict | None = None,
            launcher_source: Path | None = None, dry_run: bool = False, site_hub: bool = False) -> dict:
    """Run LAUNCHER_ROOT/run.sh for one case; return the recorded serving containers.

    A non-zero exit (unknown key, unused key, bad value) raises RuntimeError
    with the launcher stderr.
    """
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temporary:
        root = Path(temporary)
        (root / "bin").mkdir()
        for tool in ("docker", "ssh", "nvidia-smi", "curl", "ss", "nest", "id", "hostname", "timeout"):
            path = root / "bin" / tool
            path.write_text(stub_text())
            path.chmod(0o755)
        coordinator_host = "coordinator" if release_entry else "raptor"
        home = root / "hosts" / coordinator_host
        home.mkdir(parents=True)
        namespace = root / "namespace"
        namespace.mkdir()
        if not site_hub:
            (namespace / "hf-home").symlink_to(root / "hf")
        hub = root / "hf" / "hub"
        checkpoints, revisions = dict(CHECKPOINTS), dict(REVISIONS)
        release_values = {}
        first, last = "0", "null"
        if release_entry:
            release_values = dict(line.split("=", 1) for line in
                (ROOT / release_entry["config"]).read_text().splitlines() if line and not line.startswith("#"))
            release_values.update(release_entry["set"])
            model = release_values["MODEL_ID"]
            revision = release_values["MODEL_REVISION"]
            checkpoint = release_checkpoint(release_entry["family"], model)
            checkpoints[model], revisions[model] = checkpoint, revision
            for key in ("SPECULATOR_MODEL_ID", "CHAT_TEMPLATE_FROM"):
                companion = release_values.get(key)
                if companion and companion != "off":
                    checkpoints.setdefault(companion, {"architectures": ["DFlash2DraftModel"]})
                    revisions.setdefault(companion, "companion-revision")
        for model, config in checkpoints.items():
            snapshot = hub / f"models--{model.replace('/', '--')}" / "snapshots" / revisions[model]
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text(json.dumps(config))
            if release_entry and model == release_values["MODEL_ID"]:
                described = subprocess.check_output([sys.executable, str(ROOT / "scripts/lib/checkpoint-family.py"),
                    str(snapshot / "config.json")], text=True).split()
                first, last = described[2], "null" if described[3] == "-1" else described[3]
            (hub / f"models--{model.replace('/', '--')}" / "refs").mkdir()
            (hub / f"models--{model.replace('/', '--')}" / "refs" / "main").write_text(revisions[model])
        capture_hosts = tuple(value for key, value in release_values.items() if key.startswith("SPARK_") and key.endswith("_HOST")) if release_entry else HOSTS
        for host in capture_hosts + (coordinator_host,):
            cache = root / "hosts" / host / ".cache" / "huggingface"
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "hub").symlink_to(hub)
        # The same launcher tree at a fixed path inside the root, so paths compare.
        repo = root / "repo"
        copy_tree(launcher_root, repo, symlinks=True, ignore=launcher_tree_ignore(launcher_root))
        (repo / "rust/crates/cuteafd-core/src").mkdir(parents=True)
        shutil.copy(launcher_root / "rust/crates/cuteafd-core/src/coordinator_programs.rs",
                    repo / "rust/crates/cuteafd-core/src/coordinator_programs.rs")
        copy_launcher_shared_inputs(launcher_root, repo)
        (repo / "third_party/sparkinfer").mkdir(parents=True)
        lock = json.loads((launcher_root / "third_party/sparkinfer.lock.json").read_text())
        (repo / "third_party/sparkinfer.lock.json").write_text(json.dumps(lock))
        (repo / "scripts/build").mkdir(parents=True, exist_ok=True)
        (repo / "scripts/build/verify-sparkinfer-source.py").write_text(
            f"import sys\nprint({lock['revision']!r}) if '--print-revision' in sys.argv else None\n")
        from launcher_sandbox import stub_cuda_capacity
        stub_cuda_capacity(repo / "scripts/lib/release-common.sh", 97887 * 2**20)
        if launcher_source:
            shutil.copy(launcher_source, repo / "scripts/launch/run-family.sh")
            (repo / "scripts/launch/run-family.sh").chmod(0o755)
        directory = root / "config"
        directory.mkdir()
        if release_entry:
            config = directory / f"{case}.config"
            config.write_text("".join(f"{key}={value}\n" for key, value in release_values.items()))
        else:
            config = kit_config(case, directory) if case in KIT_CARDS else example_config(case, directory)
        text = config.read_text()
        sparks = next(int(line.split("=", 1)[1]) for line in text.splitlines() if line.startswith("SPARK_COUNT="))
        values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#"))
        served = values.get("SERVED_MODEL_ID") or values.get("MODEL_ID") or "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        rtx = next(int(line.split("=", 1)[1]) for line in text.splitlines() if line.startswith("RTX_GPUS="))
        spec = root / "nvidia.yaml"
        spec.write_text("devices:\n" + "".join(f"  - name: {name}\n" for name in (*GPU_UUIDS, "0", "1", "all")))
        # A host power governor's state directory is mounted when it exists; seed
        # one so the recorded line carries the mount on every host (normalize).
        powerd = root / "gpu-powerd"
        powerd.mkdir()
        log = root / "log.jsonl"
        env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(home), "HF_HOME": str(root / "hf"),
               "CUTEAFD_NAMESPACE_ROOT": str(namespace), "CAPTURE_LOG": str(log), "CAPTURE_ROOT": str(root), "CAPTURE_HOST": coordinator_host,
               "CAPTURE_SPARKS": str(sparks), "CAPTURE_SPARKINFER": lock["revision"],
               "CAPTURE_FAMILY": release_entry["family"] if release_entry else "deepseek_v41",
               "CAPTURE_EXL3": "1" if checkpoints.get(values.get("MODEL_ID", served), {}).get("quantization_config", {}).get("quant_method") == "exl3" else "0",
               "CAPTURE_FIRST_LAYER": first, "CAPTURE_LAST_LAYER": last, "CAPTURE_RELEASE": "1" if release_entry else "",
               "CAPTURE_SERVED_MODEL": served,
               "CUTEAFD_CDI_CHECK": "on", "CUTEAFD_CDI_SPECS": str(spec),
               "CUTEAFD_GPU_POWERD_DIR": str(powerd),
               "CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS": "30", "TMPDIR": str(root),
               "LANG": "C.UTF-8", "USER": "test-user" if release_entry else "tj", "LOGNAME": "test-user" if release_entry else "tj"}
        args = ["--config", str(config), "--dry-run" if dry_run else "--restart"]
        if case in KIT_CARDS:
            args += ["--wip", WIP_SLOT]
        result = subprocess.run(["bash", str(repo / "run.sh"), *args], cwd=repo, env=env,
                                capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        if result.returncode:
            raise RuntimeError(f"{case}: launcher exited {result.returncode}\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}")
        runs, plans = [], []
        for line in log.read_text().splitlines() if log.exists() else []:
            kind, host, value = json.loads(line)
            if kind == "run":
                runs.append({"host": host, "argv": [normalize(v, root) for v in value]})
            elif kind == "plan":
                plans.append([normalize(v, root) for v in value])
        # Spark workers start in parallel: order by host, coordinator first.
        runs.sort(key=lambda run: (run["host"] != coordinator_host, run["host"]))
        return {"case": case, "containers": runs, "plans": plans}


def namespace_launch_contract(run: dict) -> dict:
    """Apply the explicit full-namespace migration to an old parsed capture."""
    run["env"]["HF_HOME"] = "/mnt/sparknest/hf-home"
    run["mounts"] = sorted("/mnt/sparknest:/mnt/sparknest:ro" if mount.endswith(":/hf/hub:ro")
                           else mount for mount in run["mounts"])
    run["command"] = [value.replace("/hf/hub/", "<root>/hf/hub/") for value in run["command"]]
    return run


def parse_run(argv: list[str]) -> dict:
    """A `docker run -d` argv as {options, env, mounts, image, command}, order-free where Docker is."""
    options, env, mounts = [], {}, []
    flags_with_value = {"--name", "--restart", "--gpus", "--network", "--ipc", "--ulimit", "--device",
                        "--security-opt", "--user", "--group-add", "--entrypoint", "--stop-signal",
                        "--stop-timeout", "--label", "--mount"}
    index = 2
    while index < len(argv):
        token = argv[index]
        if token == "-e":
            key, _, value = argv[index + 1].partition("=")
            env[key] = value
            index += 2
        elif token == "-v":
            mounts.append(argv[index + 1])
            index += 2
        elif token == "--mount":
            mounts.append("mount:" + argv[index + 1])
            index += 2
        elif token in flags_with_value:
            options.append(f"{token} {argv[index + 1]}")
            index += 2
        elif token.startswith("-"):
            options.append(token)
            index += 1
        else:
            break
    return {"options": sorted(options), "env": env, "mounts": sorted(mounts), "image": argv[index],
            "command": argv[index + 1:]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--launcher", type=Path, default=ROOT, help="checkout whose run.sh to record")
    parser.add_argument("--write", action="store_true", help="write the goldens")
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args()
    for case in args.case or CASES:
        result = capture(args.launcher.resolve(), case)
        text = json.dumps(result, indent=1) + "\n"
        if args.write:
            FIXTURES.mkdir(parents=True, exist_ok=True)
            (FIXTURES / f"{case}.json").write_text(text)
            print(f"wrote {case}: {len(result['containers'])} containers")
        else:
            sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
