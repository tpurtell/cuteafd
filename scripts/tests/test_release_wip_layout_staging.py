"""Regression tests for #569: safe WIP staging and non-mutating --dry-run.

Verifies that:
1. --dry-run (non-V4.1 and DeepSeek V4.1, including remote Spark preflight)
   never creates, deletes, or modifies anything under caches/wip-run/ and cleans
   up its private ephemeral staging directory on exit (both success and error).
2. release_stage_wip_layout publishes immutable content-addressed directories
   (serve-<inst>@<16hex>) via atomic rename without deleting or overwriting
   existing staged layouts in place across repeated, modified, chmod-only, or
   concurrent calls; fails closed without mutating corrupted existing targets
   (both initial check and concurrent-publish EEXIST/ENOTEMPTY fallback).
3. Remote Spark staging scripts (non-V4.1 STAGE and DeepSeek V4.1 REMOTE)
   publish immutable directories, strictly require a single valid
   WIP_STAGED_LAYOUT_SLOT receipt before starting any worker, and label WIP
   worker containers with io.cuteafd.serving.instance.
4. Launching never prunes sibling layouts (zero launch-time delete race by
   construction); scripts/dev/cache-gc handles idle content-addressed layouts.
5. scripts/bench/wip-cards.py stop_memory_worker accepts legacy and verified
   content-addressed mounts while preventing legacy-vs-hashed instance
   collisions (e.g. foo vs foo-0123456789abcdef) and refusing foreign workers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import pytest

from launcher_sandbox import (
    DOCKER_STARTED_CONTAINER,
    copy_input,
    fake_deployment_memory_layout,
    fake_gpus,
    fake_nvidia_smi,
    serialized_stub_log,
    stub_cuda_capacity,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "scripts/lib/release-common.sh"
CACHE_GC = ROOT / "scripts/dev/cache-gc"
WIP_CARDS = ROOT / "scripts/bench/wip-cards.py"


def _load_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def _make_wip_slot(
    wip_root: Path,
    slot: str,
    role: str = "coordinator",
    *,
    entrypoint_body: str = "#!/usr/bin/env bash\n# v1\nexec \"$@\"\n",
    native_bytes: bytes = b"ELF-fake-native-v1\n",
    programs_json: str = '{"programs": []}\n',
    verify_ok: bool = True,
) -> Path:
    ws = wip_root / "slots" / slot / role / "workspace"
    art = ws / ".cuteafd-wip"
    art.mkdir(parents=True, exist_ok=True)
    cuteafd = art / "cuteafd"
    cuteafd.write_text("#!/usr/bin/env bash\nexit 0\n")
    cuteafd.chmod(0o755)
    (art / "libcuteafd_native.so").write_bytes(native_bytes)
    (art / "PROGRAMS.json").write_text(programs_json)
    docker_dir = ws / "docker"
    docker_dir.mkdir(parents=True, exist_ok=True)
    ep = docker_dir / "release-entrypoint.sh"
    ep.write_text(entrypoint_body)
    ep.chmod(0o755)
    sp = ws / "third_party" / "sparkinfer"
    sp.mkdir(parents=True, exist_ok=True)
    (sp / "marker.txt").write_text("sparkinfer-fixture\n")
    (ws / "third_party" / "sparkinfer.lock.json").write_text(
        json.dumps({"revision": "test-pin", "ok": verify_ok}) + "\n"
    )
    sb = ws / "scripts" / "build"
    sb.mkdir(parents=True, exist_ok=True)
    verifier = sb / "verify-sparkinfer-source.py"
    verifier.write_text(
        "import json, pathlib, sys\n"
        "lock = pathlib.Path(sys.argv[sys.argv.index('--lock') + 1])\n"
        "data = json.loads(lock.read_text())\n"
        "if not data.get('ok', True):\n"
        "    sys.stderr.write('sparkinfer verification failed\\n')\n"
        "    sys.exit(2)\n"
        "print('verified SparkInfer revision=' + data.get('revision', 'test-pin'))\n"
    )
    return ws


def _seed_live_layout(layout_dir: Path, sentinel_text: str = "live-sentinel-v0\n") -> dict[str, tuple[int, int, int, int]]:
    """Create a realistic staged layout directory and return {rel: (dev, ino, mtime_ns, mode)}."""
    for sub in ("bin", "lib", "share", "source/third_party"):
        (layout_dir / sub).mkdir(parents=True, exist_ok=True)
    (layout_dir / "bin/cuteafd").write_text("#!/usr/bin/env bash\nexit 0\n")
    (layout_dir / "bin/cuteafd").chmod(0o755)
    (layout_dir / "lib/libcuteafd_native.so").write_bytes(b"live-native\n")
    (layout_dir / "share/release-entrypoint.sh").write_text("#!/usr/bin/env bash\n# live\nexec \"$@\"\n")
    (layout_dir / "share/release-entrypoint.sh").chmod(0o755)
    (layout_dir / "share/LIVE_SENTINEL").write_text(sentinel_text)
    (layout_dir / "source/third_party/sparkinfer.lock.json").write_text('{"revision":"live"}\n')
    return _snapshot_tree(layout_dir)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int, int]]:
    snap: dict[str, tuple[int, int, int, int]] = {}
    for cur, dirs, files in os.walk(root):
        dirs.sort()
        files.sort()
        cur_p = Path(cur)
        rel = "." if cur_p == root else str(cur_p.relative_to(root))
        st = cur_p.lstat()
        snap[rel] = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_mode)
        for name in files:
            fp = cur_p / name
            fst = fp.lstat()
            snap[str(fp.relative_to(root))] = (fst.st_dev, fst.st_ino, fst.st_mtime_ns, fst.st_mode)
    return snap


def _stage_via_common(
    cache_root: Path,
    wip_root: Path,
    slot: str,
    layout_base: Path,
    *,
    role: str = "coordinator",
    container: str = "cuteafd-coordinator-wip-absent",
    extra_bin: Path | None = None,
    ephemeral: bool = False,
    tmpdir: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        **minimal_env(),
        "CUTEAFD_CACHE_ROOT": str(cache_root),
        "WIP_ROOT": str(wip_root),
    }
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)
    if extra_bin is not None:
        env["PATH"] = f"{extra_bin}:{env['PATH']}"
    if ephemeral:
        body = (
            'set -euo pipefail\n'
            'source "$1"\n'
            'release_stage_wip_ephemeral "$2" "$3" "$4"\n'
            'printf "LAYOUT=%s\\n" "$RELEASE_WIP_LAYOUT"\n'
        )
        args = ["bash", "-c", body, "test", str(COMMON), container, slot, role]
    else:
        body = (
            'set -euo pipefail\n'
            'source "$1"\n'
            'release_stage_wip_layout "$2" "$3" "$4" "$5"\n'
            'printf "LAYOUT=%s\\nDIGEST=%s\\n" "$RELEASE_WIP_LAYOUT" "$RELEASE_WIP_LAYOUT_DIGEST"\n'
        )
        args = ["bash", "-c", body, "test", str(COMMON), container, slot, role, str(layout_base)]
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=60)


def _parse_kv(stdout: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def _make_stub_docker(bin_dir: Path, *, inspect_fail: bool = True, ps_stdout: str = "", mounts: list[str] | None = None) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    mounts_text = "\\n".join(mounts or [])
    script = (
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        f'  container) exit {1 if inspect_fail else 0} ;;\n'
        '  ps)\n'
        f'    printf "%b" {shlex.quote(ps_stdout)}\n'
        '    exit 0 ;;\n'
        '  inspect)\n'
        f'    printf "%b" {shlex.quote(mounts_text + ("\\n" if mounts_text else ""))}\n'
        '    exit 0 ;;\n'
        '  *) exit 0 ;;\n'
        'esac\n'
    )
    path = bin_dir / "docker"
    path.write_text(script)
    path.chmod(0o755)


def _setup_launcher_sandbox(
    tmp_path: Path,
    *,
    family: str = "qwen4",
    spark_count: int = 0,
    slot: str = "slot-569",
    instance: str = "inst569",
    wip_instance: str = "w569",
    execute_remote_stage: bool = False,
) -> dict[str, Path]:
    repo = tmp_path / "repo"
    for sub in ("scripts/launch", "scripts/lib", "scripts/build", "docker"):
        (repo / sub).mkdir(parents=True, exist_ok=True)
    for rel in (
        "scripts/launch/run-family.sh",
        "scripts/launch/preflight-native-media.py",
        "scripts/launch/preflight-fp8-bf16.py",
        "scripts/launch/preflight-spark-packages.py",
        "scripts/launch/spark-memory-probe.py",
        "scripts/lib/checkpoint-family.py",
        "scripts/lib/release-common.sh",
        "scripts/lib/cdi-gpus.sh",
        "scripts/lib/coordinator-gpus.py",
    ):
        copy_input(ROOT / rel, repo / rel)
    stub_cuda_capacity(repo / "scripts/lib/release-common.sh", 96 << 30)
    (repo / "scripts/build/verify-sparkinfer-source.py").write_text("print('test-pin')\n")
    (repo / "docker/seccomp-code-bench.json").write_text("{}\n")

    native_v41 = family == "deepseek_v41"
    if native_v41:
        prog = Path("rust/crates/cuteafd-core/src/coordinator_programs.rs")
        (repo / prog.parent).mkdir(parents=True, exist_ok=True)
        copy_input(ROOT / prog, repo / prog)

    hf = tmp_path / "hf"
    if native_v41:
        model_id = "deepseek-ai/DeepSeek-V4.1-Flash"
        rev = "a" * 40
        cfg_json = {"model_type": "deepseek_v41", "num_hidden_layers": 42, "first_k_dense_replace": 2}
    else:
        model_id = "test/qwen4-model"
        rev = "b" * 40
        cfg_json = {
            "model_type": "qwen4_exp",
            "text_config": {
                "num_hidden_layers": 2,
                "mtp_num_hidden_layers": 1,
                "layer_types": ["linear_attention", "full_attention"],
            },
        }
    snap = hf / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text(json.dumps(cfg_json))
    refs = snap.parent.parent / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(rev + "\n")

    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    cache_root = home / "Developer/cuteafd/peerswarm.state/caches"
    wip_root = cache_root / "builds" / f"wip-{wip_instance}"
    _make_wip_slot(wip_root, slot, "coordinator")

    spark_home = tmp_path / "spark-home"
    spark_cache = spark_home / "Developer/cuteafd/peerswarm.state/caches"
    spark_wip_root = spark_cache / "builds" / f"wip-{wip_instance}"
    _make_wip_slot(spark_wip_root, slot, "spark-expert")

    # Record WIP slot metadata so release_wip_slot_instance resolves WIP_INSTANCE.
    slots_meta = cache_root / "wip-slots" / wip_instance
    slots_meta.mkdir(parents=True, exist_ok=True)
    meta_payload = json.dumps({"slot": slot, "wip_instance": wip_instance})
    (slots_meta / f"{slot}.json").write_text(meta_payload)
    (cache_root / "wip-slots" / f"{slot}.json").write_text(meta_payload)

    dryrun_tmp = tmp_path / "dryrun-tmp"
    dryrun_tmp.mkdir(parents=True, exist_ok=True)
    spark_tmp = tmp_path / "spark-tmp"
    spark_tmp.mkdir(parents=True, exist_ok=True)

    # Deployment plan stub matching launcher expectations.
    plan_stub = tmp_path / "plan-stub.py"
    import inspect
    layout_src = inspect.getsource(fake_deployment_memory_layout)
    plan_stub.write_text(
        "import json, sys\n"
        + layout_src
        + "\nargs = sys.argv[1:]\n"
        f"native_v41 = {native_v41!r}\n"
        f"ranks = {spark_count!r}\n"
        f"family = {family!r}\n"
        "peers = [f'10.0.0.{i+1}:18080' for i in range(ranks)]\n"
        "roles = [{'rank': i, 'experts': True, 'layers': [], 'encoder': None, 'audio_encoder': None, "
        "'drafter': None} for i in range(ranks)]\n"
        "mem = fake_deployment_memory_layout(1, ranks)\n"
        "plan = {\n"
        "  'version': 1, 'family': family, 'executable': True, 'wip_launchable': True,\n"
        "  'rtx_gpus': 1, 'spark_ranks': ranks, 'spark_expert_world': ranks, 'peers': peers, 'spark_roles': roles,\n"
        "  'spark_admission': 'coordinator_authoritative',\n"
        "  'launch': {'family': family, 'first_expert_layer': 2, 'last_expert_layer': 39},\n"
        "  'topology': {'tp': max(ranks, 1)},\n"
        "  'speculator': 'off', 'decode_lanes': 1, 'decode_rows': 64,\n"
        "  'prefill_unit_rows': 4096, 'prefill_waves': 1, 'prefill_span_rows': 4096, 'prefill_reserve_rows': 8192,\n"
        "  'admission': {'admitted_concurrency': 4, 'kv_pool_size': '16GiB', 'max_context_tokens': 32768, 'memory_policy': {}},\n"
        "  'resolved_settings': {'coordinator_weight_budget_gib': {'value': 80.0, 'provenance': 'auto'}},\n"
        "  'artifact_requirements': {'spark_packages': {}, 'spark_tp_role': None},\n"
        "  'memory_layout': mem,\n"
        "  'report': {'fits': True, 'placement_supported': True, 'admitted_concurrency': 4, 'pool_tokens': 65536, "
        "'spark_ranks': ranks, 'memory_layout': mem},\n"
        "}\n"
        "print(json.dumps(plan))\n"
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    stub_log = serialized_stub_log(tmp_path / "stub-stderr.lock")

    docker_stub = bin_dir / "docker"
    docker_stub.write_text(
        "#!/usr/bin/env bash\n"
        + stub_log
        + DOCKER_STARTED_CONTAINER
        + 'case "$*" in\n'
        + '  *" plan "*"--deployment"*|*" plan "*"--resolve-settings-only"*) exec python3 "$STUB_PLAN" "$@" ;;\n'
        + '  *"/opt/cuteafd-serve-probe"*) exit 0 ;;\n'
        + '  "container inspect"*) exit 1 ;;\n'
        + '  "image inspect"*) echo test-pin; exit 0 ;;\n'
        + '  "info"*) exit 0 ;;\n'
        + '  "inspect "*) exit 1 ;;\n'
        + '  "ps -q"*) echo deadbeef0001; exit 0 ;;\n'
        + '  "ps -aq"*) exit 0 ;;\n'
        + '  *) exit 0 ;;\n'
        + 'esac\n'
    )
    docker_stub.chmod(0o755)

    ssh_stub = bin_dir / "ssh"
    if execute_remote_stage:
        # Execute remote bash -s -- staging/preflight scripts against spark_home/spark_tmp,
        # while stubbing other remote commands (docker logs, ss, docker run -d, etc.).
        ssh_stub.write_text(
            "#!/usr/bin/env bash\n"
            + stub_log
            + 'if [[ "$*" == *"python3 -I -"* ]]; then\n'
            + '  echo \'{"bytes": 124211863552, "boot_id": "fixture", "age_seconds": 0, "cached": false}\'\n'
            + '  exit 0\n'
            + 'fi\n'
            + 'if [[ "$*" == *"docker logs"* ]]; then\n'
            + '  echo "worker bootstrap ready"\n'
            + '  exit 0\n'
            + 'fi\n'
            + 'if [[ "$*" == *"docker ps -q"* ]]; then\n'
            + '  echo deadbeef0002\n'
            + '  exit 0\n'
            + 'fi\n'
            + 'if [[ "$*" == *"State.Status"* ]]; then\n'
            + '  echo running\n'
            + '  exit 0\n'
            + 'fi\n'
            + 'if [[ "$*" == *"bash -s --"* ]]; then\n'
            + '  args=()\n'
            + '  while [[ $# -gt 0 ]]; do\n'
            + '    case "$1" in\n'
            + '      -o) shift 2 ;;\n'
            + '      -T|-n) shift ;;\n'
            + '      *) break ;;\n'
            + '    esac\n'
            + '  done\n'
            + '  shift # host\n'
            + '  # Emulate OpenSSH remote shell expansion of $HOME in argv.\n'
            + '  HOME="$STUB_SPARK_HOME" TMPDIR="$STUB_SPARK_TMPDIR" exec bash -c "$*"\n'
            + 'fi\n'
            + 'exit 0\n'
        )
    else:
        ssh_stub.write_text(
            "#!/usr/bin/env bash\n"
            + stub_log
            + 'case "$*" in\n'
            + '  *"python3 -I -"*) echo \'{"bytes": 124211863552, "boot_id": "fixture", "age_seconds": 0, "cached": false}\'; exit 0 ;;\n'
            + '  *"docker logs"*) echo "worker bootstrap ready"; exit 0 ;;\n'
            + '  *"docker ps -q"*) echo deadbeef0002; exit 0 ;;\n'
            + '  *"State.Status"*) echo running; exit 0 ;;\n'
            + 'esac\n'
            + 'exit 0\n'
        )
    ssh_stub.chmod(0o755)

    (bin_dir / "ss").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "ss").chmod(0o755)
    served = "deepseek-ai/DeepSeek-V4.1-Flash" if native_v41 else "test/qwen4-model"
    (bin_dir / "curl").write_text(
        f'#!/usr/bin/env bash\nprintf \'%s\\n\' \'{{"object":"list","data":[{{"id":"{served}"}}]}}\'\n'
    )
    (bin_dir / "curl").chmod(0o755)
    fake_nvidia_smi(bin_dir)

    cfg = tmp_path / "launch.config"
    lines = [
        f"MODEL_ID={model_id}",
        f"MODEL_REVISION={rev}",
        f"INSTANCE={instance}",
        f"WIP_INSTANCE={wip_instance}",
        f"WIP_ROOT={wip_root}",
        "COORDINATOR_DOCKER_INFERENCE=cuteafd-coordinator:test",
        "COORDINATOR_DOCKER_DEV=cuteafd-coordinator-dev:test",
        "SPARK_EXPERT_DOCKER_INFERENCE=cuteafd-spark-expert:test",
        "SPARK_EXPERT_DOCKER_DEV=cuteafd-spark-expert-dev:test",
        "RTX_GPUS=1",
        f"SPARK_COUNT={spark_count}",
        "SPECULATOR=off",
        "VISION=off",
        "AUDIO=off",
        "ADDR=127.0.0.1:18999",
        "EXPERT_PORT=18080",
    ]
    if not native_v41 and spark_count == 0:
        lines.append("EXPERT_BACKEND=local")
    for rank in range(spark_count):
        lines.append(f"SPARK_{rank}_HOST=h{rank}")
        lines.append(f"SPARK_{rank}_LANE_A=10.0.0.{rank + 1}")
        if native_v41:
            lines.append(f"SPARK_{rank}_LANE_B=10.0.1.{rank + 1}")
    cfg.write_text("\n".join(lines) + "\n")

    return {
        "repo": repo,
        "hf": hf,
        "home": home,
        "cache_root": cache_root,
        "wip_root": wip_root,
        "spark_home": spark_home,
        "spark_cache": spark_cache,
        "spark_wip_root": spark_wip_root,
        "dryrun_tmp": dryrun_tmp,
        "spark_tmp": spark_tmp,
        "bin_dir": bin_dir,
        "plan_stub": plan_stub,
        "config": cfg,
    }


def _run_launcher(
    sb: dict[str, Path],
    *extra_args: str,
    slot: str = "slot-569",
) -> subprocess.CompletedProcess[str]:
    env = {
        **minimal_env(),
        "HOME": str(sb["home"]),
        "HF_HOME": str(sb["hf"]),
        "CUTEAFD_NAMESPACE_ROOT": str(sb["hf"].parent / "absent-namespace"),
        "CUTEAFD_CACHE_ROOT": str(sb["cache_root"]),
        "TMPDIR": str(sb["dryrun_tmp"]),
        "PATH": f"{sb['bin_dir']}:{os.environ['PATH']}",
        "FAKE_GPUS": json.dumps(fake_gpus(1)),
        "STUB_PLAN": str(sb["plan_stub"]),
        "STUB_SPARK_HOME": str(sb["spark_home"]),
        "STUB_SPARK_TMPDIR": str(sb["spark_tmp"]),
    }
    return subprocess.run(
        [
            "bash",
            str(sb["repo"] / "scripts/launch/run-family.sh"),
            "--config",
            str(sb["config"]),
            "--wip",
            slot,
            *extra_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_dry_run_never_touches_live_wip_layout_and_cleans_ephemeral_tmp(tmp_path):
    """Test 1a: non-V4.1 --dry-run leaves live wip-run dirs/inodes/sentinels untouched."""
    sb = _setup_launcher_sandbox(tmp_path, family="qwen4", spark_count=0)
    wip_run = sb["cache_root"] / "wip-run"
    legacy_live = wip_run / "w569" / "slot-569" / "serve-inst569"
    hashed_live = wip_run / "w569" / "slot-569" / "serve-inst569@0123456789abcdef"
    _seed_live_layout(legacy_live, "legacy-sentinel\n")
    _seed_live_layout(hashed_live, "hashed-sentinel\n")
    before = _snapshot_tree(wip_run)

    result = _run_launcher(sb, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert _snapshot_tree(wip_run) == before, "wip-run was mutated by --dry-run!"
    assert (legacy_live / "share/LIVE_SENTINEL").read_text() == "legacy-sentinel\n"
    assert (hashed_live / "share/LIVE_SENTINEL").read_text() == "hashed-sentinel\n"
    # Private ephemeral dry-run staging dir must be removed on exit.
    assert list(sb["dryrun_tmp"].iterdir()) == [], f"leaked dry-run tmp: {list(sb['dryrun_tmp'].iterdir())}"
    # The planner container must have mounted the ephemeral dir, not wip-run/.
    plan_lines = [line for line in result.stderr.splitlines() if " plan " in line]
    assert plan_lines, result.stderr
    assert str(wip_run) not in plan_lines[0]
    assert str(sb["dryrun_tmp"]) in plan_lines[0]


def test_dry_run_cleans_ephemeral_tmp_on_failure_and_never_touches_wip_run(tmp_path):
    """Test 1b: failing --dry-run (bad SparkInfer lock) still cleans up and leaves wip-run untouched."""
    sb = _setup_launcher_sandbox(tmp_path, family="qwen4", spark_count=0)
    _make_wip_slot(sb["wip_root"], "slot-569", "coordinator", verify_ok=False)
    wip_run = sb["cache_root"] / "wip-run"
    live = wip_run / "w569" / "slot-569" / "serve-inst569"
    _seed_live_layout(live)
    before = _snapshot_tree(wip_run)

    result = _run_launcher(sb, "--dry-run")
    assert result.returncode != 0
    assert _snapshot_tree(wip_run) == before
    assert list(sb["dryrun_tmp"].iterdir()) == []


def test_v41_dry_run_leaves_coordinator_and_remote_spark_wip_run_untouched(tmp_path):
    """Test 1c: DeepSeek V4.1 --dry-run never touches coordinator OR Spark wip-run/."""
    sb = _setup_launcher_sandbox(
        tmp_path,
        family="deepseek_v41",
        spark_count=1,
        execute_remote_stage=True,
    )
    coord_wip_run = sb["cache_root"] / "wip-run"
    spark_wip_run = sb["spark_cache"] / "wip-run"
    _seed_live_layout(coord_wip_run / "w569" / "slot-569" / "serve-inst569", "coord-live\n")
    _seed_live_layout(spark_wip_run / "w569" / "slot-569" / "serve-inst569", "spark-live\n")
    before_coord = _snapshot_tree(coord_wip_run)
    before_spark = _snapshot_tree(spark_wip_run)

    result = _run_launcher(sb, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "Dry-run checks passed for native V4.1" in result.stdout
    assert _snapshot_tree(coord_wip_run) == before_coord, "V4.1 --dry-run mutated coordinator wip-run!"
    assert _snapshot_tree(spark_wip_run) == before_spark, "V4.1 --dry-run mutated remote Spark wip-run!"
    assert list(sb["dryrun_tmp"].iterdir()) == []
    assert list(sb["spark_tmp"].iterdir()) == []


def test_release_stage_wip_layout_immutable_same_and_changed_content(tmp_path):
    """Test 2a/2b: repeated & changed staging never deletes/replaces existing layouts in place."""
    cache = tmp_path / "caches"
    wip_root = cache / "builds" / "wip-t"
    bin_dir = tmp_path / "bin"
    _make_stub_docker(bin_dir, inspect_fail=True)
    _make_wip_slot(wip_root, "slot-a", entrypoint_body="#!/usr/bin/env bash\n# rev-1\nexec \"$@\"\n")

    layout_base = cache / "wip-run" / "t" / "slot-a" / "serve-inst"
    # Pre-seed a legacy serve-inst directory to prove staging never deletes legacy mounts either.
    legacy_snap = _seed_live_layout(layout_base, "legacy-still-mounted\n")

    # 1st staging call (content v1).
    r1 = _stage_via_common(cache, wip_root, "slot-a", layout_base, extra_bin=bin_dir)
    assert r1.returncode == 0, r1.stderr
    kv1 = _parse_kv(r1.stdout)
    p1 = Path(kv1["LAYOUT"])
    d1 = kv1["DIGEST"]
    assert re.fullmatch(r"[0-9a-f]{16}", d1)
    assert p1 == Path(f"{layout_base}@{d1}")
    assert (p1 / "share/release-entrypoint.sh").read_text().splitlines()[1] == "# rev-1"
    # Legacy serve-inst is completely untouched.
    assert _snapshot_tree(layout_base) == legacy_snap

    inodes_1 = {
        rel: (p1 / rel).lstat().st_ino
        for rel in ("bin/cuteafd", "lib/libcuteafd_native.so", "share/release-entrypoint.sh", "share/PROGRAMS.json")
    }
    dir_ino_1 = p1.lstat().st_ino

    # 2nd staging call (identical content v1) -> reuses p1 with identical inodes.
    r2 = _stage_via_common(cache, wip_root, "slot-a", layout_base, extra_bin=bin_dir)
    assert r2.returncode == 0, r2.stderr
    kv2 = _parse_kv(r2.stdout)
    assert kv2["LAYOUT"] == str(p1)
    assert kv2["DIGEST"] == d1
    assert p1.lstat().st_ino == dir_ino_1
    for rel, orig_ino in inodes_1.items():
        assert (p1 / rel).lstat().st_ino == orig_ino, f"inode of {rel} changed on idempotent restage!"

    # 3rd staging call (modified content v2) -> creates new p3, leaves p1 intact & readable!
    _make_wip_slot(
        wip_root,
        "slot-a",
        entrypoint_body="#!/usr/bin/env bash\n# rev-2\nexec \"$@\"\n",
        native_bytes=b"ELF-fake-native-v2\n",
    )
    r3 = _stage_via_common(cache, wip_root, "slot-a", layout_base, extra_bin=bin_dir)
    assert r3.returncode == 0, r3.stderr
    kv3 = _parse_kv(r3.stdout)
    p3 = Path(kv3["LAYOUT"])
    d3 = kv3["DIGEST"]
    assert d3 != d1
    assert p3 == Path(f"{layout_base}@{d3}")
    assert (p3 / "share/release-entrypoint.sh").read_text().splitlines()[1] == "# rev-2"
    # p1 MUST still exist with every original inode and byte intact!
    assert p1.lstat().st_ino == dir_ino_1
    assert (p1 / "share/release-entrypoint.sh").read_text().splitlines()[1] == "# rev-1"
    for rel, orig_ino in inodes_1.items():
        assert (p1 / rel).lstat().st_ino == orig_ino, f"inode of {rel} in old layout changed!"
    assert _snapshot_tree(layout_base) == legacy_snap
    # No stray .tmp staging dirs left behind.
    assert not [p for p in layout_base.parent.iterdir() if p.name.endswith(".tmp")]


def test_release_stage_wip_layout_concurrent_calls_preserve_inodes(tmp_path):
    """Test 2c: overlapping concurrent release_stage_wip_layout calls never race or corrupt mounts."""
    cache = tmp_path / "caches"
    wip_root = cache / "builds" / "wip-conc"
    bin_dir = tmp_path / "bin"
    _make_stub_docker(bin_dir, inspect_fail=True)
    _make_wip_slot(wip_root, "slot-c", entrypoint_body="#!/usr/bin/env bash\n# conc-v1\nexec \"$@\"\n")
    layout_base = cache / "wip-run" / "conc" / "slot-c" / "serve-inst"

    # Race 6 concurrent staging calls against an initially empty target directory.
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(
                lambda _: _stage_via_common(cache, wip_root, "slot-c", layout_base, extra_bin=bin_dir),
                range(6),
            )
        )
    for res in results:
        assert res.returncode == 0, res.stderr
    paths = {_parse_kv(res.stdout)["LAYOUT"] for res in results}
    assert len(paths) == 1
    first_layout = Path(next(iter(paths)))
    first_ep = first_layout / "share/release-entrypoint.sh"
    orig_ino = first_ep.lstat().st_ino

    # Continuously poll the live mounted file while another 6 concurrent calls run
    # (including after mutating slot content mid-flight).
    stop = threading.Event()
    errors: list[str] = []

    def live_container_reader():
        while not stop.is_set():
            try:
                st = first_ep.lstat()
                if st.st_ino != orig_ino:
                    errors.append(f"inode changed: {orig_ino} -> {st.st_ino}")
                    return
                if "# conc-v1" not in first_ep.read_text():
                    errors.append("content corrupted")
                    return
            except OSError as exc:
                errors.append(f"live mount disappeared: {exc}")
                return

    reader = threading.Thread(target=live_container_reader)
    reader.start()
    try:
        _make_wip_slot(wip_root, "slot-c", entrypoint_body="#!/usr/bin/env bash\n# conc-v2\nexec \"$@\"\n")
        with ThreadPoolExecutor(max_workers=6) as pool:
            wave2 = list(
                pool.map(
                    lambda _: _stage_via_common(cache, wip_root, "slot-c", layout_base, extra_bin=bin_dir),
                    range(6),
                )
            )
        for res in wave2:
            assert res.returncode == 0, res.stderr
    finally:
        stop.set()
        reader.join(timeout=10)

    assert not errors, errors
    assert first_ep.lstat().st_ino == orig_ino
    assert not [p for p in layout_base.parent.iterdir() if p.name.endswith(".tmp")]


def test_concurrent_dry_run_and_relaunch_keep_live_mounted_layout_healthy(tmp_path):
    """Test 3: real launch mounts immutable dir; concurrent --dry-run + modified relaunch keep it healthy."""
    sb = _setup_launcher_sandbox(tmp_path, family="qwen4", spark_count=0)

    # First real launch stages content-addressed layout and mounts it in docker run -d.
    live_launch = _run_launcher(sb)
    assert live_launch.returncode == 0, live_launch.stderr
    coord_runs = [line for line in live_launch.stderr.splitlines() if line.startswith("docker run -d ")]
    assert len(coord_runs) == 1, live_launch.stderr
    m = re.search(r"-v ([^ ]+)/share:/opt/cuteafd/share:ro", coord_runs[0])
    assert m, coord_runs[0]
    mounted_layout = Path(m.group(1))
    assert re.fullmatch(r"serve-inst569@[0-9a-f]{16}", mounted_layout.name), mounted_layout
    ep = mounted_layout / "share/release-entrypoint.sh"
    orig_ino = ep.lstat().st_ino

    stop = threading.Event()
    errors: list[str] = []

    def monitor():
        while not stop.is_set():
            try:
                if ep.lstat().st_ino != orig_ino or "# v1" not in ep.read_text():
                    errors.append("mounted entrypoint changed or corrupted")
                    return
            except OSError as exc:
                errors.append(f"mounted entrypoint vanished: {exc}")
                return

    t = threading.Thread(target=monitor)
    t.start()
    try:
        # Run overlapping --dry-run calls and a relaunch after modifying the slot.
        _make_wip_slot(sb["wip_root"], "slot-569", "coordinator", entrypoint_body="#!/usr/bin/env bash\n# v2\nexec \"$@\"\n")
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_run_launcher, sb, "--dry-run") for _ in range(3)]
            futs.append(pool.submit(_run_launcher, sb))
            results = [f.result() for f in futs]
        for res in results:
            assert res.returncode == 0, res.stderr
    finally:
        stop.set()
        t.join(timeout=10)

    assert not errors, errors
    assert ep.lstat().st_ino == orig_ino
    assert "# v1" in ep.read_text()
    assert list(sb["dryrun_tmp"].iterdir()) == []


@pytest.mark.parametrize("family", ["qwen4", "deepseek_v41"])
def test_remote_spark_staging_is_content_addressed_and_immutable(tmp_path, family):
    """Test 4: both non-V4.1 and V4.1 remote Spark staging mount immutable dirs without rm -rf."""
    sb = _setup_launcher_sandbox(
        tmp_path,
        family=family,
        spark_count=1,
        execute_remote_stage=True,
    )
    r1 = _run_launcher(sb)
    assert r1.returncode == 0, r1.stderr

    spark_parent = sb["spark_cache"] / "wip-run" / "w569" / "slot-569"
    staged_1 = [p for p in spark_parent.iterdir() if re.fullmatch(r"serve-inst569@[0-9a-f]{16}", p.name)]
    assert len(staged_1) == 1, list(spark_parent.iterdir())
    dir_1 = staged_1[0]
    ep_1 = dir_1 / "share/release-entrypoint.sh"
    ino_1 = ep_1.lstat().st_ino
    # Worker launch command must reference the exact content-addressed staged dir
    # and carry the independent serving-instance container label.
    worker_launches = [
        line for line in r1.stderr.splitlines()
        if "docker run -d " in line and "cuteafd-spark-expert-h0-18080" in line and "expertd-native" in line
    ]
    assert worker_launches and any(
        f"{dir_1.name}/bin:/opt/cuteafd/bin:ro" in line and "--label io.cuteafd.serving.instance=inst569" in line
        for line in worker_launches
    ), r1.stderr

    # Update Spark slot and relaunch: new immutable dir is staged, old dir stays intact!
    _make_wip_slot(
        sb["spark_wip_root"],
        "slot-569",
        "spark-expert",
        entrypoint_body="#!/usr/bin/env bash\n# spark-v2\nexec \"$@\"\n",
    )
    r2 = _run_launcher(sb)
    assert r2.returncode == 0, r2.stderr
    staged_2 = sorted(p for p in spark_parent.iterdir() if re.fullmatch(r"serve-inst569@[0-9a-f]{16}", p.name))
    assert len(staged_2) == 2, staged_2
    assert ep_1.exists() and ep_1.lstat().st_ino == ino_1
    assert "# v1" in ep_1.read_text()
    dir_2 = next(p for p in staged_2 if p != dir_1)
    assert "# spark-v2" in (dir_2 / "share/release-entrypoint.sh").read_text()
    worker_launches_2 = [
        line for line in r2.stderr.splitlines()
        if "docker run -d " in line and "cuteafd-spark-expert-h0-18080" in line and "expertd-native" in line
    ]
    assert worker_launches_2 and any(
        f"{dir_2.name}/bin:/opt/cuteafd/bin:ro" in line and "--label io.cuteafd.serving.instance=inst569" in line
        for line in worker_launches_2
    ), r2.stderr


def test_wip_tree_digest_includes_directory_permissions(tmp_path):
    """Finding #1: directory chmod-only changes must change the digest and publish a new layout."""
    cache = tmp_path / "caches"
    wip_root = cache / "builds" / "wip-perm"
    bin_dir = tmp_path / "bin"
    _make_stub_docker(bin_dir, inspect_fail=True)
    ws = _make_wip_slot(wip_root, "slot-perm")
    sp_dir = ws / "third_party" / "sparkinfer"
    sp_dir.chmod(0o700)

    layout_base = cache / "wip-run" / "perm" / "slot-perm" / "serve-inst"
    r1 = _stage_via_common(cache, wip_root, "slot-perm", layout_base, extra_bin=bin_dir)
    assert r1.returncode == 0, r1.stderr
    kv1 = _parse_kv(r1.stdout)
    p1 = Path(kv1["LAYOUT"])
    d1 = kv1["DIGEST"]
    assert (p1 / "source/third_party/sparkinfer").lstat().st_mode & 0o777 == 0o700

    # Fix ONLY directory traversal permissions (0700 -> 0755) without changing any file bytes.
    sp_dir.chmod(0o755)
    r2 = _stage_via_common(cache, wip_root, "slot-perm", layout_base, extra_bin=bin_dir)
    assert r2.returncode == 0, r2.stderr
    kv2 = _parse_kv(r2.stdout)
    p2 = Path(kv2["LAYOUT"])
    d2 = kv2["DIGEST"]
    assert d2 != d1, "directory chmod-only rebuild collided with old digest!"
    assert p2 != p1
    assert (p1 / "source/third_party/sparkinfer").lstat().st_mode & 0o777 == 0o700
    assert (p2 / "source/third_party/sparkinfer").lstat().st_mode & 0o777 == 0o755

    # Changing root directory mode directly also changes release_wip_tree_digest.
    def digest_of(tree: Path) -> str:
        res = subprocess.run(
            ["bash", "-c", 'set -euo pipefail; source "$1"; release_wip_tree_digest "$2"', "test", str(COMMON), str(tree)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr
        return res.stdout.strip()

    probe = tmp_path / "root-mode-probe"
    probe.mkdir()
    (probe / "f").write_text("x\n")
    probe.chmod(0o755)
    h755 = digest_of(probe)
    probe.chmod(0o700)
    h700 = digest_of(probe)
    assert h755 != h700


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_sparkinfer",
        "modified_native_so",
        "subdir_chmod",
        "empty_dir",
        "concurrent_eexist_corrupt",
        "concurrent_eexist_empty_dir",
    ],
)
def test_publish_corrupted_existing_target_fails_closed_without_mutation(tmp_path, corruption):
    """Finding #2: corrupted existing target (initial or EEXIST fallback) fails closed without mutating target."""
    cache = tmp_path / "caches"
    wip_root = cache / "builds" / "wip-corr"
    bin_dir = tmp_path / "bin"
    _make_stub_docker(bin_dir, inspect_fail=True)
    _make_wip_slot(wip_root, "slot-corr")
    layout_base = cache / "wip-run" / "corr" / "slot-corr" / "serve-inst"

    # First stage cleanly to obtain the real expected content-addressed target path.
    r1 = _stage_via_common(cache, wip_root, "slot-corr", layout_base, extra_bin=bin_dir)
    assert r1.returncode == 0, r1.stderr
    kv1 = _parse_kv(r1.stdout)
    target = Path(kv1["LAYOUT"])
    expected_digest = kv1["DIGEST"]

    extra_bin = bin_dir
    race_marker: Path | None = None
    race_empty_ino_file: Path | None = None
    if corruption == "missing_sparkinfer":
        # Sentinels bin/lib/share/source + files all still exist, but source/third_party/sparkinfer is gone!
        shutil.rmtree(target / "source/third_party/sparkinfer")
        before = _snapshot_tree(target)
    elif corruption == "modified_native_so":
        (target / "lib/libcuteafd_native.so").write_bytes(b"CORRUPTED-BYTES\n")
        before = _snapshot_tree(target)
    elif corruption == "subdir_chmod":
        (target / "source/third_party/sparkinfer").chmod(0o700)
        before = _snapshot_tree(target)
    elif corruption == "empty_dir":
        shutil.rmtree(target)
        target.mkdir(mode=0o755)
        before = _snapshot_tree(target)
    elif corruption in ("concurrent_eexist_corrupt", "concurrent_eexist_empty_dir"):
        # Remove target before calling release_stage_wip_layout, then inject a racing
        # target right before renameat2(RENAME_NOREPLACE) executes.
        corrupt_src = tmp_path / "injected-corrupt"
        if corruption == "concurrent_eexist_corrupt":
            shutil.copytree(target, corrupt_src)
            shutil.rmtree(corrupt_src / "source/third_party/sparkinfer")
        shutil.rmtree(target)
        race_bin = tmp_path / "race-bin"
        race_bin.mkdir()
        shutil.copy2(bin_dir / "docker", race_bin / "docker")
        race_marker = tmp_path / "race-injected.marker"
        race_empty_ino_file = tmp_path / "race-empty-ino.txt"
        py_wrap = race_bin / "python3"
        inject_code = (
            "    shutil.copytree(corrupt_src, target)\n"
            if corruption == "concurrent_eexist_corrupt"
            else (
                "    os.mkdir(target, 0o755)\n"
                f"    open({str(race_empty_ino_file)!r}, 'w').write(str(os.lstat(target).st_ino))\n"
            )
        )
        py_wrap.write_text(
            f"#!{sys.executable}\n"
            "import os, shutil, subprocess, sys\n"
            "code = sys.stdin.read()\n"
            f"target = {str(target)!r}\n"
            f"corrupt_src = {str(corrupt_src)!r}\n"
            "if 'RENAME_NOREPLACE' in code and not os.path.exists(target):\n"
            + inject_code
            + f"    open({str(race_marker)!r}, 'w').write('injected\\n')\n"
            f"res = subprocess.run([{sys.executable!r}, *sys.argv[1:]], input=code, text=True)\n"
            "sys.exit(res.returncode)\n"
        )
        py_wrap.chmod(0o755)
        extra_bin = race_bin
        before = None
    else:
        raise AssertionError(corruption)

    # Backdate existing target so any illicit touch/utime would also change mtime_ns.
    if before is not None:
        old_ts = time.time() - 3600
        os.utime(target, (old_ts, old_ts))
        before = _snapshot_tree(target)

    r2 = _stage_via_common(cache, wip_root, "slot-corr", layout_base, extra_bin=extra_bin)
    assert r2.returncode != 0, f"expected fail-closed on {corruption}, got rc=0 stdout={r2.stdout!r}"
    if race_marker is not None:
        assert race_marker.exists(), f"race hook never triggered for {corruption}!"
    if corruption in ("empty_dir", "concurrent_eexist_empty_dir"):
        assert "missing directory" in r2.stderr, r2.stderr
    else:
        assert "digest mismatch" in r2.stderr and expected_digest in r2.stderr, r2.stderr
    # Existing target must NOT be modified, touched, replaced, or deleted!
    assert target.exists(), f"corrupted target was deleted on {corruption}!"
    if before is not None:
        assert _snapshot_tree(target) == before, f"corrupted target was mutated on {corruption}!"
    elif corruption == "concurrent_eexist_empty_dir":
        assert race_empty_ino_file is not None
        orig_empty_ino = int(race_empty_ino_file.read_text().strip())
        assert list(target.iterdir()) == [], "racing empty target was overwritten!"
        assert target.lstat().st_ino == orig_empty_ino, "racing empty target inode changed!"
    else:
        assert not (target / "source/third_party/sparkinfer").exists()
    # Temporary staging directory must be cleaned up on failure.
    assert not [p for p in layout_base.parent.iterdir() if p.name.endswith(".tmp")]


@pytest.mark.parametrize(
    ("failure_mode", "fake_errno"),
    [
        ("missing_symbol", None),
        ("enosys", errno.ENOSYS),
        ("einval", errno.EINVAL),
        ("eopnotsupp", errno.EOPNOTSUPP),
    ],
)
@pytest.mark.parametrize("target_exists", [True, False])
def test_publish_fails_closed_when_renameat2_unavailable_or_unsupported(
    tmp_path, failure_mode, fake_errno, target_exists
):
    """OCR #1688 Finding #1: fail closed without overwriting an existing empty dir when renameat2 is unavailable."""
    common_text = COMMON.read_text()
    pub_start = common_text.index("release_publish_wip_layout()")
    pub_end = common_text.index("release_stage_wip_tree()", pub_start)
    assert "os.rename(" not in common_text[pub_start:pub_end], "unsafe os.rename fallback must be removed"

    stage_dir = tmp_path / ".serve-inst.stage-abc123.tmp"
    _seed_live_layout(stage_dir, "staged-v1\n")
    digest_res = subprocess.run(
        ["bash", "-c", 'set -euo pipefail; source "$1"; release_wip_tree_digest "$2"', "test", str(COMMON), str(stage_dir)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert digest_res.returncode == 0, digest_res.stderr
    expected_digest = digest_res.stdout.strip()

    target = tmp_path / f"serve-inst@{expected_digest}"
    before_target = None
    if target_exists:
        target.mkdir(mode=0o755)
        old_ts = time.time() - 3600
        os.utime(target, (old_ts, old_ts))
        before_target = _snapshot_tree(target)

    site_dir = tmp_path / "site"
    site_dir.mkdir()
    hook_marker = tmp_path / "renameat2-hook.marker"
    if failure_mode == "missing_symbol":
        shim_body = (
            "import ctypes\n"
            "_orig_cdll = ctypes.CDLL\n"
            "class _NoRenameat2:\n"
            "    def __init__(self, inner):\n"
            "        self._inner = inner\n"
            "    def __getattr__(self, name):\n"
            "        if name == 'renameat2':\n"
            f"            open({str(hook_marker)!r}, 'w').write('missing_symbol\\n')\n"
            "            raise AttributeError('renameat2 unavailable in test libc')\n"
            "        return getattr(self._inner, name)\n"
            "def _patched_cdll(name, *args, **kwargs):\n"
            "    inner = _orig_cdll(name, *args, **kwargs)\n"
            "    return _NoRenameat2(inner) if name is None else inner\n"
            "ctypes.CDLL = _patched_cdll\n"
        )
    else:
        shim_body = (
            "import ctypes\n"
            "_orig_cdll = ctypes.CDLL\n"
            "class _ErrRenameat2:\n"
            "    def __init__(self, inner):\n"
            "        self._inner = inner\n"
            "    def __getattr__(self, name):\n"
            "        if name == 'renameat2':\n"
            "            def _fail(*_args):\n"
            f"                open({str(hook_marker)!r}, 'w').write({failure_mode!r} + '\\n')\n"
            f"                ctypes.set_errno({int(fake_errno)})\n"
            "                return -1\n"
            "            return _fail\n"
            "        return getattr(self._inner, name)\n"
            "def _patched_cdll(name, *args, **kwargs):\n"
            "    inner = _orig_cdll(name, *args, **kwargs)\n"
            "    return _ErrRenameat2(inner) if name is None else inner\n"
            "ctypes.CDLL = _patched_cdll\n"
        )
    (site_dir / "sitecustomize.py").write_text(shim_body)

    env = {
        **minimal_env(),
        "PYTHONPATH": f"{site_dir}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
    }
    res = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; release_publish_wip_layout "$2" "$3" "$4"',
            "test",
            str(COMMON),
            str(stage_dir),
            str(target),
            expected_digest,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0, f"expected fail-closed for {failure_mode} (target_exists={target_exists})"
    assert hook_marker.exists(), f"renameat2 failure hook did not execute for {failure_mode}"
    assert "renameat2(RENAME_NOREPLACE)" in res.stderr, res.stderr
    assert "refusing unsafe rename" in res.stderr, res.stderr
    assert stage_dir.exists(), "staged temp dir should not have been renamed away on failure"
    if target_exists:
        assert target.exists(), "existing empty target directory was removed!"
        assert list(target.iterdir()) == [], "existing empty target directory was overwritten!"
        assert _snapshot_tree(target) == before_target, "existing empty target directory was mutated!"
    else:
        assert not target.exists(), "target should not be created when renameat2 fails closed"


def test_publish_renameat2_succeeds_on_real_filesystems(tmp_path):
    """OCR #1688 Finding #1: verify real renameat2(RENAME_NOREPLACE) works on actual host filesystems."""
    roots: list[Path] = [tmp_path]
    seen_devs = {tmp_path.stat().st_dev}
    candidates: list[Path] = []
    if env_cache := os.environ.get("CUTEAFD_CACHE_ROOT"):
        candidates.append(Path(env_cache))
    candidates.append(ROOT / "peerswarm.state/caches")
    candidates.extend(p / "caches" for p in ROOT.parents if p.name == "peerswarm.state")
    candidates.append(Path("/dev/shm"))
    for candidate in candidates:
        if candidate.is_dir() and os.access(candidate, os.W_OK | os.X_OK):
            dev = candidate.stat().st_dev
            if candidate not in roots and (dev not in seen_devs or candidate.name == "caches"):
                roots.append(candidate)
                seen_devs.add(dev)

    for base_root in roots:
        with tempfile.TemporaryDirectory(dir=base_root, prefix=".test-renameat2-569-") as d_str:
            work = Path(d_str)
            tmp_dir = work / ".serve-real.stage-111111.tmp"
            _seed_live_layout(tmp_dir, f"real-fs-{base_root.name}\n")
            orig_ep_ino = (tmp_dir / "share/release-entrypoint.sh").lstat().st_ino
            digest_res = subprocess.run(
                ["bash", "-c", 'set -euo pipefail; source "$1"; release_wip_tree_digest "$2"', "test", str(COMMON), str(tmp_dir)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert digest_res.returncode == 0, digest_res.stderr
            digest = digest_res.stdout.strip()
            target = work / f"serve-real@{digest}"

            pub1 = subprocess.run(
                [
                    "bash",
                    "-c",
                    'set -euo pipefail; source "$1"; release_publish_wip_layout "$2" "$3" "$4"',
                    "test",
                    str(COMMON),
                    str(tmp_dir),
                    str(target),
                    digest,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert pub1.returncode == 0, f"{base_root}: {pub1.stderr}"
            assert not tmp_dir.exists()
            assert (target / "share/release-entrypoint.sh").lstat().st_ino == orig_ep_ino

            # Second publish onto an existing EMPTY directory must return EEXIST and fail closed untouched.
            tmp_dir_2 = work / ".serve-real.stage-222222.tmp"
            _seed_live_layout(tmp_dir_2, f"real-fs-{base_root.name}\n")
            empty_target = work / f"serve-empty@{digest}"
            empty_target.mkdir(mode=0o755)
            old_ts = time.time() - 3600
            os.utime(empty_target, (old_ts, old_ts))
            empty_snap = _snapshot_tree(empty_target)

            pub2 = subprocess.run(
                [
                    "bash",
                    "-c",
                    'set -euo pipefail; source "$1"; release_publish_wip_layout "$2" "$3" "$4"',
                    "test",
                    str(COMMON),
                    str(tmp_dir_2),
                    str(empty_target),
                    digest,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert pub2.returncode != 0, f"{base_root}: expected EEXIST fail-closed on empty dir"
            assert "missing directory" in pub2.stderr, pub2.stderr
            assert list(empty_target.iterdir()) == []
            assert _snapshot_tree(empty_target) == empty_snap


@pytest.mark.parametrize("family", ["qwen4", "deepseek_v41"])
def test_mktemp_gnu_compatibility_in_common_and_both_remote_spark_scripts(tmp_path, family):
    """OCR #1688 Finding #2: execute REAL GNU mktemp in release-common.sh and both V4.1 & non-V4.1 Spark scripts."""
    common_text = COMMON.read_text()
    run_family_text = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert ".stage-XXXXXX.tmp" not in common_text, "release-common.sh must use --suffix=.tmp with trailing XXXXXX"
    assert ".stage-XXXXXX.tmp" not in run_family_text, "run-family.sh must use --suffix=.tmp with trailing XXXXXX"

    real_mktemp = "/usr/bin/gnumktemp" if Path("/usr/bin/gnumktemp").is_file() else shutil.which("mktemp")
    assert real_mktemp is not None

    # 1. Execute the literal unwrapped real GNU mktemp binary (symlinked on PATH, never stubbed!)
    #    inside both coordinator staging and remote Spark staging for this family.
    sb_direct = _setup_launcher_sandbox(
        tmp_path / "direct",
        family=family,
        spark_count=1,
        execute_remote_stage=True,
    )
    (sb_direct["bin_dir"] / "mktemp").symlink_to(real_mktemp)
    res_direct = _run_launcher(sb_direct)
    assert res_direct.returncode == 0, res_direct.stderr
    spark_parent = sb_direct["spark_cache"] / "wip-run" / "w569" / "slot-569"
    staged_spark = [p for p in spark_parent.iterdir() if re.fullmatch(r"serve-inst569@[0-9a-f]{16}", p.name)]
    assert len(staged_spark) == 1, list(spark_parent.iterdir())
    assert not [p for p in spark_parent.iterdir() if p.name.endswith(".tmp")]

    # 2. Execute the real GNU mktemp binary via a strict GNU-template auditing pass-through
    #    that records argv and execs the real binary (confirming every staging call passes
    #    --suffix=.tmp with a template ending in XXXXXX, never trailing .tmp without --suffix).
    sb_audit = _setup_launcher_sandbox(
        tmp_path / "audit",
        family=family,
        spark_count=1,
        execute_remote_stage=True,
    )
    mktemp_log = tmp_path / f"mktemp-{family}.jsonl"
    mktemp_audit = sb_audit["bin_dir"] / "mktemp"
    mktemp_audit.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "positional = []\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    a = args[i]\n"
        "    if a == '--':\n"
        "        positional.extend(args[i + 1:])\n"
        "        break\n"
        "    if a in ('-p', '--tmpdir', '--suffix'):\n"
        "        i += 2\n"
        "        continue\n"
        "    if a.startswith('-'):\n"
        "        i += 1\n"
        "        continue\n"
        "    positional.append(a)\n"
        "    i += 1\n"
        "for tmpl in positional:\n"
        "    if not tmpl.endswith('XXX'):\n"
        "        sys.stderr.write(f'strict GNU mktemp rejected template without trailing Xs: {tmpl!r} (args={args!r})\\n')\n"
        "        sys.exit(2)\n"
        f"with open({str(mktemp_log)!r}, 'a') as fh:\n"
        "    fh.write(json.dumps(args) + '\\n')\n"
        f"os.execv({real_mktemp!r}, [{real_mktemp!r}, *args])\n"
    )
    mktemp_audit.chmod(0o755)

    res_launch = _run_launcher(sb_audit)
    assert res_launch.returncode == 0, res_launch.stderr
    res_dry = _run_launcher(sb_audit, "--dry-run")
    assert res_dry.returncode == 0, res_dry.stderr

    invocations = [json.loads(line) for line in mktemp_log.read_text().splitlines() if line.strip()]
    stage_calls = [
        argv for argv in invocations
        if "-d" in argv and "--suffix=.tmp" in argv and any(a.endswith(".stage-XXXXXX") for a in argv)
    ]
    # Coordinator staging (release-common.sh) + Spark remote staging (run-family.sh) both executed.
    assert any(str(sb_audit["cache_root"]) in " ".join(argv) for argv in stage_calls), invocations
    assert any(str(sb_audit["spark_cache"]) in " ".join(argv) for argv in stage_calls), invocations
    # Dry-run calls executed too (coordinator for both families, plus remote Spark for V4.1).
    dryrun_calls = [
        argv for argv in invocations
        if "-d" in argv and any(a.endswith("cuteafd-wip-dryrun-XXXXXX") for a in argv)
    ]
    assert any(str(sb_audit["dryrun_tmp"]) in " ".join(argv) for argv in dryrun_calls), invocations
    if family == "deepseek_v41":
        assert any(str(sb_audit["spark_tmp"]) in " ".join(argv) for argv in dryrun_calls), invocations


@pytest.mark.parametrize("family", ["qwen4", "deepseek_v41"])
@pytest.mark.parametrize("receipt_mode", ["missing", "empty", "legacy_unhashed", "bad_hex", "duplicate"])
def test_missing_or_invalid_spark_staging_receipt_fails_closed_before_worker_launch(tmp_path, family, receipt_mode):
    """Findings #3 & #4: real WIP launch fails closed before any worker starts if a Spark omits/mangles receipt."""
    sb = _setup_launcher_sandbox(
        tmp_path,
        family=family,
        spark_count=2,
        execute_remote_stage=False,
    )
    stub_log = serialized_stub_log(tmp_path / "stub-stderr.lock")
    # Rank 0 (h0) emits a valid receipt; rank 1 (h1) triggers the defective receipt mode.
    # Launching must abort in the staging/preflight loop before starting ANY worker (including h0!).
    valid_receipt = "w569/slot-569/serve-inst569@0123456789abcdef"
    if receipt_mode == "missing":
        h1_emit = ":"
    elif receipt_mode == "empty":
        h1_emit = "printf 'WIP_STAGED_LAYOUT_SLOT=\\n'"
    elif receipt_mode == "legacy_unhashed":
        h1_emit = "printf 'WIP_STAGED_LAYOUT_SLOT=w569/slot-569/serve-inst569\\n'"
    elif receipt_mode == "bad_hex":
        h1_emit = "printf 'WIP_STAGED_LAYOUT_SLOT=w569/slot-569/serve-inst569@not16hex\\n'"
    elif receipt_mode == "duplicate":
        h1_emit = f"printf 'WIP_STAGED_LAYOUT_SLOT={valid_receipt}\\nWIP_STAGED_LAYOUT_SLOT={valid_receipt}\\n'"
    else:
        raise AssertionError(receipt_mode)

    ssh_stub = sb["bin_dir"] / "ssh"
    ssh_stub.write_text(
        "#!/usr/bin/env bash\n"
        + stub_log
        + 'case "$*" in\n'
        + '  *"python3 -I -"*) echo \'{"bytes": 124211863552, "boot_id": "fixture", "age_seconds": 0, "cached": false}\'; exit 0 ;;\n'
        + 'esac\n'
        + 'if [[ "$*" == *"bash -s --"* && "$*" != *"release_hub_mounts ()"* ]]; then\n'
        + '  if [[ "$*" == *"h0 "* ]]; then\n'
        + f'    printf \'WIP_STAGED_LAYOUT_SLOT={valid_receipt}\\n\'\n'
        + '  else\n'
        + f'    {h1_emit}\n'
        + '  fi\n'
        + '  exit 0\n'
        + 'fi\n'
        + 'exit 0\n'
    )
    ssh_stub.chmod(0o755)

    res = _run_launcher(sb)
    assert res.returncode != 0, f"expected fail-closed for {family}/{receipt_mode}, stderr={res.stderr}"
    # Must fail before starting ANY Spark worker or coordinator container!
    assert "cuteafd-spark-expert-h0-18080" not in res.stderr or "docker run -d" not in res.stderr, res.stderr
    assert not any(
        "docker run -d" in line and ("cuteafd-spark-expert-" in line or "expertd-native" in line)
        for line in res.stderr.splitlines()
    ), res.stderr


def test_launch_staging_never_prunes_sibling_layouts(tmp_path):
    """Findings #6 & #7: launch-time pruning is removed; staging never deletes old sibling layouts."""
    common_text = COMMON.read_text()
    run_family_text = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert "release_prune_stale_wip_layouts" not in common_text
    assert "release_prune_stale_wip_layouts" not in run_family_text

    cache = tmp_path / "caches"
    wip_root = cache / "builds" / "wip-noprune"
    bin_dir = tmp_path / "bin"
    _make_stub_docker(bin_dir, inspect_fail=True, ps_stdout="", mounts=[])
    _make_wip_slot(wip_root, "slot-np")

    layout_base = cache / "wip-run" / "noprune" / "slot-np" / "serve-inst"
    old_sibling = layout_base.parent / "serve-inst@0123456789abcdef"
    legacy_sibling = layout_base
    _seed_live_layout(old_sibling, "old-unmounted-sibling\n")
    _seed_live_layout(legacy_sibling, "legacy-sibling\n")

    old_ts = time.time() - 10 * 86400
    for d in (old_sibling, legacy_sibling):
        for cur, _, files in os.walk(d):
            os.utime(cur, (old_ts, old_ts))
            for fn in files:
                os.utime(os.path.join(cur, fn), (old_ts, old_ts))
    snap_old = _snapshot_tree(old_sibling)
    snap_legacy = _snapshot_tree(legacy_sibling)

    res = _stage_via_common(cache, wip_root, "slot-np", layout_base, extra_bin=bin_dir)
    assert res.returncode == 0, res.stderr
    assert _snapshot_tree(old_sibling) == snap_old, "staging deleted or mutated old unmounted sibling!"
    assert _snapshot_tree(legacy_sibling) == snap_legacy, "staging deleted or mutated legacy sibling!"


def test_cache_gc_handles_content_addressed_wip_run_layouts(tmp_path):
    """Findings #6 & #7: scripts/dev/cache-gc discovers, protects mounted, and cleans unmounted serve-<inst>@<hex>."""
    gc = _load_module("cache_gc_host_agent_569", ROOT / "scripts/lib/cache_gc_host_agent.py")
    cache = tmp_path / "cache"
    mounted_dir = cache / "wip-run/inst/slot/serve-x@0123456789abcdef"
    idle_dir = cache / "wip-run/inst/slot/serve-x@fedcba9876543210"
    _seed_live_layout(mounted_dir)
    _seed_live_layout(idle_dir)
    old_ts = time.time() - 10 * 86400
    for d in (mounted_dir, idle_dir):
        for cur, _, files in os.walk(d):
            os.utime(cur, (old_ts, old_ts))
            for fn in files:
                os.utime(os.path.join(cur, fn), (old_ts, old_ts))
    os.utime(cache / "wip-run/inst/slot", (old_ts, old_ts))
    os.utime(cache / "wip-run/inst", (old_ts, old_ts))

    found = {c.path.relative_to(cache).as_posix() for c in gc.candidates(cache)}
    assert "wip-run/inst/slot/serve-x@0123456789abcdef" in found
    assert "wip-run/inst/slot/serve-x@fedcba9876543210" in found

    bin_ok = tmp_path / "bin-gc"
    _make_stub_docker(bin_ok, ps_stdout="abcdef012345\n", mounts=[str(mounted_dir / "share")])
    res = subprocess.run(
        ["python3", str(CACHE_GC), "--root", str(cache), "--days", "1", "--no-docker-prune"],
        env={**minimal_env(), "PATH": f"{bin_ok}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert (mounted_dir / "share/release-entrypoint.sh").exists()
    assert not idle_dir.exists()


def test_wip_cards_stop_memory_worker_accepts_content_addressed_and_rejects_foreign(tmp_path, monkeypatch):
    """Finding #5: stop_memory_worker eliminates foo vs legacy foo-0123456789abcdef collision & checks label."""
    cards = _load_module("wip_cards_569", WIP_CARDS)
    captured: list[list[str]] = []

    def fake_run(cmd, timeout=None):
        captured.append(cmd)

    monkeypatch.setattr(cards, "run", fake_run)
    job = {
        "entry": {
            "run_args": ["--wip", "claude-bms483d"],
            "set": {
                "WIP_INSTANCE": "ch483d",
                "INSTANCE": "foo",
                "EXPERT_PORT": "18080",
            },
        }
    }
    cards.stop_memory_worker(job, "rhea")
    assert len(captured) == 1
    remote_argv = shlex.split(captured[0][-1])
    # remote_argv = ['python3', '-I', '-c', program, name, layout_base, instance]
    program, name, layout_base, instance = remote_argv[3], remote_argv[4], remote_argv[5], remote_argv[6]
    assert name == "cuteafd-spark-expert-rhea-18080"
    assert instance == "foo"
    assert layout_base.endswith("/wip-run/ch483d/claude-bms483d/serve-foo")

    case_idx = 0

    def run_check(mount_source: str, labels: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        nonlocal case_idx
        case_idx += 1
        fake_bin = tmp_path / f"bin-check-{case_idx}"
        fake_bin.mkdir(exist_ok=True)
        container_obj: dict[str, object] = {
            "Id": "cid123456789",
            "Mounts": [{"Destination": "/opt/cuteafd/bin", "Source": mount_source}],
        }
        if labels is not None:
            container_obj["Config"] = {"Labels": labels}
        payload = json.dumps([container_obj])
        (fake_bin / "docker").write_text(
            "#!/usr/bin/env bash\n"
            f'if [[ "$1" == inspect ]]; then printf \'%s\\n\' {shlex.quote(payload)}; exit 0; fi\n'
            'if [[ "$1" == stop ]]; then exit 0; fi\n'
            'exit 1\n'
        )
        (fake_bin / "docker").chmod(0o755)
        return subprocess.run(
            ["python3", "-I", "-c", program, name, layout_base, instance],
            env={**minimal_env(), "PATH": f"{fake_bin}:{os.environ['PATH']}"},
            capture_output=True,
            text=True,
            timeout=15,
        )

    prefix = f"/home/tj{layout_base}"
    # Legacy mount for instance `foo` (unlabeled or matching label) is accepted.
    assert run_check(f"{prefix}/bin").returncode == 0
    assert run_check(f"{prefix}/bin", {"io.cuteafd.serving.instance": "foo"}).returncode == 0
    # Hashed mount for instance `foo` with matching label is accepted.
    assert run_check(f"{prefix}@0123456789abcdef/bin", {"io.cuteafd.serving.instance": "foo"}).returncode == 0
    # Regression for Finding #5: legacy instance `foo-0123456789abcdef` MUST NOT match instance `foo`!
    assert run_check(f"{prefix}-0123456789abcdef/bin").returncode != 0
    assert run_check(
        f"{prefix}-0123456789abcdef@fedcba9876543210/bin",
        {"io.cuteafd.serving.instance": "foo-0123456789abcdef"},
    ).returncode != 0
    # Hashed mount without label or with mismatched label MUST be refused.
    assert run_check(f"{prefix}@0123456789abcdef/bin").returncode != 0
    assert run_check(f"{prefix}@0123456789abcdef/bin", {"io.cuteafd.serving.instance": "other"}).returncode != 0
    assert run_check(
        f"{prefix}@0123456789abcdef/bin",
        {"io.cuteafd.serving.instance": "foo-0123456789abcdef"},
    ).returncode != 0
    # Legacy mount with mismatched label MUST be refused.
    assert run_check(f"{prefix}/bin", {"io.cuteafd.serving.instance": "other"}).returncode != 0
    # Foreign instances, wrong slots, or non-16hex suffixes must be refused.
    assert run_check(f"{prefix}-other/bin").returncode != 0
    assert run_check(f"{prefix}@0123456789abcde/bin", {"io.cuteafd.serving.instance": "foo"}).returncode != 0
    assert run_check(
        "/home/tj/Developer/cuteafd/peerswarm.state/caches/wip-run/ch483d/other-slot/serve-foo@0123456789abcdef/bin",
        {"io.cuteafd.serving.instance": "foo"},
    ).returncode != 0


def test_v41_mul1_preflight_rejects_missing_coordinator_receipt(tmp_path):
    sb = _setup_launcher_sandbox(tmp_path, family="deepseek_v41", spark_count=1, execute_remote_stage=True)
    for rel in ("scripts/build/spark-exl3-metadata.py", "python/tools/lib/_fitq_aot.py"):
        (sb["repo"] / rel).parent.mkdir(parents=True, exist_ok=True)
        copy_input(ROOT / rel, sb["repo"] / rel)
    raw = sb["wip_root"] / "slots/slot-569/coordinator/workspace/.cuteafd-wip"
    package = raw / "exl3/exl3-v41-k2p53-mul1"
    package.mkdir(parents=True)
    (package / "manifest.json").write_text(json.dumps({"mul1_a8_decode": True}))
    result = _run_launcher(sb, "--dry-run")
    assert result.returncode != 0
    assert "missing or invalid coordinator Spark EXL3 receipt" in result.stderr
    assert not list(sb["dryrun_tmp"].iterdir())
