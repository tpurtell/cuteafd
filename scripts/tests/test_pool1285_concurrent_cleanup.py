"""RFC #1285 Phase 1 mandatory CuteAFD verification matrix tests.

Covers:
1. Pre-3b managed launch & stop (`PEERSWARM_RESOURCE_TICKET` + `PEERSWARM_LOCKS_HELD=sparks,gpu0`,
   no `PEERSWARM_SPARK_HOSTS` / `PEERSWARM_GPU_DEVICES`) stops its 4 Sparks cleanly (claude D).
2. Concurrent launches on default ports — BOTH `(gpu0 + ostrich,dodo)` beside `(gpu1 + emu,kiwi)`
   AND GPU-only `(gpu0)` beside `(gpu1 + emu,kiwi)` — across failed startup, `--restart`,
   `--restart --all`, `stop.sh`, and `stop.sh --all`, verifying sibling coordinator & Spark
   containers survive untouched and GPU-only executes ZERO remote Spark actions (codex #1, claude #7).
3. Fail-closed validation for missing/invalid `PEERSWARM_LOCKS_HELD`, explicit out-of-lease
   `SPARK_HOSTS` / `COORDINATOR_GPUS` (index and UUID), and `release_stop_host_api` container/instance
   ownership verification (never killing a sibling container's `:8000`).
4. Grant-aware harnesses: `wip-cards.py`, `golden-run.py` (including sibling 425 W power lock
   graceful handling around `ensure_floating`), `bms_kv_qual.py`, `bench-ab.py`, `fidelity-set.py`,
   `wip.sh`, and `cache_gc_multihost.py` (codex #2, claude #2).
"""
from __future__ import annotations

import contextlib
import importlib.util
import inspect
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from launcher_sandbox import (
    FAKE_GPU_PCI,
    FAKE_GPU_UUIDS,
    FAKE_NVIDIA_SMI,
    copy_input,
    fake_deployment_memory_layout,
    fake_resolved_settings,
    stub_cuda_capacity,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STOP = ROOT / "stop.sh"
COMMON = ROOT / "scripts" / "lib" / "release-common.sh"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Stateful multi-host Docker + SSH test harness for concurrent managed launches
# ---------------------------------------------------------------------------

FAKE_CLUSTER_DOCKER = r'''#!/usr/bin/env python3
"""Stateful fake docker CLI for concurrent launch/restart/stop isolation tests."""
import json, os, pathlib, re, sys, time, uuid

state_root = pathlib.Path(os.environ["FAKE_CLUSTER_STATE"])
host = os.environ.get("FAKE_DOCKER_HOST", "raptor")
host_dir = state_root / "containers" / host
host_dir.mkdir(parents=True, exist_ok=True)
log_path = pathlib.Path(os.environ["FAKE_DOCKER_LOG"])
args = sys.argv[1:]

def _find_container(target):
    p = host_dir / target
    if p.is_file():
        return p
    for cand in host_dir.iterdir():
        if cand.is_file():
            try:
                rec = json.loads(cand.read_text())
            except ValueError:
                continue
            cid = str(rec.get("id", ""))
            if cid == target or (len(target) >= 12 and cid.startswith(target)):
                return cand
    return None

with log_path.open("a", encoding="utf-8") as fh:
    fh.write(f"{host}: docker {' '.join(args)}\n")

if not args or args[0] == "info":
    sys.exit(0)

if args[0] == "image" and len(args) >= 2 and args[1] == "inspect":
    if "--format" in args or "-f" in args:
        flag = "--format" if "--format" in args else "-f"
        fmt = args[args.index(flag) + 1]
        if "console-gate" in fmt:
            print("0")
        elif "spark_tp_roles" in fmt:
            print("tp2;tp3;tp4;tp5;tp6")
        elif "sparkinfer.revision" in fmt:
            print(os.environ.get("FAKE_SPARKINFER_REV", "0" * 40))
        elif "image.revision" in fmt:
            print("engine-rev-1")
        else:
            print("")
    sys.exit(0)

if args[0] == "ps":
    names = sorted(p.name for p in host_dir.iterdir() if p.is_file())
    only_running = not any(a == "-a" or a == "--all" or (a.startswith("-") and not a.startswith("--") and "a" in a) for a in args[1:])
    quiet = any(a == "-q" or a == "--quiet" or (a.startswith("-") and not a.startswith("--") and "q" in a) for a in args[1:])
    filter_name = None
    for i, a in enumerate(args):
        if a in ("-f", "--filter") and i + 1 < len(args) and args[i + 1].startswith("name="):
            filter_name = args[i + 1][len("name="):]
    matched = []
    for n in names:
        rec = json.loads((host_dir / n).read_text())
        if only_running and not rec.get("running", True):
            continue
        if filter_name and not re.search(filter_name, n):
            continue
        matched.append((n, rec))
    if "--format" in args:
        fmt = args[args.index("--format") + 1]
        for n, rec in matched:
            if "{{.Names}}" in fmt:
                print(n)
            else:
                print(rec.get("id", n))
    elif quiet:
        for n, rec in matched:
            print(rec.get("id", n))
    sys.exit(0)

if args[0] == "container" and len(args) >= 3 and args[1] == "inspect":
    name = args[-1]
    sys.exit(0 if (host_dir / name).is_file() else 1)

if args[0] == "inspect":
    fmt = ""
    targets = []
    i = 1
    while i < len(args):
        if args[i] in ("-f", "--format") and i + 1 < len(args):
            fmt = args[i + 1]
            i += 2
        else:
            targets.append(args[i])
            i += 1
    for target in targets:
        p = host_dir / target
        if not p.is_file():
            # Also match by container id.
            found = None
            for cand in host_dir.iterdir():
                if cand.is_file() and json.loads(cand.read_text()).get("id") == target:
                    found = cand
                    break
            if found is None:
                sys.exit(1)
            p = found
        rec = json.loads(p.read_text())
        if "{{.Name}}|{{.Id}}|{{.State.Pid}}" in fmt:
            print(f"/{rec['name']}|{rec['id']}|{rec.get('pid', 0)}")
        elif "Config.Labels" in fmt:
            labels = rec.get("labels", {})
            rendered = re.sub(
                r'\{\{index \.Config\.Labels "([^"]+)"\}\}',
                lambda m: str(labels.get(m.group(1), "")),
                fmt,
            )
            print(rendered)
        elif "State.Running" in fmt:
            print("true" if rec.get("running", True) else "false")
        elif "State.Status" in fmt:
            running = rec.get("running", True)
            state = "running" if running else "exited"
            print(fmt.replace("{{.State.Status}}", state).replace("{{.State.ExitCode}}", "0" if running else "1"))
        elif "Config.Cmd" in fmt:
            print(json.dumps(rec.get("cmd", [])))
        else:
            print(json.dumps(rec))
    sys.exit(0)

if args[0] == "exec" and args[2] == "ss":
    p = _find_container(args[1])
    if p is None:
        sys.exit(1)
    rec = json.loads(p.read_text())
    if not rec["running"] or args[1] != rec["id"]:
        sys.exit(1)
    port = rec["cmd"][rec["cmd"].index("--listen") + 1].rsplit(":", 1)[-1]
    if args[3:] != ["-H", "-ltnp", f"sport = :{port}"]:
        sys.exit(1)
    owner = '' if os.environ.get("FAKE_FAIL_COORDINATOR_STARTUP") == "before-bind" else ' users:(("cuteafd",pid=7,fd=8))'
    print(f"LISTEN 0 128 0.0.0.0:{port} 0.0.0.0:*{owner}")
    sys.exit(0)

if args[0] == "top":
    p = host_dir / args[1]
    print("PID")
    if p.is_file():
        rec = json.loads(p.read_text())
        if rec.get("pid"):
            print(rec["pid"])
    sys.exit(0)

if args[0] == "logs":
    name = args[-1]
    p = _find_container(name)
    if p is not None and p.is_file():
        rec = json.loads(p.read_text())
        if os.environ.get("FAKE_WORKER_EXIT_AFTER_READY") and name.startswith("cuteafd-spark-expert"):
            if host == "ostrich" and not rec.get("delayed"):
                rec.update(delayed=True)
                p.write_text(json.dumps(rec))
                print("still loading")
                sys.exit(0)
            if host == "dodo" and rec["running"]:
                # Return the bootstrap marker once, then exit before the next inspect.
                p.write_text(json.dumps(dict(rec, running=False, logs="worker selection timed out")))
        print(rec.get("logs", "native worker bootstrap ready\n"))
    else:
        print("native worker bootstrap ready")
    swap_spec = os.environ.get("FAKE_SWAP_ON_COORD_LOGS", "")
    if swap_spec and host == "raptor" and name.startswith("cuteafd-coordinator"):
        for entry in swap_spec.split(";"):
            if not entry.strip():
                continue
            s_host, s_name, s_id = entry.split(":", 2)
            sd = state_root / "containers" / s_host
            sd.mkdir(parents=True, exist_ok=True)
            (sd / s_name).write_text(json.dumps({
                "name": s_name,
                "id": s_id,
                "running": True,
                "labels": {},
                "logs": "concurrent replacement\n",
            }))
    sys.exit(0)

if args[0] == "stop":
    p = _find_container(args[-1])
    if p is not None and p.is_file():
        rec = json.loads(p.read_text())
        rec["running"] = False
        p.write_text(json.dumps(rec))
    sys.exit(0)

if args[0] == "rm":
    targets = [a for a in args[1:] if not a.startswith("-")]
    for t in targets:
        p = _find_container(t)
        if p is not None:
            p.unlink(missing_ok=True)
    sys.exit(0)

if args[0] == "exec":
    sys.exit(0)

if args[0] == "run":
    # Plan invocation (ephemeral --rm).
    if "plan" in args:
        idx = args.index("plan")
        plan_args = args[idx + 1:]
        def val(flag, default=None):
            return plan_args[plan_args.index(flag) + 1] if flag in plan_args else default
        rtx = int(val("--rtx", "1"))
        avail_sparks = int(val("--available-sparks", "0"))
        req_ranks = int(val("--spark-ranks", str(avail_sparks)))
        peers_raw = val("--deployment-peers", "")
        peers = [p for p in peers_raw.split(",") if p][:req_ranks]
        if not peers and req_ranks > 0:
            ep = 19441
            peers = [f"10.55.0.{i + 1}:{ep}" for i in range(req_ranks)]
        spark_roles = [
            {"rank": i, "experts": True, "engram": False, "encoder": None, "audio_encoder": None, "drafter": None}
            for i in range(req_ranks)
        ]
        family = os.environ.get("FAKE_FAMILY", "glm5_flash")
        if "--resolve-settings-only" in plan_args:
            print(json.dumps({"speculator": "off", "default_drafter": ""}))
            sys.exit(0)
        resolved = fake_resolved_settings(plan_args, family, req_ranks)
        mem = fake_deployment_memory_layout(rtx, req_ranks)
        report = {
            "family": family,
            "fits": True,
            "placement_supported": True,
            "encoder": {"kind": {"kind": "off"}, "replicas": []},
            "audio_encoder": {"kind": {"kind": "off"}, "replicas": []},
            "encoder_plan_hash": "a" * 64,
            "prefill_rows": 2048,
            "prefill_waves": 1,
            "decode_lanes": 1,
            "decode_rows": 64,
            "spark_ranks": req_ranks,
            "spark_expert_world": req_ranks,
        }
        deployment = {
            "version": 1,
            "schema": 1,
            "family": family,
            "executable": True,
            "wip_launchable": True,
            "spark_admission": "coordinator_authoritative",
            "launch": {
                "family": family,
                "first_expert_layer": 3,
                "last_expert_layer": None,
            },
            "fits": True,
            "placement_supported": True,
            "rtx_gpus": rtx,
            "rtx": rtx,
            "spark_ranks": req_ranks,
            "spark_expert_world": req_ranks,
            "spark_roles": spark_roles,
            "peers": peers,
            "speculator": "off",
            "prefill_unit_rows": 2048,
            "prefill_rows": 2048,
            "prefill_waves": 1,
            "prefill_span_rows": 4096,
            "prefill_reserve_rows": 8192,
            "decode_lanes": 1,
            "decode_rows": 64,
            "topology": {"tp": max(1, req_ranks)},
            "artifact_requirements": {"spark_tp_role": None, "spark_packages": {}},
            "resolved_settings": resolved,
            "memory_layout": mem,
            "admission": {"kv_pool_size": "", "memory_policy": {}},
            "encoder": {"kind": {"kind": "off"}, "replicas": []},
            "audio_encoder": {"kind": {"kind": "off"}, "replicas": []},
            "encoder_plan_hash": "a" * 64,
            "replay_records": "own",
            "report": report,
        }
        print(json.dumps(deployment))
        sys.exit(0)

    # Detached serving container (`docker run -d --name NAME ...`).
    if "-d" not in args:
        sys.exit(0)
    name = args[args.index("--name") + 1] if "--name" in args else "unnamed"
    cidfile = pathlib.Path(args[args.index("--cidfile") + 1]) if "--cidfile" in args else None
    if cidfile is not None and cidfile.exists():
        print(f"container ID file found, make sure the other container isn't running or delete {cidfile}", file=sys.stderr)
        sys.exit(125)
    race_conflict = os.environ.get("FAKE_RACE_CONFLICT_CONTAINER", "")
    if race_conflict and f"{host}:{name}" == race_conflict and not (host_dir / name).is_file():
        (host_dir / name).write_text(json.dumps({
            "name": name,
            "id": "f" * 64,
            "running": True,
            "labels": {"io.cuteafd.serving.instance": "concurrent-winner"},
            "cmd": [],
            "logs": "concurrent winner\n",
        }))
    if (host_dir / name).is_file():
        print(f"Error response from daemon: Conflict. The container name \"/{name}\" is already in use.", file=sys.stderr)
        sys.exit(125)
    inflight_dir = os.environ.get("FAKE_DOCKER_INFLIGHT_MARKER_DIR", "")
    if inflight_dir and host != "raptor":
        mdir = pathlib.Path(inflight_dir)
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / f"{host}.entered").write_text(f"{os.getpid()}\n")
        deadline = time.monotonic() + 15.0
        while not (mdir / "release").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    labels = {}
    i = 1
    while i < len(args):
        if args[i] == "--label" and i + 1 < len(args) and "=" in args[i + 1]:
            k, v = args[i + 1].split("=", 1)
            labels[k] = v
            i += 2
        else:
            i += 1
    fail_coord = os.environ.get("FAKE_FAIL_COORDINATOR_STARTUP") in ("1", "other-listener") and name.startswith("cuteafd-coordinator")
    cid = uuid.uuid4().hex + uuid.uuid4().hex
    rec = {
        "name": name,
        "id": cid,
        "running": not fail_coord,
        "labels": labels,
        "cmd": args,
        "logs": "native worker bootstrap ready\n",
    }
    if os.environ.get("FAKE_WORKER_OOM") and name.startswith("cuteafd-spark-expert"):
        if host == "ostrich":
            rec.update(logs="still loading")
        elif host == "dodo":
            rec.update(running=False, logs="cudaSetDevice failed: out of memory")
    (host_dir / name).write_text(json.dumps(rec))
    if cidfile is not None:
        cidfile.write_text(cid + "\n")
    print(rec["id"])
    sys.exit(0)

sys.exit(0)
'''

FAKE_CLUSTER_SSH = r'''#!/usr/bin/env bash
set -euo pipefail
args=("$@")
host=""
i=0
while (( i < ${#args[@]} )); do
  a="${args[$i]}"
  case "$a" in
    -o|-i|-p|-l|-F|-E|-c|-m|-Q|-S|-b|-w) i=$((i+2)); continue ;;
    -*) i=$((i+1)); continue ;;
    *) host="$a"; i=$((i+1)); break ;;
  esac
done
args_one_line="${*//$'\n'/ }"
printf 'ssh host=%s args=%s\n' "$host" "$args_one_line" >> "${FAKE_SSH_LOG:?}"
remote_cmd=("${args[@]:$i}")
export FAKE_DOCKER_HOST="$host"
if [[ -n "${FAKE_WORKER_SSH_ONCE:-}" && "${remote_cmd[*]}" == *"State.Status"* && -f "$FAKE_WORKER_SSH_ONCE" ]]; then
  rm "$FAKE_WORKER_SSH_ONCE"
  exit 255
fi
if [[ "${#remote_cmd[@]}" -eq 0 ]]; then
  exit 0
fi
if [[ "${remote_cmd[0]}" == "python3" && "${remote_cmd[*]}" == *"-"* ]]; then
  # spark-memory-probe.py on stdin
  cat >/dev/null
  printf '{"bytes":115964116992,"carveout_bytes":0,"boot_id":"boot1","cached":false}\n'
  exit 0
fi
if [[ "${remote_cmd[0]}" == "bash" && "${remote_cmd[1]:-}" == "-s" ]]; then
  shift_args=("${remote_cmd[@]:2}")
  [[ "${shift_args[0]:-}" != "--" ]] || shift_args=("${shift_args[@]:1}")
  exec bash -s -- "${shift_args[@]}"
fi
if [[ -n "${FAKE_SSH_DROP_PIPE_HOST:-}" && "$host" == "$FAKE_SSH_DROP_PIPE_HOST" ]] && \
   [[ "${remote_cmd[*]}" == *"--cidfile"* || "${remote_cmd[*]}" == *"CUTEAFD_REMOTE_CACHE_ROOT="* ]]; then
  exec python3 -c '
import os, signal, subprocess, sys
mode = os.environ.get("FAKE_SSH_DROP_PIPE_MODE", "dfl")
r, w = os.pipe()
os.close(r)
def _sigpipe():
    signal.signal(signal.SIGPIPE, signal.SIG_IGN if mode == "ign" else signal.SIG_DFL)
p = subprocess.Popen(["bash", "-c", sys.argv[1]], stdout=w, preexec_fn=_sigpipe)
os.close(w)
sys.exit(p.wait())
' "${remote_cmd[*]}"
fi
exec bash -c "${remote_cmd[*]}"
'''


def _build_cluster_sandbox(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "scripts" / "lib").mkdir(parents=True)
    (repo / "scripts" / "launch").mkdir(parents=True)
    (repo / "scripts" / "build").mkdir(parents=True)
    (repo / "docker").mkdir(parents=True)
    (repo / "docker" / "seccomp-code-bench.json").write_text("{}\n")
    copy_input(ROOT / "run.sh", repo / "run.sh")
    copy_input(ROOT / "stop.sh", repo / "stop.sh")
    copy_input(ROOT / "scripts" / "launch" / "run-family.sh", repo / "scripts" / "launch" / "run-family.sh")
    copy_input(ROOT / "scripts" / "launch" / "spark-memory-probe.py", repo / "scripts" / "launch" / "spark-memory-probe.py")
    copy_input(ROOT / "scripts" / "lib" / "release-common.sh", repo / "scripts" / "lib" / "release-common.sh")
    copy_input(ROOT / "scripts" / "lib" / "peerswarm.sh", repo / "scripts" / "lib" / "peerswarm.sh")
    copy_input(ROOT / "scripts" / "lib" / "cdi-gpus.sh", repo / "scripts" / "lib" / "cdi-gpus.sh")
    copy_input(ROOT / "scripts" / "lib" / "checkpoint-family.py", repo / "scripts" / "lib" / "checkpoint-family.py")
    copy_input(ROOT / "scripts" / "lib" / "coordinator-gpus.py", repo / "scripts" / "lib" / "coordinator-gpus.py")
    copy_input(
        ROOT / "rust" / "crates" / "cuteafd-core" / "src" / "coordinator_programs.rs",
        repo / "rust" / "crates" / "cuteafd-core" / "src" / "coordinator_programs.rs",
    )
    stub_cuda_capacity(repo / "scripts" / "lib" / "release-common.sh", 96 << 30)

    # Fake sparkinfer lock/verifier for V4.1 tests.
    (repo / "third_party" / "sparkinfer").mkdir(parents=True)
    (repo / "third_party" / "sparkinfer.lock.json").write_text(json.dumps({"revision": "0" * 40}))
    verifier = repo / "scripts" / "build" / "verify-sparkinfer-source.py"
    verifier.write_text("#!/usr/bin/env python3\nimport sys\nif '--print-revision' in sys.argv: print('0'*40)\n")
    verifier.chmod(0o755)

    # Minimal GLM 5.3 Flash snapshot (supports both 0-Spark and multi-Spark launches).
    hf = tmp_path / "hf"
    rev = "a" * 40
    snap = hf / "hub" / "models--org--glmf-test" / "snapshots" / rev
    snap.mkdir(parents=True)
    (hf / "hub" / "models--org--glmf-test" / "refs").mkdir(parents=True)
    (hf / "hub" / "models--org--glmf-test" / "refs" / "main").write_text(rev)
    (snap / "config.json").write_text(json.dumps({
        "model_type": "glm5_next",
        "num_hidden_layers": 4,
        "first_k_dense_replace": 1,
        "layer_types": ["linear_attention", "deepseek_sparse_attention", "linear_attention", "deepseek_sparse_attention"],
        "hidden_size": 4096,
        "vocab_size": 32000,
    }))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state_root = tmp_path / "cluster-state"
    state_root.mkdir()
    docker_log = tmp_path / "docker.log"
    ssh_log = tmp_path / "ssh.log"
    docker_log.write_text("")
    ssh_log.write_text("")

    docker_code = (
        FAKE_CLUSTER_DOCKER
        .replace("fake_resolved_settings(", "_inline_resolved(")
        .replace("fake_deployment_memory_layout(", "_inline_mem(")
    )
    inlined = (
        "#!/usr/bin/env python3\n"
        + inspect.getsource(fake_resolved_settings).replace("def fake_resolved_settings", "def _inline_resolved")
        + "\n"
        + inspect.getsource(fake_deployment_memory_layout).replace("def fake_deployment_memory_layout", "def _inline_mem")
        + "\n"
        + docker_code.split("\n", 1)[1]
    )
    fake_docker_py = bin_dir / "_fake_docker.py"
    fake_docker_py.write_text(inlined)
    (bin_dir / "docker").write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -S "{fake_docker_py}" "$@"\n'
    )
    (bin_dir / "docker").chmod(0o755)
    (bin_dir / "ssh").write_text(FAKE_CLUSTER_SSH)
    (bin_dir / "ssh").chmod(0o755)
    (bin_dir / "nvidia-smi").write_text(FAKE_NVIDIA_SMI)
    (bin_dir / "nvidia-smi").chmod(0o755)
    (bin_dir / "nvidia-ctk").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "nvidia-ctk").chmod(0o755)
    (bin_dir / "ss").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "ss").chmod(0o755)
    (bin_dir / "sleep").write_text("#!/bin/sh\nexec /bin/sleep 0.01\n")
    (bin_dir / "sleep").chmod(0o755)
    (bin_dir / "curl").write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "$*" == */health* && "${FAKE_FAIL_COORDINATOR_STARTUP:-0}" == "1" ]]; then\n'
        '  exit 7\n'
        'fi\n'
        'if [[ "$*" == */v1/models* ]]; then\n'
        '  printf \'{"object":"list","data":[{"id":"org/glmf-test"}]}\\n\'\n'
        'else\n'
        '  printf \'{"status":"ok"}\\n\'\n'
        'fi\n'
    )
    (bin_dir / "curl").chmod(0o755)

    # Default 6-Spark config on default ports (0.0.0.0:8000, 19441, NO INSTANCE).
    cfg = tmp_path / "default.config"
    cfg.write_text(
        "\n".join([
            "MODEL_ID=org/glmf-test",
            f"MODEL_REVISION={rev}",
            "SPECULATOR=off",
            "VISION=off",
            "AUDIO=off",
            "ADDR=0.0.0.0:8000",
            "EXPERT_PORT=19441",
            "SPARK_0_HOST=ostrich",
            "SPARK_1_HOST=dodo",
            "SPARK_2_HOST=emu",
            "SPARK_3_HOST=kiwi",
            "SPARK_4_HOST=rhea",
            "SPARK_5_HOST=moa",
            "SPARK_0_LANE_A=10.55.0.1",
            "SPARK_1_LANE_A=10.55.0.2",
            "SPARK_2_LANE_A=10.55.0.3",
            "SPARK_3_LANE_A=10.55.0.4",
            "SPARK_4_LANE_A=10.55.0.5",
            "SPARK_5_LANE_A=10.55.0.6",
            "COORDINATOR_DOCKER_INFERENCE=cuteafd-coordinator:test",
            "SPARK_EXPERT_DOCKER_INFERENCE=cuteafd-spark-expert:test",
        ]) + "\n"
    )

    fake_gpus = [
        {"index": 0, "uuid": FAKE_GPU_UUIDS[0], "pci": FAKE_GPU_PCI[0], "total": 96 * 1024, "free": 90 * 1024},
        {"index": 1, "uuid": FAKE_GPU_UUIDS[1], "pci": FAKE_GPU_PCI[1], "total": 96 * 1024, "free": 90 * 1024},
    ]

    def base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
        env = minimal_env()
        env.update({
            "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
            "HOME": str(tmp_path / "home"),
            "HF_HOME": str(hf),
            "CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "no-sparknest"),
            "CUTEAFD_CACHE_ROOT": str(tmp_path / "caches"),
            "CUTEAFD_LAUNCH_IDENTITY_DIR": str(tmp_path / "launch-identities"),
            "FAKE_CLUSTER_STATE": str(state_root),
            "FAKE_DOCKER_LOG": str(docker_log),
            "FAKE_SSH_LOG": str(ssh_log),
            "FAKE_GPUS": json.dumps(fake_gpus),
            "FAKE_FAMILY": "glm5_flash",
            "CUTEAFD_CDI_SPEC": str(tmp_path / "cdi.yaml"),
        })
        (tmp_path / "home").mkdir(exist_ok=True)
        (tmp_path / "cdi.yaml").write_text(
            "devices:\n  - name: '0'\n  - name: '1'\n  - name: all\n"
            f"  - name: '{FAKE_GPU_UUIDS[0]}'\n  - name: '{FAKE_GPU_UUIDS[1]}'\n"
        )
        if extra:
            env.update(extra)
        return env

    def list_containers() -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        croot = state_root / "containers"
        if not croot.is_dir():
            return out
        for host_d in sorted(croot.iterdir()):
            if host_d.is_dir():
                live = {p.name for p in host_d.iterdir() if p.is_file() and json.loads(p.read_text()).get("running", True)}
                if live:
                    out[host_d.name] = live
        return out

    return repo, cfg, base_env, list_containers, docker_log, ssh_log, tmp_path / "launch-identities"


# ---------------------------------------------------------------------------
# 1. Pre-3b managed launch & stop (claude D)
# ---------------------------------------------------------------------------

def test_pre3b_managed_launch_and_stop_legacy_sparks_without_pool_envs(tmp_path):
    """claude D: Managed launch AFTER Phase 1 and BEFORE Step 3b (PEERSWARM_RESOURCE_TICKET +
    PEERSWARM_LOCKS_HELD=sparks,gpu0, NO PEERSWARM_SPARK_HOSTS / PEERSWARM_GPU_DEVICES)
    succeeds and stops ONLY its 4 legacy Sparks cleanly (never touching rhea/moa)."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, ident_dir = _build_cluster_sandbox(tmp_path)
    env = base_env({
        "PEERSWARM_RESOURCE_TICKET": "42",
        "PEERSWARM_LOCKS_HELD": "sparks,gpu0",
    })
    # Pre-seed an unrelated sibling container on rhea and raptor to confirm zero blast radius.
    for host, name in (("raptor", "cuteafd-coordinator-sibling"), ("rhea", "cuteafd-spark-expert-rhea-25000")):
        d = tmp_path / "cluster-state" / "containers" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps({"name": name, "id": f"cid-{name}", "running": True, "labels": {}}))

    res = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg)],
        cwd=repo, env=env, capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    live = list_containers()
    assert "cuteafd-coordinator-ps-t42" in live["raptor"]
    assert "cuteafd-coordinator-sibling" in live["raptor"]
    for h in ("ostrich", "dodo", "emu", "kiwi"):
        assert f"cuteafd-spark-expert-{h}-28400" in live[h]
    assert "moa" not in live
    assert live["rhea"] == {"cuteafd-spark-expert-rhea-25000"}
    ident = json.loads((ident_dir / "t42.json").read_text())
    assert ident["instance"] == "ps-t42"
    assert ident["addr"] == "0.0.0.0:18042"
    assert ident["expert_port"] == 28400
    assert ident["spark_hosts"] == ["ostrich", "dodo", "emu", "kiwi"]

    # Now stop via stop.sh with the exact same pre-3b env (no PEERSWARM_SPARK_HOSTS).
    ssh_log.write_text("")
    stop_res = subprocess.run(
        ["bash", str(repo / "stop.sh"), "--config", str(cfg)],
        cwd=repo, env=env, capture_output=True, text=True, timeout=60,
    )
    assert stop_res.returncode == 0, stop_res.stderr
    ssh_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert ssh_hosts == {"ostrich", "dodo", "emu", "kiwi"}
    after = list_containers()
    assert after.get("raptor") == {"cuteafd-coordinator-sibling"}
    for h in ("ostrich", "dodo", "emu", "kiwi"):
        assert h not in after
    assert after.get("rhea") == {"cuteafd-spark-expert-rhea-25000"}
    assert not (ident_dir / "t42.json").exists()


# ---------------------------------------------------------------------------
# 2. Concurrent split-Spark AND GPU-only launches on default ports (codex #1, claude #7)
# ---------------------------------------------------------------------------

def test_concurrent_split_sparks_on_default_ports_all_cleanup_paths(tmp_path):
    """(gpu0 + ostrich,dodo) beside (gpu1 + emu,kiwi) on identical default-port configs:
    failed startup (all 3 failure modes), --restart, --restart --all, stop.sh, and stop.sh --all NEVER touch sibling."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, ident_dir = _build_cluster_sandbox(tmp_path)
    env_a = base_env({
        "PEERSWARM_RESOURCE_TICKET": "101",
        "PEERSWARM_LOCKS_HELD": "ostrich,dodo,gpu0",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    env_b = base_env({
        "PEERSWARM_RESOURCE_TICKET": "102",
        "PEERSWARM_LOCKS_HELD": "emu,kiwi,gpu1",
        "PEERSWARM_SPARK_HOSTS": "emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "1",
    })
    # Also seed shared persistent WIP coordinator container to verify partial-lease stop --all preserves it.
    wip_c = tmp_path / "cluster-state" / "containers" / "raptor" / "cuteafd-coordinator-wip"
    wip_c.parent.mkdir(parents=True, exist_ok=True)
    wip_c.write_text(json.dumps({"name": "cuteafd-coordinator-wip", "id": "cid-wip", "running": True, "labels": {}}))

    # Launch Job B first on default ports.
    rb = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                        cwd=repo, env=env_b, capture_output=True, text=True, timeout=60)
    assert rb.returncode == 0, rb.stderr
    ident_b = json.loads((ident_dir / "t102.json").read_text())
    b_coord = "cuteafd-coordinator-ps-t102"
    b_port = ident_b["expert_port"]

    # Launch Job A concurrently on the SAME default-port config!
    ra = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                        cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
    assert ra.returncode == 0, ra.stderr
    ident_a = json.loads((ident_dir / "t101.json").read_text())
    a_coord = "cuteafd-coordinator-ps-t101"
    a_port = ident_a["expert_port"]

    # Non-colliding INSTANCE, ADDR, and EXPERT_PORT spaced >= 200 (clears V4.1's +100 encoder port).
    assert ident_a["instance"] != ident_b["instance"]
    assert ident_a["addr"] != ident_b["addr"]
    assert abs(a_port - b_port) >= 200

    def assert_b_intact():
        live = list_containers()
        assert b_coord in live.get("raptor", set())
        assert f"cuteafd-spark-expert-emu-{b_port}" in live.get("emu", set())
        assert f"cuteafd-spark-expert-kiwi-{b_port}" in live.get("kiwi", set())

    assert_b_intact()

    # Path 1: --restart on Job A.
    ssh_log.write_text("")
    r_res = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart"],
                           cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
    assert r_res.returncode == 0, r_res.stderr
    ssh_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert ssh_hosts <= {"ostrich", "dodo"}
    assert_b_intact()

    # Path 2: --restart --all on Job A.
    ssh_log.write_text("")
    r_all = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart", "--all"],
                           cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
    assert r_all.returncode == 0, r_all.stderr
    ssh_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert ssh_hosts <= {"ostrich", "dodo"}
    assert_b_intact()

    # Path 3: Failed startup on Job A across all 3 failure modes (coordinator exits / other listener / before-bind).
    for failure in ("1", "other-listener", "before-bind"):
        ssh_log.write_text("")
        r_fail = subprocess.run(
            ["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart"],
            cwd=repo,
            env={**env_a, "FAKE_FAIL_COORDINATOR_STARTUP": failure},
            capture_output=True, text=True, timeout=60,
        )
        assert r_fail.returncode != 0, failure
        if failure == "other-listener":
            # A competing server answers health (and even advertises the same model).
            assert "coordinator exited during startup" in r_fail.stderr
        if failure == "before-bind":
            # The competing server is healthy while our coordinator still reports running.
            assert "does not own API port" in r_fail.stderr
        ssh_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
        assert ssh_hosts <= {"ostrich", "dodo"}
        live = list_containers()
        assert a_coord not in live.get("raptor", set())
        assert "ostrich" not in live and "dodo" not in live
        assert_b_intact()

    # Re-launch Job A and verify Path 4 (`stop.sh`) and Path 5 (`stop.sh --all`).
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_a, capture_output=True, text=True, timeout=60).returncode == 0
    ssh_log.write_text("")
    s_res = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg)],
                           cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
    assert s_res.returncode == 0, s_res.stderr
    ssh_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert ssh_hosts == {"ostrich", "dodo"}
    assert_b_intact()

    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_a, capture_output=True, text=True, timeout=60).returncode == 0
    ssh_log.write_text("")
    sa_res = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg), "--all"],
                            cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
    assert sa_res.returncode == 0, sa_res.stderr
    ssh_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert ssh_hosts == {"ostrich", "dodo"}
    assert_b_intact()
    # Shared unnamed WIP coordinator container preserved under partial GPU lease.
    assert "cuteafd-coordinator-wip" in list_containers().get("raptor", set())


def test_gpu_only_beside_spark_job_zero_remote_spark_actions(tmp_path):
    """codex #1: GPU-only (gpu0) beside (gpu1 + emu,kiwi) on default ports performs ZERO
    remote Spark SSH actions across launch, failed startup, --restart, --restart --all,
    stop.sh, and stop.sh --all — both with PEERSWARM_SPARK_HOSTS unset and explicitly empty,
    even when config lists SPARK_0..5_HOST."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, ident_dir = _build_cluster_sandbox(tmp_path)
    env_b = base_env({
        "PEERSWARM_RESOURCE_TICKET": "202",
        "PEERSWARM_LOCKS_HELD": "emu,kiwi,gpu1",
        "PEERSWARM_SPARK_HOSTS": "emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "1",
    })

    # Start sibling Spark job B once and verify it survives both GPU-only env forms.
    rb = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                        cwd=repo, env=env_b, capture_output=True, text=True, timeout=60)
    assert rb.returncode == 0, rb.stderr
    ident_b = json.loads((ident_dir / "t202.json").read_text())
    b_port = ident_b["expert_port"]

    def assert_b_intact():
        live = list_containers()
        assert "cuteafd-coordinator-ps-t202" in live.get("raptor", set())
        assert f"cuteafd-spark-expert-emu-{b_port}" in live.get("emu", set())
        assert f"cuteafd-spark-expert-kiwi-{b_port}" in live.get("kiwi", set())

    for explicit_empty_spark_env in (False, True):
        extra_a = {
            "PEERSWARM_RESOURCE_TICKET": "201",
            "PEERSWARM_LOCKS_HELD": "gpu0",
            "PEERSWARM_GPU_DEVICES": "0",
        }
        if explicit_empty_spark_env:
            extra_a["PEERSWARM_SPARK_HOSTS"] = ""
        env_a = base_env(extra_a)

        # 1. GPU-only launch: ZERO SSH!
        ssh_log.write_text("")
        ra = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                            cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
        assert ra.returncode == 0, (explicit_empty_spark_env, ra.stderr)
        assert ssh_log.read_text().strip() == ""
        assert "cuteafd-coordinator-ps-t201" in list_containers().get("raptor", set())
        assert_b_intact()

        # 2. --restart and --restart --all: ZERO SSH!
        for flags in (["--restart"], ["--restart", "--all"]):
            ssh_log.write_text("")
            res = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg), *flags],
                                 cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
            assert res.returncode == 0, (explicit_empty_spark_env, flags, res.stderr)
            assert ssh_log.read_text().strip() == ""
            assert_b_intact()

        # 3. Failed startup: ZERO SSH, own coordinator removed, sibling intact!
        ssh_log.write_text("")
        rfail = subprocess.run(
            ["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart"],
            cwd=repo, env={**env_a, "FAKE_FAIL_COORDINATOR_STARTUP": "1"},
            capture_output=True, text=True, timeout=60,
        )
        assert rfail.returncode != 0
        assert ssh_log.read_text().strip() == ""
        assert "cuteafd-coordinator-ps-t201" not in list_containers().get("raptor", set())
        assert_b_intact()

        # 4. stop.sh and stop.sh --all: ZERO SSH, sibling intact!
        for flags in ([], ["--all"]):
            assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                                  cwd=repo, env=env_a, capture_output=True, text=True, timeout=60).returncode == 0
            ssh_log.write_text("")
            sres = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg), *flags],
                                  cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
            assert sres.returncode == 0, (explicit_empty_spark_env, flags, sres.stderr)
            assert ssh_log.read_text().strip() == ""
            assert "cuteafd-coordinator-ps-t201" not in list_containers().get("raptor", set())
            assert_b_intact()


# ---------------------------------------------------------------------------
# 3. Fail-closed lease validation & release_stop_host_api ownership guard
# ---------------------------------------------------------------------------

def test_managed_lease_fail_closed_validation_and_ownership_guard(tmp_path):
    repo, cfg, base_env, _list_c, docker_log, ssh_log, _ident = _build_cluster_sandbox(tmp_path)

    # 1. PEERSWARM_RESOURCE_TICKET without PEERSWARM_LOCKS_HELD -> fail closed!
    for script, args in (("run.sh", ["--config", str(cfg)]), ("stop.sh", ["--config", str(cfg)])):
        docker_log.write_text("")
        ssh_log.write_text("")
        res = subprocess.run(
            ["bash", str(repo / script), *args],
            cwd=repo, env=base_env({"PEERSWARM_RESOURCE_TICKET": "55"}),
            capture_output=True, text=True, timeout=30,
        )
        assert res.returncode == 2 and "PEERSWARM_LOCKS_HELD" in res.stderr
        assert ssh_log.read_text().strip() == ""

    # 2. Invalid lock token (unresolved pool count `gpu:1` or unknown `bogus`) -> fail closed!
    for bad_locks in ("gpu:1", "bogus", "gpu0,,gpu1"):
        res = subprocess.run(
            ["bash", str(repo / "stop.sh"), "--config", str(cfg)],
            cwd=repo, env=base_env({"PEERSWARM_RESOURCE_TICKET": "55", "PEERSWARM_LOCKS_HELD": bad_locks}),
            capture_output=True, text=True, timeout=30,
        )
        assert res.returncode == 2

    # 3. Explicit SPARK_HOSTS outside leased Spark set (split lease and GPU-only lease) -> fail closed!
    for lease_env in (
        {"PEERSWARM_RESOURCE_TICKET": "56", "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo", "PEERSWARM_SPARK_HOSTS": "ostrich,dodo"},
        {"PEERSWARM_RESOURCE_TICKET": "57", "PEERSWARM_LOCKS_HELD": "gpu0", "PEERSWARM_SPARK_HOSTS": ""},
    ):
        res = subprocess.run(
            ["bash", str(repo / "run.sh"), "--config", str(cfg), "--set", "SPARK_HOSTS=emu,kiwi"],
            cwd=repo, env=base_env(lease_env), capture_output=True, text=True, timeout=30,
        )
        assert res.returncode == 2 and "outside managed lease Spark set" in res.stderr

    # 4. Explicit COORDINATOR_GPUS outside leased GPU set (both numeric index AND physical GPU UUID) -> fail closed!
    for bad_gpu in ("1", FAKE_GPU_UUIDS[1]):
        res = subprocess.run(
            ["bash", str(repo / "run.sh"), "--config", str(cfg), "--set", f"COORDINATOR_GPUS={bad_gpu}", "--dry-run"],
            cwd=repo,
            env=base_env({"PEERSWARM_RESOURCE_TICKET": "58", "PEERSWARM_LOCKS_HELD": "gpu0", "PEERSWARM_GPU_DEVICES": "0"}),
            capture_output=True, text=True, timeout=30,
        )
        assert res.returncode == 2 and "outside managed lease GPU set" in res.stderr

    # 5. release_stop_host_api refuses to kill a sibling container owning :8000!
    stub_bin = tmp_path / "api-guard-bin"
    stub_bin.mkdir()
    kill_log = tmp_path / "kill.log"
    kill_log.write_text("")
    (stub_bin / "ss").write_text('#!/usr/bin/env bash\necho \'LISTEN 0 128 0.0.0.0:8000 0.0.0.0:* users:(("cuteafd",pid=424242,fd=7))\'\n')
    (stub_bin / "ss").chmod(0o755)
    (stub_bin / "ps").write_text('#!/usr/bin/env bash\necho "cuteafd coordinator serve-glmf"\n')
    (stub_bin / "ps").chmod(0o755)
    (stub_bin / "docker").write_text(
        '#!/usr/bin/env bash\n'
        'case "$1" in\n'
        '  ps) echo "cid-sibling" ;;\n'
        '  inspect) echo "/cuteafd-coordinator-sibling|cid-sibling|424242" ;;\n'
        '  *) exit 0 ;;\n'
        'esac\n'
    )
    (stub_bin / "docker").chmod(0o755)
    env_guard = minimal_env({"PATH": f"{stub_bin}{os.pathsep}{os.environ['PATH']}", "KILL_LOG": str(kill_log)})
    guard_res = subprocess.run(
        [
            "bash", "-euo", "pipefail", "-c",
            'source "$1"\n'
            'kill() { printf "kill %s\\n" "$*" >> "$KILL_LOG"; }\n'
            'INSTANCE=own\n'
            'RELEASE_COORDINATOR_CONTAINER_NAME=cuteafd-coordinator-own\n'
            'release_stop_host_api "0.0.0.0:8000" "cuteafd-coordinator-own"\n',
            "bash", str(COMMON),
        ],
        env=env_guard, capture_output=True, text=True, timeout=15,
    )
    assert guard_res.returncode == 0, guard_res.stderr
    assert "leaving port 8000 untouched" in guard_res.stdout
    assert "cuteafd-coordinator-sibling" in guard_res.stdout
    assert kill_log.read_text() == ""


# ---------------------------------------------------------------------------
# 4. Grant-aware harnesses (codex #2, claude #2)
# ---------------------------------------------------------------------------

def test_wip_cards_serving_turn_concrete_grants_and_partial_rejection(monkeypatch):
    cards = _load_mod("wip_cards_1285", ROOT / "scripts/bench/wip-cards.py")
    seen_holds = []

    @contextlib.contextmanager
    def fake_hold(locks, wait, owner, **kwargs):
        seen_holds.append(locks)
        yield {"ticket_seq": 9, "granted_locks": ["gpu0", "ostrich", "dodo"], "pool_grants": {"gpu": ["gpu0"], "sparks": ["ostrich", "dodo"]}}

    monkeypatch.setattr(cards.hwlock, "hold", fake_hold)
    job_2spark = {"card": "c2", "arm": "a", "repeat": 1, "entry": {"gpus": [0], "sparks": ["ostrich", "dodo"], "timeout_s": 60}}
    job_3spark = {"card": "c3", "arm": "a", "repeat": 1, "entry": {"gpus": [0], "sparks": ["ostrich", "dodo", "emu"], "timeout_s": 60}}
    budget = cards.turn_budget([job_2spark])

    # Concrete grant matching requested hosts succeeds with zero nested hold.
    env_concrete = {"PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo", "PEERSWARM_SPARK_HOSTS": "ostrich,dodo", "PEERSWARM_GPU_DEVICES": "0"}
    with cards.serving_turn([job_2spark], env_concrete, 30, budget):
        assert env_concrete["PEERSWARM_LOCKS_HELD"] == "gpu0,ostrich,dodo"
    assert not seen_holds

    # Legacy `sparks,gpu0` still works for 3-Spark job.
    env_legacy = {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}
    with cards.serving_turn([job_3spark], env_legacy, 30, budget):
        assert env_legacy["PEERSWARM_LOCKS_HELD"] == "sparks,gpu0"
    assert not seen_holds

    # Partial concrete grant (`ostrich,dodo` for 3-Spark job needing `emu`) MUST fail closed!
    with pytest.raises(ValueError, match="emu"):
        with cards.serving_turn([job_3spark], {"PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo"}, 30, budget):
            pytest.fail("partial grant must not pass")


def test_golden_run_concrete_grants_and_sibling_425w_power_lock(monkeypatch, capsys):
    gr = _load_mod("golden_run_1285", ROOT / "scripts/bench/golden-run.py")
    state_2s = {"gpus": [0], "sparks": {"hosts": ["ostrich", "dodo"]}, "locks": ["sparks", "gpu0"]}
    state_3s = {"gpus": [0], "sparks": {"hosts": ["ostrich", "dodo", "emu"]}, "locks": ["sparks", "gpu0"]}
    state_2g = {"gpus": [0, 1], "sparks": None, "locks": ["gpu0", "gpu1"]}

    # Concrete grants accepted; legacy `sparks` accepted; partial grant rejected!
    assert gr.enclosing_lease_missing(state_2s, {"PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo"}) == []
    assert gr.enclosing_lease_missing(state_3s, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}) == []
    assert gr.enclosing_lease_missing(state_3s, {"PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo"}) == ["emu"]
    assert gr.enclosing_lease_missing(state_2s, {"PEERSWARM_LOCKS_HELD": "ostrich,dodo"}) == ["gpu0"]

    # Sibling 425 W power lock handling around ensure_floating:
    def _raise_drift(*_a, **_kw):
        raise gr.rtx_power_lock.PowerLockDriftError("live gpu-powerd is 425 W")

    monkeypatch.setattr(gr.rtx_power_lock, "ensure_floating", _raise_drift)
    # (a) Healthy tracked sibling holder + single-GPU non-timing run -> succeeds gracefully & records provenance!
    monkeypatch.setattr(gr.rtx_power_lock, "status", lambda **_kw: {
        "locked": True, "healthy": True, "holders": [{"holder_id": "sibling-gpu1"}],
    })
    gr.ensure_rtx_power_mode(state_2s)
    assert state_2s["sibling_power_lock"] == {"holders": ["sibling-gpu1"], "watts": 425}
    assert "sibling active 425 W RTX power lock" in capsys.readouterr().err

    # (b) 2-GPU run -> still fails closed (no sibling can own the other card!).
    with pytest.raises(gr.rtx_power_lock.PowerLockDriftError):
        gr.ensure_rtx_power_mode(state_2g)

    # (c) 0 live holders (untracked external lock) -> still fails closed!
    monkeypatch.setattr(gr.rtx_power_lock, "status", lambda **_kw: {
        "locked": False, "healthy": False, "holders": [],
    })
    with pytest.raises(gr.rtx_power_lock.PowerLockDriftError):
        gr.ensure_rtx_power_mode(state_2s)

    # (d) Stale dead holder reported by ensure_floating -> still fails closed!
    def _raise_stale(*_a, **_kw):
        raise gr.rtx_power_lock.PowerLockDriftError(
            "refusing floating-mode run: live gpu-powerd is not floating 600 W with 0 live power-lock holders; run reap"
        )
    monkeypatch.setattr(gr.rtx_power_lock, "ensure_floating", _raise_stale)
    monkeypatch.setattr(gr.rtx_power_lock, "status", lambda **_kw: {
        "locked": True, "healthy": True, "holders": [{"holder_id": "dead-sibling"}],
    })
    with pytest.raises(gr.rtx_power_lock.PowerLockDriftError):
        gr.ensure_rtx_power_mode(state_2s)

    # (e) Timed single-GPU run -> still fails closed even with healthy live sibling!
    monkeypatch.setattr(gr.rtx_power_lock, "ensure_floating", _raise_drift)
    state_timed = {**state_2s, "timing": {"base": "a"}}
    with pytest.raises(gr.rtx_power_lock.PowerLockDriftError):
        gr.ensure_rtx_power_mode(state_timed)


def test_custom_rank6_spark_host_preserves_lane_under_managed_lease(tmp_path):
    """Managed lease on a non-fabric Spark host (e.g. kakapo at SPARK_6_HOST) must keep its
    configured LANE_A until release_spark_host_rows resolves it, then clear unused ranks."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, _ident_dir = _build_cluster_sandbox(tmp_path)
    custom_cfg = tmp_path / "custom-kakapo.config"
    custom_cfg.write_text(
        cfg.read_text()
        + "SPARK_6_HOST=kakapo\nSPARK_6_LANE_A=10.55.0.7\n"
    )
    env = base_env({
        "PEERSWARM_RESOURCE_TICKET": "133",
        "PEERSWARM_LOCKS_HELD": "gpu0,kakapo",
        "PEERSWARM_SPARK_HOSTS": "kakapo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    res = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(custom_cfg)],
        cwd=repo, env=env, capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    live = list_containers()
    assert "cuteafd-coordinator-ps-t133" in live.get("raptor", set())
    assert any(c.startswith("cuteafd-spark-expert-kakapo-") for c in live.get("kakapo", set()))
    assert set(live.keys()) == {"raptor", "kakapo"}


def _write_fake_peerswarm_status(tmp_path: Path, name: str, payload_or_rc) -> Path:
    """Create a stub peerswarm binary responding to `--json resource status`."""
    script = tmp_path / name
    if isinstance(payload_or_rc, int):
        script.write_text(f"#!/usr/bin/env bash\nexit {payload_or_rc}\n", encoding="utf-8")
    elif isinstance(payload_or_rc, str):
        script.write_text(
            "#!/usr/bin/env python3\n"
            f"import sys\nsys.stdout.write({payload_or_rc!r})\n",
            encoding="utf-8",
        )
    else:
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            f"print(json.dumps({payload_or_rc!r}))\n",
            encoding="utf-8",
        )
    script.chmod(0o755)
    return script


def test_kakapo_and_cassowary_pool_lease_resolve_built_in_fabric_lanes_and_exclusive_checks(tmp_path):
    """#1681: A managed lease granting kakapo/cassowary + their -gpu companions via sparks:N
    resolves 10.55.0.7 / 10.55.0.8 automatically even on a 6-Spark config, and enforces full
    foreign-worker collision detection just like ostrich..moa when status proves exclusivity."""
    repo, cfg, base_env, list_containers, _dlog, _ssh_log, _ident_dir = _build_cluster_sandbox(tmp_path)
    ps_188 = _write_fake_peerswarm_status(tmp_path, "ps-188", {
        "resources": [
            {"name": "kakapo", "capacity": 3, "holders": [{"seq": 188, "slots": [0, 1, 2]}]},
            {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 188, "slots": [0]}]},
            {"name": "cassowary", "capacity": 3, "holders": [{"seq": 188, "slots": [0, 1, 2]}]},
            {"name": "cassowary-gpu", "capacity": 1, "holders": [{"seq": 188, "slots": [0]}]},
        ],
    })
    # Stock 6-Spark config (no SPARK_6_HOST/SPARK_7_HOST) + managed lease granting kakapo,cassowary.
    env = base_env({
        "PEERSWARM_BIN": str(ps_188),
        "PEERSWARM_RESOURCE_TICKET": "188",
        "PEERSWARM_LOCKS_HELD": "gpu0,kakapo,cassowary,kakapo-gpu,cassowary-gpu",
        "PEERSWARM_SPARK_HOSTS": "kakapo,cassowary",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    res = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg)],
        cwd=repo, env=env, capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    live = list_containers()
    assert "cuteafd-coordinator-ps-t188" in live.get("raptor", set())
    assert any(c.startswith("cuteafd-spark-expert-kakapo-") for c in live.get("kakapo", set()))
    assert any(c.startswith("cuteafd-spark-expert-cassowary-") for c in live.get("cassowary", set()))
    assert set(live.keys()) == {"raptor", "kakapo", "cassowary"}

    # With kakapo-gpu held AND verified all-slot exclusive, a pre-existing foreign serving worker on
    # kakapo MUST fail closed without --restart (while leaving WIP containers untouched).
    ps_189 = _write_fake_peerswarm_status(tmp_path, "ps-189", {
        "resources": [
            {"name": "kakapo", "capacity": 3, "holders": [{"seq": 189, "slots": [0, 1, 2]}]},
            {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 189, "slots": [0]}]},
        ],
    })
    env_second = base_env({
        "PEERSWARM_BIN": str(ps_189),
        "PEERSWARM_RESOURCE_TICKET": "189",
        "PEERSWARM_LOCKS_HELD": "gpu1,kakapo,kakapo-gpu",
        "PEERSWARM_SPARK_HOSTS": "kakapo",
        "PEERSWARM_GPU_DEVICES": "1",
    })
    res_collide = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg)],
        cwd=repo, env=env_second, capture_output=True, text=True, timeout=60,
    )
    assert res_collide.returncode != 0
    assert "already has serving worker container(s)" in res_collide.stderr


def test_kakapo_exclusive_vs_shared_managed_cleanup_paths(tmp_path):
    """#1681 R2 Finding 3: release_stop_all_worker_containers, release_stop_services, and
    release_stop_wip_containers must distinguish exclusive serving leases (verified all-slot
    kakapo + kakapo-gpu) from shared 1/3 build leases (kakapo without kakapo-gpu)."""
    repo, cfg, base_env, list_containers, _dlog, _ssh_log, _ident_dir = _build_cluster_sandbox(tmp_path)
    kd = tmp_path / "cluster-state" / "containers" / "kakapo"
    kd.mkdir(parents=True, exist_ok=True)
    ps_220 = _write_fake_peerswarm_status(tmp_path, "ps-220", {
        "resources": [
            {"name": "kakapo", "capacity": 3, "holders": [{"seq": 220, "slots": [0, 1, 2]}]},
            {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 220, "slots": [0]}]},
        ],
    })

    def _seed_kakapo_containers():
        (kd / "cuteafd-spark-expert-kakapo-20400").write_text(json.dumps({
            "name": "cuteafd-spark-expert-kakapo-20400",
            "id": "cid-stale-foreign-worker",
            "running": True,
            "labels": {"io.peerswarm.ticket_seq": "101", "io.peerswarm.spark_host": "kakapo"},
        }))
        (kd / "cuteafd-spark-expert-wip").write_text(json.dumps({
            "name": "cuteafd-spark-expert-wip",
            "id": "cid-kakapo-wip",
            "running": True,
            "labels": {},
        }))

    # 1. Exclusive serving lease (`gpu0,kakapo,kakapo-gpu` verified 3/3 + 1/1): `--restart --all`
    #    sweeps stale foreign-ticket serving workers (ticket 101) while starting our new ticket
    #    220 worker, and leaves persistent WIP container untouched during run.sh.
    _seed_kakapo_containers()
    env_excl = base_env({
        "PEERSWARM_BIN": str(ps_220),
        "PEERSWARM_RESOURCE_TICKET": "220",
        "PEERSWARM_LOCKS_HELD": "gpu0,kakapo,kakapo-gpu",
        "PEERSWARM_SPARK_HOSTS": "kakapo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    res_restart = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart", "--all"],
        cwd=repo, env=env_excl, capture_output=True, text=True, timeout=60,
    )
    assert res_restart.returncode == 0, res_restart.stderr
    live_after_restart = list_containers()
    assert "cuteafd-spark-expert-kakapo-20400" not in live_after_restart.get("kakapo", set())
    assert any(c.startswith("cuteafd-spark-expert-kakapo-") for c in live_after_restart.get("kakapo", set()))
    assert "cuteafd-spark-expert-wip" in live_after_restart.get("kakapo", set())

    # 2. Exclusive serving lease + `stop.sh` (without --all): `release_stop_services` sweeps
    #    stale foreign-ticket serving workers on kakapo cleanly (just like ostrich..moa).
    _seed_kakapo_containers()
    res_stop = subprocess.run(
        ["bash", str(repo / "stop.sh"), "--config", str(cfg)],
        cwd=repo, env=env_excl, capture_output=True, text=True, timeout=60,
    )
    assert res_stop.returncode == 0, res_stop.stderr
    assert "cuteafd-spark-expert-kakapo-20400" not in list_containers().get("kakapo", set())

    # 3. Exclusive serving lease + `stop.sh --all`: stops persistent WIP container AND sweeps
    #    all foreign serving workers on kakapo.
    _seed_kakapo_containers()
    res_stop_all_excl = subprocess.run(
        ["bash", str(repo / "stop.sh"), "--config", str(cfg), "--all"],
        cwd=repo, env=env_excl, capture_output=True, text=True, timeout=60,
    )
    assert res_stop_all_excl.returncode == 0, res_stop_all_excl.stderr
    assert "cuteafd-spark-expert-kakapo-20400" not in list_containers().get("kakapo", set())
    wip_rec = json.loads((kd / "cuteafd-spark-expert-wip").read_text())
    assert wip_rec["running"] is False

    # 4. Shared build lease (`gpu0,kakapo`, NO `kakapo-gpu`): `stop.sh --all` MUST spare
    #    foreign-ticket workers AND keep persistent WIP container running!
    _seed_kakapo_containers()
    env_shared = base_env({
        "PEERSWARM_RESOURCE_TICKET": "221",
        "PEERSWARM_LOCKS_HELD": "gpu0,kakapo",
        "PEERSWARM_SPARK_HOSTS": "kakapo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    res_stop_all_shared = subprocess.run(
        ["bash", str(repo / "stop.sh"), "--config", str(cfg), "--all"],
        cwd=repo, env=env_shared, capture_output=True, text=True, timeout=60,
    )
    assert res_stop_all_shared.returncode == 0, res_stop_all_shared.stderr
    assert "cuteafd-spark-expert-kakapo-20400" in list_containers().get("kakapo", set())
    wip_rec_shared = json.loads((kd / "cuteafd-spark-expert-wip").read_text())
    assert wip_rec_shared["running"] is True


def test_release_common_seed_exclusivity_fails_closed_on_unavailable_or_incomplete_status(tmp_path):
    """#1681 R3 Finding 1: `_release_detect_non_exclusive_seeds` MUST fail closed (classify
    candidate seeds as SHARED) whenever `peerswarm --json resource status` fails, emits empty or
    malformed JSON, omits the seed or companion `-gpu` resource/holder data, or lacks full slots;
    and destructive cleanup (`stop.sh --all`) must spare concurrent workers and WIP containers."""
    probe_sh = (
        f'source "{COMMON}"; '
        'release_resolve_managed_lease; '
        'if release_host_shared_seed_lease kakapo; then echo SHARED; else echo EXCLUSIVE; fi'
    )
    cases = [
        ("status-exit-1", 1),
        ("status-empty", ""),
        ("status-bad-json", "{not-json"),
        ("status-bad-root", ["not-a-dict"]),
        ("status-missing-resources", {"reaped": 0}),
        ("status-missing-seed", {
            "resources": [{"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 300, "slots": [0]}]}],
        }),
        ("status-missing-gpu", {
            "resources": [{"name": "kakapo", "capacity": 3, "holders": [{"seq": 300, "slots": [0, 1, 2]}]}],
        }),
        ("status-missing-holders", {
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": []},
                {"name": "kakapo-gpu", "capacity": 1, "holders": []},
            ],
        }),
        ("status-wrong-ticket", {
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 999, "slots": [0, 1, 2]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 999, "slots": [0]}]},
            ],
        }),
        ("status-partial-seed-slots", {
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 300, "slots": [0]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 300, "slots": [0]}]},
            ],
        }),
        ("status-bad-gpu-slots", {
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 300, "slots": [0, 1, 2]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 300, "slots": [99]}]},
            ],
        }),
        ("status-bool-gpu-slots", {
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 300, "slots": [0, 1, 2]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 300, "slots": [True]}]},
            ],
        }),
        ("status-second-holder", {
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [
                    {"seq": 300, "slots": [0, 1]},
                    {"seq": 301, "slots": [2]},
                ]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 300, "slots": [0]}]},
            ],
        }),
    ]
    for label, spec in cases:
        ps_stub = _write_fake_peerswarm_status(tmp_path, f"ps-{label}", spec)
        res = subprocess.run(
            ["bash", "-c", probe_sh],
            env={
                **minimal_env(),
                "PEERSWARM_BIN": str(ps_stub),
                "PEERSWARM_RESOURCE_TICKET": "300",
                "PEERSWARM_LOCKS_HELD": "gpu0,kakapo,kakapo-gpu",
            },
            capture_output=True, text=True, timeout=15, check=True,
        )
        assert res.stdout.strip() == "SHARED", (label, res.stdout, res.stderr)

    # Missing ticket or missing peerswarm binary also fails closed to SHARED.
    ps_ok = _write_fake_peerswarm_status(tmp_path, "ps-ok-300", {
        "resources": [
            {"name": "kakapo", "capacity": 3, "holders": [{"seq": 300, "slots": [0, 1, 2]}]},
            {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 300, "slots": [0]}]},
        ],
    })
    res_no_ticket = subprocess.run(
        ["bash", "-c", probe_sh],
        env={
            **minimal_env(),
            "PEERSWARM_BIN": str(ps_ok),
            "PEERSWARM_LOCKS_HELD": "gpu0,kakapo,kakapo-gpu",
        },
        capture_output=True, text=True, timeout=15, check=True,
    )
    assert res_no_ticket.stdout.strip() == "SHARED"

    res_no_bin = subprocess.run(
        ["bash", "-c", probe_sh],
        env={
            **minimal_env(),
            "PATH": "/usr/bin:/bin",
            "PEERSWARM_BIN": str(tmp_path / "does-not-exist"),
            "PEERSWARM_ROOT": str(tmp_path / "empty-root"),
            "PEERSWARM_RESOURCE_TICKET": "300",
            "PEERSWARM_LOCKS_HELD": "gpu0,kakapo,kakapo-gpu",
        },
        capture_output=True, text=True, timeout=15, check=True,
    )
    assert res_no_bin.stdout.strip() == "SHARED"

    # Control: valid all-slot exclusive status for ticket 300 classifies as EXCLUSIVE.
    res_ok = subprocess.run(
        ["bash", "-c", probe_sh],
        env={
            **minimal_env(),
            "PEERSWARM_BIN": str(ps_ok),
            "PEERSWARM_RESOURCE_TICKET": "300",
            "PEERSWARM_LOCKS_HELD": "gpu0,kakapo,kakapo-gpu",
        },
        capture_output=True, text=True, timeout=15, check=True,
    )
    assert res_ok.stdout.strip() == "EXCLUSIVE"

    # End-to-end cleanup check: when status fails, `stop.sh --all` with `kakapo,kakapo-gpu`
    # MUST NOT stop concurrent build-slot WIP containers or foreign-ticket workers on kakapo!
    repo, cfg, base_env, list_containers, _dlog, _ssh_log, _ident_dir = _build_cluster_sandbox(tmp_path / "cleanup")
    kd = tmp_path / "cleanup" / "cluster-state" / "containers" / "kakapo"
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "cuteafd-spark-expert-kakapo-20400").write_text(json.dumps({
        "name": "cuteafd-spark-expert-kakapo-20400",
        "id": "cid-foreign-build-worker",
        "running": True,
        "labels": {"io.peerswarm.ticket_seq": "101", "io.peerswarm.spark_host": "kakapo"},
    }))
    (kd / "cuteafd-spark-expert-wip").write_text(json.dumps({
        "name": "cuteafd-spark-expert-wip",
        "id": "cid-kakapo-wip",
        "running": True,
        "labels": {},
    }))
    ps_fail = _write_fake_peerswarm_status(tmp_path, "ps-fail-stop", 1)
    res_stop = subprocess.run(
        ["bash", str(repo / "stop.sh"), "--config", str(cfg), "--all"],
        cwd=repo,
        env=base_env({
            "PEERSWARM_BIN": str(ps_fail),
            "PEERSWARM_RESOURCE_TICKET": "300",
            "PEERSWARM_LOCKS_HELD": "gpu0,kakapo,kakapo-gpu",
            "PEERSWARM_SPARK_HOSTS": "kakapo",
            "PEERSWARM_GPU_DEVICES": "0",
        }),
        capture_output=True, text=True, timeout=60,
    )
    assert res_stop.returncode == 0, res_stop.stderr
    assert "cuteafd-spark-expert-kakapo-20400" in list_containers().get("kakapo", set())
    assert json.loads((kd / "cuteafd-spark-expert-wip").read_text())["running"] is True


def test_release_common_detects_live_non_exclusive_seed_plus_gpu_as_shared(tmp_path):
    """#1681 R2 Findings 3 & 7: Under a REAL `peerswarm resource exec`, a 1-slot
    `kakapo,kakapo-gpu` lease must classify kakapo as SHARED, while `--exclusive kakapo,kakapo-gpu`
    and `sparks:8` classify kakapo as EXCLUSIVE."""
    ps = _load_mod("ps_rel_live", ROOT / "scripts/hw/peerswarm_resource.py")
    ps_bin = ps.peerswarm_bin()
    ws_root = tmp_path / "ws"
    state_dir = tmp_path / "state"
    ws_root.mkdir()
    state_dir.mkdir()
    raw_toml = (ROOT / "peerswarm.toml").read_text(encoding="utf-8")
    stripped = "\n".join(l for l in raw_toml.splitlines() if not l.lstrip().startswith("coordinator_host")) + "\n"
    (ws_root / "peerswarm.toml").write_text(stripped, encoding="utf-8")
    env = {
        **minimal_env(),
        "PEERSWARM_BIN": ps_bin,
        "PEERSWARM_ROOT": str(ws_root),
        "PEERSWARM_STATE_DIR": str(state_dir),
    }
    en = subprocess.run(
        [ps_bin, "--root", str(ws_root), "resource", "pool-mode", "enable", "--by", "pytest"],
        env=env, capture_output=True, text=True, check=False,
    )
    if en.returncode != 0 and "unrecognized subcommand" in (en.stderr or "").lower():
        pytest.skip("installed peerswarm binary predates pool-mode")
    assert en.returncode == 0, en.stderr

    probe_sh = (
        f'source "{COMMON}"; '
        'release_resolve_managed_lease; '
        'if release_host_shared_seed_lease kakapo; then echo SHARED; else echo EXCLUSIVE; fi'
    )
    for flags, expected in [
        (["--locks", "kakapo,kakapo-gpu"], "SHARED"),
        (["--locks", "kakapo,kakapo-gpu", "--exclusive"], "EXCLUSIVE"),
        (["--locks", "sparks:8"], "EXCLUSIVE"),
    ]:
        res = subprocess.run(
            [ps_bin, "--root", str(ws_root), "resource", "exec", *flags, "--", "bash", "-c", probe_sh],
            env=env, capture_output=True, text=True, timeout=30, check=True,
        )
        assert res.stdout.strip() == expected, (flags, res.stdout, res.stderr)


def test_extract_grant_env_preserves_pre3b_parent_locks():
    ps = _load_mod("ps_1285_merge", ROOT / "scripts/hw/peerswarm_resource.py")
    parent_env = {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}
    merged = ps.extract_grant_env({"ticket_seq": 90, "resources": ["build"]}, parent_env)
    assert merged["PEERSWARM_LOCKS_HELD"] == "sparks,gpu0,build"
    assert merged["PEERSWARM_SPARK_HOSTS"] == "ostrich,dodo,emu,kiwi"
    assert merged["PEERSWARM_GPU_DEVICES"] == "0"
    assert merged["PEERSWARM_GPU_LOCKS"] == "gpu0"


def test_bms_kv_qual_concrete_grants_and_managed_addr(tmp_path, monkeypatch):
    bms = _load_mod("bms_1285", ROOT / "scripts/qualify/bms_kv_qual.py")
    cfg = tmp_path / "qwen.config"
    cfg.write_text(
        "MODEL_ID=org/qwen\nINSTANCE=bms-inst\nRTX_GPUS=1\nCOORDINATOR_GPUS=0\n"
        "SPARK_COUNT=2\nSPARK_0_HOST=ostrich\nSPARK_0_LANE_A=10.55.0.1\n"
        "SPARK_1_HOST=dodo\nSPARK_1_LANE_A=10.55.0.2\n"
    )
    monkeypatch.setenv("PEERSWARM_RESOURCE_TICKET", "105")
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "gpu0,ostrich,dodo")
    monkeypatch.setenv("PEERSWARM_SPARK_HOSTS", "ostrich,dodo")
    monkeypatch.setenv("PEERSWARM_GPU_DEVICES", "0")
    monkeypatch.setenv("CUTEAFD_LAUNCH_IDENTITY_DIR", str(tmp_path / "ident"))

    parsed = bms.parse_config_file(cfg)
    topo = bms.extract_topology(cfg, parsed)
    spec = bms.resolve_family_spec("qwen4_moe")
    # Managed derived ADDR/EXPERT_PORT honored when config omits them (never blindly :8000!).
    assert topo.base_url == "http://127.0.0.1:18105"
    assert topo.expert_port == 41000
    assert bms.infer_required_locks(topo, spec) == ["sparks", "gpu0"]
    # Concrete locks accepted by both compute_required_locks and check_enclosing_lease!
    assert bms.compute_required_locks(topo, spec, "ostrich,dodo,gpu0") == ["gpu0", "ostrich", "dodo"]
    bms.check_enclosing_lease(["sparks", "gpu0"], {"PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo"}, topology=topo, spec=spec)
    bms.check_enclosing_lease(["sparks", "gpu0"], {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}, topology=topo, spec=spec)
    # Insufficient partial concrete grant MUST fail closed!
    with pytest.raises(ValueError, match="dodo"):
        bms.compute_required_locks(topo, spec, "ostrich,gpu0")
    with pytest.raises(RuntimeError, match="dodo"):
        bms.check_enclosing_lease(["sparks", "gpu0"], {"PEERSWARM_LOCKS_HELD": "gpu0,ostrich"}, topology=topo, spec=spec)


def test_bench_ab_and_fidelity_set_honor_managed_base_url(tmp_path, monkeypatch):
    ps = _load_mod("ps_1285", ROOT / "scripts/hw/peerswarm_resource.py")
    ident_dir = tmp_path / "launch-identities"
    ident_dir.mkdir()
    monkeypatch.setenv("CUTEAFD_LAUNCH_IDENTITY_DIR", str(ident_dir))
    monkeypatch.setenv("PEERSWARM_RESOURCE_TICKET", "110")
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "gpu1")

    # Without persisted file: derives deterministic managed port (never :8000!).
    assert ps.resolve_managed_base_url(None) == "http://127.0.0.1:18110"
    # With persisted launch identity (e.g. custom port): honors persisted probe_url!
    (ident_dir / "t110.json").write_text(json.dumps({
        "schema": 1, "lease_key": "t110", "instance": "ps-t110",
        "addr": "127.0.0.1:19876", "probe_url": "http://127.0.0.1:19876", "expert_port": 42000,
    }))
    assert ps.resolve_managed_base_url(None) == "http://127.0.0.1:19876"
    # Explicit --base-url always wins.
    assert ps.resolve_managed_base_url("http://127.0.0.1:9999") == "http://127.0.0.1:9999"

    # Unmanaged shell preserves http://127.0.0.1:8000 default.
    monkeypatch.delenv("PEERSWARM_RESOURCE_TICKET")
    monkeypatch.delenv("PEERSWARM_LOCKS_HELD")
    assert ps.resolve_managed_base_url(None) == "http://127.0.0.1:8000"


def test_wip_sh_distribute_accepts_concrete_sparks_and_rejects_partial(tmp_path):
    wip_src = (ROOT / "wip.sh").read_text()
    helpers = wip_src[wip_src.index("# The seed Spark's lock:"):wip_src.index("\n\ndocker info")]
    distribute = wip_src[wip_src.index("wip_distribute_locks() {"):wip_src.index("wip_build_selected_roles() {")]
    prelude = (
        'set -euo pipefail\n'
        'repo_root=/nonexistent\n'
        'release_die() { echo "$*" >&2; exit 2; }\n'
        'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
        'peerswarm_repo_root() { echo /nonexistent; }\n'
        'wip_hosts=(ostrich dodo)\n'
        'wip_target_hosts=(ostrich dodo)\n'
        'seed_host=ostrich\n'
        'wip_nest_staged=1\n'
        'wip_from_slot_nest_source=0\n'
        'ran=0\n'
        'my_dist() { echo "RAN_DIRECT"; }\n'
    )
    override = '\nwip_lease_exec() { echo "REQUESTED_LOCK:$2"; return 0; }\n'
    # 1. Exact concrete grant covers ostrich,dodo -> runs directly without nested lock!
    r_ok = subprocess.run(
        ["bash", "-c", prelude + helpers + "\n" + distribute + override + '\nwip_run_distribute_under_locks my_dist 1000 test\n'],
        env={**minimal_env(), "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo"},
        capture_output=True, text=True, timeout=15,
    )
    assert r_ok.returncode == 0 and "RAN_DIRECT" in r_ok.stdout, (r_ok.stdout, r_ok.stderr)

    # 2. Partial concrete grant (only ostrich, missing dodo) -> does NOT bypass lock acquisition!
    r_partial = subprocess.run(
        ["bash", "-c", prelude + helpers + "\n" + distribute + override + '\nwip_run_distribute_under_locks my_dist 1000 test\n'],
        env={**minimal_env(), "PEERSWARM_LOCKS_HELD": "gpu0,ostrich"},
        capture_output=True, text=True, timeout=15,
    )
    assert r_partial.returncode == 0 and "REQUESTED_LOCK:sparks" in r_partial.stdout, (r_partial.stdout, r_partial.stderr)


def test_cache_gc_multihost_concrete_spark_locks_and_granted_resources_json(tmp_path):
    gc = _load_mod("cache_gc_1285", ROOT / "scripts/lib/cache_gc_multihost.py")
    # Build a post-3b style peerswarm.toml with concrete ostrich..moa + [resources.pools.sparks].
    repo = tmp_path / "repo"
    state_dir = repo / "peerswarm.state"
    (state_dir / "work").mkdir(parents=True)
    (repo / "peerswarm.toml").write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\ncoordinator_host = "raptor"\n'
        '[resources]\norder = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "gpu0", "gpu1", "build"]\n'
        '[resources.definitions.build]\ncapacity = 5\n'
        '[resources.definitions.gpu0]\ncapacity = 1\n'
        '[resources.definitions.gpu1]\ncapacity = 1\n'
        + "".join(
            f'[resources.definitions.{h}]\ncapacity = 1\nssh_host = "{h}"\n'
            for h in ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa")
        )
        + '[resources.pools.sparks]\nmembers = ["moa", "rhea", "kiwi", "emu", "dodo", "ostrich"]\n'
        + 'legacy_bare_members = ["ostrich", "dodo", "emu", "kiwi"]\n'
        + "".join(f'[[remote_hosts]]\nhost = "{h}"\nrole = "spark-rank-{i}"\n'
                  for i, h in enumerate(("ostrich", "dodo", "emu", "kiwi", "rhea", "moa")))
    )
    inv = gc.load_cluster_inventory(repo / "peerswarm.toml")
    for h in ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa"):
        assert inv.host_shared_lock[h] == h
        assert inv.resource_hosts[h] == [h]
        assert h in inv.serving_exclusive_resources
    assert inv.resource_hosts["sparks"] == ["ostrich", "dodo", "emu", "kiwi"]
    assert "sparks" in inv.serving_exclusive_resources

    # SQLite v30 ticket holding concrete granted_resources_json = ["ostrich", "dodo", "gpu0"]
    # marks ONLY ostrich and dodo busy; emu, kiwi, rhea, moa stay cleanable!
    db = state_dir / "work" / "peerswarm.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE jobs (id INTEGER PRIMARY KEY, name TEXT, host TEXT, workdir TEXT, locks_json TEXT, command TEXT, status TEXT, ticket_seq INTEGER, peer_id TEXT, item_id INTEGER, finished_at TEXT);"
        "CREATE TABLE resource_tickets (seq INTEGER PRIMARY KEY, resources_json TEXT, granted_resources_json TEXT, exclusive INTEGER, state TEXT, owner TEXT, command TEXT, task TEXT, branch TEXT, job_id INTEGER, fenced_job_id INTEGER, item_id INTEGER, pid INTEGER);"
        "INSERT INTO resource_tickets VALUES (1, '[\"gpu:1\",\"sparks:2\"]', '[\"gpu0\",\"ostrich\",\"dodo\"]', 0, 'held', 'agy', './run.sh', 't1', '', NULL, NULL, NULL, NULL);"
    )
    conn.close()
    liv = gc.load_peerswarm_liveness(db, inv)
    assert set(liv.exclusive_hosts.keys()) == {"ostrich", "dodo"}

    # OCR #10: Queued non-exclusive pool requests (`["gpu:1", "sparks:2"]`) expand pool tokens
    # to concrete member hosts before exclusive_hosts and _build_cache_host_block_reasons!
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO resource_tickets VALUES (2, '[\"gpu:1\",\"sparks:2\"]', NULL, 0, 'queued', 'codex', './run.sh', 't2', '', NULL, NULL, NULL, NULL);"
    )
    conn.commit()
    conn.close()
    liv_q = gc.load_peerswarm_liveness(db, inv)
    assert set(liv_q.exclusive_hosts.keys()) == {"ostrich", "dodo", "emu", "kiwi", "rhea", "moa"}
    for h in ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa"):
        t_list = [t for t in liv_q.active_tickets_by_host.get(h, ()) if t["seq"] == 2]
        assert t_list, f"queued sparks:2 must record active_tickets_by_host for {h}"
        res_list = t_list[0]["resources"]
        assert h in res_list and h in inv.serving_exclusive_resources and h in inv.resource_hosts.get(h, [])


# ---------------------------------------------------------------------------
# 5. R2 Review Hardening Regression Tests (OCR #4646 + Claude #42554)
# ---------------------------------------------------------------------------

def test_same_explicit_instance_across_tickets_refuses_foreign_cleanup_and_separates_ports(tmp_path):
    """Claude #1 (B1, I2) & OCR #14: Two separate leases setting the SAME explicit INSTANCE:
    - Both still separate default :8000 / 19441 ports (I2) and stamp ticket_seq + gpu_devices + spark_host labels.
    - Sibling's --restart, stop.sh, and failed startup without --restart NEVER delete Job A's coordinator!
    - Occupied API port is refused when ss reports port in use (I2)."""
    repo, cfg, base_env, list_containers, _dlog, _slog, ident_dir = _build_cluster_sandbox(tmp_path)
    named_cfg = tmp_path / "named.config"
    named_cfg.write_text(cfg.read_text() + "INSTANCE=shared-team\n")
    env_a = base_env({
        "PEERSWARM_RESOURCE_TICKET": "301",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    env_b = base_env({
        "PEERSWARM_RESOURCE_TICKET": "302",
        "PEERSWARM_LOCKS_HELD": "gpu1",
        "PEERSWARM_SPARK_HOSTS": "",
        "PEERSWARM_GPU_DEVICES": "1",
    })
    ra = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(named_cfg)],
                        cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
    assert ra.returncode == 0, ra.stderr
    ident_a = json.loads((ident_dir / "t301.json").read_text())
    # I2: explicit INSTANCE still separates default :8000 / 19441!
    assert ident_a["instance"] == "shared-team"
    assert ident_a["addr"] == "0.0.0.0:18101"
    assert ident_a["expert_port"] == 40200
    # B1: coordinator and workers carry ticket_seq, gpu_devices, spark_host labels.
    coord_rec = json.loads((tmp_path / "cluster-state" / "containers" / "raptor" / "cuteafd-coordinator-shared-team").read_text())
    assert coord_rec["labels"]["io.peerswarm.ticket_seq"] == "301"
    assert coord_rec["labels"]["io.peerswarm.gpu_devices"] == "0"
    worker_rec = json.loads((tmp_path / "cluster-state" / "containers" / "ostrich" / "cuteafd-spark-expert-ostrich-40200").read_text())
    assert worker_rec["labels"]["io.peerswarm.ticket_seq"] == "301"
    assert worker_rec["labels"]["io.peerswarm.spark_host"] == "ostrich"

    # Job B without --restart fails cleanly and does NOT remove Job A's coordinator (#14/B1).
    rb_no_restart = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(named_cfg)],
                                   cwd=repo, env=env_b, capture_output=True, text=True, timeout=60)
    assert rb_no_restart.returncode != 0
    assert "already exists; use --restart" in rb_no_restart.stderr
    assert "cuteafd-coordinator-shared-team" in list_containers().get("raptor", set())

    # Job B with --restart refuses to remove Job A's coordinator (B1).
    rb_restart = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(named_cfg), "--restart"],
                                cwd=repo, env=env_b, capture_output=True, text=True, timeout=60)
    assert rb_restart.returncode != 0
    assert "belongs to another managed PeerSwarm lease" in rb_restart.stderr
    assert "cuteafd-coordinator-shared-team" in list_containers().get("raptor", set())

    # Job B stop.sh refuses to stop Job A's coordinator (B1).
    sb = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(named_cfg)],
                        cwd=repo, env=env_b, capture_output=True, text=True, timeout=60)
    assert sb.returncode != 0
    assert "refusing to stop cuteafd-coordinator-shared-team" in sb.stderr
    assert "cuteafd-coordinator-shared-team" in list_containers().get("raptor", set())

    # I2: Occupied API port is refused on generic path when fake ss reports port in use!
    busy_bin = tmp_path / "busy-ss-bin"
    busy_bin.mkdir()
    (busy_bin / "ss").write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "$*" == *"18102"* ]]; then\n'
        '  printf "State Recv-Q Send-Q Local Address:Port Peer Address:Port\\nLISTEN 0 128 0.0.0.0:18102 0.0.0.0:*\\n"\n'
        'fi\n'
    )
    (busy_bin / "ss").chmod(0o755)
    env_b_busy = dict(env_b)
    env_b_busy["PATH"] = f"{busy_bin}{os.pathsep}{env_b['PATH']}"
    rb_busy = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg), "--set", "INSTANCE=distinct-b"],
        cwd=repo, env=env_b_busy, capture_output=True, text=True, timeout=60,
    )
    assert rb_busy.returncode != 0
    assert "API port 18102 is already in use" in rb_busy.stderr
    assert "cuteafd-coordinator-shared-team" in list_containers().get("raptor", set())


def test_new_ticket_after_crash_and_nested_stop_clean_exclusively_leased_leftovers(tmp_path):
    """Claude #2 (B3): Crashed earlier ticket 410 leaves serving containers on gpu0 + ostrich,dodo;
    new ticket 412/413 with the same exclusive lease cleans ticket 410's leftovers via stop.sh and
    --restart (and nested resource exec -- ./stop.sh), while sparing sibling ticket 411 on gpu1 + emu,kiwi."""
    repo, cfg, base_env, list_containers, _dlog, _slog, ident_dir = _build_cluster_sandbox(tmp_path)
    env_t410 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "410",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    env_t411 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "411",
        "PEERSWARM_LOCKS_HELD": "gpu1,emu,kiwi",
        "PEERSWARM_SPARK_HOSTS": "emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "1",
    })
    env_t412 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "412",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    env_t413 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "413",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })

    # Start sibling 411 and soon-to-be-crashed 410.
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_t411, capture_output=True, text=True, timeout=60).returncode == 0
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_t410, capture_output=True, text=True, timeout=60).returncode == 0
    assert (ident_dir / "t410.json").is_file()

    # Ticket 412 (new ticket / nested resource exec -- ./stop.sh) cleans ticket 410's leftovers!
    s412 = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_t412, capture_output=True, text=True, timeout=60)
    assert s412.returncode == 0, s412.stderr
    live = list_containers()
    assert live.get("raptor") == {"cuteafd-coordinator-ps-t411"}
    assert "ostrich" not in live and "dodo" not in live
    assert "emu" in live and "kiwi" in live
    assert not (ident_dir / "t410.json").exists()

    # Re-launch 410, then ticket 413 runs `run.sh --restart` -> cleans 410's leftovers & launches 413 cleanly!
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_t410, capture_output=True, text=True, timeout=60).returncode == 0
    r413 = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart"],
                          cwd=repo, env=env_t413, capture_output=True, text=True, timeout=60)
    assert r413.returncode == 0, r413.stderr
    live2 = list_containers()
    assert live2.get("raptor") == {"cuteafd-coordinator-ps-t411", "cuteafd-coordinator-ps-t413"}
    assert "cuteafd-coordinator-ps-t410" not in live2.get("raptor", set())
    assert len(live2.get("ostrich", set())) == 1 and next(iter(live2["ostrich"])).endswith("-22600")
    assert len(live2.get("dodo", set())) == 1 and next(iter(live2["dodo"])).endswith("-22600")
    assert "emu" in live2 and "kiwi" in live2


def test_missing_or_corrupt_launch_identity_file_still_stops_cleanly(tmp_path):
    """Claude #3: Missing or corrupt launch-identity JSON does not break stop.sh cleanup."""
    repo, cfg, base_env, list_containers, _dlog, _slog, ident_dir = _build_cluster_sandbox(tmp_path)
    env = base_env({
        "PEERSWARM_RESOURCE_TICKET": "420",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env, capture_output=True, text=True, timeout=60).returncode == 0
    # Delete the launch-identity file completely.
    (ident_dir / "t420.json").unlink()
    s1 = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg)],
                        cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    assert s1.returncode == 0, s1.stderr
    assert list_containers() == {}

    # Re-launch and corrupt the launch-identity JSON with truncated garbage.
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env, capture_output=True, text=True, timeout=60).returncode == 0
    (ident_dir / "t420.json").write_text("{corrupt json")
    s2 = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg)],
                        cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    assert s2.returncode == 0, s2.stderr
    assert list_containers() == {}


def test_unmanaged_all_skips_and_lists_peerswarm_leased_containers(tmp_path):
    """Claude #4 (I1): Unmanaged stop.sh --all and run.sh --restart --all by hand skip and list
    containers carrying io.peerswarm.ticket_seq, while removing unlabeled containers."""
    repo, cfg, base_env, list_containers, _dlog, _slog, _ident_dir = _build_cluster_sandbox(tmp_path)
    env_leased = base_env({
        "PEERSWARM_RESOURCE_TICKET": "430",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_leased, capture_output=True, text=True, timeout=60).returncode == 0

    # Also seed unlabeled containers + shared WIP containers on raptor and ostrich.
    for host, name, labels in (
        ("raptor", "cuteafd-coordinator", {}),
        ("raptor", "cuteafd-coordinator-wip", {}),
        ("ostrich", "cuteafd-spark-expert-ostrich-19441", {}),
        ("ostrich", "cuteafd-spark-expert-wip", {}),
        ("emu", "cuteafd-spark-expert-emu-19441", {}),
    ):
        d = tmp_path / "cluster-state" / "containers" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps({"name": name, "id": f"cid-{name}", "running": True, "labels": labels}))

    # Unmanaged stop.sh --all (no PEERSWARM_* env):
    env_unmanaged = base_env()
    s_all = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg), "--all"],
                           cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60)
    assert s_all.returncode == 0, s_all.stderr
    assert "skipping PeerSwarm-leased container" in s_all.stdout
    assert "ticket=430" in s_all.stdout
    assert "skipping shared persistent cuteafd-coordinator-wip" in s_all.stdout
    assert "skipping shared persistent cuteafd-spark-expert-wip" in s_all.stdout
    live = list_containers()
    # PeerSwarm-leased coordinator, workers, and WIP containers on active hosts SURVIVE!
    assert "cuteafd-coordinator-ps-t430" in live.get("raptor", set())
    assert "cuteafd-coordinator-wip" in live.get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-26000" in live.get("ostrich", set())
    assert "cuteafd-spark-expert-ostrich-wip" not in live.get("ostrich", set())
    assert "cuteafd-spark-expert-wip" in live.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-26000" in live.get("dodo", set())
    # Unlabeled containers WERE removed!
    assert "cuteafd-coordinator" not in live.get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-19441" not in live.get("ostrich", set())
    assert "emu" not in live

    # Unmanaged run.sh --restart --all with an unlabeled container also skips PeerSwarm workers on ostrich/dodo!
    r_unm = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart", "--all", "--set", "INSTANCE=hand-run", "--set", "ADDR=0.0.0.0:19123", "--set", "EXPERT_PORT=19555", "--set", "SPARK_COUNT=1", "--set", "SPARK_HOSTS=emu"],
        cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60,
    )
    assert r_unm.returncode == 0, r_unm.stderr
    live2 = list_containers()
    assert "cuteafd-coordinator-ps-t430" in live2.get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-26000" in live2.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-26000" in live2.get("dodo", set())


def test_kakapo_build_slot_beside_serving_job_is_not_treated_as_serving_spark(tmp_path):
    """Claude #5 (B2): `gpu0,kakapo` and `sparks,gpu0,kakapo` beside a serving job NEVER treat
    kakapo as a serving Spark, NEVER fail with 'unknown Spark pool host', and NEVER stop
    cuteafd-spark-expert-wip on kakapo even on stop.sh --all."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, _ident = _build_cluster_sandbox(tmp_path)
    # Seed shared build-slot WIP container on kakapo.
    kd = tmp_path / "cluster-state" / "containers" / "kakapo"
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "cuteafd-spark-expert-wip").write_text(json.dumps({
        "name": "cuteafd-spark-expert-wip", "id": "cid-kakapo-wip", "running": True, "labels": {},
    }))

    # Case A: GPU-only + kakapo build slot (`gpu0,kakapo`): ZERO SSH at all, kakapo WIP untouched!
    env_gpu_seed = base_env({
        "PEERSWARM_RESOURCE_TICKET": "440",
        "PEERSWARM_LOCKS_HELD": "gpu0,kakapo",
    })
    ssh_log.write_text("")
    r_a = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                         cwd=repo, env=env_gpu_seed, capture_output=True, text=True, timeout=60)
    assert r_a.returncode == 0, r_a.stderr
    assert ssh_log.read_text().strip() == ""
    s_a = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg), "--all"],
                         cwd=repo, env=env_gpu_seed, capture_output=True, text=True, timeout=60)
    assert s_a.returncode == 0, s_a.stderr
    assert ssh_log.read_text().strip() == ""
    assert "cuteafd-spark-expert-wip" in list_containers().get("kakapo", set())

    # Case B: 4-Spark + kakapo build slot (`sparks,gpu0,kakapo`): serves on ostrich..kiwi ONLY, zero SSH to kakapo!
    env_sparks_seed = base_env({
        "PEERSWARM_RESOURCE_TICKET": "441",
        "PEERSWARM_LOCKS_HELD": "sparks,gpu0,kakapo",
    })
    ssh_log.write_text("")
    r_b = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                         cwd=repo, env=env_sparks_seed, capture_output=True, text=True, timeout=60)
    assert r_b.returncode == 0, r_b.stderr
    ssh_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert ssh_hosts == {"ostrich", "dodo", "emu", "kiwi"}
    assert "kakapo" not in ssh_hosts
    s_b = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg), "--all"],
                         cwd=repo, env=env_sparks_seed, capture_output=True, text=True, timeout=60)
    assert s_b.returncode == 0, s_b.stderr
    assert "cuteafd-spark-expert-wip" in list_containers().get("kakapo", set())


def test_non_serving_release_load_config_succeeds_under_cpu_and_maxq_leases(tmp_path):
    """Claude #6 (B4 / OCR #12) + Bonus #2: Non-serving scripts (`build.sh`, `wip.sh`) AND
    `release_load_config "$cfg"` (default `launch` mode) AND `run.sh --dry-run` succeed under
    `--locks build` and `--locks maxq` without requiring a GPU or blanking SPARK_0..5_HOST,
    while `serve` mode fails closed."""
    repo, cfg, base_env, _list_c, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    # Minimal rsync stub so build.sh --dry-run's tool check passes in the sandbox.
    (tmp_path / "bin" / "rsync").write_text("#!/usr/bin/env bash\nexit 0\n")
    (tmp_path / "bin" / "rsync").chmod(0o755)
    for locks in ("build", "maxq"):
        env = base_env({
            "PEERSWARM_RESOURCE_TICKET": "450",
            "PEERSWARM_LOCKS_HELD": locks,
        })
        # 1. Non-serving release_load_config succeeds and preserves configured Spark hosts!
        r_ok = subprocess.run(
            [
                "bash", "-euo", "pipefail", "-c",
                'source "$1"; release_load_config "$2"; printf "%s,%s\\n" "$SPARK_0_HOST" "$SPARK_5_HOST"',
                "bash", str(repo / "scripts" / "lib" / "release-common.sh"), str(cfg),
            ],
            env=env, capture_output=True, text=True, timeout=15,
        )
        assert r_ok.returncode == 0, r_ok.stderr
        assert r_ok.stdout.strip() == "ostrich,moa"

        # 2. Real build.sh --dry-run succeeds under --locks build / --locks maxq!
        r_build = subprocess.run(
            ["bash", str(ROOT / "build.sh"), "--config", str(cfg), "--scope", "explicit", "--dry-run"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
        )
        assert r_build.returncode == 0, (r_build.stdout, r_build.stderr)
        assert "grants no coordinator GPU" not in r_build.stderr

        # 3. Real wip.sh --dry-run succeeds through release_load_config under --locks build / --locks maxq!
        r_wip = subprocess.run(
            ["bash", str(ROOT / "wip.sh"), "--config", str(cfg), "--role", "coordinator", "--dry-run"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
        )
        assert r_wip.returncode == 0, (r_wip.stdout, r_wip.stderr)
        assert "grants no coordinator GPU" not in r_wip.stderr

        # 4. Bonus #2: run.sh --dry-run succeeds under --locks build / --locks maxq without a leased GPU!
        r_dry = subprocess.run(
            ["bash", str(repo / "run.sh"), "--config", str(cfg), "--dry-run"],
            cwd=repo, env=env, capture_output=True, text=True, timeout=30,
        )
        assert r_dry.returncode == 0, (r_dry.stdout, r_dry.stderr)

        # 5. Serving mode STILL fails closed without a leased GPU!
        r_serve = subprocess.run(
            [
                "bash", "-euo", "pipefail", "-c",
                'source "$1"; release_load_config "$2" serve',
                "bash", str(repo / "scripts" / "lib" / "release-common.sh"), str(cfg),
            ],
            env=env, capture_output=True, text=True, timeout=15,
        )
        assert r_serve.returncode == 2
        assert "grants no coordinator GPU" in r_serve.stderr


@pytest.mark.parametrize("failure", ["1", "other-listener", "before-bind"])
def test_v41_managed_launch_failure_trap_and_auto_gpu_rules(tmp_path, failure):
    """Claude #7 & OCR #7: V4.1 launch path under managed lease labels containers, cleans ONLY
    containers it started on failure (sparing sibling), preserves 32 GB single-card auto rule under
    2-GPU lease, and generic opt-in split keeps operator_coordinator_gpus empty under 2-GPU lease."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, ident_dir = _build_cluster_sandbox(tmp_path)
    # Create minimal DeepSeek V4.1 snapshot in HF_HOME.
    hf = tmp_path / "hf"
    rev = "b" * 40
    snap = hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "snapshots" / rev
    snap.mkdir(parents=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs").mkdir(parents=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs" / "main").write_text(rev)
    (snap / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "num_hidden_layers": 4,
    }))
    v41_cfg = tmp_path / "v41.config"
    v41_cfg.write_text(
        "\n".join([
            "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
            f"MODEL_REVISION={rev}",
            "SPECULATOR=off",
            "VISION=off",
            "AUDIO=off",
            "ADDR=0.0.0.0:8000",
            "EXPERT_PORT=19441",
            "SPARK_0_HOST=ostrich",
            "SPARK_1_HOST=dodo",
            "SPARK_2_HOST=emu",
            "SPARK_3_HOST=kiwi",
            "SPARK_0_LANE_A=10.55.0.1",
            "SPARK_1_LANE_A=10.55.0.2",
            "SPARK_2_LANE_A=10.55.0.3",
            "SPARK_3_LANE_A=10.55.0.4",
            "COORDINATOR_DOCKER_INFERENCE=cuteafd-coordinator:test",
            "SPARK_EXPERT_DOCKER_INFERENCE=cuteafd-spark-expert:test",
        ]) + "\n"
    )
    # Update curl stub to advertise DeepSeek-V4.1-Flash model id too.
    (tmp_path / "bin" / "curl").write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "$*" == */health* && "${FAKE_FAIL_COORDINATOR_STARTUP:-0}" == "1" ]]; then exit 7; fi\n'
        'if [[ "$*" == */v1/models* ]]; then\n'
        '  printf \'{"object":"list","data":[{"id":"deepseek-ai/DeepSeek-V4.1-Flash"},{"id":"org/glmf-test"}]}\\n\'\n'
        'else\n'
        '  printf \'{"status":"ok"}\\n\'\n'
        'fi\n'
    )
    (tmp_path / "bin" / "curl").chmod(0o755)
    # Seed a sibling container on gpu1 + emu,kiwi.
    for host, name, labels in (
        ("raptor", "cuteafd-coordinator-ps-t499", {"io.peerswarm.ticket_seq": "499", "io.peerswarm.gpu_devices": "1"}),
        ("emu", "cuteafd-spark-expert-emu-39800", {"io.peerswarm.ticket_seq": "499", "io.peerswarm.spark_host": "emu"}),
    ):
        d = tmp_path / "cluster-state" / "containers" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps({"name": name, "id": f"cid-{name}", "running": True, "labels": labels}))

    env_v41 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "460",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "FAKE_FAMILY": "deepseek_v41",
    })
    # 1. V4.1 managed launch succeeds with labels and saves identity!
    r_ok = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(v41_cfg)],
                          cwd=repo, env=env_v41, capture_output=True, text=True, timeout=60)
    assert r_ok.returncode == 0, r_ok.stderr
    live = list_containers()
    assert "cuteafd-coordinator-ps-t460" in live["raptor"]
    assert "cuteafd-coordinator-ps-t499" in live["raptor"]
    assert "cuteafd-spark-expert-ostrich-32000" in live["ostrich"]
    assert "cuteafd-spark-expert-dodo-32000" in live["dodo"]
    assert "cuteafd-spark-expert-emu-39800" in live["emu"]
    coord_rec = json.loads((tmp_path / "cluster-state" / "containers" / "raptor" / "cuteafd-coordinator-ps-t460").read_text())
    assert coord_rec["labels"]["io.peerswarm.ticket_seq"] == "460"
    assert coord_rec["labels"]["io.peerswarm.gpu_devices"] == "0"
    assert (ident_dir / "t460.json").is_file()

    # 2. V4.1 failure trap on restart cleans ONLY ticket 460's containers, sparing sibling 499!
    ssh_log.write_text("")
    r_fail = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg), "--restart"],
        cwd=repo, env={**env_v41, "FAKE_FAIL_COORDINATOR_STARTUP": failure},
        capture_output=True, text=True, timeout=60,
    )
    assert r_fail.returncode != 0
    if failure == "other-listener":
        # A competing server answers health (and even advertises the same model).
        assert "coordinator exited during startup" in r_fail.stderr
    if failure == "before-bind":
        # The competing server is healthy while our coordinator still reports running.
        assert "does not own API port" in r_fail.stderr
    live2 = list_containers()
    assert live2.get("raptor") == {"cuteafd-coordinator-ps-t499"}
    assert "ostrich" not in live2 and "dodo" not in live2
    assert live2.get("emu") == {"cuteafd-spark-expert-emu-39800"}
    assert not (ident_dir / "t460.json").exists()

    # 3. OCR #7: Under 2-GPU lease with unset COORDINATOR_GPUS, RELEASE_COORDINATOR_GPUS_EXPLICIT=0
    # so V4.1 32 GB single-card rule stays intact (RTX_GPUS=1 on 32 GB GPU)!
    stub_cuda_capacity(repo / "scripts" / "lib" / "release-common.sh", 32 << 30)
    env_2g_32 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "461",
        "PEERSWARM_LOCKS_HELD": "gpu0,gpu1,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0,1",
        "FAKE_FAMILY": "deepseek_v41",
        "FAKE_GPUS": json.dumps([
            {"index": 0, "uuid": FAKE_GPU_UUIDS[0], "pci": FAKE_GPU_PCI[0], "total": 32 * 1024, "free": 30 * 1024},
            {"index": 1, "uuid": FAKE_GPU_UUIDS[1], "pci": FAKE_GPU_PCI[1], "total": 32 * 1024, "free": 30 * 1024},
        ]),
    })
    r_32 = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg), "--dry-run"],
        cwd=repo, env=env_2g_32, capture_output=True, text=True, timeout=60,
    )
    assert r_32.returncode == 0, r_32.stderr
    assert "RTX layout: 1 GPU(s)" in r_32.stdout, r_32.stdout


def test_r2_ocr_and_harness_regressions(tmp_path, monkeypatch):
    """Focused regressions for OCR #1, #5, #6, #8, #9, #13, #15/16, Nit 1 + Claude I3, I4, I6, I7."""
    # OCR #1: _launch_identity_dir uses cuteafd_paths.cache_root() (outer repo in nested worktree).
    ps = _load_mod("ps_r2", ROOT / "scripts/hw/peerswarm_resource.py")
    monkeypatch.delenv("CUTEAFD_LAUNCH_IDENTITY_DIR", raising=False)
    monkeypatch.delenv("CUTEAFD_CACHE_ROOT", raising=False)
    monkeypatch.setenv("PEERSWARM_CACHES", str(tmp_path / "shared-caches"))
    assert ps._launch_identity_dir() == tmp_path / "shared-caches" / "launch-identities"

    # OCR Nit 1: is_free excludes pinned names from pool count and treats missing resources as False.
    status_payload = {
        "resources": [
            {"name": "ostrich", "held_slots": 0, "status": "idle"},
            {"name": "dodo", "held_slots": 0, "status": "idle"},
            {"name": "emu", "held_slots": 0, "status": "idle"},
            {"name": "kiwi", "held_slots": 0, "status": "idle"},
            {"name": "gpu0", "held_slots": 0, "status": "idle"},
        ],
        "pools": {"sparks": {"members": ["ostrich", "dodo", "emu", "kiwi"]}},
    }
    with monkeypatch.context() as mp:
        mp.setattr(ps.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, json.dumps(status_payload), ""))
        assert ps.is_free(["ostrich", "sparks:3"]) is True
        assert ps.is_free(["ostrich", "sparks:4"]) is False
        assert ps.is_free(["rhea"]) is False  # known lock missing from status_payload -> not free
        with pytest.raises(ValueError):
            ps.is_free(["nonexistent"])
        # Pre-3b legacy `sparks` held blocks concrete member `ostrich`!
        legacy_payload = {"resources": [{"name": "sparks", "held_slots": 1, "status": "held"}]}
        mp.setattr(ps.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, json.dumps(legacy_payload), ""))
        assert ps.is_free(["ostrich"]) is False

    # OCR #5 & #6: golden-run persists sibling_power_lock in summary.md and accepts single --sm121-host emu!
    gr = _load_mod("gr_r2", ROOT / "scripts/bench/golden-run.py")
    state_sm121 = {"gpus": [], "sparks": None, "sm121": {"host": "emu"}, "locks": ["sparks"]}
    assert gr.enclosing_lease_missing(state_sm121, {"PEERSWARM_LOCKS_HELD": "emu"}) == []
    assert gr.enclosing_lease_missing(state_sm121, {"PEERSWARM_LOCKS_HELD": "ostrich"}) == ["emu"]
    gr_root = tmp_path / "gr-out"
    gr_root.mkdir()
    gr.write_summary(
        {
            "root": str(gr_root),
            "task": "t-425w",
            "mode": "golden",
            "family": "glm5_flash",
            "snapshot": "org/m@abc",
            "gpus": [0],
            "locks": ["gpu0"],
            "golden": ["--case", "c1"],
            "slots": {},
            "sibling_power_lock": {"holders": ["sib1"], "watts": 425},
        },
        [],
        [],
    )
    summary_text = (gr_root / "summary.md").read_text()
    assert "sibling active 425 W" in summary_text and "sib1" in summary_text

    # OCR #8, #9, #15/16 & Claude I2, I6: bms_kv_qual preserves widened --locks, handles WIP_INSTANCE,
    # uses topology.addr (never base_url / --base-url), and adopts leased gpu1!
    bms = _load_mod("bms_r2", ROOT / "scripts/qualify/bms_kv_qual.py")
    wip_cfg = tmp_path / "wip-only.config"
    wip_cfg.write_text("MODEL_ID=org/qwen\nWIP_INSTANCE=w1\nRTX_GPUS=1\nSPARK_COUNT=0\nADDR=0.0.0.0:8000\n")
    monkeypatch.setenv("PEERSWARM_RESOURCE_TICKET", "115")
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "gpu1")
    monkeypatch.setenv("PEERSWARM_GPU_DEVICES", "1")
    monkeypatch.setenv("PEERSWARM_SPARK_HOSTS", "")
    monkeypatch.setenv("CUTEAFD_LAUNCH_IDENTITY_DIR", str(tmp_path / "bms-ident"))
    parsed_w = bms.parse_config_file(wip_cfg)
    topo_w = bms.extract_topology(wip_cfg, parsed_w)
    spec_q = bms.resolve_family_spec("qwen4_moe")
    assert list(topo_w.coordinator_gpus) == [1]  # I6: adopted leased gpu1!
    assert topo_w.addr == "0.0.0.0:18115"   # OCR #9 & I2: replaced default :8000!
    assert topo_w.base_url == "http://127.0.0.1:18115"
    # OCR #15/16: synthesize_effective_config writes bind address (0.0.0.0:18115), NEVER base_url!
    import dataclasses
    topo_override = dataclasses.replace(topo_w, base_url="http://127.0.0.1:9999")
    _synth_path, synth_text = bms.synthesize_effective_config(wip_cfg, parsed_w, topo_override, tmp_path / "synth")
    assert synth_text is not None and "ADDR=0.0.0.0:18115" in synth_text and "9999" not in synth_text
    # OCR #8: check_enclosing_lease preserves widened --locks gpu0,gpu1!
    with pytest.raises(RuntimeError, match="gpu0"):
        bms.check_enclosing_lease(["gpu0", "gpu1"], {"PEERSWARM_LOCKS_HELD": "gpu1"}, topology=topo_w, spec=spec_q)

    # Claude I6: wip-cards.py::card_layout adopts leased gpu1 when COORDINATOR_GPUS is unset!
    cards = _load_mod("wip_cards_r2", ROOT / "scripts/bench/wip-cards.py")
    card_cfg = tmp_path / "card.config"
    card_cfg.write_text("MODEL_ID=org/m\nRTX_GPUS=1\nSPARK_COUNT=0\n")
    gpus, sparks = cards.card_layout({"config": str(card_cfg)})
    assert gpus == [1] and sparks == []

    # Claude I4: remote-arena-qual.py derives managed ADDR/INSTANCE/EXPERT_PORT/leased GPU and accepts concrete Sparks!
    raq = _load_mod("raq_r2", ROOT / "scripts/bench/remote-arena-qual.py")
    raq_cfg = tmp_path / "raq.config"
    raq_cfg.write_text("MODEL_ID=org/m\nRTX_GPUS=1\nSPARK_COUNT=2\nSPARK_0_HOST=ostrich\nSPARK_1_HOST=dodo\nADDR=0.0.0.0:8000\nEXPERT_PORT=19441\n")
    raq_topo = raq.extract_topology(raq_cfg, raq.parse_config_file(raq_cfg))
    assert raq_topo.instance == "ps-t115"
    assert raq_topo.addr == "0.0.0.0:18115"
    assert raq_topo.base_url == "http://127.0.0.1:18115"
    assert raq_topo.expert_port == 43000
    assert list(raq_topo.coordinator_gpus) == [1]
    raq.check_enclosing_lease(["sparks", "gpu1"], {"PEERSWARM_LOCKS_HELD": "ostrich,dodo,gpu1"}, spark_hosts=("ostrich", "dodo"))
    with pytest.raises(RuntimeError, match="dodo"):
        raq.check_enclosing_lease(["sparks", "gpu1"], {"PEERSWARM_LOCKS_HELD": "ostrich,gpu1"}, spark_hosts=("ostrich", "dodo"))

    # Claude I3: bench-ab.py forwards explicit --set ADDR=<bind> to both arms!
    bab = _load_mod("bab_r2", ROOT / "scripts/bench/bench-ab.py")
    seen_cmds = []
    monkeypatch.setattr(bab, "stop_all", lambda *a, **kw: None)
    monkeypatch.setattr(bab, "run", lambda argv, **kw: seen_cmds.append(list(argv)))
    monkeypatch.setattr(bab, "agentic_session", lambda *a, **kw: {"ok": True, "base_url": kw.get("base_url")})
    import types
    fake_args = types.SimpleNamespace(
        base_url=None, launch="./run.sh --config x.config --set RTX_GPUS={rtx}",
        run_arg=[], arm_arg=[], battery="agentic",
    )
    res_bab = bab.session("armA", tmp_path, {"armA": tmp_path}, 1, tmp_path / "bab-out", fake_args)
    assert res_bab["base_url"] == "http://127.0.0.1:18115"
    assert seen_cmds and seen_cmds[0][-2:] == ["--set", "ADDR=0.0.0.0:18115"]

    # Claude I7: api-smoke.sh and api-constrained-smoke.sh resolve managed base URL when URL omitted!
    stub_curl_bin = tmp_path / "smoke-curl-bin"
    stub_curl_bin.mkdir()
    curl_urls = tmp_path / "curl-urls.log"
    (stub_curl_bin / "curl").write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{curl_urls}"\n'
        'if [[ "$*" == */v1/models* ]]; then echo \'{"data":[{"id":"m"}]}\'; else echo \'{"ok":true}\'; fi\n'
    )
    (stub_curl_bin / "curl").chmod(0o755)
    smoke_env = {**os.environ, "PATH": f"{stub_curl_bin}{os.pathsep}{os.environ['PATH']}"}
    r_smoke = subprocess.run(["bash", str(ROOT / "scripts/qualify/api-smoke.sh")], env=smoke_env, capture_output=True, text=True, timeout=15)
    assert r_smoke.returncode == 0, r_smoke.stderr
    assert "http://127.0.0.1:18115/health" in curl_urls.read_text()

    # OCR #13: release_stop_host_api fails closed (nonzero) on unverified host PID under managed lease,
    # and still stops unmanaged host `cuteafd coordinator` even with INSTANCE set!
    guard_bin = tmp_path / "ocr13-bin"
    guard_bin.mkdir()
    kill_log = tmp_path / "ocr13-kill.log"
    (guard_bin / "ss").write_text('#!/usr/bin/env bash\necho \'LISTEN 0 128 0.0.0.0:18115 0.0.0.0:* users:(("cuteafd",pid=999998,fd=7))\'\n')
    (guard_bin / "ss").chmod(0o755)
    (guard_bin / "ps").write_text('#!/usr/bin/env bash\necho "cuteafd coordinator serve-glmf"\n')
    (guard_bin / "ps").chmod(0o755)
    (guard_bin / "docker").write_text('#!/usr/bin/env bash\nexit 0\n')
    (guard_bin / "docker").chmod(0o755)
    env_g = minimal_env({"PATH": f"{guard_bin}{os.pathsep}{os.environ['PATH']}", "KILL_LOG": str(kill_log)})
    # (a) Managed lease + unverified host PID -> nonzero return & zero kills!
    r_unver = subprocess.run(
        [
            "bash", "-euo", "pipefail", "-c",
            'source "$1"\n'
            'kill() { if [[ "$1" == -0 ]]; then return 0; fi; printf "kill %s\\n" "$*" >> "$KILL_LOG"; }\n'
            'RELEASE_MANAGED_LEASE=1 RELEASE_LEASE_TICKET=115 INSTANCE=ps-t115\n'
            'release_stop_host_api "0.0.0.0:18115" "cuteafd-coordinator-ps-t115"\n',
            "bash", str(COMMON),
        ],
        env=env_g, capture_output=True, text=True, timeout=15,
    )
    assert r_unver.returncode != 0
    assert "refusing to stop unverified host process" in r_unver.stderr
    assert not kill_log.exists() or kill_log.read_text() == ""

    # (b) Unmanaged stop of host `cuteafd coordinator` with INSTANCE set -> still stops it!
    r_unm_stop = subprocess.run(
        [
            "bash", "-euo", "pipefail", "-c",
            'source "$1"\n'
            'stopped=0\n'
            'ss() { if ((stopped)); then return 0; fi; echo \'LISTEN 0 128 0.0.0.0:18115 0.0.0.0:* users:(("cuteafd",pid=999998,fd=7))\'; }\n'
            'kill() { if [[ "$1" == -0 ]]; then return $((stopped)); fi; stopped=1; printf "kill %s\\n" "$*" >> "$KILL_LOG"; }\n'
            'RELEASE_MANAGED_LEASE=0 INSTANCE=custom\n'
            'release_stop_host_api "0.0.0.0:18115" "cuteafd-coordinator-custom"\n',
            "bash", str(COMMON),
        ],
        env=env_g, capture_output=True, text=True, timeout=15,
    )
    assert r_unm_stop.returncode == 0, r_unm_stop.stderr
    assert "kill -TERM 999998" in kill_log.read_text()


# ---------------------------------------------------------------------------
# 6. R3 Hardening Tests (Claude #4652: M1, M2, M3, M4 + idle WIP + Bonus #3)
# ---------------------------------------------------------------------------

def test_m1_two_servers_inside_same_lease_never_kill_each_other(tmp_path):
    """M1: Two servers running inside ONE shared parent lease (gpu0,gpu1 + ostrich,dodo,emu,kiwi):
    launching, --restart-ing, and stop.sh-ing server B (gpu1 + emu,kiwi, INSTANCE=srv-b)
    NEVER touches server A (gpu0 + ostrich,dodo, INSTANCE=srv-a)."""
    repo, cfg, base_env, list_containers, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    shared_lease_env = base_env({
        "PEERSWARM_RESOURCE_TICKET": "500",
        "PEERSWARM_LOCKS_HELD": "gpu0,gpu1,ostrich,dodo,emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "0,1",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo,emu,kiwi",
    })
    cfg_a = tmp_path / "srv-a.config"
    cfg_a.write_text(
        cfg.read_text()
        + "INSTANCE=srv-a\nCOORDINATOR_GPUS=0\nRTX_GPUS=1\nSPARK_HOSTS=ostrich,dodo\n"
        + "ADDR=0.0.0.0:19101\nEXPERT_PORT=20200\n"
    )
    cfg_b = tmp_path / "srv-b.config"
    cfg_b.write_text(
        cfg.read_text()
        + "INSTANCE=srv-b\nCOORDINATOR_GPUS=1\nRTX_GPUS=1\nSPARK_HOSTS=emu,kiwi\n"
        + "ADDR=0.0.0.0:19102\nEXPERT_PORT=20400\n"
    )

    # Launch Server A, then launch Server B inside the exact same lease!
    ra = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_a)],
                        cwd=repo, env=shared_lease_env, capture_output=True, text=True, timeout=60)
    assert ra.returncode == 0, ra.stderr
    rb = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_b)],
                        cwd=repo, env=shared_lease_env, capture_output=True, text=True, timeout=60)
    assert rb.returncode == 0, rb.stderr

    def assert_a_intact():
        live = list_containers()
        assert "cuteafd-coordinator-srv-a" in live.get("raptor", set())
        assert "cuteafd-spark-expert-ostrich-20200" in live.get("ostrich", set())
        assert "cuteafd-spark-expert-dodo-20200" in live.get("dodo", set())

    assert_a_intact()
    assert "cuteafd-coordinator-srv-b" in list_containers().get("raptor", set())

    # --restart on Server B sweeps ONLY gpu1 + emu,kiwi -> Server A survives untouched!
    rb_restart = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_b), "--restart"],
                                cwd=repo, env=shared_lease_env, capture_output=True, text=True, timeout=60)
    assert rb_restart.returncode == 0, rb_restart.stderr
    assert_a_intact()
    assert "cuteafd-coordinator-srv-b" in list_containers().get("raptor", set())

    # stop.sh on Server B (explicit INSTANCE=srv-b) stops ONLY Server B -> Server A survives untouched!
    sb = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg_b)],
                        cwd=repo, env=shared_lease_env, capture_output=True, text=True, timeout=60)
    assert sb.returncode == 0, sb.stderr
    assert_a_intact()
    assert "cuteafd-coordinator-srv-b" not in list_containers().get("raptor", set())
    assert "emu" not in list_containers() and "kiwi" not in list_containers()


def test_m2_m3_unmanaged_same_instance_refuses_leased_coordinators_and_any_peerswarm_label(tmp_path):
    """M2 + M3: Without a PeerSwarm lock, BOTH `stop.sh` and `run.sh --restart` (even WITHOUT `--all`)
    refuse to remove a container carrying io.peerswarm.ticket_seq OR io.peerswarm.gpu_devices OR
    io.peerswarm.spark_host; unmanaged `--all` skips and lists them cleanly."""
    repo, cfg, base_env, list_containers, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    named_cfg = tmp_path / "named.config"
    named_cfg.write_text(cfg.read_text() + "INSTANCE=team-leased\n")

    # Seed a PeerSwarm-leased coordinator carrying ticket_seq + gpu_devices, plus a worker carrying ONLY spark_host (no ticket_seq).
    for host, name, labels in (
        ("raptor", "cuteafd-coordinator-team-leased", {"io.peerswarm.ticket_seq": "505", "io.peerswarm.gpu_devices": "0"}),
        ("raptor", "cuteafd-coordinator-gpu-only-label", {"io.peerswarm.gpu_devices": "1"}),
        ("ostrich", "cuteafd-spark-expert-ostrich-25000", {"io.peerswarm.spark_host": "ostrich"}),
    ):
        d = tmp_path / "cluster-state" / "containers" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps({"name": name, "id": f"cid-{name}", "running": True, "labels": labels}))

    env_unmanaged = base_env()
    # 1. Unmanaged stop.sh (NO --all) with same INSTANCE refuses and leaves leased coordinator running!
    s_unm = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(named_cfg)],
                           cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60)
    assert s_unm.returncode != 0
    assert "refusing to stop PeerSwarm-leased container cuteafd-coordinator-team-leased" in s_unm.stderr
    assert "cuteafd-coordinator-team-leased" in list_containers().get("raptor", set())

    # 2. Unmanaged run.sh --restart (NO --all) with same INSTANCE refuses and leaves leased coordinator running!
    r_unm = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(named_cfg), "--restart", "--set", "SPARK_COUNT=0"],
                           cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60)
    assert r_unm.returncode != 0
    assert "owned by a PeerSwarm lease" in r_unm.stderr
    assert "cuteafd-coordinator-team-leased" in list_containers().get("raptor", set())

    # 3. Container with ONLY io.peerswarm.gpu_devices (no ticket_seq) is ALSO refused by unmanaged stop.sh & skipped by --all!
    gpu_label_cfg = tmp_path / "gpu-only-label.config"
    gpu_label_cfg.write_text(cfg.read_text() + "INSTANCE=gpu-only-label\n")
    s_gpu = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(gpu_label_cfg)],
                           cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60)
    assert s_gpu.returncode != 0
    assert "gpus=1" in s_gpu.stderr
    assert "cuteafd-coordinator-gpu-only-label" in list_containers().get("raptor", set())

    # 4. Unmanaged stop.sh --all skips containers carrying ONLY spark_host / gpu_devices and reports them!
    s_all = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(gpu_label_cfg), "--all"],
                           cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60)
    assert s_all.returncode == 0, s_all.stderr
    assert "cuteafd-coordinator-gpu-only-label" in list_containers().get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-25000" in list_containers().get("ostrich", set())
    assert "left other running container(s)/process(es) untouched" in s_all.stdout


def test_m4_non_restart_refuses_prior_ticket_workers_and_idle_wip_survives_sweep(tmp_path):
    """M4 + Required Test #3: Managed launch WITHOUT --restart refuses when a prior ticket left
    serving workers running on a leased Spark (both generic & V4.1), while --restart cleans the
    prior worker and preserves an idle persistent `cuteafd-spark-expert-wip` container on that Spark."""
    repo, cfg, base_env, list_containers, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    env_t510 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "510",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    env_t511 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "511",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
    })
    # Seed idle persistent WIP container on leased Spark `ostrich` (running=False -> idle!).
    od = tmp_path / "cluster-state" / "containers" / "ostrich"
    od.mkdir(parents=True, exist_ok=True)
    wip_file = od / "cuteafd-spark-expert-wip"
    wip_file.write_text(json.dumps({
        "name": "cuteafd-spark-expert-wip", "id": "cid-ostrich-wip", "running": False, "labels": {},
    }))

    # Ticket 510 starts and leaves workers behind on ostrich & dodo.
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_t510, capture_output=True, text=True, timeout=60).returncode == 0
    assert "cuteafd-spark-expert-ostrich-42000" in list_containers().get("ostrich", set())

    # M4 (generic): Ticket 511 WITHOUT --restart refuses cleanly instead of starting beside ticket 510's worker!
    r_refuse = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                              cwd=repo, env=env_t511, capture_output=True, text=True, timeout=60)
    assert r_refuse.returncode != 0
    assert "already has serving worker container(s)" in r_refuse.stderr
    assert "use --restart" in r_refuse.stderr
    assert "cuteafd-coordinator-ps-t511" not in list_containers().get("raptor", set())

    # Ticket 511 WITH --restart sweeps ticket 510's workers & coordinator, starts 511, AND preserves idle WIP container!
    r_ok = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart"],
                          cwd=repo, env=env_t511, capture_output=True, text=True, timeout=60)
    assert r_ok.returncode == 0, r_ok.stderr
    live = list_containers()
    assert live.get("raptor") == {"cuteafd-coordinator-ps-t511"}
    assert "cuteafd-spark-expert-ostrich-42000" not in live.get("ostrich", set())
    assert "cuteafd-spark-expert-ostrich-42200" in live.get("ostrich", set())
    assert wip_file.is_file(), "idle persistent cuteafd-spark-expert-wip must survive leftover sweep!"

    # stop.sh leftover sweep ALSO preserves the idle persistent WIP container!
    s_ok = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg)],
                          cwd=repo, env=env_t511, capture_output=True, text=True, timeout=60)
    assert s_ok.returncode == 0, s_ok.stderr
    assert list_containers() == {}
    assert wip_file.is_file(), "idle persistent cuteafd-spark-expert-wip must survive stop.sh leftover sweep!"

    # M4 (V4.1): Seed a prior worker on ostrich -> V4.1 launch WITHOUT --restart refuses cleanly!
    hf = tmp_path / "hf"
    rev = "d" * 40
    snap = hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "snapshots" / rev
    snap.mkdir(parents=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs").mkdir(parents=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs" / "main").write_text(rev)
    (snap / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "num_hidden_layers": 4,
    }))
    v41_cfg = tmp_path / "v41-m4.config"
    v41_cfg.write_text(
        "\n".join([
            "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
            f"MODEL_REVISION={rev}",
            "SPECULATOR=off", "VISION=off", "AUDIO=off",
            "ADDR=0.0.0.0:8000", "EXPERT_PORT=19441",
            "SPARK_0_HOST=ostrich", "SPARK_1_HOST=dodo",
            "SPARK_0_LANE_A=10.55.0.1", "SPARK_1_LANE_A=10.55.0.2",
            "COORDINATOR_DOCKER_INFERENCE=cuteafd-coordinator:test",
            "SPARK_EXPERT_DOCKER_INFERENCE=cuteafd-spark-expert:test",
        ]) + "\n"
    )
    (od / "cuteafd-spark-expert-ostrich-42000").write_text(json.dumps({
        "name": "cuteafd-spark-expert-ostrich-42000", "id": "cid-old-v41", "running": True,
        "labels": {"io.peerswarm.ticket_seq": "510", "io.peerswarm.spark_host": "ostrich"},
    }))
    r_v41_refuse = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg)],
        cwd=repo, env={**env_t511, "FAKE_FAMILY": "deepseek_v41"},
        capture_output=True, text=True, timeout=60,
    )
    assert r_v41_refuse.returncode != 0
    assert "already has serving worker container(s)" in r_v41_refuse.stderr
    assert "use --restart" in r_v41_refuse.stderr


def test_bonus3_stop_sh_names_foreign_api_port_owner(tmp_path):
    """Bonus #3: When another instance's container still owns the API port, stop.sh prints a
    clear message naming it instead of claiming everything is stopped."""
    repo, cfg, base_env, _list_c, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    # Pre-seed an unrelated container owning port 8000 with pid 424242.
    rd = tmp_path / "cluster-state" / "containers" / "raptor"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "cuteafd-coordinator-other").write_text(json.dumps({
        "name": "cuteafd-coordinator-other", "id": "cid-other", "running": True, "pid": 424242, "labels": {},
    }))
    (tmp_path / "bin" / "ss").write_text(
        '#!/usr/bin/env bash\necho \'LISTEN 0 128 0.0.0.0:8000 0.0.0.0:* users:(("cuteafd",pid=424242,fd=7))\'\n'
    )
    (tmp_path / "bin" / "ss").chmod(0o755)
    (tmp_path / "bin" / "ps").write_text('#!/usr/bin/env bash\necho "cuteafd coordinator serve-glmf"\n')
    (tmp_path / "bin" / "ps").chmod(0o755)
    own_cfg = tmp_path / "own.config"
    own_cfg.write_text(cfg.read_text() + "INSTANCE=mine\nSPARK_COUNT=0\n")
    res = subprocess.run(
        ["bash", str(repo / "stop.sh"), "--config", str(own_cfg)],
        cwd=repo, env=base_env(), capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert "cuteafd-coordinator-other" in res.stdout
    assert "left other running container(s)/process(es) untouched" in res.stdout
    assert "CUTEAFD release and WIP services are stopped." not in res.stdout


# ---------------------------------------------------------------------------
# 7. R4 Delta Tests (Claude #4653 / #42607: Fixes 1, 2, 3 + Hint Polish)
# ---------------------------------------------------------------------------

def test_fix1_v41_early_restart_scopes_cards_and_cleans_prior_ticket_workers_with_explicit_instance(tmp_path):
    """Fix 1: V4.1 early release_stop_services on --restart (L1153) scopes to THIS launch's
    resolved GPUs & Sparks: (a) without explicit INSTANCE it spares sibling coordinator/workers on
    another card/Spark inside the same lease, and (b) with explicit INSTANCE it STILL cleans
    prior-ticket worker leftovers on its target Spark."""
    repo, _cfg, base_env, list_containers, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    hf = tmp_path / "hf"
    rev = "e" * 40
    snap = hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "snapshots" / rev
    snap.mkdir(parents=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs").mkdir(parents=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs" / "main").write_text(rev)
    (snap / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "num_hidden_layers": 4,
    }))
    (tmp_path / "bin" / "curl").write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "$*" == */v1/models* ]]; then\n'
        '  printf \'{"object":"list","data":[{"id":"deepseek-ai/DeepSeek-V4.1-Flash"}]}\\n\'\n'
        'else\n'
        '  printf \'{"status":"ok"}\\n\'\n'
        'fi\n'
    )
    (tmp_path / "bin" / "curl").chmod(0o755)
    v41_cfg = tmp_path / "v41-fix1.config"
    v41_cfg.write_text(
        "\n".join([
            "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
            f"MODEL_REVISION={rev}",
            "SPECULATOR=off", "VISION=off", "AUDIO=off",
            "RTX_GPUS=1", "COORDINATOR_GPUS=0",
            "SPARK_HOSTS=ostrich,dodo",
            "SPARK_0_HOST=ostrich", "SPARK_1_HOST=dodo",
            "SPARK_2_HOST=emu", "SPARK_3_HOST=kiwi",
            "SPARK_0_LANE_A=10.55.0.1", "SPARK_1_LANE_A=10.55.0.2",
            "SPARK_2_LANE_A=10.55.0.3", "SPARK_3_LANE_A=10.55.0.4",
            "ADDR=0.0.0.0:8000", "EXPERT_PORT=19441",
            "COORDINATOR_DOCKER_INFERENCE=cuteafd-coordinator:test",
            "SPARK_EXPERT_DOCKER_INFERENCE=cuteafd-spark-expert:test",
        ]) + "\n"
    )
    env_shared = base_env({
        "PEERSWARM_RESOURCE_TICKET": "530",
        "PEERSWARM_LOCKS_HELD": "gpu0,gpu1,ostrich,dodo,emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "0,1",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo,emu,kiwi",
        "FAKE_FAMILY": "deepseek_v41",
    })
    # Seed a sibling server on gpu1 + emu,kiwi inside the SAME parent lease (ticket 530),
    # plus a crashed prior-ticket (529) leftover on gpu0 + ostrich.
    for host, name, labels in (
        ("raptor", "cuteafd-coordinator-sib-gpu1", {
            "io.peerswarm.ticket_seq": "530", "io.peerswarm.gpu_devices": "1",
            "io.cuteafd.serving.instance": "sib-gpu1",
        }),
        ("emu", "cuteafd-spark-expert-emu-24000", {
            "io.peerswarm.ticket_seq": "530", "io.peerswarm.spark_host": "emu",
            "io.cuteafd.serving.instance": "sib-gpu1", "io.cuteafd.serving.expert_port": "24000",
        }),
        ("raptor", "cuteafd-coordinator-ps-t529", {
            "io.peerswarm.ticket_seq": "529", "io.peerswarm.gpu_devices": "0",
            "io.cuteafd.serving.instance": "ps-t529",
        }),
        ("ostrich", "cuteafd-spark-expert-ostrich-39999", {
            "io.peerswarm.ticket_seq": "529", "io.peerswarm.spark_host": "ostrich",
            "io.cuteafd.serving.instance": "ps-t529", "io.cuteafd.serving.expert_port": "39999",
        }),
    ):
        d = tmp_path / "cluster-state" / "containers" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps({"name": name, "id": f"cid-{name}", "running": True, "labels": labels}))

    # (a) V4.1 --restart WITHOUT explicit INSTANCE: spares sib-gpu1 on gpu1 & emu, cleans t529 on gpu0 & ostrich!
    r_no_inst = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg), "--restart"],
        cwd=repo, env=env_shared, capture_output=True, text=True, timeout=60,
    )
    assert r_no_inst.returncode == 0, r_no_inst.stderr
    live_a = list_containers()
    assert "cuteafd-coordinator-sib-gpu1" in live_a.get("raptor", set())
    assert "cuteafd-spark-expert-emu-24000" in live_a.get("emu", set())
    assert "cuteafd-coordinator-ps-t529" not in live_a.get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-39999" not in live_a.get("ostrich", set())
    assert "cuteafd-coordinator-ps-t530" in live_a.get("raptor", set())

    # (b) V4.1 --restart WITH explicit INSTANCE=v41-exp: STILL cleans a prior-ticket leftover on ostrich
    # while sparing sib-gpu1 on gpu1 & emu!
    od = tmp_path / "cluster-state" / "containers" / "ostrich"
    (od / "cuteafd-spark-expert-ostrich-38888").write_text(json.dumps({
        "name": "cuteafd-spark-expert-ostrich-38888", "id": "cid-old-528", "running": True,
        "labels": {"io.peerswarm.ticket_seq": "528", "io.peerswarm.spark_host": "ostrich",
                   "io.cuteafd.serving.instance": "old", "io.cuteafd.serving.expert_port": "38888"},
    }))
    r_exp_inst = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg), "--restart",
         "--set", "INSTANCE=v41-exp", "--set", "ADDR=0.0.0.0:19330", "--set", "EXPERT_PORT=26200"],
        cwd=repo, env=env_shared, capture_output=True, text=True, timeout=60,
    )
    assert r_exp_inst.returncode == 0, r_exp_inst.stderr
    live_b = list_containers()
    assert "cuteafd-spark-expert-ostrich-38888" not in live_b.get("ostrich", set())
    assert "cuteafd-spark-expert-ostrich-26200" in live_b.get("ostrich", set())
    assert "cuteafd-coordinator-v41-exp" in live_b.get("raptor", set())
    assert "cuteafd-coordinator-sib-gpu1" in live_b.get("raptor", set())
    assert "cuteafd-spark-expert-emu-24000" in live_b.get("emu", set())


def test_fix2_unmanaged_stop_and_restart_refuse_peerswarm_leased_remote_workers(tmp_path):
    """Fix 2 + Hint Polish: Unmanaged stop.sh with a leased job's config & non-default EXPERT_PORT
    refuses BOTH coordinator AND remote Spark workers, leaving all running; unmanaged run.sh --restart
    targeting the same non-default EXPERT_PORT also refuses the leased remote workers."""
    repo, cfg, base_env, list_containers, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    leased_cfg = tmp_path / "leased-port.config"
    leased_cfg.write_text(
        cfg.read_text()
        + "INSTANCE=leased-w\nADDR=0.0.0.0:19401\nEXPERT_PORT=27777\nSPARK_HOSTS=ostrich,dodo\n"
    )
    env_leased = base_env({
        "PEERSWARM_RESOURCE_TICKET": "540",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
    })
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(leased_cfg)],
                          cwd=repo, env=env_leased, capture_output=True, text=True, timeout=60).returncode == 0

    # 1. Unmanaged stop.sh with exact leased config & non-default EXPERT_PORT:
    # refuses BOTH coordinator AND ostrich/dodo Spark workers!
    env_unmanaged = base_env()
    s_unm = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(leased_cfg)],
                           cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60)
    assert s_unm.returncode != 0
    assert "refusing to stop PeerSwarm-leased container cuteafd-coordinator-leased-w" in s_unm.stderr
    assert "refusing to stop PeerSwarm-leased container cuteafd-spark-expert-ostrich-27777" in s_unm.stderr
    assert "refusing to stop PeerSwarm-leased container cuteafd-spark-expert-dodo-27777" in s_unm.stderr
    assert "acquire a new lease on the same cards/Sparks and run stop.sh without INSTANCE" in s_unm.stderr
    live = list_containers()
    assert "cuteafd-coordinator-leased-w" in live.get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-27777" in live.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-27777" in live.get("dodo", set())

    # 2. Unmanaged run.sh --restart with a DIFFERENT INSTANCE but SAME EXPERT_PORT=27777:
    # refuses removing the leased workers on ostrich/dodo!
    r_unm = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(leased_cfg), "--restart",
         "--set", "INSTANCE=unm-other", "--set", "ADDR=0.0.0.0:19402"],
        cwd=repo, env=env_unmanaged, capture_output=True, text=True, timeout=60,
    )
    assert r_unm.returncode != 0
    assert "refusing to stop PeerSwarm-leased container cuteafd-spark-expert-ostrich-27777" in r_unm.stderr
    live2 = list_containers()
    assert "cuteafd-spark-expert-ostrich-27777" in live2.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-27777" in live2.get("dodo", set())


def test_fix3_two_servers_sharing_same_spark_and_card_inside_one_lease(tmp_path):
    """Fix 3: Two servers sharing the SAME Spark (and card) inside ONE ticket/lease with distinct
    INSTANCE and EXPERT_PORT/ADDR:
    - Second server starts cleanly WITHOUT --restart alongside the first!
    - Restarting second server WITH --restart spares the first server's coordinator & workers
      while STILL cleaning a prior ticket's stale coordinator & worker leftovers!"""
    repo, cfg, base_env, list_containers, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    env_t550 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "550",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
    })
    cfg_1 = tmp_path / "share-a.config"
    cfg_1.write_text(
        cfg.read_text()
        + "INSTANCE=share-a\nCOORDINATOR_GPUS=0\nRTX_GPUS=1\nSPARK_HOSTS=ostrich,dodo\n"
        + "ADDR=0.0.0.0:19201\nEXPERT_PORT=20600\n"
    )
    cfg_2 = tmp_path / "share-b.config"
    cfg_2.write_text(
        cfg.read_text()
        + "INSTANCE=share-b\nCOORDINATOR_GPUS=0\nRTX_GPUS=1\nSPARK_HOSTS=ostrich,dodo\n"
        + "ADDR=0.0.0.0:19202\nEXPERT_PORT=20800\n"
    )

    # 1. Start Server 1, then start Server 2 WITHOUT --restart on the SAME card & Sparks!
    r1 = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_1)],
                        cwd=repo, env=env_t550, capture_output=True, text=True, timeout=60)
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_2)],
                        cwd=repo, env=env_t550, capture_output=True, text=True, timeout=60)
    assert r2.returncode == 0, r2.stderr
    live = list_containers()
    assert {"cuteafd-coordinator-share-a", "cuteafd-coordinator-share-b"} <= live.get("raptor", set())
    assert {"cuteafd-spark-expert-ostrich-20600", "cuteafd-spark-expert-ostrich-20800"} <= live.get("ostrich", set())
    assert {"cuteafd-spark-expert-dodo-20600", "cuteafd-spark-expert-dodo-20800"} <= live.get("dodo", set())

    # 2. Seed prior-ticket (549) leftovers on the same card & ostrich, then --restart Server 2:
    # prior-ticket 549 IS cleaned, Server 2 restarts, and same-ticket Server 1 SURVIVES!
    for host, name, labels in (
        ("raptor", "cuteafd-coordinator-ps-t549", {
            "io.peerswarm.ticket_seq": "549", "io.peerswarm.gpu_devices": "0",
            "io.cuteafd.serving.instance": "ps-t549",
        }),
        ("ostrich", "cuteafd-spark-expert-ostrich-19999", {
            "io.peerswarm.ticket_seq": "549", "io.peerswarm.spark_host": "ostrich",
            "io.cuteafd.serving.instance": "ps-t549", "io.cuteafd.serving.expert_port": "19999",
        }),
    ):
        d = tmp_path / "cluster-state" / "containers" / host
        (d / name).write_text(json.dumps({"name": name, "id": f"cid-{name}", "running": True, "labels": labels}))

    r2_restart = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_2), "--restart"],
                                cwd=repo, env=env_t550, capture_output=True, text=True, timeout=60)
    assert r2_restart.returncode == 0, r2_restart.stderr
    live2 = list_containers()
    assert "cuteafd-coordinator-share-a" in live2.get("raptor", set())
    assert "cuteafd-coordinator-share-b" in live2.get("raptor", set())
    assert "cuteafd-coordinator-ps-t549" not in live2.get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-20600" in live2.get("ostrich", set())
    assert "cuteafd-spark-expert-ostrich-20800" in live2.get("ostrich", set())
    assert "cuteafd-spark-expert-ostrich-19999" not in live2.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-20600" in live2.get("dodo", set())
    assert "cuteafd-spark-expert-dodo-20800" in live2.get("dodo", set())


# ---------------------------------------------------------------------------
# 8. Phase 1b Pre-Step-3b Follow-ups (Claude #4657 / #42620)
# ---------------------------------------------------------------------------

def _stage_v41_fixture(tmp_path: Path, rev: str = "f" * 40) -> Path:
    hf = tmp_path / "hf"
    snap = hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs").mkdir(parents=True, exist_ok=True)
    (hf / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "refs" / "main").write_text(rev)
    (snap / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "num_hidden_layers": 4,
    }))
    (tmp_path / "bin" / "curl").write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "$*" == */health* && "${FAKE_FAIL_COORDINATOR_STARTUP:-0}" == "1" ]]; then exit 7; fi\n'
        'if [[ "$*" == */v1/models* ]]; then\n'
        '  printf \'{"object":"list","data":[{"id":"deepseek-ai/DeepSeek-V4.1-Flash"},{"id":"org/glmf-test"}]}\\n\'\n'
        'else\n'
        '  printf \'{"status":"ok"}\\n\'\n'
        'fi\n'
    )
    (tmp_path / "bin" / "curl").chmod(0o755)
    v41_cfg = tmp_path / "v41-p1b.config"
    v41_cfg.write_text(
        "\n".join([
            "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
            f"MODEL_REVISION={rev}",
            "SPECULATOR=off", "VISION=off", "AUDIO=off",
            "RTX_GPUS=1", "COORDINATOR_GPUS=0",
            "SPARK_HOSTS=ostrich,dodo",
            "SPARK_0_HOST=ostrich", "SPARK_1_HOST=dodo",
            "SPARK_2_HOST=emu", "SPARK_3_HOST=kiwi",
            "SPARK_0_LANE_A=10.55.0.1", "SPARK_1_LANE_A=10.55.0.2",
            "SPARK_2_LANE_A=10.55.0.3", "SPARK_3_LANE_A=10.55.0.4",
            "ADDR=0.0.0.0:8000", "EXPERT_PORT=19441",
            "COORDINATOR_DOCKER_INFERENCE=cuteafd-coordinator:test",
            "SPARK_EXPERT_DOCKER_INFERENCE=cuteafd-spark-expert:test",
        ]) + "\n"
    )
    return v41_cfg


def test_v41_worker_exit_before_coordinator(tmp_path):
    repo, _, base_env, list_containers, docker_log, _, ident_dir = _build_cluster_sandbox(tmp_path)
    cfg = _stage_v41_fixture(tmp_path)
    env = base_env({
        "PEERSWARM_RESOURCE_TICKET": "460",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "FAKE_FAMILY": "deepseek_v41",
    })
    cmd = ["bash", str(repo / "run.sh"), "--config", str(cfg)]
    # Rank 0 is still loading when rank 1 exits, either before or after its marker.
    for scenario, diagnostic in (
        ("FAKE_WORKER_OOM", "cudaSetDevice failed: out of memory"),
        ("FAKE_WORKER_EXIT_AFTER_READY", "worker selection timed out"),
    ):
        failed = subprocess.run(cmd, cwd=repo, env={**env, scenario: "1"},
                                capture_output=True, text=True, timeout=60)
        assert failed.returncode != 0
        assert "dodo native expert rank 1 exited during startup (exit code 1)" in failed.stderr
        assert diagnostic in failed.stderr
        assert not list_containers()
        assert not (ident_dir / "t460.json").exists()
        assert not any("run -d" in line and "--name cuteafd-coordinator" in line for line in docker_log.read_text().splitlines())

    # A transient SSH failure during readiness should only delay startup.
    drop = tmp_path / "drop-once"
    drop.touch()
    ok = subprocess.run(cmd, cwd=repo, env={**env, "FAKE_WORKER_SSH_ONCE": str(drop)},
                        capture_output=True, text=True, timeout=60)
    assert ok.returncode == 0, ok.stderr
    assert not drop.exists()



def test_p1b_same_instance_changed_port_replaces_old_worker_and_prints_spared_sibling(tmp_path):
    """Claude #42620 Items 1 & 2:
    - Spare a same-ticket worker ONLY if its INSTANCE is strictly different (drop port condition).
    - Restarting V4.1 or generic with the SAME INSTANCE and a NEW EXPERT_PORT stops/removes the old
      worker on the old port instead of leaking it, while sparing a different-INSTANCE sibling AND
      explicitly printing each spared worker with its host and INSTANCE!
    - Non-`--restart` with SAME INSTANCE and a NEW EXPERT_PORT refuses an orphaned worker of the
      same instance (not spared!) while sparing and printing a different-INSTANCE sibling."""
    repo, cfg, base_env, list_containers, _dlog, _slog, _ident = _build_cluster_sandbox(tmp_path)
    v41_cfg = _stage_v41_fixture(tmp_path)
    env_v41 = base_env({
        "PEERSWARM_RESOURCE_TICKET": "560",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "FAKE_FAMILY": "deepseek_v41",
    })

    # 1. Start V4.1 Server A (v41-a @ 21200), then sibling Server B (v41-b @ 21400) WITHOUT --restart.
    ra = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg),
         "--set", "INSTANCE=v41-a", "--set", "ADDR=0.0.0.0:19501", "--set", "EXPERT_PORT=21200"],
        cwd=repo, env=env_v41, capture_output=True, text=True, timeout=60,
    )
    assert ra.returncode == 0, ra.stderr
    rb = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg),
         "--set", "INSTANCE=v41-b", "--set", "ADDR=0.0.0.0:19502", "--set", "EXPERT_PORT=21400"],
        cwd=repo, env=env_v41, capture_output=True, text=True, timeout=60,
    )
    assert rb.returncode == 0, rb.stderr
    # Non-`--restart` prints spared sibling workers with their INSTANCE on stderr.
    assert "ostrich: sparing same-lease sibling worker cuteafd-spark-expert-ostrich-21200 (ticket=560, instance=v41-a)" in rb.stderr
    assert "dodo: sparing same-lease sibling worker cuteafd-spark-expert-dodo-21200 (ticket=560, instance=v41-a)" in rb.stderr

    # 2. V4.1 --restart with SAME INSTANCE=v41-a and NEW EXPERT_PORT=21600!
    ra_new_port = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg), "--restart",
         "--set", "INSTANCE=v41-a", "--set", "ADDR=0.0.0.0:19503", "--set", "EXPERT_PORT=21600"],
        cwd=repo, env=env_v41, capture_output=True, text=True, timeout=60,
    )
    assert ra_new_port.returncode == 0, ra_new_port.stderr
    live = list_containers()
    # Old v41-a workers on port 21200 WERE removed (not spared!); new 21600 workers ARE running!
    assert "cuteafd-spark-expert-ostrich-21200" not in live.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-21200" not in live.get("dodo", set())
    assert "cuteafd-spark-expert-ostrich-21600" in live.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-21600" in live.get("dodo", set())
    # Sibling v41-b SURVIVED and was explicitly printed with its INSTANCE!
    assert "cuteafd-coordinator-v41-b" in live.get("raptor", set())
    assert "cuteafd-spark-expert-ostrich-21400" in live.get("ostrich", set())
    assert "cuteafd-spark-expert-dodo-21400" in live.get("dodo", set())
    assert "ostrich: sparing same-lease sibling worker cuteafd-spark-expert-ostrich-21400 (ticket=560, instance=v41-b)" in ra_new_port.stdout
    assert "dodo: sparing same-lease sibling worker cuteafd-spark-expert-dodo-21400 (ticket=560, instance=v41-b)" in ra_new_port.stdout
    assert "coordinator: sparing same-lease sibling container cuteafd-coordinator-v41-b (ticket=560, instance=v41-b)" in ra_new_port.stdout

    # 3. Non-`--restart` with SAME INSTANCE=v41-a and NEW EXPERT_PORT=21800 after coordinator disappears:
    # must REFUSE because ostrich-21600 belongs to the SAME instance (not spared!), while sparing v41-b!
    (tmp_path / "cluster-state" / "containers" / "raptor" / "cuteafd-coordinator-v41-a").unlink()
    ra_refuse = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(v41_cfg),
         "--set", "INSTANCE=v41-a", "--set", "ADDR=0.0.0.0:19504", "--set", "EXPERT_PORT=21800"],
        cwd=repo, env=env_v41, capture_output=True, text=True, timeout=60,
    )
    assert ra_refuse.returncode != 0
    assert "cuteafd-spark-expert-ostrich-21600" in ra_refuse.stderr
    assert "already has serving worker container(s)" in ra_refuse.stderr
    assert "ostrich: sparing same-lease sibling worker cuteafd-spark-expert-ostrich-21400 (ticket=560, instance=v41-b)" in ra_refuse.stderr

    # 4. Generic path: remove gen-a coordinator so previous_csv cannot rescue it, then --restart
    # gen-a on a NEW port -> old gen-a worker IS removed via release_stop_remote_leased_workers,
    # while sibling gen-b IS spared and printed!
    env_gen = base_env({
        "PEERSWARM_RESOURCE_TICKET": "561",
        "PEERSWARM_LOCKS_HELD": "gpu1,emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "1",
        "PEERSWARM_SPARK_HOSTS": "emu,kiwi",
        "FAKE_FAMILY": "glm5_flash",
    })
    assert subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg),
         "--set", "INSTANCE=gen-a", "--set", "ADDR=0.0.0.0:19511", "--set", "EXPERT_PORT=22200",
         "--set", "COORDINATOR_GPUS=1", "--set", "SPARK_HOSTS=emu,kiwi"],
        cwd=repo, env=env_gen, capture_output=True, text=True, timeout=60,
    ).returncode == 0
    assert subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg),
         "--set", "INSTANCE=gen-b", "--set", "ADDR=0.0.0.0:19512", "--set", "EXPERT_PORT=22400",
         "--set", "COORDINATOR_GPUS=1", "--set", "SPARK_HOSTS=emu,kiwi"],
        cwd=repo, env=env_gen, capture_output=True, text=True, timeout=60,
    ).returncode == 0
    (tmp_path / "cluster-state" / "containers" / "raptor" / "cuteafd-coordinator-gen-a").unlink()
    rgen_new_port = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart",
         "--set", "INSTANCE=gen-a", "--set", "ADDR=0.0.0.0:19513", "--set", "EXPERT_PORT=22600",
         "--set", "COORDINATOR_GPUS=1", "--set", "SPARK_HOSTS=emu,kiwi"],
        cwd=repo, env=env_gen, capture_output=True, text=True, timeout=60,
    )
    assert rgen_new_port.returncode == 0, rgen_new_port.stderr
    live_g = list_containers()
    assert "cuteafd-spark-expert-emu-22200" not in live_g.get("emu", set())
    assert "cuteafd-spark-expert-kiwi-22200" not in live_g.get("kiwi", set())
    assert "cuteafd-spark-expert-emu-22600" in live_g.get("emu", set())
    assert "cuteafd-spark-expert-kiwi-22600" in live_g.get("kiwi", set())
    assert "cuteafd-spark-expert-emu-22400" in live_g.get("emu", set())
    assert "cuteafd-spark-expert-kiwi-22400" in live_g.get("kiwi", set())
    assert "emu: sparing same-lease sibling worker cuteafd-spark-expert-emu-22400 (ticket=561, instance=gen-b)" in rgen_new_port.stdout
    assert "kiwi: sparing same-lease sibling worker cuteafd-spark-expert-kiwi-22400 (ticket=561, instance=gen-b)" in rgen_new_port.stdout


def test_p1b_unscoped_stop_without_instance_stops_all_leased_sparks_despite_narrow_spark_hosts(tmp_path):
    """Claude #42620 Item 3:
    When TWO servers with different INSTANCEs run inside one lease, a final stop.sh WITHOUT
    INSTANCE stops containers across ALL leased Sparks even if SPARK_HOSTS names fewer Sparks
    (tested for BOTH PEERSWARM_SPARK_HOSTS and pre-3b PEERSWARM_LOCKS_HELD=sparks fallback),
    while NEVER touching unleased Sparks outside the lease; setting INSTANCE still scopes to
    narrow SPARK_HOSTS."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, ident_dir = _build_cluster_sandbox(tmp_path)

    # Seed an unleased container on rhea (outside both 4-Spark leases below) to prove zero blast radius.
    rhea_d = tmp_path / "cluster-state" / "containers" / "rhea"
    rhea_d.mkdir(parents=True, exist_ok=True)
    (rhea_d / "cuteafd-spark-expert-rhea-29999").write_text(json.dumps({
        "name": "cuteafd-spark-expert-rhea-29999",
        "id": "e" * 64,
        "running": True,
        "labels": {"io.peerswarm.ticket_seq": "599", "io.peerswarm.spark_host": "rhea"},
    }))

    # --- Part A: Post-3b PEERSWARM_SPARK_HOSTS=ostrich,dodo,emu,kiwi ---
    env_post3b = base_env({
        "PEERSWARM_RESOURCE_TICKET": "570",
        "PEERSWARM_LOCKS_HELD": "gpu0,gpu1,ostrich,dodo,emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "0,1",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo,emu,kiwi",
    })
    cfg_a = tmp_path / "two-a.config"
    cfg_a.write_text(
        cfg.read_text()
        + "INSTANCE=srv-a\nCOORDINATOR_GPUS=0\nRTX_GPUS=1\nSPARK_HOSTS=ostrich,dodo\n"
        + "ADDR=0.0.0.0:19601\nEXPERT_PORT=23200\n"
    )
    cfg_b = tmp_path / "two-b.config"
    cfg_b.write_text(
        cfg.read_text()
        + "INSTANCE=srv-b\nCOORDINATOR_GPUS=1\nRTX_GPUS=1\nSPARK_HOSTS=emu,kiwi\n"
        + "ADDR=0.0.0.0:19602\nEXPERT_PORT=23400\n"
    )
    cfg_narrow_no_inst = tmp_path / "narrow-no-inst.config"
    cfg_narrow_no_inst.write_text(cfg.read_text() + "SPARK_HOSTS=ostrich,dodo\n")

    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_a)],
                          cwd=repo, env=env_post3b, capture_output=True, text=True, timeout=60).returncode == 0
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_b)],
                          cwd=repo, env=env_post3b, capture_output=True, text=True, timeout=60).returncode == 0
    live = list_containers()
    assert {"cuteafd-coordinator-srv-a", "cuteafd-coordinator-srv-b"} == live.get("raptor")
    assert "cuteafd-spark-expert-ostrich-23200" in live.get("ostrich", set())
    assert "cuteafd-spark-expert-emu-23400" in live.get("emu", set())

    # Control: stop.sh WITH explicit INSTANCE=srv-a and narrow SPARK_HOSTS=ostrich,dodo spares srv-b!
    ssh_log.write_text("")
    s_scoped = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg_a)],
                              cwd=repo, env=env_post3b, capture_output=True, text=True, timeout=60)
    assert s_scoped.returncode == 0, s_scoped.stderr
    scoped_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert scoped_hosts == {"ostrich", "dodo"}
    assert "cuteafd-coordinator-srv-b" in list_containers().get("raptor", set())
    assert "cuteafd-spark-expert-emu-23400" in list_containers().get("emu", set())

    # Re-launch Server A so BOTH servers exist again, then run final stop.sh WITHOUT INSTANCE
    # with narrow SPARK_HOSTS=ostrich,dodo -> MUST stop across ALL 4 leased Sparks!
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_a)],
                          cwd=repo, env=env_post3b, capture_output=True, text=True, timeout=60).returncode == 0
    ssh_log.write_text("")
    s_all_post3b = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg_narrow_no_inst)],
                                  cwd=repo, env=env_post3b, capture_output=True, text=True, timeout=60)
    assert s_all_post3b.returncode == 0, s_all_post3b.stderr
    post3b_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert post3b_hosts == {"ostrich", "dodo", "emu", "kiwi"}
    after_post3b = list_containers()
    assert "raptor" not in after_post3b
    for h in ("ostrich", "dodo", "emu", "kiwi"):
        assert h not in after_post3b
    assert after_post3b.get("rhea") == {"cuteafd-spark-expert-rhea-29999"}
    assert not (ident_dir / "t570.json").exists()

    # --- Part B: Pre-3b PEERSWARM_LOCKS_HELD=sparks,gpu0,gpu1 (NO PEERSWARM_SPARK_HOSTS) ---
    env_pre3b = base_env({
        "PEERSWARM_RESOURCE_TICKET": "572",
        "PEERSWARM_LOCKS_HELD": "sparks,gpu0,gpu1",
    })
    cfg_pre3b_narrow = tmp_path / "pre3b-narrow-no-inst.config"
    cfg_pre3b_narrow.write_text(cfg.read_text() + "SPARK_HOSTS=ostrich\n")
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_a)],
                          cwd=repo, env=env_pre3b, capture_output=True, text=True, timeout=60).returncode == 0
    assert subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg_b)],
                          cwd=repo, env=env_pre3b, capture_output=True, text=True, timeout=60).returncode == 0
    ssh_log.write_text("")
    s_all_pre3b = subprocess.run(["bash", str(repo / "stop.sh"), "--config", str(cfg_pre3b_narrow)],
                                 cwd=repo, env=env_pre3b, capture_output=True, text=True, timeout=60)
    assert s_all_pre3b.returncode == 0, s_all_pre3b.stderr
    pre3b_hosts = {line.split("host=", 1)[1].split(" ", 1)[0] for line in ssh_log.read_text().splitlines() if line}
    assert pre3b_hosts == {"ostrich", "dodo", "emu", "kiwi"}
    after_pre3b = list_containers()
    assert "raptor" not in after_pre3b
    for h in ("ostrich", "dodo", "emu", "kiwi"):
        assert h not in after_pre3b
    assert after_pre3b.get("rhea") == {"cuteafd-spark-expert-rhea-29999"}
    assert not (ident_dir / "t572.json").exists()


@pytest.mark.parametrize("family_mode", ["generic", "v41"])
def test_p1b_startup_trap_removes_by_cidfile_container_id_not_name(tmp_path, family_mode):
    """Claude #42620 Item 4:
    Both generic and V4.1 start-up traps use `--cidfile` and remove containers by exact
    64-hex container ID rather than name:
    1. Normal startup failure removes coordinator + workers by exact container ID (never by name)
       and cleans up all temporary cidfiles/dirs.
    2. Name-reuse race: if concurrent containers reuse the exact coordinator/worker names with new
       container IDs before the trap fires, the trap leaves the concurrent replacements intact
       while still removing our own un-replaced worker by ID.
    3. Pre-creation name conflict on `docker run -d` leaves no cidfile and never removes the
       pre-existing container."""
    repo, cfg, base_env, list_containers, docker_log, _slog, _ident = _build_cluster_sandbox(tmp_path)
    if family_mode == "v41":
        run_cfg = _stage_v41_fixture(tmp_path)
        extra_family = {"FAKE_FAMILY": "deepseek_v41"}
    else:
        run_cfg = cfg
        extra_family = {"FAKE_FAMILY": "glm5_flash"}

    env_base = base_env({
        "PEERSWARM_RESOURCE_TICKET": "580",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        **extra_family,
    })

    # 1. Clean failure: verify --cidfile used on coordinator & workers, docker rm -f uses 64-hex ID
    #    (never container name), and temp cidfiles are removed!
    docker_log.write_text("")
    r_fail = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(run_cfg),
         "--set", "INSTANCE=cid-clean", "--set", "ADDR=0.0.0.0:19701", "--set", "EXPERT_PORT=24200"],
        cwd=repo, env={**env_base, "FAKE_FAIL_COORDINATOR_STARTUP": "1"},
        capture_output=True, text=True, timeout=60,
    )
    assert r_fail.returncode != 0
    assert list_containers() == {}
    log_lines = docker_log.read_text().splitlines()
    run_lines = [ln for ln in log_lines if "docker run -d " in ln]
    assert len(run_lines) == 3, run_lines
    cidfile_paths = []
    for ln in run_lines:
        assert "--cidfile " in ln, ln
        toks = ln.split()
        cidfile_paths.append(Path(toks[toks.index("--cidfile") + 1]))
    # Every temporary cidfile and its parent directory must be cleaned up!
    for cf in cidfile_paths:
        assert not cf.exists(), f"leaked cidfile {cf}"
        assert not cf.parent.exists(), f"leaked cidfile dir {cf.parent}"
    rm_lines = [ln for ln in log_lines if "docker rm -f " in ln]
    assert len(rm_lines) == 3, rm_lines
    for ln in rm_lines:
        target = ln.rsplit(" ", 1)[-1]
        assert re.fullmatch(r"[0-9a-f]{64}", target), f"trap must remove by 64-hex container ID, got: {ln}"
        assert "cuteafd-" not in ln, f"trap must not remove by container name: {ln}"

    # 2. Name-reuse race: concurrent containers replace coordinator (raptor) and ostrich worker
    #    with the EXACT SAME NAMES but new container IDs right before trap runs -> replacements
    #    SURVIVE untouched, while our un-replaced dodo worker IS removed by ID!
    coord_name = "cuteafd-coordinator-cid-race"
    ostrich_name = "cuteafd-spark-expert-ostrich-24400"
    new_coord_id = "1" * 64
    new_ostrich_id = "2" * 64
    swap_spec = f"raptor:{coord_name}:{new_coord_id};ostrich:{ostrich_name}:{new_ostrich_id}"
    r_race = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(run_cfg),
         "--set", "INSTANCE=cid-race", "--set", "ADDR=0.0.0.0:19702", "--set", "EXPERT_PORT=24400"],
        cwd=repo, env={
            **env_base,
            "FAKE_FAIL_COORDINATOR_STARTUP": "1",
            "FAKE_SWAP_ON_COORD_LOGS": swap_spec,
        },
        capture_output=True, text=True, timeout=60,
    )
    assert r_race.returncode != 0
    live_race = list_containers()
    assert live_race.get("raptor") == {coord_name}
    assert live_race.get("ostrich") == {ostrich_name}
    assert "dodo" not in live_race
    assert json.loads((tmp_path / "cluster-state" / "containers" / "raptor" / coord_name).read_text())["id"] == new_coord_id
    assert json.loads((tmp_path / "cluster-state" / "containers" / "ostrich" / ostrich_name).read_text())["id"] == new_ostrich_id

    # Clean up the synthetic replacement containers before part 3.
    (tmp_path / "cluster-state" / "containers" / "raptor" / coord_name).unlink()
    (tmp_path / "cluster-state" / "containers" / "ostrich" / ostrich_name).unlink()

    # 3. Pre-creation docker run conflict: another launcher wins the coordinator name right after
    #    pre-check and before `docker run -d --cidfile` -> docker exits 125 without writing cidfile ->
    #    trap removes our started ostrich/dodo workers by ID and leaves the concurrent winner untouched!
    winner_name = "cuteafd-coordinator-cid-conflict"
    r_conflict = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(run_cfg),
         "--set", "INSTANCE=cid-conflict", "--set", "ADDR=0.0.0.0:19703", "--set", "EXPERT_PORT=24600"],
        cwd=repo, env={**env_base, "FAKE_RACE_CONFLICT_CONTAINER": f"raptor:{winner_name}"},
        capture_output=True, text=True, timeout=60,
    )
    assert r_conflict.returncode != 0
    live_conflict = list_containers()
    assert live_conflict.get("raptor") == {winner_name}
    assert json.loads((tmp_path / "cluster-state" / "containers" / "raptor" / winner_name).read_text())["id"] == "f" * 64
    assert "ostrich" not in live_conflict and "dodo" not in live_conflict


@pytest.mark.parametrize("family_mode", ["generic", "v41"])
def test_p1b_term_during_inflight_worker_start_waits_and_removes_by_cid(tmp_path, family_mode):
    """Claude #42803 Case 1:
    Sending SIGTERM to run.sh while Spark `docker run -d --cidfile` calls are actively in flight
    must make local startup cleanup wait for those ssh children to finish/return their container
    IDs, remove every created worker by exact 64-hex container ID, and leave 0 containers running."""
    repo, cfg, base_env, list_containers, docker_log, _slog, _ident = _build_cluster_sandbox(tmp_path)
    if family_mode == "v41":
        run_cfg = _stage_v41_fixture(tmp_path)
        extra_family = {"FAKE_FAMILY": "deepseek_v41"}
    else:
        run_cfg = cfg
        extra_family = {"FAKE_FAMILY": "glm5_flash"}

    barrier = tmp_path / "inflight-barrier"
    env = base_env({
        "PEERSWARM_RESOURCE_TICKET": "581",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "FAKE_DOCKER_INFLIGHT_MARKER_DIR": str(barrier),
        **extra_family,
    })

    docker_log.write_text("")
    proc = subprocess.Popen(
        ["bash", str(repo / "run.sh"), "--config", str(run_cfg),
         "--set", "INSTANCE=term-race", "--set", "ADDR=0.0.0.0:19711", "--set", "EXPERT_PORT=24800"],
        cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        # Wait deterministically until BOTH Spark docker runs are actively in flight.
        deadline = time.monotonic() + 30.0
        while not ((barrier / "ostrich.entered").exists() and (barrier / "dodo.entered").exists()):
            assert proc.poll() is None, f"run.sh exited early: {proc.communicate()}"
            assert time.monotonic() < deadline, "timed out waiting for in-flight Spark docker runs"
            time.sleep(0.05)

        assert list_containers() == {}
        # Send SIGTERM strictly to run.sh's PID (NOT the process group!).
        os.kill(proc.pid, signal.SIGTERM)
        # Confirm local cleanup waits for the in-flight ssh children instead of exiting immediately.
        time.sleep(0.25)
        assert proc.poll() is None, "cleanup exited before in-flight Spark ssh children finished!"

        # Release both in-flight Spark docker runs so they finish creating their containers & cidfiles.
        (barrier / "release").write_text("go\n")
        _out, err = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            (barrier / "release").write_text("go\n")
            proc.kill()
            proc.wait(timeout=10)

    assert proc.returncode != 0
    assert list_containers() == {}, f"leaked containers after SIGTERM during worker start: {list_containers()} stderr={err}"
    log_lines = docker_log.read_text().splitlines()
    worker_runs = [ln for ln in log_lines if "docker run -d " in ln and (ln.startswith("ostrich:") or ln.startswith("dodo:"))]
    assert len(worker_runs) == 2, worker_runs
    for ln in worker_runs:
        toks = ln.split()
        cf = Path(toks[toks.index("--cidfile") + 1])
        assert not cf.exists() and not cf.parent.exists(), f"leaked remote cidfile dir: {cf}"
    rm_lines = [ln for ln in log_lines if "docker rm -f " in ln]
    rm_hosts = {ln.split(":", 1)[0] for ln in rm_lines}
    assert rm_hosts == {"ostrich", "dodo"}, rm_lines
    for ln in rm_lines:
        target = ln.rsplit(" ", 1)[-1]
        assert re.fullmatch(r"[0-9a-f]{64}", target), f"expected 64-hex cid rm, got: {ln}"
        assert "cuteafd-" not in ln, f"must not rm by container name: {ln}"


@pytest.mark.parametrize("family_mode", ["generic", "v41"])
@pytest.mark.parametrize("sigpipe_mode", ["dfl", "ign"])
def test_p1b_remote_worker_sigpipe_removes_container_by_cid(tmp_path, family_mode, sigpipe_mode):
    """Claude #42803 Case 2:
    When remote stdout closes before `printf CUTEAFD_CID=` executes (SSH drop with no TTY ->
    SIGPIPE in 'dfl' mode or EPIPE in 'ign' mode), the remote PIPE/write-error handler removes
    the newly created container by container ID and leaves 0 containers running."""
    repo, cfg, base_env, list_containers, docker_log, _slog, _ident = _build_cluster_sandbox(tmp_path)
    if family_mode == "v41":
        run_cfg = _stage_v41_fixture(tmp_path)
        extra_family = {"FAKE_FAMILY": "deepseek_v41"}
    else:
        run_cfg = cfg
        extra_family = {"FAKE_FAMILY": "glm5_flash"}

    env = base_env({
        "PEERSWARM_RESOURCE_TICKET": "582",
        "PEERSWARM_LOCKS_HELD": "gpu0,ostrich,dodo",
        "PEERSWARM_GPU_DEVICES": "0",
        "PEERSWARM_SPARK_HOSTS": "ostrich,dodo",
        "FAKE_SSH_DROP_PIPE_HOST": "ostrich",
        "FAKE_SSH_DROP_PIPE_MODE": sigpipe_mode,
        **extra_family,
    })

    docker_log.write_text("")
    res = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(run_cfg),
         "--set", "INSTANCE=pipe-drop", "--set", "ADDR=0.0.0.0:19712", "--set", "EXPERT_PORT=25000"],
        cwd=repo, env=env, capture_output=True, text=True, timeout=60,
    )
    assert res.returncode != 0
    assert list_containers() == {}, f"leaked container after remote SIGPIPE ({sigpipe_mode}): {list_containers()}"
    log_lines = docker_log.read_text().splitlines()
    ostrich_runs = [ln for ln in log_lines if ln.startswith("ostrich: docker run -d ")]
    ostrich_rms = [ln for ln in log_lines if ln.startswith("ostrich: docker rm -f ")]
    dodo_rms = [ln for ln in log_lines if ln.startswith("dodo: docker rm -f ")]
    assert len(ostrich_runs) == 1, log_lines
    assert len(ostrich_rms) == 1, log_lines
    assert len(dodo_rms) == 1, log_lines
    for ln in (*ostrich_rms, *dodo_rms):
        target = ln.rsplit(" ", 1)[-1]
        assert re.fullmatch(r"[0-9a-f]{64}", target), f"expected 64-hex cid rm, got: {ln}"
        assert "cuteafd-" not in ln, f"must not rm by container name: {ln}"
    # Verify remote temp cidfile dirs were cleaned up too.
    for ln in [l for l in log_lines if "docker run -d " in l]:
        toks = ln.split()
        cf = Path(toks[toks.index("--cidfile") + 1])
        assert not cf.exists() and not cf.parent.exists(), f"leaked cidfile dir: {cf}"


def test_wip_distribution_can_reparse_cleanup_functions():
    # WIP ships serialized definitions. Parsing release-common.sh alone misses
    # Bash inserting a stray semicolon after a backgrounded heredoc.
    definitions = subprocess.check_output(
        ["bash", "-c", "source scripts/lib/release-common.sh && declare -f"],
        cwd=ROOT,
    )
    subprocess.run(["bash", "-n"], input=definitions, check=True)
