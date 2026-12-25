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
import sqlite3
import subprocess
import sys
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
import json, os, pathlib, re, sys

state_root = pathlib.Path(os.environ["FAKE_CLUSTER_STATE"])
host = os.environ.get("FAKE_DOCKER_HOST", "raptor")
host_dir = state_root / "containers" / host
host_dir.mkdir(parents=True, exist_ok=True)
log_path = pathlib.Path(os.environ["FAKE_DOCKER_LOG"])
args = sys.argv[1:]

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
    only_running = "-a" not in args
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
    elif "-q" in args:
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
        elif "State.Running" in fmt:
            print("true" if rec.get("running", True) else "false")
        elif "State.Status" in fmt:
            print("running" if rec.get("running", True) else "exited")
        elif "graceful-stop" in fmt:
            print(rec.get("labels", {}).get("cuteafd.graceful-stop", "0"))
        elif "Config.Cmd" in fmt:
            print(json.dumps(rec.get("cmd", [])))
        else:
            print(json.dumps(rec))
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
    p = host_dir / name
    if p.is_file():
        rec = json.loads(p.read_text())
        print(rec.get("logs", "native worker bootstrap ready\n"))
    else:
        print("native worker bootstrap ready")
    sys.exit(0)

if args[0] == "stop":
    name = args[-1]
    p = host_dir / name
    if p.is_file():
        rec = json.loads(p.read_text())
        rec["running"] = False
        p.write_text(json.dumps(rec))
    sys.exit(0)

if args[0] == "rm":
    targets = [a for a in args[1:] if not a.startswith("-")]
    for t in targets:
        (host_dir / t).unlink(missing_ok=True)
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
    name = args[args.index("--name") + 1] if "--name" in args else "unnamed"
    labels = {}
    i = 1
    while i < len(args):
        if args[i] == "--label" and i + 1 < len(args) and "=" in args[i + 1]:
            k, v = args[i + 1].split("=", 1)
            labels[k] = v
            i += 2
        else:
            i += 1
    fail_coord = os.environ.get("FAKE_FAIL_COORDINATOR_STARTUP") == "1" and name.startswith("cuteafd-coordinator")
    rec = {
        "name": name,
        "id": f"cid-{host}-{name}",
        "running": not fail_coord,
        "labels": labels,
        "cmd": args,
        "logs": "native worker bootstrap ready\n",
    }
    (host_dir / name).write_text(json.dumps(rec))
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
    (bin_dir / "docker").write_text(inlined)
    (bin_dir / "docker").chmod(0o755)
    (bin_dir / "ssh").write_text(FAKE_CLUSTER_SSH)
    (bin_dir / "ssh").chmod(0o755)
    (bin_dir / "nvidia-smi").write_text(FAKE_NVIDIA_SMI)
    (bin_dir / "nvidia-smi").chmod(0o755)
    (bin_dir / "nvidia-ctk").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "nvidia-ctk").chmod(0o755)
    (bin_dir / "ss").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "ss").chmod(0o755)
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
    failed startup, --restart, --restart --all, stop.sh, and stop.sh --all NEVER touch sibling."""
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

    # Path 3: Failed startup on Job A (coordinator exits before readiness -> EXIT cleanup runs).
    ssh_log.write_text("")
    r_fail = subprocess.run(
        ["bash", str(repo / "run.sh"), "--config", str(cfg), "--restart"],
        cwd=repo,
        env={**env_a, "FAKE_FAIL_COORDINATOR_STARTUP": "1"},
        capture_output=True, text=True, timeout=60,
    )
    assert r_fail.returncode != 0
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


@pytest.mark.parametrize("explicit_empty_spark_env", [False, True])
def test_gpu_only_beside_spark_job_zero_remote_spark_actions(tmp_path, explicit_empty_spark_env):
    """codex #1: GPU-only (gpu0) beside (gpu1 + emu,kiwi) on default ports performs ZERO
    remote Spark SSH actions across launch, failed startup, --restart, --restart --all,
    stop.sh, and stop.sh --all — even when config lists SPARK_0..5_HOST."""
    repo, cfg, base_env, list_containers, _dlog, ssh_log, ident_dir = _build_cluster_sandbox(tmp_path)
    extra_a = {
        "PEERSWARM_RESOURCE_TICKET": "201",
        "PEERSWARM_LOCKS_HELD": "gpu0",
        "PEERSWARM_GPU_DEVICES": "0",
    }
    if explicit_empty_spark_env:
        extra_a["PEERSWARM_SPARK_HOSTS"] = ""
    env_a = base_env(extra_a)
    env_b = base_env({
        "PEERSWARM_RESOURCE_TICKET": "202",
        "PEERSWARM_LOCKS_HELD": "emu,kiwi,gpu1",
        "PEERSWARM_SPARK_HOSTS": "emu,kiwi",
        "PEERSWARM_GPU_DEVICES": "1",
    })

    # Start sibling Spark job B.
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

    # 1. GPU-only launch: ZERO SSH!
    ssh_log.write_text("")
    ra = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg)],
                        cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
    assert ra.returncode == 0, ra.stderr
    assert ssh_log.read_text().strip() == ""
    assert "cuteafd-coordinator-ps-t201" in list_containers().get("raptor", set())
    assert_b_intact()

    # 2. --restart and --restart --all: ZERO SSH!
    for flags in (["--restart"], ["--restart", "--all"]):
        ssh_log.write_text("")
        res = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(cfg), *flags],
                             cwd=repo, env=env_a, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, res.stderr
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
        assert sres.returncode == 0, sres.stderr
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
        assert env_concrete["PEERSWARM_LOCKS_HELD"] == "ostrich,dodo,gpu0"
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
    assert bms.compute_required_locks(topo, spec, "ostrich,dodo,gpu0") == ["ostrich", "dodo", "gpu0"]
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
    distribute = wip_src[wip_src.index("wip_distribute_locks() {"):wip_src.index("# Read the sealed worker's PROGRAMS.json")]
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
