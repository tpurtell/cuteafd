#!/usr/bin/env python3
"""Fleet runner for RemoteArena M2a-HW G0 diagnosis & decisive-cell harness (RFC #425 R2 §§6–7).

Coordinates Spark responder servers (`cuteafd bench-remote-arena --mode server`) over SSH and
the RTX initiator client (`cuteafd bench-remote-arena --mode client`) on the coordinator host,
capturing all 4 G0 suites into `results.json`, `REPORT.md`, and `SHA256SUMS`.

By default, every Spark responder binds strictly to loopback (`127.0.0.1:<port>`) and its TCP
control channel is tunneled over the authenticated, encrypted SSH connection (`ssh -L
127.0.0.1:<local_port>:127.0.0.1:<remote_port>`) in addition to the per-connection one-shot
HMAC-SHA256 challenge-response handshake. Passing explicit `--peer-ips` opts into direct
non-tunneled control links (still authenticated via challenge-response HMAC-SHA256).

Hardware leases are NEVER auto-acquired by this script; wrap real hardware runs inside:
    peerswarm resource exec --locks sparks,gpu0,rhea,moa --max-run 1800 -- \
        python3 scripts/bench/remote-arena-g0.py ...
Use `--dry-run` to inspect the exact lease, SSH, and coordinator commands without side effects.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import shlex
import signal
import subprocess
import sys
import time
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SPARK_HOSTS: tuple[str, ...] = ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa")
LAN_SEEDS: tuple[str, ...] = ("kakapo", "cassowary")
LEGACY_SPARK_HOSTS: tuple[str, ...] = ("ostrich", "dodo", "emu", "kiwi")
SPARK_FABRIC_IPS: dict[str, str] = {
    "ostrich": "10.55.0.1",
    "dodo": "10.55.0.2",
    "emu": "10.55.0.3",
    "kiwi": "10.55.0.4",
    "rhea": "10.55.0.5",
    "moa": "10.55.0.6",
    "kakapo": "10.55.0.7",
    "cassowary": "10.55.0.8",
}
HOST_LOCK_MAP: dict[str, str] = {
    "ostrich": "sparks",
    "dodo": "sparks",
    "emu": "sparks",
    "kiwi": "sparks",
    "rhea": "rhea",
    "moa": "moa",
    "kakapo": "kakapo",
    "cassowary": "cassowary",
}
CANONICAL_LOCK_ORDER: tuple[str, ...] = (
    "sparks",
    "gpu0",
    "gpu1",
    "rhea",
    "moa",
    "kakapo",
    "cassowary",
    "kakapo-gpu",
    "cassowary-gpu",
)

ENGRAM_FULL_ARENA_BYTES = 63 * (1 << 29)  # 31.5 GiB (exact 2 MiB multiple)
KV_COMPACT_ARENA_BYTES = 1 << 30  # 1 GiB (exact 2 MiB multiple)
TWO_MIB = 2 * 1024 * 1024
LAUNCH_PREFIX = "REMOTE_ARENA_G0_LAUNCH "
READY_PREFIX = "REMOTE_ARENA_G0_READY "
PRIOR_RUN_ARTIFACTS: tuple[str, ...] = (
    "results.json",
    "REPORT.md",
    "fleet-plan.json",
    "spark-exit-codes.json",
    "SHA256SUMS",
)


@dataclass(frozen=True)
class SparkTarget:
    rank: int
    host: str
    fabric_ip: str
    port: int
    container_name: str
    local_port: int | None = None
    control_tunneled: bool = True

    @property
    def bind_endpoint(self) -> str:
        """Responder TCP bind address on the Spark host (strictly loopback when SSH-tunneled)."""
        if self.control_tunneled:
            return f"127.0.0.1:{self.port}"
        return f"{self.fabric_ip}:{self.port}"

    @property
    def peer_endpoint(self) -> str:
        """Initiator TCP connect address on the coordinator host."""
        if self.control_tunneled:
            lp = self.local_port if self.local_port is not None else self.port
            return f"127.0.0.1:{lp}"
        return f"{self.fabric_ip}:{self.port}"

    @property
    def ssh_local_forward(self) -> str | None:
        """SSH `-L` bind:target spec forwarding local loopback to remote Spark loopback."""
        if not self.control_tunneled:
            return None
        lp = self.local_port if self.local_port is not None else self.port
        return f"127.0.0.1:{lp}:127.0.0.1:{self.port}"

    @property
    def endpoint(self) -> str:
        return self.peer_endpoint

    @property
    def pidfile(self) -> str:
        return f"/tmp/{self.container_name}.pid"


@dataclass(frozen=True)
class FleetPlan:
    mode: str
    session_id: str
    required_locks: list[str]
    lease_command: list[str]
    cuda_device: int
    suites: str
    arena_bytes: int
    targets: list[SparkTarget]
    spark_commands: dict[str, list[str]]
    spark_cleanup_commands: dict[str, list[str]]
    coordinator_command: list[str]
    output_dir: str
    control_transport: str = "ssh_tunnel"


def required_hardware_locks(hosts: Sequence[str], cuda_device: int) -> list[str]:
    """Computes required PeerSwarm locks in canonical lock acquisition order."""
    locks: set[str] = set()
    for host in hosts:
        if host in HOST_LOCK_MAP:
            locks.add(HOST_LOCK_MAP[host])
            if host in ("kakapo", "cassowary"):
                locks.add(f"{host}-gpu")
        else:
            raise ValueError(
                f"unknown Spark host `{host}`; expected one of {', '.join(SPARK_FABRIC_IPS)}"
            )
    if cuda_device == 0:
        locks.add("gpu0")
    elif cuda_device == 1:
        locks.add("gpu1")
    else:
        raise ValueError(f"cuda_device must be 0 (gpu0) or 1 (gpu1), got {cuda_device}")
    return [lock for lock in CANONICAL_LOCK_ORDER if lock in locks]


def _load_peerswarm_resource():
    path = REPO_ROOT / "scripts" / "hw" / "peerswarm_resource.py"
    spec = importlib.util.spec_from_file_location("_remote_arena_g0_peerswarm_resource", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load peerswarm_resource helper from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_enclosing_lease(
    required_locks: Sequence[str],
    env: dict[str, str] | None = None,
    *,
    spark_hosts: Sequence[str] = (),
) -> None:
    """Verifies `PEERSWARM_LOCKS_HELD` covers every required hardware lock, including verified
    all-slot exclusivity for any dual-use LAN seed (`kakapo`/`cassowary`)."""
    environ = os.environ if env is None else env
    raw = environ.get("PEERSWARM_LOCKS_HELD") or environ.get("CUTEAFD_HW_LOCKS_HELD") or ""
    held = {
        tok.strip().removesuffix(".lock")
        for tok in raw.split(",")
        if tok.strip()
    }
    required_list = list(required_locks)
    for host in spark_hosts:
        if host in LAN_SEEDS:
            if host not in required_list:
                required_list.append(host)
            if f"{host}-gpu" not in required_list:
                required_list.append(f"{host}-gpu")
    for lock in list(required_list):
        if lock in LAN_SEEDS and f"{lock}-gpu" not in required_list:
            required_list.append(f"{lock}-gpu")

    legacy_needed = [h for h in spark_hosts if h in LEGACY_SPARK_HOSTS] or list(LEGACY_SPARK_HOSTS)
    missing: list[str] = []
    for lock in required_list:
        if lock in held:
            continue
        if lock == "sparks" and set(legacy_needed) <= held:
            continue
        missing.append(lock)

    seed_locks = [lock for lock in required_list if lock in LAN_SEEDS]
    excl_flag = " --exclusive" if seed_locks else ""
    if missing:
        locks_csv = ",".join(required_list)
        raise RuntimeError(
            f"missing required PeerSwarm hardware locks {missing} in PEERSWARM_LOCKS_HELD "
            f"(held={sorted(held)}). Run inside: "
            f"peerswarm resource exec --locks {locks_csv}{excl_flag} --max-run 1800 -- ..."
        )

    if seed_locks:
        ps = _load_peerswarm_resource()
        excl_check_locks = [tok for s in seed_locks for tok in (s, f"{s}-gpu")]
        try:
            ps.require_exclusive_enclosing_locks(excl_check_locks, env=environ, spark_hosts=spark_hosts)
        except ValueError as exc:
            locks_csv = ",".join(required_list)
            raise RuntimeError(
                f"enclosing PeerSwarm lease for dual-use seed(s) {seed_locks} is not verified exclusive "
                f"({exc}). Run inside: "
                f"peerswarm resource exec --locks {locks_csv} --exclusive --max-run 1800 -- ..."
            ) from exc


def resolve_hosts_and_targets(
    hosts_csv: str,
    peer_ips_csv: str | None,
    base_port: int,
    session_id: str,
) -> list[SparkTarget]:
    hosts = [h.strip() for h in hosts_csv.split(",") if h.strip()]
    if not hosts:
        raise ValueError("at least one Spark host is required")
    if len(set(hosts)) != len(hosts):
        raise ValueError(f"duplicate Spark host in --hosts: {hosts}")

    explicit_ips = (
        [ip.strip() for ip in peer_ips_csv.split(",") if ip.strip()]
        if peer_ips_csv
        else None
    )
    if explicit_ips is not None and len(explicit_ips) != len(hosts):
        raise ValueError(
            f"--peer-ips count ({len(explicit_ips)}) must match --hosts count ({len(hosts)})"
        )

    control_tunneled = explicit_ips is None
    targets: list[SparkTarget] = []
    for rank, host in enumerate(hosts):
        ip = explicit_ips[rank] if explicit_ips is not None else SPARK_FABRIC_IPS.get(host)
        if not ip:
            raise ValueError(
                f"no default fabric IP for host `{host}`; pass --peer-ips explicitly"
            )
        port = base_port + rank
        if not (1 <= port <= 65535):
            raise ValueError(f"computed port {port} out of valid TCP range")
        safe_sess = re.sub(r"[^a-zA-Z0-9_.-]+", "-", session_id)
        targets.append(
            SparkTarget(
                rank=rank,
                host=host,
                fabric_ip=ip,
                port=port,
                container_name=f"cuteafd-g0-{safe_sess}-r{rank}",
                local_port=port if control_tunneled else None,
                control_tunneled=control_tunneled,
            )
        )
    return targets


def default_wip_paths(slot: str, cache_root: str) -> tuple[str, str, str, str]:
    """Resolves standard WIP slot binary & native DSO paths for coordinator and Sparks."""
    coord_art = f"{cache_root}/wip-roots/{slot}/coordinator/workspace/.cuteafd-wip"
    spark_art = f"{cache_root}/wip-roots/{slot}/expert/workspace/.cuteafd-wip"
    return (
        f"{coord_art}/cuteafd",
        f"{coord_art}/libcuteafd_native.so",
        f"{spark_art}/cuteafd",
        f"{spark_art}/libcuteafd_native.so",
    )


def build_session_cleanup_script(
    session_id: str,
    pidfile: str,
    recorded_pids: Sequence[int] = (),
    cmdline_marker: str | None = "bench-remote-arena",
) -> str:
    """Builds a POSIX sh script that signals ONLY processes verified to belong to this run's
    session-owned PID(s) and `CUTEAFD_G0_SESSION_ID` environment identity.

    Never searches by port/endpoint so a failed launch on an already-bound port cannot kill
    an unrelated pre-existing responder.
    """
    q_sess = shlex.quote(session_id)
    q_pidfile = shlex.quote(pidfile)
    seed_pids = " ".join(str(int(p)) for p in sorted(set(recorded_pids)) if int(p) > 0)
    q_seeds = shlex.quote(seed_pids)
    if cmdline_marker:
        cmd_check = (
            f'tr "\\0" "\\n" < "/proc/$t/cmdline" 2>/dev/null | '
            f'grep -Fq -- {shlex.quote(cmdline_marker)} || return 1; '
        )
    else:
        cmd_check = ""
    return (
        f'SESS={q_sess}; PIDFILE={q_pidfile}; PIDS="${{EXTRA_PIDS:-}} "{q_seeds}; '
        f'if [ -f "$PIDFILE" ]; then '
        f'FPID=$(cat "$PIDFILE" 2>/dev/null || true); '
        f'PIDS="$PIDS $FPID"; '
        f'fi; '
        f'matches_session() {{ '
        f't="$1"; '
        f'case "$t" in ""|*[!0-9]*) return 1 ;; esac; '
        f'[ -r "/proc/$t/environ" ] || return 1; '
        f'tr "\\0" "\\n" < "/proc/$t/environ" 2>/dev/null | '
        f'grep -Fqx -- "CUTEAFD_G0_SESSION_ID=$SESS" || return 1; '
        f'{cmd_check}'
        f'return 0; '
        f'}}; '
        f'TARGETS=""; '
        f'for p in $PIDS; do '
        f'case "$p" in ""|*[!0-9]*) continue ;; esac; '
        f'TARGETS="$TARGETS $p"; '
        f'for c in $(cat /proc/"$p"/task/*/children 2>/dev/null || true); do '
        f'TARGETS="$TARGETS $c"; '
        f'done; '
        f'done; '
        f'for t in $TARGETS; do '
        f'if matches_session "$t"; then '
        f'kill -TERM "$t" 2>/dev/null || true; '
        f'fi; '
        f'done; '
        f'rm -f "$PIDFILE" 2>/dev/null || true'
    )


def build_spark_ssh_command(
    target: SparkTarget,
    session_id: str,
    spark_bin: str,
    spark_native_lib: str,
    arena_bytes: int,
    qps: int,
    timeout_ms: int,
    watchdog_seconds: int,
    rdma_device: str | None = None,
    rdma_port: int | None = None,
    gid_index: int | None = None,
    spark_image: str | None = None,
) -> tuple[list[str], list[str]]:
    """Constructs the SSH launch command and session-scoped cleanup command for one Spark rank."""
    server_argv = [
        spark_bin if not spark_image else "/opt/cuteafd/bin/cuteafd",
        "bench-remote-arena",
        "--mode",
        "server",
        "--listen",
        target.bind_endpoint,
        "--rank",
        str(target.rank),
        "--arena-bytes",
        str(arena_bytes),
        "--qps",
        str(qps),
        "--native-lib",
        spark_native_lib if not spark_image else "/opt/cuteafd/lib/libcuteafd_native.so",
        "--timeout-ms",
        str(timeout_ms),
    ]
    if rdma_device:
        server_argv += ["--rdma-device", rdma_device]
    if rdma_port is not None:
        server_argv += ["--rdma-port", str(rdma_port)]
    if gid_index is not None:
        server_argv += ["--gid-index", str(gid_index)]

    ssh_common = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ForwardX11=no",
        "-o",
        "ConnectTimeout=8",
    ]
    if target.ssh_local_forward is not None:
        # Carry the responder control channel over the authenticated, encrypted SSH tunnel.
        # ClearAllForwardings=no is required so ssh_config cannot strip the explicit -L forward;
        # ExitOnForwardFailure=yes fails closed immediately if the local loopback port is busy.
        ssh_launch_base = [
            *ssh_common,
            "-o",
            "ClearAllForwardings=no",
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            target.ssh_local_forward,
            target.host,
        ]
    else:
        ssh_launch_base = [
            *ssh_common,
            "-o",
            "ClearAllForwardings=yes",
            target.host,
        ]
    ssh_cleanup_base = [
        *ssh_common,
        "-o",
        "ClearAllForwardings=yes",
        target.host,
    ]

    if spark_image:
        spark_kernels_lib = str(Path(spark_native_lib).with_name("libcuteafd_kernels.so"))
        docker_argv = [
            "timeout",
            "--signal=TERM",
            "--kill-after=5s",
            str(watchdog_seconds),
            "docker",
            "run",
            "--rm",
            "--name",
            target.container_name,
            "--gpus",
            "all",
            "--network",
            "host",
            "--ipc",
            "host",
            "--ulimit",
            "memlock=-1:-1",
            "--cap-add",
            "IPC_LOCK",
            "--device=/dev/infiniband",
            "-v",
            f"{spark_bin}:/opt/cuteafd/bin/cuteafd:ro",
            "-v",
            f"{spark_native_lib}:/opt/cuteafd/lib/libcuteafd_native.so:ro",
            "-v",
            f"{spark_kernels_lib}:/opt/cuteafd/lib/libcuteafd_kernels.so:ro",
            "-e",
            "CUTEAFD_NATIVE_LIB=/opt/cuteafd/lib/libcuteafd_native.so",
            "-e",
            "CUTEAFD_G0_AUTH_TOKEN",
            "-e",
            f"CUTEAFD_G0_SESSION_ID={session_id}",
            "-e",
            "RUST_LOG=info",
            spark_image,
            *server_argv,
        ]
        q_kernels = shlex.quote(spark_kernels_lib)
        remote_docker_script = (
            'if [ -z "${CUTEAFD_G0_AUTH_TOKEN:-}" ]; then '
            "IFS= read -r CUTEAFD_G0_AUTH_TOKEN || exit 1; fi; "
            "export CUTEAFD_G0_AUTH_TOKEN; "
            f'test -f {q_kernels} || {{ echo "missing companion kernel library: "{q_kernels} >&2; exit 1; }}; '
            f"exec {shlex.join(docker_argv)} </dev/null"
        )
        launch = [*ssh_launch_base, remote_docker_script]
        cleanup = [
            *ssh_cleanup_base,
            f"docker rm -f {shlex.quote(target.container_name)} >/dev/null 2>&1 || true",
        ]
        return launch, cleanup

    q_sess_json = shlex.quote(json.dumps(session_id))
    remote_script = (
        'if [ -z "${CUTEAFD_G0_AUTH_TOKEN:-}" ]; then '
        "IFS= read -r CUTEAFD_G0_AUTH_TOKEN || exit 1; fi; "
        "export CUTEAFD_G0_AUTH_TOKEN; "
        f"export CUTEAFD_G0_SESSION_ID={shlex.quote(session_id)}; "
        "ulimit -l unlimited || exit 1; "
        f"PIDFILE={shlex.quote(target.pidfile)}; "
        'CHILD_PID=""; '
        'trap \'if [ -n "$CHILD_PID" ]; then kill -TERM "$CHILD_PID" 2>/dev/null || true; fi; '
        'rm -f "$PIDFILE"\' INT TERM HUP; '
        'trap \'rm -f "$PIDFILE"\' EXIT; '
        f"timeout --signal=TERM --kill-after=5s {int(watchdog_seconds)} "
        f"{shlex.join(server_argv)} </dev/null & "
        "CHILD_PID=$!; "
        'printf "%s\\n" "$CHILD_PID" > "$PIDFILE"; '
        f'printf \'{LAUNCH_PREFIX}{{"rank":%d,"session_id":%s,"pid":%s}}\\n\' '
        f'{int(target.rank)} {q_sess_json} "$CHILD_PID"; '
        'wait "$CHILD_PID"'
    )
    launch = [*ssh_launch_base, remote_script]
    cleanup = [
        *ssh_cleanup_base,
        build_session_cleanup_script(session_id=session_id, pidfile=target.pidfile),
    ]
    return launch, cleanup


def build_coordinator_command(
    args: argparse.Namespace,
    coordinator_bin: str,
    coordinator_native_lib: str | None,
    targets: Sequence[SparkTarget],
) -> list[str]:
    cmd = [
        coordinator_bin,
        "bench-remote-arena",
        "--mode",
        "client",
        "--suites",
        args.suites,
        "--cuda-device",
        str(args.cuda_device),
        "--qps",
        str(args.qps),
        "--window",
        str(args.window),
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        "--engram-batches",
        args.engram_batches,
        "--kv-sizes",
        args.kv_sizes,
        "--kv-batch",
        str(args.kv_batch),
        "--rank-counts",
        args.rank_counts,
        "--write-limits",
        args.write_limits,
        "--output-dir",
        str(args.output_dir),
        "--timeout-ms",
        str(args.timeout_ms),
    ]
    if args.mock:
        cmd += [
            "--mock",
            "--mock-ranks",
            str(args.mock_ranks),
            "--mock-arena-bytes",
            str(args.mock_arena_bytes),
        ]
    else:
        cmd += ["--peers", ",".join(t.peer_endpoint for t in targets)]
        if coordinator_native_lib:
            cmd += ["--native-lib", coordinator_native_lib]
    if args.rdma_device:
        cmd += ["--rdma-device", args.rdma_device]
    if args.rdma_port is not None:
        cmd += ["--rdma-port", str(args.rdma_port)]
    if args.gid_index is not None:
        cmd += ["--gid-index", str(args.gid_index)]
    if args.sysfs_root:
        cmd += ["--sysfs-root", str(args.sysfs_root)]
    if args.skip_gpu_probe:
        cmd.append("--skip-gpu-probe")
    return cmd


def build_fleet_plan(args: argparse.Namespace, session_id: str) -> FleetPlan:
    if args.arena_bytes <= 0 or args.arena_bytes % TWO_MIB != 0:
        raise ValueError(
            f"--arena-bytes ({args.arena_bytes}) must be a positive multiple of 2 MiB ({TWO_MIB})"
        )

    cache_root = args.cache_root
    if args.wip_slot:
        c_bin, c_lib, s_bin, s_lib = default_wip_paths(args.wip_slot, cache_root)
    else:
        c_bin = args.coordinator_bin or "cuteafd"
        c_lib = args.coordinator_native_lib or os.environ.get("CUTEAFD_NATIVE_LIB", "")
        s_bin = args.spark_bin or c_bin
        s_lib = args.spark_native_lib or c_lib

    if args.coordinator_bin:
        c_bin = args.coordinator_bin
    if args.coordinator_native_lib:
        c_lib = args.coordinator_native_lib
    if args.spark_bin:
        s_bin = args.spark_bin
    if args.spark_native_lib:
        s_lib = args.spark_native_lib

    if args.mock:
        coord_cmd = build_coordinator_command(args, c_bin, None, ())
        return FleetPlan(
            mode="mock",
            session_id=session_id,
            required_locks=[],
            lease_command=[],
            cuda_device=args.cuda_device,
            suites=args.suites,
            arena_bytes=args.mock_arena_bytes,
            targets=[],
            spark_commands={},
            spark_cleanup_commands={},
            coordinator_command=coord_cmd,
            output_dir=str(args.output_dir),
            control_transport="mock",
        )

    if not c_lib or not s_lib:
        raise ValueError(
            "production RDMA mode requires --wip-slot or both --coordinator-native-lib and --spark-native-lib (or CUTEAFD_NATIVE_LIB)"
        )

    targets = resolve_hosts_and_targets(args.hosts, args.peer_ips, args.base_port, session_id)
    locks = required_hardware_locks([t.host for t in targets], args.cuda_device)

    spark_cmds: dict[str, list[str]] = {}
    spark_cleanups: dict[str, list[str]] = {}
    for target in targets:
        launch, cleanup = build_spark_ssh_command(
            target=target,
            session_id=session_id,
            spark_bin=s_bin,
            spark_native_lib=s_lib,
            arena_bytes=args.arena_bytes,
            qps=args.qps,
            timeout_ms=args.timeout_ms,
            watchdog_seconds=args.max_run_seconds,
            rdma_device=args.spark_rdma_device,
            rdma_port=args.spark_rdma_port,
            gid_index=args.spark_gid_index,
            spark_image=args.spark_image,
        )
        spark_cmds[target.host] = launch
        spark_cleanups[target.host] = cleanup

    coord_cmd = build_coordinator_command(args, c_bin, c_lib, targets)

    self_argv = [
        "python3",
        "scripts/bench/remote-arena-g0.py",
        "--hosts",
        args.hosts,
    ]
    if args.peer_ips:
        self_argv += ["--peer-ips", args.peer_ips]
    self_argv += [
        "--base-port",
        str(args.base_port),
        "--cuda-device",
        str(args.cuda_device),
        "--suites",
        args.suites,
        "--arena-bytes",
        str(args.arena_bytes),
        "--qps",
        str(args.qps),
        "--window",
        str(args.window),
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        "--engram-batches",
        args.engram_batches,
        "--kv-sizes",
        args.kv_sizes,
        "--kv-batch",
        str(args.kv_batch),
        "--rank-counts",
        args.rank_counts,
        "--write-limits",
        args.write_limits,
        "--timeout-ms",
        str(args.timeout_ms),
        "--max-run-seconds",
        str(args.max_run_seconds),
        "--startup-timeout-s",
        str(args.startup_timeout_s),
        "--output-dir",
        str(args.output_dir),
    ]
    if args.wip_slot:
        self_argv += ["--wip-slot", args.wip_slot, "--cache-root", args.cache_root]
        if args.coordinator_bin:
            self_argv += ["--coordinator-bin", args.coordinator_bin]
        if args.coordinator_native_lib:
            self_argv += ["--coordinator-native-lib", args.coordinator_native_lib]
        if args.spark_bin:
            self_argv += ["--spark-bin", args.spark_bin]
        if args.spark_native_lib:
            self_argv += ["--spark-native-lib", args.spark_native_lib]
    else:
        self_argv += [
            "--coordinator-bin",
            c_bin,
            "--coordinator-native-lib",
            c_lib,
            "--spark-bin",
            s_bin,
            "--spark-native-lib",
            s_lib,
        ]
    if args.spark_image:
        self_argv += ["--spark-image", args.spark_image]
    if args.rdma_device:
        self_argv += ["--rdma-device", args.rdma_device]
    if args.rdma_port is not None:
        self_argv += ["--rdma-port", str(args.rdma_port)]
    if args.gid_index is not None:
        self_argv += ["--gid-index", str(args.gid_index)]
    if args.spark_rdma_device:
        self_argv += ["--spark-rdma-device", args.spark_rdma_device]
    if args.spark_rdma_port is not None:
        self_argv += ["--spark-rdma-port", str(args.spark_rdma_port)]
    if args.spark_gid_index is not None:
        self_argv += ["--spark-gid-index", str(args.spark_gid_index)]
    if args.sysfs_root:
        self_argv += ["--sysfs-root", str(args.sysfs_root)]
    if args.skip_gpu_probe:
        self_argv.append("--skip-gpu-probe")

    needs_exclusive = any(t.host in LAN_SEEDS for t in targets)
    lease_cmd = [
        "peerswarm",
        "resource",
        "exec",
        "--locks",
        ",".join(locks),
        *(["--exclusive"] if needs_exclusive else []),
        "--max-run",
        str(args.max_run_seconds),
        "--",
        *self_argv,
    ]

    return FleetPlan(
        mode="rdma",
        session_id=session_id,
        required_locks=locks,
        lease_command=lease_cmd,
        cuda_device=args.cuda_device,
        suites=args.suites,
        arena_bytes=args.arena_bytes,
        targets=targets,
        spark_commands=spark_cmds,
        spark_cleanup_commands=spark_cleanups,
        coordinator_command=coord_cmd,
        output_dir=str(args.output_dir),
        control_transport="ssh_tunnel" if all(t.control_tunneled for t in targets) else "direct",
    )


def parse_launch_line(line: str) -> dict | None:
    stripped = line.strip()
    if not stripped.startswith(LAUNCH_PREFIX):
        return None
    return json.loads(stripped[len(LAUNCH_PREFIX) :])


def parse_ready_line(line: str) -> dict | None:
    stripped = line.strip()
    if not stripped.startswith(READY_PREFIX):
        return None
    return json.loads(stripped[len(READY_PREFIX) :])


def invalidate_prior_artifacts(output_dir: Path) -> None:
    """Removes prior run artifacts before writing a new fleet-plan.json so a failed startup
    can never leave stale reports or checksums paired with the new plan."""
    for name in PRIOR_RUN_ARTIFACTS:
        path = output_dir / name
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.exists():
            raise IsADirectoryError(f"expected file for artifact {path}, found directory")


def seal_sha256sums(output_dir: Path, filenames: Iterable[str]) -> Path:
    names = sorted(filenames)
    missing = [name for name in names if not (output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"cannot seal SHA256SUMS in {output_dir}: missing expected artifacts {missing}"
        )
    entries = []
    for name in names:
        path = output_dir / name
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{h}  {name}\n")
    sums_path = output_dir / "SHA256SUMS"
    tmp_path = output_dir / "SHA256SUMS.tmp"
    tmp_path.write_text("".join(entries), encoding="utf-8")
    tmp_path.replace(sums_path)
    return sums_path


class ManagedSparkFleet:
    """Supervises remote Spark responder processes with readiness waits and guaranteed teardown."""

    def __init__(self, plan: FleetPlan, log_dir: Path, auth_token: str | None = None) -> None:
        self.plan = plan
        self.log_dir = log_dir
        self.auth_token = auth_token
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self.remote_pids: dict[str, set[int]] = {t.host: set() for t in plan.targets}
        self.log_files: list = []

    def start_and_wait_ready(self, startup_timeout_s: float) -> dict[str, dict]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for target in self.plan.targets:
            cmd = self.plan.spark_commands[target.host]
            stderr_path = self.log_dir / f"rank-{target.rank}-{target.host}.stderr.log"
            err_fp = stderr_path.open("wb")
            self.log_files.append(err_fp)
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if self.auth_token else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err_fp,
                start_new_session=True,
            )
            if self.auth_token and proc.stdin is not None:
                try:
                    proc.stdin.write((self.auth_token + "\n").encode("utf-8"))
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
            self.procs[target.host] = proc

        ready: dict[str, dict] = {}
        buffers: dict[str, bytearray] = {t.host: bytearray() for t in self.plan.targets}
        deadline = time.monotonic() + startup_timeout_s

        with selectors.DefaultSelector() as sel:
            for target in self.plan.targets:
                stdout = self.procs[target.host].stdout
                assert stdout is not None
                sel.register(stdout, selectors.EVENT_READ, target.host)

            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    pending = sorted(set(buffers) - set(ready))
                    raise TimeoutError(
                        f"Spark responders did not emit {READY_PREFIX.strip()} within "
                        f"{startup_timeout_s:.1f}s: pending={pending}"
                    )
                for key, _ in sel.select(timeout=min(remaining, 0.25)):
                    host = key.data
                    chunk = os.read(key.fd, 4096)
                    if not chunk:
                        rc = self.procs[host].poll()
                        raise RuntimeError(
                            f"Spark responder on {host} exited early (rc={rc}) before readiness; "
                            f"inspect {self.log_dir}"
                        )
                    buf = buffers[host]
                    buf.extend(chunk)
                    while b"\n" in buf:
                        idx = buf.index(b"\n")
                        line = bytes(buf[:idx]).decode("utf-8", errors="replace")
                        del buf[: idx + 1]
                        launched = parse_launch_line(line)
                        if launched is not None:
                            pid_val = launched.get("pid")
                            if isinstance(pid_val, int) and pid_val > 0:
                                self.remote_pids.setdefault(host, set()).add(pid_val)
                            continue
                        parsed = parse_ready_line(line)
                        if parsed is not None:
                            pid_val = parsed.get("pid")
                            if isinstance(pid_val, int) and pid_val > 0:
                                self.remote_pids.setdefault(host, set()).add(pid_val)
                            ready[host] = parsed
                            sel.unregister(key.fileobj)
                            break

        return ready

    def teardown(self, graceful_timeout_s: float = 5.0, run_remote_cleanup: bool = True) -> dict[str, int]:
        """Reaps every spawned SSH/Spark process cleanly, escalating SIGTERM -> SIGKILL."""
        exit_codes: dict[str, int] = {}
        deadline = time.monotonic() + graceful_timeout_s

        # 1. Wait briefly for servers that received Shutdown RPC to exit cleanly.
        for host, proc in self.procs.items():
            if proc.poll() is None:
                left = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=left)
                except subprocess.TimeoutExpired:
                    pass

        # 2. Terminate any still-alive local SSH/worker process groups.
        still_running = [h for h, p in self.procs.items() if p.poll() is None]
        for host in still_running:
            proc = self.procs[host]
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        # 3. Best-effort session-scoped remote cleanup for any rank that did not exit cleanly (0).
        if run_remote_cleanup:
            for host, proc in self.procs.items():
                if proc.poll() != 0 and host in self.plan.spark_cleanup_commands:
                    cleanup_cmd = list(self.plan.spark_cleanup_commands[host])
                    recorded = sorted(self.remote_pids.get(host, ()))
                    if recorded and cleanup_cmd and "EXTRA_PIDS" in cleanup_cmd[-1]:
                        extra = shlex.quote(" ".join(str(p) for p in recorded))
                        cleanup_cmd[-1] = f"EXTRA_PIDS={extra}; {cleanup_cmd[-1]}"
                    try:
                        subprocess.run(
                            cleanup_cmd,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=10,
                            check=False,
                        )
                    except (OSError, subprocess.SubprocessError):
                        pass

        # 4. Final SIGKILL sweep for stubborn local process groups so nothing leaks.
        kill_deadline = time.monotonic() + 2.0
        for host, proc in self.procs.items():
            if proc.poll() is None:
                left = max(0.0, kill_deadline - time.monotonic())
                try:
                    proc.wait(timeout=left)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=2.0)
            exit_codes[host] = proc.returncode if proc.returncode is not None else -1
            if proc.stdout is not None:
                proc.stdout.close()

        for fp in self.log_files:
            try:
                fp.close()
            except OSError:
                pass
        self.log_files.clear()
        return exit_codes


def run_plan(
    plan: FleetPlan,
    startup_timeout_s: float = 30.0,
    auth_token: str | None = None,
) -> int:
    output_dir = Path(plan.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    invalidate_prior_artifacts(output_dir)
    plan_tmp = output_dir / "fleet-plan.json.tmp"
    plan_tmp.write_text(
        json.dumps(asdict(plan), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    plan_tmp.replace(output_dir / "fleet-plan.json")

    if plan.mode == "mock":
        proc = subprocess.run(plan.coordinator_command, check=False)
        if proc.returncode == 0:
            seal_sha256sums(output_dir, ("results.json", "REPORT.md", "fleet-plan.json"))
        return proc.returncode

    run_auth_token = auth_token if auth_token is not None else secrets.token_hex(32)
    fleet = ManagedSparkFleet(plan, output_dir / "logs", auth_token=run_auth_token)
    client_proc: subprocess.Popen[bytes] | None = None
    client_rc = 1
    try:
        fleet.start_and_wait_ready(startup_timeout_s=startup_timeout_s)
        client_env = {**os.environ, "CUTEAFD_G0_AUTH_TOKEN": run_auth_token}
        client_proc = subprocess.Popen(
            plan.coordinator_command,
            env=client_env,
            start_new_session=True,
        )
        client_rc = client_proc.wait()
    finally:
        if client_proc is not None and client_proc.poll() is None:
            try:
                os.killpg(client_proc.pid, signal.SIGTERM)
                client_proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(client_proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                client_proc.wait(timeout=2)
        exit_codes = fleet.teardown()
        exits_tmp = output_dir / "spark-exit-codes.json.tmp"
        exits_tmp.write_text(
            json.dumps(exit_codes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        exits_tmp.replace(output_dir / "spark-exit-codes.json")

    if client_rc == 0:
        seal_sha256sums(
            output_dir,
            ("results.json", "REPORT.md", "fleet-plan.json", "spark-exit-codes.json"),
        )
    return client_rc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run or plan the RemoteArena M2a-HW 4-suite G0 diagnosis & decisive-cell harness."
    )
    parser.add_argument(
        "--hosts",
        default=",".join(DEFAULT_SPARK_HOSTS),
        help="Comma-separated Spark hosts (default: ostrich,dodo,emu,kiwi,rhea,moa)",
    )
    parser.add_argument(
        "--peer-ips",
        default=None,
        help=(
            "Optional comma-separated direct bind/peer IPs matching --hosts for explicit "
            "non-tunneled control links (default: bind responders strictly to 127.0.0.1 and "
            "tunnel every control port over ssh -L)"
        ),
    )
    parser.add_argument("--base-port", type=int, default=18760)
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=0,
        choices=(0, 1),
        help="RTX CUDA device ordinal (0=gpu0, 1=gpu1; default: 0 for Suite 4 gpu0 RO A/B)",
    )
    parser.add_argument(
        "--suites",
        default="all",
        help="Suites to run: all or comma-separated decisive,write-congestion,write-inflight-ab,gpu-ro-ab",
    )
    parser.add_argument(
        "--arena-bytes",
        type=int,
        default=ENGRAM_FULL_ARENA_BYTES,
        help="2 MiB THP arena size per Spark in bytes (default: 31.5 GiB = 33822867456)",
    )
    parser.add_argument("--qps", type=int, default=4)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--engram-batches", default="4,256,11008")
    parser.add_argument("--kv-sizes", default="41984,91136")
    parser.add_argument("--kv-batch", type=int, default=1024)
    parser.add_argument("--rank-counts", default="1,2,6")
    parser.add_argument("--write-limits", default="1048576,2097152,unbounded")
    parser.add_argument("--timeout-ms", type=int, default=60_000)
    parser.add_argument("--max-run-seconds", type=int, default=1800)
    parser.add_argument("--startup-timeout-s", type=float, default=45.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wip-slot", default=None, help="WIP slot name built by ./wip.sh --role both")
    parser.add_argument(
        "--cache-root",
        default=str(Path.home() / "Developer/cuteafd/peerswarm.state/caches"),
        help="Shared cache root for --wip-slot artifact resolution",
    )
    parser.add_argument("--coordinator-bin", default=None)
    parser.add_argument("--coordinator-native-lib", default=None)
    parser.add_argument("--spark-bin", default=None)
    parser.add_argument("--spark-native-lib", default=None)
    parser.add_argument(
        "--spark-image",
        default=None,
        help="Optional Spark Docker image (e.g. cuteafd-spark-expert-dev) to run servers containerized",
    )
    parser.add_argument("--rdma-device", default=None)
    parser.add_argument("--rdma-port", type=int, default=None)
    parser.add_argument("--gid-index", type=int, default=None)
    parser.add_argument("--spark-rdma-device", default=None)
    parser.add_argument("--spark-rdma-port", type=int, default=None)
    parser.add_argument("--spark-gid-index", type=int, default=None)
    parser.add_argument("--sysfs-root", default=None)
    parser.add_argument("--skip-gpu-probe", action="store_true")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run CPU loopback/mock mode locally without SSH, RDMA, or GPU locks",
    )
    parser.add_argument("--mock-ranks", type=int, default=6)
    parser.add_argument("--mock-arena-bytes", type=int, default=128 * 1024 * 1024)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact fleet & PeerSwarm lease plan as JSON and exit 0 without running commands",
    )
    parser.add_argument(
        "--allow-unleased",
        action="store_true",
        help="Bypass PEERSWARM_LOCKS_HELD check (never use on shared fleet hardware)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    session_id = f"g0-{os.getpid()}-{int(time.time())}-{secrets.token_hex(4)}"
    plan = build_fleet_plan(args, session_id=session_id)

    if args.dry_run:
        print(json.dumps(asdict(plan), indent=2, sort_keys=True))
        return 0

    if plan.mode == "rdma" and not args.allow_unleased:
        check_enclosing_lease(plan.required_locks, spark_hosts=[t.host for t in plan.targets])

    def _on_signal(signum: int, _frame) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, _on_signal)
    return run_plan(plan, startup_timeout_s=args.startup_timeout_s)


if __name__ == "__main__":
    raise SystemExit(main())
