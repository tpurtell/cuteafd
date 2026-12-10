#!/usr/bin/env python3
"""Fleet runner for RFC #574 Step 0B (`ergo-reply-replay`): 6-Spark -> 1-RTX RoCE wire-ingest benchmark.

Coordinates 6 zero-GPU-compute Spark responders (`ergo-reply-replay server`) over SSH
(`ostrich,dodo,emu,kiwi,rhea,moa` on `10.55.0.1..6`) and the coordinator client
(`ergo-reply-replay client`) on `raptor`, streaming Ergo's exact 8K prefill `i8`
partial-reply traffic (63 routed layers x 3 waves [2752, 2752, 2688] = 189 waves:
212.450 GB reply RX + 26.581 GB request TX = 239.031 GB total engine wire) and
evaluating the RFC #574 §4.1B `> 26.0 GB/s` stop/re-plan gate.

Hardware leases are NEVER auto-acquired by this script; wrap live runs inside:
    peerswarm resource exec --locks sparks,gpu0,rhea,moa --max-run 600 -- \\
        python3 scripts/bench/ergo-reply-replay.py \\
            --coordinator-bin <x86_64-ergo-reply-replay> \\
            --coordinator-native-lib <x86_64-libcuteafd_native.so> \\
            --spark-bin <arm64-ergo-reply-replay> \\
            --spark-native-lib <arm64-libcuteafd_native.so> \\
            --output-dir <managed-output-dir>

Use `--dry-run` to inspect the exact lease, SSH, and coordinator commands without side effects,
or `--mock-loopback` to run a CPU-only 6-rank loopback self-test with zero hardware locks.

Arms (#574 dual-GPU probe): each `--intakes` entry is `INTAKE[@DEVICES]`, where DEVICES is
one CUDA ordinal or `+`-joined ordinals (`gpu@0`, `gpu@1`, `gpu@0+1`). A bare intake uses
`--device`. `gpu@0+1` passes `--devices 0,1` to the client: Spark ranks 0-2 land in GPU0's
dma-buf ring and 3-5 in GPU1's. Only `gpu` arms may split; required locks cover every GPU used.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import time
from typing import Sequence

DEFAULT_SPARK_HOSTS: tuple[str, ...] = ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa")
SPARK_FABRIC_IPS: dict[str, str] = {
    "ostrich": "10.55.0.1",
    "dodo": "10.55.0.2",
    "emu": "10.55.0.3",
    "kiwi": "10.55.0.4",
    "rhea": "10.55.0.5",
    "moa": "10.55.0.6",
}
HOST_LOCK_MAP: dict[str, str] = {
    "ostrich": "sparks",
    "dodo": "sparks",
    "emu": "sparks",
    "kiwi": "sparks",
    "rhea": "rhea",
    "moa": "moa",
}
CANONICAL_LOCK_ORDER: tuple[str, ...] = (
    "sparks",
    "gpu0",
    "gpu1",
    "rhea",
    "moa",
    "kakapo",
    "cassowary",
)
VALID_INTAKES: tuple[str, ...] = ("host", "gpu", "pinned-h2d")
VALID_DEVICES: tuple[int, ...] = (0, 1)
GPU_LOCKS: dict[int, str] = {0: "gpu0", 1: "gpu1"}
# Dual-GPU reading bands (#574, ask #211), stated before the run: a split arm at or above
# SCALES_FRACTION of the pinned-h2d line-rate control means the ~28.9 GB/s single-GPU cap
# is per target root complex; at or below SHARED_FRACTION of the best single-GPU arm means
# the cap is the NIC's own cross-RC egress, shared by both GPUs.
DUAL_GPU_SCALES_FRACTION = 0.90
DUAL_GPU_SHARED_FRACTION = 1.10
VALID_FORMATS: tuple[str, ...] = ("i8", "fp8", "nvfp4", "bf16")
VERDICT_PASS = "PASS_PROCEED_PHASE1A"
VERDICT_STOP = "STOP_REPLAN_WIRE_CODECS"


@dataclass(frozen=True)
class SparkTarget:
    rank: int
    host: str
    fabric_ip: str
    port: int
    container_name: str
    pidfile: str

    @property
    def endpoint(self) -> str:
        return f"{self.fabric_ip}:{self.port}"


@dataclass(frozen=True)
class Arm:
    """One coordinator run: an intake mode landing on one or more CUDA devices."""

    label: str
    intake: str
    devices: tuple[int, ...]

    @property
    def slug(self) -> str:
        return arm_slug(self.label)


def arm_slug(label: str) -> str:
    """File-name form of an arm label (`gpu@0+1` -> `gpu-dev0+1`)."""
    return label.replace("@", "-dev")


@dataclass(frozen=True)
class FleetPlan:
    mode: str
    session_id: str
    required_locks: list[str]
    lease_command: list[str]
    cuda_device: int
    intakes: list[str]
    arm_devices: dict[str, list[int]]
    wire_format: str
    layers: int
    tokens: int
    unit_rows: int
    uniform_unit_rows: bool
    waves_in_flight: int
    ring_depth: int
    warmup_waves: int
    repeats: int
    threshold_gb_s: float
    timeout_secs: int
    max_run_seconds: int
    no_egress: bool
    allow_stop_exit_0: bool
    targets: list[SparkTarget]
    spark_commands: dict[str, list[str]]
    spark_cleanup_commands: dict[str, list[str]]
    coordinator_commands: dict[str, list[str]]
    output_dir: str


def required_hardware_locks(hosts: Sequence[str], cuda_devices: Sequence[int]) -> list[str]:
    """Returns required PeerSwarm hardware locks in canonical lock acquisition order."""
    locks: set[str] = set()
    for host in hosts:
        if host not in HOST_LOCK_MAP:
            raise ValueError(
                f"unknown Spark host `{host}`; expected one of {', '.join(DEFAULT_SPARK_HOSTS)}"
            )
        locks.add(HOST_LOCK_MAP[host])
    if not cuda_devices:
        raise ValueError("at least one coordinator CUDA device is required")
    for device in cuda_devices:
        if device not in GPU_LOCKS:
            raise ValueError(f"--device must be 0 (gpu0) or 1 (gpu1), got {device}")
        locks.add(GPU_LOCKS[device])
    return [lock for lock in CANONICAL_LOCK_ORDER if lock in locks]


def check_enclosing_lease(required_locks: Sequence[str], env: dict[str, str] | None = None) -> None:
    """Verifies PEERSWARM_LOCKS_HELD (or CUTEAFD_HW_LOCKS_HELD) covers every required lock."""
    environ = os.environ if env is None else env
    raw = environ.get("PEERSWARM_LOCKS_HELD") or environ.get("CUTEAFD_HW_LOCKS_HELD") or ""
    held = {tok.strip() for tok in raw.split(",") if tok.strip()}
    missing = [lock for lock in required_locks if lock not in held]
    if missing:
        locks_csv = ",".join(required_locks)
        raise RuntimeError(
            f"missing required PeerSwarm hardware locks {missing} in PEERSWARM_LOCKS_HELD "
            f"(held={sorted(held)}). Wrap live execution inside:\n"
            f"  peerswarm resource exec --locks {locks_csv} --max-run 600 -- ..."
        )


def parse_intakes(raw: str) -> list[str]:
    """Returns the intake mode of every arm in `--intakes` (deduplicated, in order)."""
    deduped: list[str] = []
    for arm in parse_arms(raw, default_device=0, world=None):
        if arm.intake not in deduped:
            deduped.append(arm.intake)
    return deduped


def parse_arms(raw: str, default_device: int, world: int | None) -> list[Arm]:
    """Parses `--intakes` arms `INTAKE[@D[+D...]]` (labels unique, order kept).

    A bare intake lands on `default_device`. Multi-device arms are `gpu` only and need
    `world` (Spark ranks) to split evenly across their devices.
    """
    items = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not items:
        raise ValueError("--intakes must select at least one intake mode (host, gpu, pinned-h2d)")
    if default_device not in VALID_DEVICES:
        raise ValueError(f"--device must be 0 (gpu0) or 1 (gpu1), got {default_device}")
    arms: list[Arm] = []
    for item in items:
        intake, sep, dev_part = item.partition("@")
        if intake not in VALID_INTAKES:
            raise ValueError(f"invalid intake `{intake}` in `{item}`; expected subset of {', '.join(VALID_INTAKES)}")
        if sep:
            tokens = dev_part.split("+")
            if not dev_part or any(not tok.isdigit() for tok in tokens):
                raise ValueError(f"invalid device list in arm `{item}`; expected e.g. gpu@0 or gpu@0+1")
            devices = tuple(int(tok) for tok in tokens)
        else:
            devices = (default_device,)
        for device in devices:
            if device not in VALID_DEVICES:
                raise ValueError(f"arm `{item}` names CUDA device {device}; expected 0 (gpu0) or 1 (gpu1)")
        if len(set(devices)) != len(devices):
            raise ValueError(f"arm `{item}` repeats a CUDA device")
        if len(devices) > 1:
            if intake != "gpu":
                raise ValueError(f"arm `{item}`: only gpu (dma-buf) intake can split landing across GPUs")
            if world is not None and world % len(devices) != 0:
                raise ValueError(
                    f"arm `{item}`: {world} Spark ranks do not split evenly across {len(devices)} GPUs"
                )
        label = item if sep else intake
        if any(arm.label == label for arm in arms):
            continue
        arms.append(Arm(label=label, intake=intake, devices=devices))
    return arms


def resolve_targets(
    hosts_csv: str,
    peer_ips_csv: str | None,
    base_port: int,
    session_id: str,
) -> list[SparkTarget]:
    hosts = [h.strip() for h in hosts_csv.split(",") if h.strip()]
    if not hosts:
        raise ValueError("at least one Spark host is required")
    for host in hosts:
        if host.startswith("-") or host not in HOST_LOCK_MAP:
            raise ValueError(
                f"unsupported Spark host `{host}`; expected one of {', '.join(DEFAULT_SPARK_HOSTS)}"
            )
    if len(set(hosts)) != len(hosts):
        raise ValueError(f"duplicate Spark host in --hosts: {hosts}")
    explicit_ips = (
        [ip.strip() for ip in peer_ips_csv.split(",") if ip.strip()] if peer_ips_csv else None
    )
    if explicit_ips is not None:
        if len(explicit_ips) != len(hosts):
            raise ValueError(
                f"--peer-ips count ({len(explicit_ips)}) must match --hosts count ({len(hosts)})"
            )
        for ip in explicit_ips:
            if ip.startswith("-"):
                raise ValueError(f"invalid peer IP `{ip}`")
    safe_sess = re.sub(r"[^a-zA-Z0-9_.-]+", "-", session_id)
    targets: list[SparkTarget] = []
    for rank, host in enumerate(hosts):
        ip = explicit_ips[rank] if explicit_ips is not None else SPARK_FABRIC_IPS.get(host)
        if not ip:
            raise ValueError(f"no default fabric IP for `{host}`; pass --peer-ips")
        port = base_port + rank
        if not (1 <= port <= 65535):
            raise ValueError(f"computed port {port} out of valid TCP range")
        cname = f"cuteafd-ergo-replay-{safe_sess}-r{rank}"
        targets.append(
            SparkTarget(
                rank=rank,
                host=host,
                fabric_ip=ip,
                port=port,
                container_name=cname,
                pidfile=f"/tmp/{cname}.pid",
            )
        )
    return targets


def build_session_cleanup_script(session_id: str, pidfile: str) -> str:
    """Signals ONLY processes belonging to this run's session PID + env marker."""
    q_sess = shlex.quote(session_id)
    q_pidfile = shlex.quote(pidfile)
    return (
        f"SESS={q_sess}; PIDFILE={q_pidfile}; "
        'if [ -f "$PIDFILE" ]; then '
        '  PID=$(cat "$PIDFILE" 2>/dev/null || true); '
        '  case "$PID" in ""|*[!0-9]*) PID="" ;; esac; '
        '  if [ -n "$PID" ] && [ -r "/proc/$PID/environ" ] && '
        '     tr "\\0" "\\n" < "/proc/$PID/environ" 2>/dev/null | '
        '     grep -Fqx -- "CUTEAFD_ERGO_REPLAY_SESSION=$SESS"; then '
        '    kill -TERM "$PID" 2>/dev/null || true; '
        "  fi; "
        '  rm -f "$PIDFILE"; '
        "fi"
    )


def build_spark_ssh_command(
    target: SparkTarget,
    world: int,
    session_id: str,
    spark_bin: str,
    spark_native_lib: str,
    wire_format: str,
    max_rows: int,
    watchdog_seconds: int,
    spark_image: str | None = None,
) -> tuple[list[str], list[str]]:
    server_argv = [
        spark_bin if not spark_image else "/opt/cuteafd/bin/ergo-reply-replay",
        "server",
        "--rank",
        str(target.rank),
        "--world",
        str(world),
        "--bind",
        target.endpoint,
        "--transport",
        "roce",
        "--format",
        wire_format,
        "--max-rows",
        str(max_rows),
        "--server-mode",
        "zero-copy",
        "--native-lib",
        spark_native_lib if not spark_image else "/opt/cuteafd/lib/libcuteafd_native.so",
    ]
    ssh_base = [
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
        "ClearAllForwardings=yes",
        "-o",
        "ConnectTimeout=8",
        target.host,
    ]
    if spark_image:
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
            f"{spark_bin}:/opt/cuteafd/bin/ergo-reply-replay:ro",
            "-v",
            f"{spark_native_lib}:/opt/cuteafd/lib/libcuteafd_native.so:ro",
            "-e",
            "CUTEAFD_NATIVE_LIB=/opt/cuteafd/lib/libcuteafd_native.so",
            "-e",
            f"CUTEAFD_ERGO_REPLAY_SESSION={session_id}",
            spark_image,
            *server_argv,
        ]
        launch = [*ssh_base, f"exec {shlex.join(docker_argv)} </dev/null"]
        cleanup = [
            *ssh_base,
            f"docker rm -f {shlex.quote(target.container_name)} >/dev/null 2>&1 || true",
        ]
        return launch, cleanup

    remote_script = (
        f"export CUTEAFD_ERGO_REPLAY_SESSION={shlex.quote(session_id)}; "
        f"export CUTEAFD_NATIVE_LIB={shlex.quote(spark_native_lib)}; "
        "ulimit -l unlimited || exit 1; "
        f"PIDFILE={shlex.quote(target.pidfile)}; "
        'CHILD_PID=""; '
        'trap \'if [ -n "$CHILD_PID" ]; then kill -TERM "$CHILD_PID" 2>/dev/null || true; fi; rm -f "$PIDFILE"\' INT TERM HUP; '
        'trap \'rm -f "$PIDFILE"\' EXIT; '
        f"timeout --signal=TERM --kill-after=5s {int(watchdog_seconds)} "
        f"{shlex.join(server_argv)} </dev/null & "
        "CHILD_PID=$!; "
        'printf "%s\\n" "$CHILD_PID" > "$PIDFILE"; '
        'wait "$CHILD_PID"'
    )
    launch = [*ssh_base, remote_script]
    cleanup = [*ssh_base, build_session_cleanup_script(session_id=session_id, pidfile=target.pidfile)]
    return launch, cleanup


def build_coordinator_command(
    args: argparse.Namespace,
    coordinator_bin: str,
    coordinator_native_lib: str,
    targets: Sequence[SparkTarget],
    arm: Arm,
    json_out: Path,
) -> list[str]:
    if len(arm.devices) > 1:
        device_args = ["--devices", ",".join(str(d) for d in arm.devices)]
    else:
        device_args = ["--device", str(arm.devices[0])]
    cmd = [
        coordinator_bin,
        "client",
        "--peers",
        ",".join(t.endpoint for t in targets),
        "--transport",
        "roce",
        "--intake",
        arm.intake,
        *device_args,
        "--native-lib",
        coordinator_native_lib,
        "--layers",
        str(args.layers),
        "--tokens",
        str(args.tokens),
        "--unit-rows",
        str(args.unit_rows),
        "--waves-in-flight",
        str(args.waves_in_flight),
        "--ring-depth",
        str(args.ring_depth),
        "--warmup-waves",
        str(args.warmup_waves),
        "--repeats",
        str(args.repeats),
        "--format",
        args.format,
        "--threshold-gb-s",
        str(args.threshold_gb_s),
        "--timeout-secs",
        str(args.timeout_secs),
        "--json-out",
        str(json_out),
    ]
    if args.uniform_unit_rows:
        cmd.append("--uniform-unit-rows")
    if args.no_egress:
        cmd.append("--no-egress")
    # Do NOT pass `--fail-on-stop` to individual intake subprocesses during a sweep:
    # e.g. `gpu` may measure <= 26 GB/s (or fail CUDA init) while `host` clears > 26 GB/s.
    # `main()` isolates per-intake subprocess failures, runs all requested intake modes,
    # evaluates `evaluate_overall_verdict()`, writes all reports/artifacts, and exits with
    # code 3 when NO gate-eligible intake clears the gate.
    return cmd


def build_fleet_plan(args: argparse.Namespace, session_id: str) -> FleetPlan:
    if args.format not in VALID_FORMATS:
        raise ValueError(f"invalid --format `{args.format}`; expected one of {', '.join(VALID_FORMATS)}")
    out_dir = Path(args.output_dir)

    if args.mock_loopback:
        coord_bin = args.coordinator_bin or "ergo-reply-replay"
        cmd = [
            coord_bin,
            "loopback-test",
            "--layers",
            str(args.mock_layers),
            "--tokens",
            str(args.mock_tokens),
            "--unit-rows",
            str(args.mock_unit_rows),
            "--format",
            args.format,
            "--threshold-gb-s",
            str(args.threshold_gb_s),
            "--json-out",
            str(out_dir / "replay-loopback.json"),
        ]
        return FleetPlan(
            mode="mock-loopback",
            session_id=session_id,
            required_locks=[],
            lease_command=[],
            cuda_device=args.device,
            intakes=["host"],
            arm_devices={},
            wire_format=args.format,
            layers=args.mock_layers,
            tokens=args.mock_tokens,
            unit_rows=args.mock_unit_rows,
            uniform_unit_rows=False,
            waves_in_flight=args.waves_in_flight,
            ring_depth=args.ring_depth,
            warmup_waves=2,
            repeats=1,
            threshold_gb_s=args.threshold_gb_s,
            timeout_secs=args.timeout_secs,
            max_run_seconds=args.max_run_seconds,
            no_egress=args.no_egress,
            allow_stop_exit_0=args.allow_stop_exit_0,
            targets=[],
            spark_commands={},
            spark_cleanup_commands={},
            coordinator_commands={"host": cmd},
            output_dir=str(out_dir),
        )

    c_bin = args.coordinator_bin
    c_lib = args.coordinator_native_lib or os.environ.get("CUTEAFD_NATIVE_LIB", "")
    s_bin = args.spark_bin
    s_lib = args.spark_native_lib
    if not (c_bin and c_lib and s_bin and s_lib):
        raise ValueError(
            "live/dry-run RoCE mode requires --coordinator-bin, --coordinator-native-lib, "
            "--spark-bin, and --spark-native-lib"
        )

    targets = resolve_targets(args.hosts, args.peer_ips, args.base_port, session_id)
    arms = parse_arms(args.intakes, default_device=args.device, world=len(targets))
    used_devices = sorted({d for arm in arms for d in arm.devices})
    locks = required_hardware_locks([t.host for t in targets], used_devices)
    spark_cmds: dict[str, list[str]] = {}
    spark_cleanups: dict[str, list[str]] = {}
    for target in targets:
        launch, cleanup = build_spark_ssh_command(
            target=target,
            world=len(targets),
            session_id=session_id,
            spark_bin=s_bin,
            spark_native_lib=s_lib,
            wire_format=args.format,
            max_rows=args.unit_rows,
            watchdog_seconds=args.max_run_seconds,
            spark_image=args.spark_image,
        )
        spark_cmds[target.host] = launch
        spark_cleanups[target.host] = cleanup

    coord_cmds = {
        arm.label: build_coordinator_command(
            args,
            c_bin,
            c_lib,
            targets,
            arm,
            out_dir / f"replay-{arm.slug}.json",
        )
        for arm in arms
    }

    lease_cmd = [
        "peerswarm",
        "resource",
        "exec",
        "--locks",
        ",".join(locks),
        "--max-run",
        str(args.max_run_seconds),
        "--",
        "python3",
        "scripts/bench/ergo-reply-replay.py",
        "--hosts",
        args.hosts,
        "--base-port",
        str(args.base_port),
        "--device",
        str(args.device),
        "--intakes",
        ",".join(arm.label for arm in arms),
        "--format",
        args.format,
        "--layers",
        str(args.layers),
        "--tokens",
        str(args.tokens),
        "--unit-rows",
        str(args.unit_rows),
        "--waves-in-flight",
        str(args.waves_in_flight),
        "--ring-depth",
        str(args.ring_depth),
        "--warmup-waves",
        str(args.warmup_waves),
        "--repeats",
        str(args.repeats),
        "--threshold-gb-s",
        str(args.threshold_gb_s),
        "--timeout-secs",
        str(args.timeout_secs),
        "--max-run-seconds",
        str(args.max_run_seconds),
        "--coordinator-bin",
        c_bin,
        "--coordinator-native-lib",
        c_lib,
        "--spark-bin",
        s_bin,
        "--spark-native-lib",
        s_lib,
        "--output-dir",
        str(out_dir),
    ]
    if args.peer_ips:
        lease_cmd += ["--peer-ips", args.peer_ips]
    if args.spark_image:
        lease_cmd += ["--spark-image", args.spark_image]
    if args.uniform_unit_rows:
        lease_cmd.append("--uniform-unit-rows")
    if args.no_egress:
        lease_cmd.append("--no-egress")
    if args.allow_stop_exit_0:
        lease_cmd.append("--allow-stop-exit-0")

    return FleetPlan(
        mode="roce",
        session_id=session_id,
        required_locks=locks,
        lease_command=lease_cmd,
        cuda_device=args.device,
        intakes=[arm.label for arm in arms],
        arm_devices={arm.label: list(arm.devices) for arm in arms},
        wire_format=args.format,
        layers=args.layers,
        tokens=args.tokens,
        unit_rows=args.unit_rows,
        uniform_unit_rows=args.uniform_unit_rows,
        waves_in_flight=args.waves_in_flight,
        ring_depth=args.ring_depth,
        warmup_waves=args.warmup_waves,
        repeats=args.repeats,
        threshold_gb_s=args.threshold_gb_s,
        timeout_secs=args.timeout_secs,
        max_run_seconds=args.max_run_seconds,
        no_egress=args.no_egress,
        allow_stop_exit_0=args.allow_stop_exit_0,
        targets=targets,
        spark_commands=spark_cmds,
        spark_cleanup_commands=spark_cleanups,
        coordinator_commands=coord_cmds,
        output_dir=str(out_dir),
    )


def _tail_text(text: str, max_lines: int = 20) -> str:
    lines = text.splitlines()
    if not lines:
        return ""
    return "\n".join(lines[-max_lines:])


def _read_stderr_tail(
    log_path: Path | None,
    fallback_stderr: str | bytes | None = None,
    max_lines: int = 20,
) -> str:
    if log_path is not None and log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            return _tail_text(text, max_lines=max_lines)
    if fallback_stderr:
        if isinstance(fallback_stderr, bytes):
            decoded = fallback_stderr.decode("utf-8", errors="replace").strip()
        else:
            decoded = fallback_stderr.strip()
        if decoded:
            return _tail_text(decoded, max_lines=max_lines)
    return ""


def make_failed_intake_report(
    intake: str,
    returncode: int | None,
    stderr_tail: str,
    error: str,
    threshold_gb_s: float,
) -> dict:
    reason = f"ERROR: intake `{intake}` failed ({error})"
    return {
        "status": "failed",
        "intake": intake,
        "gate_eligible": False,
        "gate_ineligible_reason": reason,
        "byte_accounting": "failed",
        "error": error,
        "returncode": returncode,
        "stderr_tail": stderr_tail,
        "summary_verdict": {
            "verdict": VERDICT_STOP,
            "threshold_gb_s": threshold_gb_s,
            "wall_seconds": 0.0,
            "reply_ingest_gb_s": 0.0,
            "reply_payload_gb_s": 0.0,
            "request_egress_gb_s": 0.0,
            "total_wire_gb_s": 0.0,
            "implied_wire_ceiling_tok_s": 0.0,
            "reply_ingest_clears_gate": False,
            "total_wire_clears_gate": False,
            "margin_gb_s": -threshold_gb_s,
            "reason": reason,
        },
    }


def _report_summary_verdict(rep: dict) -> dict | None:
    sv = rep.get("summary_verdict")
    return sv if isinstance(sv, dict) else None


def _is_failed_intake(rep: dict) -> bool:
    return rep.get("status") == "failed" or _report_summary_verdict(rep) is None


def _record_cleanup_failure(
    cleanup_failures: list[dict[str, object]],
    *,
    host: str,
    kind: str,
    returncode: int | None,
    error: str,
    stderr_tail: str = "",
) -> None:
    cleanup_failures.append(
        {
            "host": host,
            "kind": kind,
            "returncode": returncode,
            "error": error,
            "stderr_tail": stderr_tail,
        }
    )
    print(f"warning: {error}", file=sys.stderr)


def wait_for_spark_listener(
    target: SparkTarget,
    proc: subprocess.Popen[bytes] | None = None,
    log_path: Path | None = None,
    timeout_secs: float = 30.0,
) -> None:
    deadline = time.monotonic() + timeout_secs
    probe = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ConnectTimeout=5",
        target.host,
        f"ss -ltnH src {shlex.quote(target.fabric_ip)} sport = :{int(target.port)} | grep -q .",
    ]
    last_probe_error: str | None = None
    timeout_count = 0
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_path is not None and log_path.is_file():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n" + "\n".join(lines[-20:])
            raise RuntimeError(
                f"Spark responder on {target.host} ({target.endpoint}) exited early with rc={proc.returncode}{tail}"
            )
        try:
            rc = subprocess.run(
                probe,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                timeout=15,
            )
            if rc.returncode == 0:
                return
            stderr_msg = (rc.stderr or "").strip()
            if stderr_msg:
                last_probe_error = f"probe rc={rc.returncode}: {stderr_msg.splitlines()[-1]}"
            else:
                last_probe_error = f"probe rc={rc.returncode} (port not listening yet)"
        except subprocess.TimeoutExpired as exc:
            timeout_count += 1
            last_probe_error = (
                f"SSH listener probe timed out after {exc.timeout}s ({timeout_count} timeout(s))"
            )
            print(
                f"warning: {last_probe_error} waiting for {target.host} ({target.endpoint})",
                file=sys.stderr,
            )
        time.sleep(0.25)
    detail = f"; last probe error: {last_probe_error}" if last_probe_error else ""
    raise RuntimeError(
        f"Spark responder on {target.host} ({target.endpoint}) did not listen within {timeout_secs}s{detail}"
    )


def write_sha256sums(out_dir: Path, files: Sequence[Path]) -> None:
    lines = []
    for path in sorted(files, key=lambda p: p.name):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_overall_verdict(plan: FleetPlan, intake_reports: dict[str, dict]) -> dict:
    """Computes overall sweep verdict across all executed intake modes (fail-closed)."""
    if not intake_reports:
        return {
            "verdict": VERDICT_STOP,
            "threshold_gb_s": plan.threshold_gb_s,
            "best_intake": None,
            "best_reply_ingest_gb_s": 0.0,
            "best_total_wire_gb_s": 0.0,
            "passing_intakes": [],
            "failing_intakes": [],
            "errored_intakes": [],
            "reason": "STOP: no intake modes produced a replay report",
        }

    errored_intakes = [
        intake for intake, rep in intake_reports.items() if _is_failed_intake(rep)
    ]
    passing_intakes: list[str] = []
    for intake, rep in intake_reports.items():
        if _is_failed_intake(rep):
            continue
        sv = _report_summary_verdict(rep)
        assert sv is not None
        # Fail closed when `gate_eligible` is missing or non-True.
        if (
            rep.get("gate_eligible") is True
            and sv.get("verdict") == VERDICT_PASS
            and float(sv.get("reply_ingest_gb_s", 0.0)) > plan.threshold_gb_s
        ):
            passing_intakes.append(intake)
    failing_intakes = [intake for intake in intake_reports if intake not in passing_intakes]

    if passing_intakes:
        best_intake = max(
            passing_intakes,
            key=lambda k: float(intake_reports[k]["summary_verdict"]["reply_ingest_gb_s"]),
        )
        best_v = intake_reports[best_intake]["summary_verdict"]
        errored_note = (
            f"; {len(errored_intakes)} intake(s) errored: {', '.join(errored_intakes)}"
            if errored_intakes
            else ""
        )
        return {
            "verdict": VERDICT_PASS,
            "threshold_gb_s": plan.threshold_gb_s,
            "best_intake": best_intake,
            "best_reply_ingest_gb_s": best_v["reply_ingest_gb_s"],
            "best_total_wire_gb_s": best_v["total_wire_gb_s"],
            "passing_intakes": passing_intakes,
            "failing_intakes": failing_intakes,
            "errored_intakes": errored_intakes,
            "reason": (
                f"PASS: best intake `{best_intake}` sustained "
                f"{best_v['reply_ingest_gb_s']:.2f} GB/s > {plan.threshold_gb_s:.2f} GB/s "
                f"({len(passing_intakes)}/{len(intake_reports)} intake modes cleared gate{errored_note})"
            ),
        }

    completed_intakes = [
        intake for intake, rep in intake_reports.items() if not _is_failed_intake(rep)
    ]
    if not completed_intakes:
        return {
            "verdict": VERDICT_STOP,
            "threshold_gb_s": plan.threshold_gb_s,
            "best_intake": None,
            "best_reply_ingest_gb_s": 0.0,
            "best_total_wire_gb_s": 0.0,
            "passing_intakes": [],
            "failing_intakes": failing_intakes,
            "errored_intakes": errored_intakes,
            "reason": (
                f"STOP: all {len(errored_intakes)} intake mode(s) failed "
                f"({', '.join(errored_intakes)})"
            ),
        }

    best_intake = max(
        completed_intakes,
        key=lambda k: float(intake_reports[k]["summary_verdict"]["reply_ingest_gb_s"]),
    )
    best_rep = intake_reports[best_intake]
    best_v = best_rep["summary_verdict"]
    best_eligible = best_rep.get("gate_eligible") is True
    if not best_eligible:
        if "gate_eligible" not in best_rep:
            ineligible_suffix = " (missing gate_eligible — fail-closed)"
        else:
            ineligible_suffix = " (diagnostic-only / gate_eligible=false)"
    else:
        ineligible_suffix = ""
    errored_note = (
        f"; errored intakes: {', '.join(errored_intakes)}" if errored_intakes else ""
    )
    return {
        "verdict": VERDICT_STOP,
        "threshold_gb_s": plan.threshold_gb_s,
        "best_intake": best_intake,
        "best_reply_ingest_gb_s": best_v["reply_ingest_gb_s"],
        "best_total_wire_gb_s": best_v["total_wire_gb_s"],
        "passing_intakes": [],
        "failing_intakes": failing_intakes,
        "errored_intakes": errored_intakes,
        "reason": (
            f"STOP: no gate-eligible intake mode cleared > {plan.threshold_gb_s:.2f} GB/s "
            f"(best `{best_intake}` achieved {best_v['reply_ingest_gb_s']:.2f} GB/s{ineligible_suffix}{errored_note})"
        ),
    }


def _arm_intake(label: str) -> str:
    return label.partition("@")[0]


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def per_device_ingest(rep: dict) -> list[dict]:
    """Median per-GPU reply ingest across a report's timed passes (empty if none recorded)."""
    by_device: dict[int, dict] = {}
    for pass_rep in rep.get("passes") or []:
        for dev in pass_rep.get("per_device") or []:
            entry = by_device.setdefault(
                int(dev["device"]),
                {"device": int(dev["device"]), "ranks": list(dev.get("ranks") or []), "gb_s": [], "p50_ms": []},
            )
            entry["gb_s"].append(float(dev["reply_ingest_gb_s"]))
            if dev.get("wave_landed_p50_ms") is not None:
                entry["p50_ms"].append(float(dev["wave_landed_p50_ms"]))
    out = []
    for entry in by_device.values():
        out.append(
            {
                "device": entry["device"],
                "ranks": entry["ranks"],
                "reply_ingest_gb_s": _median(entry["gb_s"]),
                "wave_landed_p50_ms": _median(entry["p50_ms"]) if entry["p50_ms"] else None,
            }
        )
    return out


def evaluate_dual_gpu_scaling(plan: FleetPlan, intake_reports: dict[str, dict]) -> dict | None:
    """Reads the #574 dual-GPU question from a sweep that has a split `gpu` arm.

    Compares the best split arm's total reply ingest against the best single-GPU `gpu`
    arm (the ~28.9 GB/s cross-RC cap) and the best host-landing control (pinned-h2d/host,
    NIC line rate), using the DUAL_GPU_* bands fixed before the run.
    """

    def ingest(label: str) -> float:
        return float(intake_reports[label]["summary_verdict"]["reply_ingest_gb_s"])

    completed = [
        label
        for label, rep in intake_reports.items()
        if not _is_failed_intake(rep) and label in plan.arm_devices
    ]
    split = [l for l in completed if _arm_intake(l) == "gpu" and len(plan.arm_devices[l]) > 1]
    if not split:
        return None
    single = [l for l in completed if _arm_intake(l) == "gpu" and len(plan.arm_devices[l]) == 1]
    control = [l for l in completed if _arm_intake(l) in ("pinned-h2d", "host")]
    best_split = max(split, key=ingest)
    split_gb_s = ingest(best_split)
    best_single = max(single, key=ingest) if single else None
    best_control = max(control, key=ingest) if control else None
    single_gb_s = ingest(best_single) if best_single else None
    control_gb_s = ingest(best_control) if best_control else None
    vs_single = split_gb_s / single_gb_s if single_gb_s else None
    vs_control = split_gb_s / control_gb_s if control_gb_s else None
    if vs_control is not None and vs_control >= DUAL_GPU_SCALES_FRACTION:
        reading = "SCALES"
        reason = (
            f"split landing reached {split_gb_s:.2f} GB/s, >= {DUAL_GPU_SCALES_FRACTION:.0%} of the "
            f"host-landing control ({control_gb_s:.2f} GB/s): the single-GPU cap is per target root complex"
        )
    elif vs_single is not None and vs_single <= DUAL_GPU_SHARED_FRACTION:
        reading = "SHARED_CAP"
        reason = (
            f"split landing stayed at {split_gb_s:.2f} GB/s, <= {DUAL_GPU_SHARED_FRACTION:.2f}x the best "
            f"single-GPU arm ({single_gb_s:.2f} GB/s): the cap is the NIC's cross-RC egress, shared by both GPUs"
        )
    elif vs_single is None or vs_control is None:
        reading = "INCOMPLETE"
        reason = "need a completed single-GPU gpu arm and a pinned-h2d/host control to read the split"
    else:
        reading = "PARTIAL"
        reason = (
            f"split landing {split_gb_s:.2f} GB/s is {vs_single:.2f}x the best single-GPU arm and "
            f"{vs_control:.0%} of the host-landing control"
        )
    return {
        "reading": reading,
        "reason": reason,
        "split_arm": best_split,
        "split_devices": plan.arm_devices[best_split],
        "split_reply_ingest_gb_s": split_gb_s,
        "split_per_device": per_device_ingest(intake_reports[best_split]),
        "best_single_gpu_arm": best_single,
        "best_single_gpu_reply_ingest_gb_s": single_gb_s,
        "control_arm": best_control,
        "control_reply_ingest_gb_s": control_gb_s,
        "split_vs_single": vs_single,
        "split_vs_control": vs_control,
        "bands": {
            "scales_fraction_of_control": DUAL_GPU_SCALES_FRACTION,
            "shared_max_ratio_to_single": DUAL_GPU_SHARED_FRACTION,
        },
    }


def render_markdown_report(
    plan: FleetPlan,
    intake_reports: dict[str, dict],
    overall_verdict: dict | None = None,
    cleanup_failures: Sequence[dict] | None = None,
    startup_error: str | None = None,
) -> str:
    overall = (
        overall_verdict
        if overall_verdict is not None
        else evaluate_overall_verdict(plan, intake_reports)
    )
    lines = [
        "# RFC #574 Step 0B — `ergo-reply-replay` Wire-Ingest Report",
        "",
        f"- **Session**: `{plan.session_id}`",
        f"- **Mode**: `{plan.mode}` (`format={plan.wire_format}`, `layers={plan.layers}`, `tokens={plan.tokens}`, `unit_rows={plan.unit_rows}`, `waves_in_flight={plan.waves_in_flight}`, `ring_depth={plan.ring_depth}`)",
        f"- **Stop / Re-Plan Bar**: `reply_ingest_gb_s > {plan.threshold_gb_s:.1f} GB/s` (RFC #574 §4.1B)",
        f"- **Overall Verdict**: `{overall['verdict']}` — {overall['reason']}",
    ]
    if startup_error is not None:
        non_empty_lines = [line.strip() for line in startup_error.splitlines() if line.strip()]
        first_line = non_empty_lines[0] if non_empty_lines else "(no message)"
        lines.append(f"- **Startup Error**: {first_line}")
    lines.extend(
        [
            "",
            "| Intake | GPUs | Median Wall (s) | Reply Ingest (GB/s) | Total TX+RX Wire (GB/s) | Wire Ceiling (tok/s) | Byte Accounting | Verdict |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ]
    )
    def gpus_label(intake: str) -> str:
        devices = plan.arm_devices.get(intake)
        if not devices or _arm_intake(intake) == "host":
            return "host"
        return "+".join(str(d) for d in devices)

    for intake, rep in intake_reports.items():
        if _is_failed_intake(rep):
            rc = rep.get("returncode")
            rc_label = f"rc={rc}" if rc is not None else "error"
            lines.append(
                f"| `{intake}` | {gpus_label(intake)} | — | **FAILED** | — | — | `failed` | `FAILED ({rc_label})` |"
            )
            continue
        v = rep["summary_verdict"]
        accounting = rep.get("byte_accounting", "unknown")
        verdict_label = v["verdict"]
        if rep.get("gate_eligible") is not True:
            if "gate_eligible" not in rep:
                verdict_label = f"{verdict_label} (missing gate_eligible)"
            else:
                verdict_label = f"{verdict_label} (diagnostic-only)"
        lines.append(
            f"| `{intake}` | {gpus_label(intake)} | {v['wall_seconds']:.3f} | **{v['reply_ingest_gb_s']:.2f}** | "
            f"{v['total_wire_gb_s']:.2f} | {v['implied_wire_ceiling_tok_s']:.0f} | "
            f"`{accounting}` | `{verdict_label}` |"
        )
    lines.append("")
    for intake, rep in intake_reports.items():
        if _is_failed_intake(rep):
            err = rep.get("error") or "unknown failure"
            stderr_tail = (rep.get("stderr_tail") or "").strip()
            lines.append(f"- **`{intake}`**: FAILED ({err})")
            if stderr_tail:
                lines.append("  ```text")
                for tail_line in stderr_tail.splitlines():
                    lines.append(f"  {tail_line}")
                lines.append("  ```")
            continue
        v = rep["summary_verdict"]
        extra_notes: list[str] = []
        if rep.get("byte_accounting") == "plan_derived_landed_mask":
            note = rep.get(
                "byte_accounting_note",
                "plan-derived gated by landed_mask (ibv_wc.byte_len not surfaced by WaveReceipt)",
            )
            extra_notes.append(f"byte_accounting=`plan_derived_landed_mask`: {note}")
        if rep.get("gate_eligible") is not True:
            if "gate_eligible" not in rep:
                reason = "missing gate_eligible field (fail-closed)"
            else:
                reason = rep.get("gate_ineligible_reason", "diagnostic-only run")
            extra_notes.append(f"gate_eligible=false: {reason}")
        suffix = f" ({'; '.join(extra_notes)})" if extra_notes else ""
        lines.append(f"- **`{intake}`**: {v['reason']}{suffix}")
        devices = per_device_ingest(rep)
        if len(devices) > 1:
            parts = []
            for dev in devices:
                p50 = dev["wave_landed_p50_ms"]
                p50_label = f", wave landed p50 {p50:.1f} ms" if p50 is not None else ""
                parts.append(
                    f"GPU{dev['device']} (ranks {dev['ranks']}): {dev['reply_ingest_gb_s']:.2f} GB/s{p50_label}"
                )
            lines.append(f"  - per GPU: {'; '.join(parts)}")
    scaling = evaluate_dual_gpu_scaling(plan, intake_reports)
    if scaling is not None:
        lines.append("")
        lines.append("## Dual-GPU Split Landing (#574)")
        lines.append("")
        lines.append(f"- **Reading**: `{scaling['reading']}` — {scaling['reason']}")
        lines.append(
            f"- Split `{scaling['split_arm']}`: {scaling['split_reply_ingest_gb_s']:.2f} GB/s total; "
            f"best single-GPU `{scaling['best_single_gpu_arm']}`: "
            + (
                f"{scaling['best_single_gpu_reply_ingest_gb_s']:.2f} GB/s"
                if scaling["best_single_gpu_reply_ingest_gb_s"] is not None
                else "n/a"
            )
            + f"; control `{scaling['control_arm']}`: "
            + (
                f"{scaling['control_reply_ingest_gb_s']:.2f} GB/s"
                if scaling["control_reply_ingest_gb_s"] is not None
                else "n/a"
            )
        )
        lines.append(
            f"- Bands (fixed before the run): SCALES if split >= {DUAL_GPU_SCALES_FRACTION:.0%} of control; "
            f"SHARED_CAP if split <= {DUAL_GPU_SHARED_FRACTION:.2f}x best single-GPU; else PARTIAL"
        )
    if cleanup_failures:
        lines.append("")
        lines.append("## Remote Cleanup Warnings")
        lines.append("")
        for failure in cleanup_failures:
            host = failure.get("host", "unknown")
            kind = failure.get("kind", "error")
            error = failure.get("error", "remote cleanup failed")
            lines.append(f"- **`{host}`** (`{kind}`): {error}")
            stderr_tail = (failure.get("stderr_tail") or "").strip()
            if stderr_tail:
                lines.append("  ```text")
                for tail_line in stderr_tail.splitlines():
                    lines.append(f"  {tail_line}")
                lines.append("  ```")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="RFC #574 Step 0B 6-Spark -> 1-RTX RoCE wire-ingest fleet runner (ergo-reply-replay)."
    )
    ap.add_argument("--hosts", default=",".join(DEFAULT_SPARK_HOSTS))
    ap.add_argument("--peer-ips", default=None, help="Optional explicit comma-separated fabric IPs matching --hosts")
    ap.add_argument("--base-port", type=int, default=19891)
    ap.add_argument("--device", type=int, default=0, help="Coordinator CUDA device (0=gpu0, 1=gpu1)")
    ap.add_argument(
        "--intakes",
        default="host,gpu,pinned-h2d",
        help="Comma-separated arms INTAKE[@D[+D]] with INTAKE in host,gpu,pinned-h2d; "
        "e.g. gpu@0,gpu@1,gpu@0+1,pinned-h2d (gpu@0+1 splits ranks 0-2 -> GPU0, 3-5 -> GPU1)",
    )
    ap.add_argument("--format", default="i8", choices=VALID_FORMATS)
    ap.add_argument("--layers", type=int, default=63)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--unit-rows", type=int, default=2752)
    ap.add_argument("--uniform-unit-rows", action="store_true")
    ap.add_argument("--waves-in-flight", type=int, default=3)
    ap.add_argument("--ring-depth", type=int, default=4)
    ap.add_argument("--warmup-waves", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--threshold-gb-s", type=float, default=26.0)
    ap.add_argument("--timeout-secs", type=int, default=60)
    ap.add_argument("--max-run-seconds", type=int, default=600)
    ap.add_argument("--no-egress", action="store_true")
    ap.add_argument(
        "--allow-stop-exit-0",
        action="store_true",
        help="Return exit code 0 instead of 3 when overall sweep verdict is STOP_REPLAN_WIRE_CODECS",
    )
    ap.add_argument("--coordinator-bin", default=None)
    ap.add_argument("--coordinator-native-lib", default=None)
    ap.add_argument("--spark-bin", default=None)
    ap.add_argument("--spark-native-lib", default=None)
    ap.add_argument("--spark-image", default=None, help="Optional Docker image on Sparks (else runs --spark-bin directly)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock-loopback", action="store_true")
    ap.add_argument("--mock-layers", type=int, default=3)
    ap.add_argument("--mock-tokens", type=int, default=48)
    ap.add_argument("--mock-unit-rows", type=int, default=16)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    session_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"
    plan = build_fleet_plan(args, session_id)

    if args.dry_run:
        print(json.dumps(asdict(plan), indent=2))
        return 0

    out_dir = Path(plan.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "fleet-plan.json"
    plan_path.write_text(json.dumps(asdict(plan), indent=2) + "\n", encoding="utf-8")

    if args.mock_loopback:
        cmd = plan.coordinator_commands["host"]
        json_path = out_dir / "replay-loopback.json"
        coord_log = out_dir / "coordinator-loopback.log"
        json_path.unlink(missing_ok=True)
        intake_reports: dict[str, dict] = {}
        try:
            with coord_log.open("wb") as log_fp:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_fp, check=True)
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"expected JSON object in {json_path.name}, got {type(parsed).__name__}"
                )
            intake_reports["host"] = parsed
        except subprocess.CalledProcessError as exc:
            stderr_tail = _read_stderr_tail(coord_log, exc.stderr)
            intake_reports["host"] = make_failed_intake_report(
                intake="host",
                returncode=exc.returncode,
                stderr_tail=stderr_tail,
                error=f"exit code {exc.returncode}",
                threshold_gb_s=plan.threshold_gb_s,
            )
            print(
                f"warning: mock-loopback failed with rc={exc.returncode}",
                file=sys.stderr,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            stderr_tail = _read_stderr_tail(coord_log)
            err_msg = str(exc) or type(exc).__name__
            intake_reports["host"] = make_failed_intake_report(
                intake="host",
                returncode=None,
                stderr_tail=stderr_tail,
                error=err_msg,
                threshold_gb_s=plan.threshold_gb_s,
            )
            print(f"warning: mock-loopback report error: {err_msg}", file=sys.stderr)
        overall = evaluate_overall_verdict(plan, intake_reports)
        summary = {
            "plan": asdict(plan),
            "overall_verdict": overall,
            "intakes": intake_reports,
            "cleanup_failures": [],
        }
        results_path = out_dir / "results.json"
        report_path = out_dir / "REPORT.md"
        results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        report_path.write_text(
            render_markdown_report(plan, intake_reports, overall, cleanup_failures=[]),
            encoding="utf-8",
        )
        write_sha256sums(out_dir, [plan_path, results_path, report_path, json_path, coord_log])
        if overall["verdict"] == VERDICT_STOP and not args.allow_stop_exit_0:
            return 3
        return 0

    check_enclosing_lease(plan.required_locks)

    spark_procs: dict[str, subprocess.Popen[bytes]] = {}
    intake_reports = {}
    cleanup_failures: list[dict[str, object]] = []
    produced_files: list[Path] = [plan_path]
    startup_error: str | None = None
    try:
        spark_log_map: dict[str, Path] = {}
        failed_target: SparkTarget | None = None
        try:
            for target in plan.targets:
                failed_target = target
                log_path = out_dir / f"spark-rank{target.rank}-{target.host}.log"
                spark_log_map[target.host] = log_path
                produced_files.append(log_path)
                with log_path.open("wb") as log_fp:
                    spark_procs[target.host] = subprocess.Popen(
                        plan.spark_commands[target.host],
                        stdin=subprocess.DEVNULL,
                        stdout=log_fp,
                        stderr=subprocess.STDOUT,
                    )

            for target in plan.targets:
                failed_target = target
                wait_for_spark_listener(
                    target,
                    proc=spark_procs[target.host],
                    log_path=spark_log_map[target.host],
                )
            failed_target = None
        except (RuntimeError, OSError) as exc:
            startup_error = str(exc) or type(exc).__name__
            failed_host = failed_target.host if failed_target is not None else None
            failed_log = spark_log_map.get(failed_host) if failed_host is not None else None
            failed_proc = spark_procs.get(failed_host) if failed_host is not None else None
            failed_rc = failed_proc.poll() if failed_proc is not None else None
            stderr_tail = _read_stderr_tail(failed_log)
            print(f"warning: Spark fleet startup failed: {startup_error}", file=sys.stderr)
            for intake in plan.intakes:
                intake_reports[intake] = make_failed_intake_report(
                    intake=intake,
                    returncode=failed_rc,
                    stderr_tail=stderr_tail,
                    error=startup_error,
                    threshold_gb_s=plan.threshold_gb_s,
                )

        if startup_error is None:
            for intake in plan.intakes:
                cmd = plan.coordinator_commands[intake]
                json_path = out_dir / f"replay-{arm_slug(intake)}.json"
                coord_log = out_dir / f"coordinator-{arm_slug(intake)}.log"
                json_path.unlink(missing_ok=True)
                produced_files.extend([json_path, coord_log])
                try:
                    with coord_log.open("wb") as log_fp:
                        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log_fp, check=True)
                    parsed = json.loads(json_path.read_text(encoding="utf-8"))
                    if not isinstance(parsed, dict):
                        raise ValueError(
                            f"expected JSON object in {json_path.name}, got {type(parsed).__name__}"
                        )
                    intake_reports[intake] = parsed
                except subprocess.CalledProcessError as exc:
                    stderr_tail = _read_stderr_tail(coord_log, exc.stderr)
                    intake_reports[intake] = make_failed_intake_report(
                        intake=intake,
                        returncode=exc.returncode,
                        stderr_tail=stderr_tail,
                        error=f"exit code {exc.returncode}",
                        threshold_gb_s=plan.threshold_gb_s,
                    )
                    print(
                        f"warning: intake `{intake}` failed with rc={exc.returncode}; continuing remaining intakes",
                        file=sys.stderr,
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    stderr_tail = _read_stderr_tail(coord_log)
                    err_msg = str(exc) or type(exc).__name__
                    intake_reports[intake] = make_failed_intake_report(
                        intake=intake,
                        returncode=None,
                        stderr_tail=stderr_tail,
                        error=err_msg,
                        threshold_gb_s=plan.threshold_gb_s,
                    )
                    print(
                        f"warning: intake `{intake}` failed to produce a valid report ({err_msg}); continuing remaining intakes",
                        file=sys.stderr,
                    )
    finally:
        for host, cleanup_cmd in plan.spark_cleanup_commands.items():
            try:
                res = subprocess.run(
                    cleanup_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if res.returncode != 0:
                    _record_cleanup_failure(
                        cleanup_failures,
                        host=host,
                        kind="nonzero_exit",
                        returncode=res.returncode,
                        error=f"remote cleanup exited with rc={res.returncode} on {host}",
                        stderr_tail=_tail_text(res.stderr or "", max_lines=10),
                    )
            except subprocess.TimeoutExpired:
                _record_cleanup_failure(
                    cleanup_failures,
                    host=host,
                    kind="timeout",
                    returncode=None,
                    error=f"remote cleanup timed out after 30s on {host}",
                )
            except OSError as exc:
                _record_cleanup_failure(
                    cleanup_failures,
                    host=host,
                    kind="os_error",
                    returncode=None,
                    error=f"remote cleanup failed on {host}: {exc}",
                )
        for host, proc in spark_procs.items():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError as exc:
                    _record_cleanup_failure(
                        cleanup_failures,
                        host=host,
                        kind="local_ssh_kill_error",
                        returncode=proc.returncode,
                        error=f"local SSH launcher for {host} did not exit within 10s after cleanup and kill failed: {exc}",
                    )
                    continue
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _record_cleanup_failure(
                        cleanup_failures,
                        host=host,
                        kind="local_ssh_kill_timeout",
                        returncode=proc.returncode,
                        error=(
                            f"local SSH launcher for {host} did not exit within 10s after cleanup "
                            f"and is still alive 5s after kill"
                        ),
                    )
                    continue
                _record_cleanup_failure(
                    cleanup_failures,
                    host=host,
                    kind="local_ssh_kill",
                    returncode=proc.returncode,
                    error=f"local SSH launcher for {host} did not exit within 10s after cleanup and was killed",
                )

    overall = evaluate_overall_verdict(plan, intake_reports)
    results_path = out_dir / "results.json"
    report_path = out_dir / "REPORT.md"
    summary: dict[str, object] = {
        "plan": asdict(plan),
        "overall_verdict": overall,
        "dual_gpu_scaling": evaluate_dual_gpu_scaling(plan, intake_reports),
        "intakes": intake_reports,
        "cleanup_failures": cleanup_failures,
    }
    if startup_error is not None:
        summary["status"] = "failed"
        summary["gate_eligible"] = False
        summary["error"] = startup_error
    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(
        render_markdown_report(
            plan,
            intake_reports,
            overall,
            cleanup_failures=cleanup_failures,
            startup_error=startup_error,
        ),
        encoding="utf-8",
    )
    produced_files.extend([results_path, report_path])
    write_sha256sums(out_dir, produced_files)
    print(report_path.read_text(encoding="utf-8"))
    if startup_error is not None or (
        overall["verdict"] == VERDICT_STOP and not args.allow_stop_exit_0
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
