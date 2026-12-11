#!/usr/bin/env python3
"""Host-memory budgeting and container limits for coordinator ./wip.sh AOT exports.

CuTe-DSL coordinator AOT export workers (`export_b12x_dsv4_aot.py`, etc.) peak at
~30-32 GiB RSS per Python worker on x86_64 coordinators. Without an explicit
container memory limit and `MemAvailable`-based worker admission, concurrent or
over-parallel coordinator exports can trigger a global host OOM on zero-swap hosts
like `raptor` (183 GiB RAM).

This helper computes two coordinated bounds for `wip.sh` coordinator builds:
1. Container `--memory` / `--memory-swap` cap (`CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT`,
   or default `min(96 GiB, floor(host_total * 0.55))` aligned to GiB, leaving
   >= 85 GiB on `raptor` for serving, `sparknestd`, `peerswarm`, and host OS).
   At `wip.sh` startup (`--no-export-admission`), this cap is validated and an
   advisory `CUTEAFD_EXPORT_JOBS` preview is computed without aborting
   `--dry-run`, cache-hit/slot-reuse/`--from-slot` runs, or lock-queued builds.
2. Fail-closed coordinator `CUTEAFD_EXPORT_JOBS` admission enforced at lease
   grant inside `exec-with-budget` (only on native export miss), derived from
   live `allocatable_memory.host_allocatable_memory()` (`30 GiB / worker`,
   `32 GiB` host headroom reserve, `36 GiB` host-allocatable floor, `34 GiB`
   effective container floor = `30 GiB/worker + 4 GiB` container overhead,
   capped at `2` by default and clamping explicit `CUTEAFD_EXPORT_JOBS` against
   both host-available memory and the container memory cap).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_LIB = str(REPO_ROOT / "python" / "tools" / "lib")
if _TOOLS_LIB not in sys.path:
    sys.path.insert(0, _TOOLS_LIB)

from allocatable_memory import host_allocatable_memory  # noqa: E402

MIB = 1024**2
GIB = 1024**3

# Empirical CuTe-DSL AOT worker RSS budget and host safety reserves.
WORKER_RAM_GIB = 30
WORKER_RAM_BYTES = WORKER_RAM_GIB * GIB
HEADROOM_RESERVE_GIB = 32
HEADROOM_RESERVE_BYTES = HEADROOM_RESERVE_GIB * GIB
MIN_AVAILABLE_GIB = 36
MIN_AVAILABLE_BYTES = MIN_AVAILABLE_GIB * GIB
DEFAULT_MAX_WORKERS = 2
CONTAINER_OVERHEAD_GIB = 4
CONTAINER_OVERHEAD_BYTES = CONTAINER_OVERHEAD_GIB * GIB
MIN_EXPORT_CONTAINER_GIB = WORKER_RAM_GIB + CONTAINER_OVERHEAD_GIB
MIN_EXPORT_CONTAINER_BYTES = WORKER_RAM_BYTES + CONTAINER_OVERHEAD_BYTES

# Container --memory / --memory-swap bounds.
# 10.5 GiB matches scripts/build/release-export-memory.py (largest Rust crate).
MIN_CONTAINER_LIMIT_MIB = 10752
MIN_CONTAINER_LIMIT_BYTES = MIN_CONTAINER_LIMIT_MIB * MIB
DEFAULT_CONTAINER_MAX_GIB = 96
DEFAULT_CONTAINER_MAX_BYTES = DEFAULT_CONTAINER_MAX_GIB * GIB
DEFAULT_CONTAINER_TOTAL_NUM = 55
DEFAULT_CONTAINER_TOTAL_DEN = 100
MAX_CAP_BYTES = (1 << 63) - 1

_UNIT_MULTIPLIERS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "m": 1024**2,
    "g": 1024**3,
    "t": 1024**4,
}
_SIZE_RE = re.compile(r"([1-9][0-9]*)(?:\.([0-9]+))?([bBkKmMgGtT]?)", re.ASCII)
_POS_INT_RE = re.compile(r"[1-9][0-9]*", re.ASCII)
_UINT_RE = re.compile(r"[0-9]+", re.ASCII)


@dataclass(frozen=True)
class WipMemoryPlan:
    host_total_bytes: int
    host_allocatable_bytes: int
    container_limit_bytes: int
    container_limit_source: str  # "default" or "explicit"
    effective_container_bytes: int
    container_worker_cap: int
    avail_worker_cap: int | None
    max_safe_workers: int | None
    requested_export_jobs: int | None
    effective_export_jobs: int | None
    export_jobs_clamped: bool
    clamp_reason: str
    admission_blocked_reason: str = ""


def parse_memory_limit(raw: str, *, var_name: str = "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT") -> int:
    """Parse a Docker byte size into canonical integer bytes (floor), fail-closed."""
    match = _SIZE_RE.fullmatch(raw)
    if match is None:
        raise ValueError(
            f"{var_name} must be a docker size such as 64g, 96g or 10.5g: {raw}"
        )
    whole, frac, unit = match.groups()
    if frac is not None and unit in ("", "b", "B"):
        raise ValueError(f"{var_name} must not use fractional bytes: {raw}")
    if len(whole) > 24:
        raise ValueError(f"{var_name} exceeds maximum supported byte size: {raw}")
    if frac is not None and len(frac) > 12:
        raise ValueError(f"{var_name} has too many fractional digits: {raw}")
    multiplier = _UNIT_MULTIPLIERS[unit.lower()]
    if frac is not None:
        scale = 10 ** len(frac)
        scaled = int(whole) * scale + int(frac)
        cap_bytes = (scaled * multiplier) // scale
    else:
        cap_bytes = int(whole) * multiplier
    if cap_bytes > MAX_CAP_BYTES:
        raise ValueError(f"{var_name} exceeds maximum supported byte size: {raw}")
    if cap_bytes < MIN_CONTAINER_LIMIT_BYTES:
        raise ValueError(
            f"{var_name} must be at least 10.5g: "
            f"the coordinator build needs at least ~10.3 GiB for Rust (got {raw})"
        )
    return cap_bytes


def parse_positive_int(name: str, raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    if _POS_INT_RE.fullmatch(raw) is None:
        raise ValueError(f"{name} must be a positive integer: {raw}")
    return int(raw)


def detect_host_total_bytes(
    *,
    meminfo: Path = Path("/proc/meminfo"),
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int:
    """Return host/cgroup static memory ceiling (MemTotal bounded by cgroup max)."""
    try:
        meminfo_text = meminfo.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read host MemTotal from {meminfo}: {exc}") from exc

    values = [
        line.removeprefix("MemTotal:")
        for line in meminfo_text.splitlines()
        if line.startswith("MemTotal:")
    ]
    if len(values) != 1 or not re.fullmatch(r"\s*[1-9][0-9]*\s+kB\s*", values[0], re.ASCII):
        raise ValueError(f"cannot parse valid MemTotal from {meminfo}")
    ceiling = int(values[0].split()[0]) * 1024

    try:
        cgroup_text = membership.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ceiling
    except OSError as exc:
        raise ValueError(f"cannot read cgroup membership from {membership}: {exc}") from exc

    for line in cgroup_text.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, relative = fields
        rel = Path(relative.lstrip("/"))
        if not controllers:
            mount, limit_name = cgroup_root, "memory.max"
        elif "memory" in controllers.split(","):
            mount, limit_name = cgroup_root / "memory", "memory.limit_in_bytes"
        else:
            continue
        member = mount if ".." in rel.parts else mount / rel
        for path in (member, *member.parents):
            if path != mount and mount not in path.parents:
                break
            try:
                raw = (path / limit_name).read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise ValueError(f"cannot read cgroup limit {path / limit_name}: {exc}") from exc
            if raw == "max":
                continue
            if _UINT_RE.fullmatch(raw) is None:
                raise ValueError(f"invalid cgroup memory limit in {path / limit_name}: {raw}")
            limit = int(raw)
            if limit > 0:
                ceiling = min(ceiling, limit)
    return ceiling


def detect_host_allocatable_bytes(
    *,
    meminfo: Path = Path("/proc/meminfo"),
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int:
    """Return host allocatable memory bytes via allocatable_memory.host_allocatable_memory()."""
    try:
        return host_allocatable_memory(
            meminfo=meminfo,
            membership=membership,
            cgroup_root=cgroup_root,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot determine host allocatable memory: {exc}") from exc


def default_container_limit_bytes(host_total_bytes: int) -> int:
    """Compute default coordinator Docker --memory cap from host total RAM.

    Uses `min(96 GiB, floor(host_total * 0.55))` aligned down to whole GiB
    (leaving >= 85 GiB on 183.8 GiB `raptor` for serving, `sparknestd`,
    `peerswarm`, and host OS). Never drops below 10.5 GiB unless the host
    itself has less than 10.5 GiB total RAM, and never exceeds `host_total_bytes`.
    """
    if host_total_bytes < 1:
        raise ValueError(f"host_total_bytes must be positive: {host_total_bytes}")
    raw_share = (host_total_bytes * DEFAULT_CONTAINER_TOTAL_NUM) // DEFAULT_CONTAINER_TOTAL_DEN
    if raw_share >= GIB:
        aligned = (raw_share // GIB) * GIB
    else:
        aligned = (raw_share // MIB) * MIB if raw_share >= MIB else raw_share
    capped = min(DEFAULT_CONTAINER_MAX_BYTES, aligned)
    floor_bytes = min(host_total_bytes, MIN_CONTAINER_LIMIT_BYTES)
    return max(floor_bytes, min(host_total_bytes, capped))


def plan_wip_memory(
    *,
    explicit_memory_limit: str | None = None,
    explicit_export_jobs: str | None = None,
    existing_container_memory_bytes: int | None = None,
    require_export_admission: bool = True,
    available_bytes: int | None = None,
    total_bytes: int | None = None,
    meminfo: Path = Path("/proc/meminfo"),
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> WipMemoryPlan:
    """Resolve coordinator container memory cap and safe CUTEAFD_EXPORT_JOBS."""
    requested_jobs = parse_positive_int("CUTEAFD_EXPORT_JOBS", explicit_export_jobs)

    if total_bytes is None:
        host_total = detect_host_total_bytes(
            meminfo=meminfo,
            membership=membership,
            cgroup_root=cgroup_root,
        )
    else:
        if total_bytes < 1:
            raise ValueError(f"total_bytes must be positive: {total_bytes}")
        host_total = total_bytes

    if available_bytes is None:
        host_avail = detect_host_allocatable_bytes(
            meminfo=meminfo,
            membership=membership,
            cgroup_root=cgroup_root,
        )
    else:
        if available_bytes < 0:
            raise ValueError(f"available_bytes must be non-negative: {available_bytes}")
        host_avail = available_bytes

    if explicit_memory_limit is not None and explicit_memory_limit != "":
        container_limit = parse_memory_limit(explicit_memory_limit)
        limit_source = "explicit"
    else:
        container_limit = default_container_limit_bytes(host_total)
        limit_source = "default"

    if existing_container_memory_bytes is not None and existing_container_memory_bytes < 0:
        raise ValueError(
            f"existing_container_memory_bytes must be non-negative: {existing_container_memory_bytes}"
        )

    effective_container = min(container_limit, host_total)
    if existing_container_memory_bytes is not None and existing_container_memory_bytes > 0:
        effective_container = min(effective_container, existing_container_memory_bytes)

    container_shortfall = (effective_container - CONTAINER_OVERHEAD_BYTES) < WORKER_RAM_BYTES
    host_shortfall = host_avail < MIN_AVAILABLE_BYTES
    block_reasons: list[str] = []
    if container_shortfall:
        block_reasons.append(
            "coordinator container memory limit is too small for even 1 AOT export worker: "
            f"{_format_gib_floor1(effective_container)} GiB ({effective_container} bytes) < "
            f"{MIN_EXPORT_CONTAINER_GIB} GiB minimum ({MIN_EXPORT_CONTAINER_BYTES} bytes; "
            f"{WORKER_RAM_GIB} GiB/worker + {CONTAINER_OVERHEAD_GIB} GiB container overhead). "
            "Raise CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT (and rerun ./wip.sh --refresh-containers "
            "if reusing a smaller container)."
        )
    if host_shortfall:
        block_reasons.append(
            "insufficient host memory for coordinator WIP AOT export: "
            f"{_format_gib_floor1(host_avail)} GiB allocatable (< {MIN_AVAILABLE_GIB} GiB minimum floor; "
            f"each CuTe-DSL worker requires ~{WORKER_RAM_GIB} GiB RSS). "
            "Wait for concurrent exports or serving to release host RAM before retrying."
        )

    if require_export_admission:
        if block_reasons:
            raise ValueError("; ".join(block_reasons))
        container_worker_cap = (effective_container - CONTAINER_OVERHEAD_BYTES) // WORKER_RAM_BYTES
    else:
        container_worker_cap = max(
            1,
            (effective_container - CONTAINER_OVERHEAD_BYTES) // WORKER_RAM_BYTES,
        )
        if block_reasons:
            avail_cap = (
                None
                if host_shortfall
                else max(1, (host_avail - HEADROOM_RESERVE_BYTES) // WORKER_RAM_BYTES)
            )
            return WipMemoryPlan(
                host_total_bytes=host_total,
                host_allocatable_bytes=host_avail,
                container_limit_bytes=container_limit,
                container_limit_source=limit_source,
                effective_container_bytes=effective_container,
                container_worker_cap=container_worker_cap,
                avail_worker_cap=avail_cap,
                max_safe_workers=None,
                requested_export_jobs=requested_jobs,
                effective_export_jobs=None,
                export_jobs_clamped=False,
                clamp_reason="",
                admission_blocked_reason="; ".join(block_reasons),
            )

    avail_worker_cap = max(1, (host_avail - HEADROOM_RESERVE_BYTES) // WORKER_RAM_BYTES)
    max_safe_workers = min(avail_worker_cap, container_worker_cap)

    if requested_jobs is None:
        effective_jobs = min(DEFAULT_MAX_WORKERS, max_safe_workers)
        clamped = False
        clamp_reason = ""
    elif requested_jobs <= max_safe_workers:
        effective_jobs = requested_jobs
        clamped = False
        clamp_reason = ""
    else:
        effective_jobs = max_safe_workers
        clamped = True
        reasons = []
        if requested_jobs > avail_worker_cap:
            reasons.append(
                f"host allocatable {host_avail / GIB:.1f} GiB allows {avail_worker_cap} "
                f"({WORKER_RAM_GIB} GiB/worker + {HEADROOM_RESERVE_GIB} GiB reserve)"
            )
        if requested_jobs > container_worker_cap:
            reasons.append(
                f"container limit {effective_container / GIB:.1f} GiB allows {container_worker_cap} "
                f"({WORKER_RAM_GIB} GiB/worker + {CONTAINER_OVERHEAD_GIB} GiB overhead)"
            )
        clamp_reason = "; ".join(reasons)

    return WipMemoryPlan(
        host_total_bytes=host_total,
        host_allocatable_bytes=host_avail,
        container_limit_bytes=container_limit,
        container_limit_source=limit_source,
        effective_container_bytes=effective_container,
        container_worker_cap=container_worker_cap,
        avail_worker_cap=avail_worker_cap,
        max_safe_workers=max_safe_workers,
        requested_export_jobs=requested_jobs,
        effective_export_jobs=effective_jobs,
        export_jobs_clamped=clamped,
        clamp_reason=clamp_reason,
        admission_blocked_reason="",
    )


def peerswarm_has_resource(peerswarm_root: Path, resource_name: str) -> bool:
    """Return True iff `peerswarm.toml` under `peerswarm_root` configures `resource_name`."""
    toml_path = peerswarm_root / "peerswarm.toml"
    try:
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    resources = data.get("resources")
    if not isinstance(resources, dict):
        return False
    definitions = resources.get("definitions")
    if isinstance(definitions, dict) and resource_name in definitions:
        return True
    order = resources.get("order")
    if isinstance(order, list) and resource_name in order:
        return True
    return False


def format_gib(byte_count: int) -> str:
    value = byte_count / GIB
    if abs(value - round(value)) < 0.05:
        return f"{int(round(value))}"
    return f"{value:.1f}"


def _format_gib_floor1(byte_count: int) -> str:
    tenths = (byte_count * 10) // GIB
    return f"{tenths // 10}.{tenths % 10}"


def _sanitize_field(text: str) -> str:
    return text.replace("|", "/").replace("\t", " ").replace("\n", " ")


def rewrite_env_arg(cmd: list[str], key: str, value: str) -> list[str]:
    """Rewrite `-e KEY=...` inside a `docker exec` command argv, preserving order."""
    prefix = f"{key}="
    updated = list(cmd)
    replaced = False
    for idx in range(len(updated) - 1):
        if updated[idx] == "-e" and updated[idx + 1].startswith(prefix):
            updated[idx + 1] = f"{prefix}{value}"
            replaced = True
    if not replaced:
        raise ValueError(f"command argv does not contain -e {prefix}...")
    return updated


def _add_plan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--memory-limit", default="")
    parser.add_argument("--export-jobs", default="")
    parser.add_argument("--container-memory-bytes", default="")
    parser.add_argument("--no-export-admission", action="store_true")
    parser.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    parser.add_argument("--cgroup-membership", type=Path, default=Path("/proc/self/cgroup"))
    parser.add_argument("--cgroup-root", type=Path, default=Path("/sys/fs/cgroup"))


def _parse_optional_nonneg_int(name: str, raw: str) -> int | None:
    if not raw:
        return None
    if _UINT_RE.fullmatch(raw) is None:
        raise ValueError(f"{name} must be a non-negative integer: {raw}")
    val = int(raw)
    return val if val > 0 else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Resolve WIP coordinator memory cap and CUTEAFD_EXPORT_JOBS.")
    _add_plan_args(p_plan)

    p_exec = sub.add_parser(
        "exec-with-budget",
        help="Resolve live coordinator CUTEAFD_EXPORT_JOBS, patch -e arg in CMD, and exec CMD.",
    )
    _add_plan_args(p_exec)
    p_exec.add_argument("cmd", nargs=argparse.REMAINDER)

    p_res = sub.add_parser(
        "has-resource",
        help="Exit 0 iff peerswarm.toml under PEERSWARM_ROOT defines RESOURCE.",
    )
    p_res.add_argument("peerswarm_root", type=Path)
    p_res.add_argument("resource_name")

    args = parser.parse_args(argv)
    try:
        if args.command == "has-resource":
            return 0 if peerswarm_has_resource(args.peerswarm_root, args.resource_name) else 1

        if args.command == "exec-with-budget" and args.no_export_admission:
            raise ValueError("exec-with-budget requires export admission")

        existing_mem = _parse_optional_nonneg_int(
            "container_memory_bytes", args.container_memory_bytes
        )
        require_admission = not args.no_export_admission
        plan = plan_wip_memory(
            explicit_memory_limit=args.memory_limit,
            explicit_export_jobs=args.export_jobs,
            existing_container_memory_bytes=existing_mem,
            require_export_admission=require_admission,
            meminfo=args.meminfo,
            membership=args.cgroup_membership,
            cgroup_root=args.cgroup_root,
        )

        if require_admission and plan.export_jobs_clamped:
            print(
                f"WIP coordinator export: clamping CUTEAFD_EXPORT_JOBS="
                f"{plan.requested_export_jobs} -> {plan.effective_export_jobs} "
                f"({plan.clamp_reason})",
                file=sys.stderr,
            )

        if args.command == "plan":
            fields = (
                str(plan.container_limit_bytes),
                format_gib(plan.container_limit_bytes),
                plan.container_limit_source,
                format_gib(plan.host_total_bytes),
                format_gib(plan.host_allocatable_bytes),
                "" if plan.effective_export_jobs is None else str(plan.effective_export_jobs),
                "" if plan.max_safe_workers is None else str(plan.max_safe_workers),
                "1" if plan.export_jobs_clamped else "0",
                _sanitize_field(plan.clamp_reason),
                _sanitize_field(plan.admission_blocked_reason),
            )
            print("|".join(fields))
            return 0

        if args.command == "exec-with-budget":
            cmd = list(args.cmd)
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                raise ValueError("exec-with-budget requires a command after --")
            if plan.effective_export_jobs is None:
                raise ValueError("exec-with-budget requires export admission")
            patched = rewrite_env_arg(cmd, "CUTEAFD_EXPORT_JOBS", str(plan.effective_export_jobs))
            os.execvp(patched[0], patched)
            return 127
    except ValueError as exc:
        print(f"WIP coordinator memory budget: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
