#!/usr/bin/env python3
"""Validate and budget CUTEAFD_EXPORT_MEMORY for coordinator release exports.

CUTEAFD_EXPORT_MEMORY is an opt-in coordinator-only hard memory ceiling
(--memory / --memory-swap in canonical integer bytes, no additional swap)
paired with a conservative heuristic per-phase job throttle:

* Rust phase (dual x86 host-ISA Cargo builds serialized when capped so one
  Cargo scheduler runs at a time):
    cargo_jobs = max(1, min(avail_cpus, 1 + (budget_mib - 410 - 10138) // 2048))
  Empirical basis (single observed release build, not a universal proof):
  cuteafd-daemon peaked at ~9.9 GiB (10138 MiB) inside a 10.3 GiB container
  peak (~410 MiB non-rustc base), with 2 GiB (2048 MiB) budgeted per
  additional rustc job and a 10.5 GiB (10752 MiB) minimum cap.
* Native CMake/Ninja + nested Python AOT export phase:
  Each Python AOT export worker is budgeted at 3072 MiB (matching
  python/tools/lib/_export_jobs.py WORKER_RAM_MIB). Because Ninja can run C
  targets concurrently while multi-worker exporters spawn up to E workers
  (bounded in aggregate by a per-build CUTEAFD_EXPORT_SLOT_DIR while retaining
  host-wide /export-slots admission), both derived C and E are bounded by
  isqrt(max(1, (budget_mib - 410) // 3072)), capped by avail_cpus and
  derived_cargo_jobs, so C * E <= native_slots and both stay monotonic.

Any tighter explicit CUTEAFD_RELEASE_NATIVE_BUILD_JOBS or CUTEAFD_EXPORT_JOBS
is preserved (never widened). This is a hard container ceiling and heuristic
throttle, not a host RAM reservation or an OOM guarantee for unrelated host
workloads.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import sys

BASE_MIB = 410
LARGEST_CRATE_MIB = 10138
RUST_EXTRA_JOB_MIB = 2048
EXPORT_WORKER_MIB = 3072
MIN_CAP_MIB = 10752
MIN_CAP_BYTES = MIN_CAP_MIB * 1024 * 1024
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
_INT_RE = re.compile(r"-?[0-9]+", re.ASCII)


@dataclass(frozen=True)
class ExportMemoryPlan:
    raw: str
    cap_bytes: int
    cap_mib: int
    budget_mib: int
    available_cpus: int
    derived_cargo_jobs: int
    derived_cmake_jobs: int
    derived_export_jobs: int
    effective_cargo_jobs: int
    effective_cmake_jobs: int
    effective_export_jobs: int
    memory_ceiling_bytes: int | None


def parse_memory_cap(raw: str) -> int:
    """Parse a Docker byte size into canonical integer bytes (floor), fail-closed."""
    match = _SIZE_RE.fullmatch(raw)
    if match is None:
        raise ValueError(
            f"CUTEAFD_EXPORT_MEMORY must be a docker size such as 16g or 10.5g: {raw}"
        )
    whole, frac, unit = match.groups()
    if frac is not None and unit in ("", "b", "B"):
        raise ValueError(
            f"CUTEAFD_EXPORT_MEMORY must not use fractional bytes: {raw}"
        )
    if len(whole) > 24:
        raise ValueError(
            f"CUTEAFD_EXPORT_MEMORY exceeds maximum supported byte size: {raw}"
        )
    if frac is not None and len(frac) > 12:
        raise ValueError(
            f"CUTEAFD_EXPORT_MEMORY has too many fractional digits: {raw}"
        )
    multiplier = _UNIT_MULTIPLIERS[unit.lower()]
    if frac is not None:
        scale = 10 ** len(frac)
        scaled = int(whole) * scale + int(frac)
        cap_bytes = (scaled * multiplier) // scale
    else:
        cap_bytes = int(whole) * multiplier
    if cap_bytes > MAX_CAP_BYTES:
        raise ValueError(
            f"CUTEAFD_EXPORT_MEMORY exceeds maximum supported byte size: {raw}"
        )
    if cap_bytes < MIN_CAP_BYTES:
        raise ValueError(
            "CUTEAFD_EXPORT_MEMORY must be at least 10.5g: "
            f"the largest crate needs ~9.9 GiB plus 0.4 GiB base (got {raw})"
        )
    return cap_bytes


def parse_positive_int(name: str, raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    if _POS_INT_RE.fullmatch(raw) is None:
        raise ValueError(f"{name} must be a positive integer: {raw}")
    return int(raw)


def detect_available_cpus(
    *,
    affinity_count: int | None = None,
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int:
    """Return usable CPU count bounded by affinity and visible cgroup CPU quotas."""
    if affinity_count is not None:
        if affinity_count < 1:
            raise ValueError("affinity_count must be positive")
        cpus = affinity_count
    else:
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
        cpus = max(1, cpus)

    try:
        cgroup_text = membership.read_text(encoding="utf-8")
    except FileNotFoundError:
        return cpus
    except OSError:
        return 1

    for line in cgroup_text.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, relative = fields
        rel = Path(relative.lstrip("/"))
        if not controllers:
            mount = cgroup_root
            member = mount if ".." in rel.parts else mount / rel
            for path in (member, *member.parents):
                if path != mount and mount not in path.parents:
                    break
                try:
                    raw = (path / "cpu.max").read_text(encoding="utf-8").strip()
                except FileNotFoundError:
                    continue
                except OSError:
                    return 1
                parts = raw.split()
                if len(parts) != 2:
                    return 1
                quota_s, period_s = parts
                if quota_s == "max":
                    if _POS_INT_RE.fullmatch(period_s) is None:
                        return 1
                    continue
                if _POS_INT_RE.fullmatch(quota_s) is None or _POS_INT_RE.fullmatch(period_s) is None:
                    return 1
                cpus = min(cpus, max(1, int(quota_s) // int(period_s)))
        elif "cpu" in controllers.split(","):
            mount = cgroup_root / "cpu"
            member = mount if ".." in rel.parts else mount / rel
            for path in (member, *member.parents):
                if path != mount and mount not in path.parents:
                    break
                try:
                    quota_s = (path / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip()
                    period_s = (path / "cpu.cfs_period_us").read_text(encoding="utf-8").strip()
                except FileNotFoundError:
                    continue
                except OSError:
                    return 1
                if _INT_RE.fullmatch(quota_s) is None or _POS_INT_RE.fullmatch(period_s) is None:
                    return 1
                quota = int(quota_s)
                if quota == -1:
                    continue
                if quota <= 0:
                    return 1
                cpus = min(cpus, max(1, quota // int(period_s)))
    return max(1, cpus)


def detect_memory_ceiling_bytes(
    *,
    meminfo: Path = Path("/proc/meminfo"),
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Return static host/cgroup memory ceiling (MemTotal + cgroup memory limits)."""
    ceiling: int | None = None
    try:
        meminfo_text = meminfo.read_text(encoding="utf-8")
    except FileNotFoundError:
        meminfo_text = ""
    except OSError:
        return MIN_CAP_BYTES

    if meminfo_text:
        values = [
            line.removeprefix("MemTotal:")
            for line in meminfo_text.splitlines()
            if line.startswith("MemTotal:")
        ]
        if len(values) != 1 or not re.fullmatch(r"\s*[1-9][0-9]*\s+kB\s*", values[0], re.ASCII):
            return MIN_CAP_BYTES
        ceiling = int(values[0].split()[0]) * 1024

    try:
        cgroup_text = membership.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ceiling
    except OSError:
        return MIN_CAP_BYTES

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
            except OSError:
                return MIN_CAP_BYTES
            if raw == "max":
                continue
            if _UINT_RE.fullmatch(raw) is None:
                return MIN_CAP_BYTES
            limit = int(raw)
            ceiling = limit if ceiling is None else min(ceiling, limit)
    return ceiling


def plan_budget(
    raw: str,
    *,
    explicit_native_jobs: str | None = None,
    explicit_export_jobs: str | None = None,
    cpus: int | None = None,
    memory_ceiling_bytes: int | None = None,
    use_host_limits: bool = True,
    meminfo: Path = Path("/proc/meminfo"),
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> ExportMemoryPlan:
    cap_bytes = parse_memory_cap(raw)
    explicit_native = parse_positive_int("CUTEAFD_RELEASE_NATIVE_BUILD_JOBS", explicit_native_jobs)
    explicit_export = parse_positive_int("CUTEAFD_EXPORT_JOBS", explicit_export_jobs)

    if cpus is not None:
        if cpus < 1:
            raise ValueError("cpus must be positive")
        avail_cpus = cpus
    elif use_host_limits:
        avail_cpus = detect_available_cpus(membership=membership, cgroup_root=cgroup_root)
    else:
        avail_cpus = 1

    if memory_ceiling_bytes is not None:
        if memory_ceiling_bytes < 1:
            raise ValueError("memory_ceiling_bytes must be positive")
        ceiling: int | None = memory_ceiling_bytes
    elif use_host_limits:
        ceiling = detect_memory_ceiling_bytes(
            meminfo=meminfo, membership=membership, cgroup_root=cgroup_root
        )
    else:
        ceiling = None

    cap_mib = cap_bytes // (1024 * 1024)
    effective_budget_bytes = cap_bytes if ceiling is None else min(cap_bytes, ceiling)
    budget_mib = effective_budget_bytes // (1024 * 1024)

    rust_by_mem = 1 + (budget_mib - BASE_MIB - LARGEST_CRATE_MIB) // RUST_EXTRA_JOB_MIB
    derived_cargo_jobs = max(1, min(avail_cpus, rust_by_mem))

    native_slots = max(1, (budget_mib - BASE_MIB) // EXPORT_WORKER_MIB)
    native_side = max(1, math.isqrt(native_slots))
    derived_cmake_jobs = max(1, min(avail_cpus, derived_cargo_jobs, native_side))
    derived_export_jobs = max(1, min(avail_cpus, derived_cargo_jobs, native_side))

    effective_cargo_jobs = derived_cargo_jobs
    effective_cmake_jobs = (
        min(explicit_native, derived_cmake_jobs)
        if explicit_native is not None
        else derived_cmake_jobs
    )
    effective_export_jobs = (
        min(explicit_export, derived_export_jobs)
        if explicit_export is not None
        else derived_export_jobs
    )

    return ExportMemoryPlan(
        raw=raw,
        cap_bytes=cap_bytes,
        cap_mib=cap_mib,
        budget_mib=budget_mib,
        available_cpus=avail_cpus,
        derived_cargo_jobs=derived_cargo_jobs,
        derived_cmake_jobs=derived_cmake_jobs,
        derived_export_jobs=derived_export_jobs,
        effective_cargo_jobs=effective_cargo_jobs,
        effective_cmake_jobs=effective_cmake_jobs,
        effective_export_jobs=effective_export_jobs,
        memory_ceiling_bytes=ceiling,
    )


def _add_fixture_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cpus", type=int, default=None)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=None)
    parser.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    parser.add_argument("--cgroup-membership", type=Path, default=Path("/proc/self/cgroup"))
    parser.add_argument("--cgroup-root", type=Path, default=Path("/sys/fs/cgroup"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate")
    p_validate.add_argument("value")

    p_bytes = sub.add_parser("bytes")
    p_bytes.add_argument("value")

    p_docker = sub.add_parser("docker-memory-args")
    p_docker.add_argument("value")

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("value")
    p_plan.add_argument("--native-jobs", default="")
    p_plan.add_argument("--export-jobs", default="")
    _add_fixture_args(p_plan)

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            parse_memory_cap(args.value)
            return 0
        if args.command == "bytes":
            print(parse_memory_cap(args.value))
            return 0
        if args.command == "docker-memory-args":
            cap_bytes = parse_memory_cap(args.value)
            print("--memory")
            print(cap_bytes)
            print("--memory-swap")
            print(cap_bytes)
            return 0
        if args.command == "plan":
            plan = plan_budget(
                args.value,
                explicit_native_jobs=args.native_jobs,
                explicit_export_jobs=args.export_jobs,
                cpus=args.cpus,
                memory_ceiling_bytes=args.memory_ceiling_bytes,
                meminfo=args.meminfo,
                membership=args.cgroup_membership,
                cgroup_root=args.cgroup_root,
            )
            print(
                "\t".join(
                    str(v)
                    for v in (
                        plan.cap_bytes,
                        plan.cap_mib,
                        plan.budget_mib,
                        plan.available_cpus,
                        plan.derived_cargo_jobs,
                        plan.derived_cmake_jobs,
                        plan.derived_export_jobs,
                        plan.effective_cargo_jobs,
                        plan.effective_cmake_jobs,
                        plan.effective_export_jobs,
                    )
                )
            )
            return 0
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
