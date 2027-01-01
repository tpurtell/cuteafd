#!/usr/bin/env python3
"""Validate and resolve the dynamic Spark AOT export container memory cap.

Contract (#1719 RFC §4.2, §6 Claude [NIT 3]):
- No hardcoded 100g cap and no max(24 GiB, ...) floor.
- Refuse fail-closed if live MemAvailable < 32 GiB on the granted exclusive
  Spark, logging the offending host memory state to stderr.
- Unset / empty / "auto": cap = MemAvailable - 8 GiB (no extra swap).
- Explicit Docker size (e.g. 64g, 48.5G, 32768m): clamped to MemAvailable
  (minimum 6 MiB Docker floor), still failing closed if MemAvailable < 32 GiB.
- "off": emit no --memory/--memory-swap flags, while still failing closed if
  MemAvailable < 32 GiB.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

GIB = 1024**3
MIB = 1024**2
MIN_AVAILABLE_BYTES = 32 * GIB
HEADROOM_RESERVE_BYTES = 8 * GIB
MIN_DOCKER_CAP_BYTES = 6 * MIB
MAX_CAP_BYTES = (1 << 63) - 1

_UNIT_MULTIPLIERS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "m": MIB,
    "g": GIB,
    "t": 1024**4,
}
_SIZE_RE = re.compile(r"([1-9][0-9]*)(?:\.([0-9]+))?([bBkKmMgGtT]?)", re.ASCII)
_SUMMARY_KEYS = (
    "MemTotal",
    "MemAvailable",
    "MemFree",
    "Buffers",
    "Cached",
    "Shmem",
    "SwapTotal",
    "SwapFree",
)


def parse_spec(raw: str) -> str:
    """Validate CUTEAFD_SPARK_EXPORT_MEMORY and return canonical spec."""
    text = raw.strip()
    if text == "" or text.lower() == "auto":
        return "auto"
    if text.lower() == "off":
        return "off"
    match = _SIZE_RE.fullmatch(text)
    if match is None:
        raise ValueError(
            "CUTEAFD_SPARK_EXPORT_MEMORY must be auto, off, or a docker size "
            f"such as 64g or 48.5g (got {raw!r})"
        )
    whole, frac, unit = match.groups()
    if frac is not None and unit in ("", "b", "B"):
        raise ValueError(
            f"CUTEAFD_SPARK_EXPORT_MEMORY must not use fractional bytes: {raw!r}"
        )
    if len(whole) > 24:
        raise ValueError(
            f"CUTEAFD_SPARK_EXPORT_MEMORY exceeds maximum supported byte size: {raw!r}"
        )
    if frac is not None and len(frac) > 12:
        raise ValueError(
            f"CUTEAFD_SPARK_EXPORT_MEMORY has too many fractional digits: {raw!r}"
        )
    multiplier = _UNIT_MULTIPLIERS[unit.lower()]
    if frac is not None:
        scale = 10 ** len(frac)
        cap_bytes = ((int(whole) * scale + int(frac)) * multiplier) // scale
    else:
        cap_bytes = int(whole) * multiplier
    if cap_bytes > MAX_CAP_BYTES:
        raise ValueError(
            f"CUTEAFD_SPARK_EXPORT_MEMORY exceeds maximum supported byte size: {raw!r}"
        )
    if cap_bytes < MIN_DOCKER_CAP_BYTES:
        raise ValueError(
            "CUTEAFD_SPARK_EXPORT_MEMORY must be at least 6m "
            f"(got {raw!r})"
        )
    return str(cap_bytes)


def parse_meminfo(meminfo_text: str) -> tuple[int, dict[str, int]]:
    matches = re.findall(r"^MemAvailable:\s+([0-9]+) kB\s*$", meminfo_text, re.M)
    if len(matches) != 1 or len(matches[0]) > 19:
        raise ValueError("cannot establish unique MemAvailable from /proc/meminfo")
    available = int(matches[0]) * 1024
    if available > MAX_CAP_BYTES:
        raise ValueError("MemAvailable exceeds maximum supported byte range")
    fields: dict[str, int] = {}
    for key in _SUMMARY_KEYS:
        m = re.search(rf"^{key}:\s+([0-9]+) kB\s*$", meminfo_text, re.M)
        if m is not None:
            fields[key] = int(m.group(1)) * 1024
    return available, fields


def format_memory_state(fields: dict[str, int]) -> str:
    parts = []
    for key in _SUMMARY_KEYS:
        if key in fields:
            parts.append(f"{key}={fields[key] / GIB:.2f}GiB")
    return " ".join(parts) if parts else "unavailable"


def resolve_against_meminfo(raw_spec: str, meminfo_text: str) -> str:
    """Validate spec, enforce >= 32 GiB MemAvailable, return 'off' or integer bytes."""
    canonical = parse_spec(raw_spec)
    available, fields = parse_meminfo(meminfo_text)
    if available < MIN_AVAILABLE_BYTES:
        state = format_memory_state(fields)
        raise ValueError(
            f"exclusive Spark MemAvailable {available / GIB:.2f}GiB is below "
            f"the 32.00GiB fail-closed floor ({state})"
        )
    if canonical == "off":
        return "off"
    if canonical == "auto":
        cap = available - HEADROOM_RESERVE_BYTES
    else:
        cap = min(int(canonical), available)
    if not MIN_DOCKER_CAP_BYTES <= cap <= MAX_CAP_BYTES:
        raise ValueError(f"resolved Spark container memory cap out of range: {cap}")
    return str(cap)


def describe_spec(raw_spec: str) -> str:
    canonical = parse_spec(raw_spec)
    if canonical == "auto":
        return "auto (MemAvailable - 8 GiB at launch, no extra swap; fail closed < 32 GiB)"
    if canonical == "off":
        return "off (no Docker memory limit; fail closed < 32 GiB)"
    cap_bytes = int(canonical)
    return (
        f"{cap_bytes} bytes ({cap_bytes // MIB} MiB, clamped to MemAvailable at launch, "
        "no extra swap; fail closed < 32 GiB)"
    )


def _read_meminfo(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--spec", default="auto")

    p_desc = sub.add_parser("describe")
    p_desc.add_argument("--spec", default="auto")

    p_check = sub.add_parser("check")
    p_check.add_argument("--spec", default="auto")
    p_check.add_argument("--meminfo", default="/proc/meminfo")

    p_args = sub.add_parser("docker-args")
    p_args.add_argument("--spec", default="auto")
    p_args.add_argument("--meminfo", default="/proc/meminfo")

    args = parser.parse_args()
    try:
        if args.action == "validate":
            print(parse_spec(args.spec))
        elif args.action == "describe":
            print(describe_spec(args.spec))
        elif args.action == "check":
            print(resolve_against_meminfo(args.spec, _read_meminfo(args.meminfo)))
        elif args.action == "docker-args":
            resolved = resolve_against_meminfo(args.spec, _read_meminfo(args.meminfo))
            if resolved != "off":
                print("--memory")
                print(resolved)
                print("--memory-swap")
                print(resolved)
    except (OSError, ValueError) as err:
        print(f"cuteafd release: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
