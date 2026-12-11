#!/usr/bin/env python3
"""Resolve one managed ephemeral Docker cap from measured MemAvailable."""
from pathlib import Path
import re
import sys

MAX_BYTES = (1 << 63) - 1
MIN_BYTES = 6 * 1024**2  # Docker's minimum hard-memory-limit value.
SIZE = re.compile(r"([1-9][0-9]{0,23})(?:\.([0-9]{1,12}))?([bBkKmMgGtT]?)", re.ASCII)


def resolve_cap(requested: str, meminfo: str) -> int:
    matches = re.findall(r"^MemAvailable:\s+([0-9]+) kB\s*$", meminfo, re.M)
    if len(matches) != 1 or len(matches[0]) > 19:
        raise ValueError("cannot establish unique MemAvailable")
    available = int(matches[0]) * 1024
    if not MIN_BYTES <= available <= MAX_BYTES:
        raise ValueError("MemAvailable is outside supported container-cap range")
    if not requested:
        return available
    value = SIZE.fullmatch(requested)
    if not value:
        raise ValueError("invalid explicit Docker memory cap")
    whole, frac, unit = value.groups()
    if frac and unit in ("", "b", "B"):
        raise ValueError("fractional byte cap is unsupported")
    multiplier = 1024 ** {"": 0, "b": 0, "k": 1, "m": 2, "g": 3, "t": 4}[unit.lower()]
    scale = 10 ** len(frac or "")
    cap = (int(whole) * scale + int(frac or "0")) * multiplier // scale
    if not MIN_BYTES <= cap <= available:
        raise ValueError("explicit Docker memory cap exceeds measured headroom or is too small")
    return cap


if __name__ == "__main__":
    try:
        print(resolve_cap(sys.argv[1], Path(sys.argv[2]).read_text()))
    except (OSError, ValueError) as err:
        print(f"PeerSwarm ephemeral memory admission refused: {err}", file=sys.stderr)
        sys.exit(2)
