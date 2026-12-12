#!/usr/bin/env python3
"""Fail fast when a snapshot has files that only an unreachable SparkNest host holds.

  nest-availability.py DIR...

A checkpoint spread across the Sparks keeps some files on one host only. While
that host is down, reading such a file through /mnt/sparknest blocks, so the
launcher's CPU planner (which reads every safetensors header) hangs until its
caller's timeout instead of naming the host (#682). This asks SparkNest which
nodes it cannot reach (`nest status`) and, only when one is down, which hosts
hold each file of the given snapshot directories (`nest ls`, one call per blob
directory). Exit 1 with one line per down host on stdout when some file has no
copy on a reachable host; exit 0 otherwise, including when `nest` is missing,
does not answer, or the directories are not on its mount (nothing to check).
"""

from __future__ import annotations

import collections
import json
import os
import re
import shutil
import subprocess
import sys


def nest_json(*args: str, seconds: int) -> dict | None:
    try:
        done = subprocess.run(["nest", "--json", *args], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=seconds)
        return json.loads(done.stdout) if done.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def host_name(holder: str) -> str:
    """A holder is a host or one of its extra disk stores ("raptor (D3)")."""
    return re.sub(r"\s*\(.*\)$", "", holder)


def unavailable(directories: list[str]) -> list[str]:
    if shutil.which("nest") is None:
        return []
    status = nest_json("status", seconds=20)
    if not isinstance(status, dict):
        return []
    down = {node["name"]: node["error"] for node in status.get("nodes", [])
            if isinstance(node, dict) and node.get("error") and node.get("name")}
    mount = os.path.realpath(status.get("mountpoint") or "/mnt/sparknest")
    if not down:
        return []
    files = {}
    for directory in directories:
        for parent, _, names in os.walk(directory):
            for name in names:
                path = os.path.join(parent, name)
                real = os.path.realpath(path)
                if real.startswith(mount + os.sep):
                    files[real] = path
    by_directory = collections.defaultdict(set)
    for real in files:
        by_directory[os.path.dirname(real)].add(os.path.basename(real))
    stranded = collections.defaultdict(lambda: [0, 0])
    for directory, names in by_directory.items():
        listing = nest_json("ls", directory, seconds=60)
        if not isinstance(listing, dict):
            continue
        for entry in listing.get("entries", []):
            holders = {host_name(h) for h in entry.get("hosts") or []}
            if entry.get("name") in names and holders and holders <= down.keys():
                key = ",".join(sorted(holders))
                stranded[key][0] += 1
                stranded[key][1] += int(entry.get("size") or 0)
    return [f"{count} file(s) ({size / 2**30:.1f} GiB) of {', '.join(directories)} are stored only on {hosts}, "
            f"which SparkNest cannot reach ({'; '.join(down[h] for h in hosts.split(','))}); wait for {hosts} "
            f"or copy them to a reachable host (nest replicate)"
            for hosts, (count, size) in sorted(stranded.items())]


def main() -> int:
    directories = [d for d in sys.argv[1:] if d]
    if not directories:
        print(__doc__.splitlines()[2].strip(), file=sys.stderr)
        return 2
    problems = unavailable(directories)
    if problems:
        print("; ".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
