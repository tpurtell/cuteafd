#!/usr/bin/env python3
"""Launch preflight for unconfirmed container teardowns.

A bounded teardown that could not confirm a container's removal records it in
<instances>/<instance>/unconfirmed-containers.json as [{"host", "container", ...}].
Before a launch, run-family.sh runs this with the hosts the launch may use
(raptor plus every Spark it may select):

  - every listed container is re-checked (in parallel, bounded); one that is
    verifiably absent is dropped from its marker under the instance directory's
    flock, with an atomic rewrite, and an emptied marker is deleted;
  - a remaining entry refuses the launch only when its host is one of the
    launch's hosts (fail closed: an entry without a host refuses every launch).
    A failed check (unreachable host, timeout) never counts as absence.

Exit 0 when the launch may go on, 1 with the refusal on stdout.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

MARKER = "unconfirmed-containers.json"
LOCAL_HOST = "raptor"


def container_absent(host: str, container: str) -> bool:
    """True only when docker on `host` answers and lists no such container."""
    query = ["docker", "ps", "-aq", "--filter", f"name=^{container}$"]
    if host == LOCAL_HOST:
        command, seconds = ["timeout", "10", *query], 12
    else:
        command = ["timeout", "15", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, *query]
        seconds = 17
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, timeout=seconds)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0 and not done.stdout.strip()


def read_entries(marker: Path) -> list | None:
    try:
        entries = json.loads(marker.read_text())
    except (OSError, ValueError):
        return None
    return entries if isinstance(entries, list) else None


def entry_key(entry) -> tuple[str, str] | None:
    if not isinstance(entry, dict):
        return None
    host, container = entry.get("host"), entry.get("container")
    if isinstance(host, str) and host and isinstance(container, str) and container:
        return host, container
    return None


def generation(marker: Path) -> tuple | None:
    """Which write of the marker this is: every writer replaces it by rename."""
    try:
        info = marker.stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def prune(marker: Path, absent: set[tuple[str, str]], probed: tuple | None) -> list | None:
    """Drops verified-absent entries from the marker, re-read under the instance
    directory's flock. The verdicts apply only to the generation they were
    probed against: a teardown that rewrote the marker since (possibly with a
    fresh failure for the same container) keeps it whole. Returns what remains
    (None: unreadable)."""
    fd = os.open(marker.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not marker.exists():
            return []
        entries = read_entries(marker)
        if entries is None:
            return None
        if generation(marker) != probed:
            return entries
        remaining = [entry for entry in entries if entry_key(entry) not in absent]
        if not remaining:
            marker.unlink()
        elif len(remaining) != len(entries):
            handle, temporary = tempfile.mkstemp(prefix=f".{MARKER}.", dir=marker.parent)
            try:
                with os.fdopen(handle, "w") as stream:
                    json.dump(remaining, stream, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, marker)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        return remaining
    finally:
        os.close(fd)


def check(instances: Path, hosts: set[str]) -> list[str]:
    """The refusal lines for this launch (empty: it may go on)."""
    markers = sorted(instances.glob(f"*/{MARKER}"))
    probed = {marker: generation(marker) for marker in markers}
    listed = {marker: read_entries(marker) for marker in markers}
    keys = {key for entries in listed.values() for entry in entries or [] if (key := entry_key(entry))}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(16, len(keys)))) as pool:
        verdicts = dict(zip(keys, pool.map(lambda key: container_absent(*key), keys)))
    absent = {key for key, gone in verdicts.items() if gone}
    refusals = []
    for marker in markers:
        instance = marker.parent.name
        remaining = prune(marker, absent, probed[marker])
        if remaining is None:
            refusals.append(f"instance {instance}: unreadable teardown marker {marker}")
            continue
        if not remaining:
            print(f"cleared cleanup marker {marker}: its containers are verifiably gone", file=sys.stderr)
            continue
        cleared = len(listed[marker] or []) - len(remaining)
        if cleared > 0:
            print(f"cleanup marker {marker}: cleared {cleared} verifiably gone container(s)", file=sys.stderr)
        for entry in remaining:
            key = entry_key(entry)
            if key is None:
                refusals.append(f"instance {instance}: malformed entry {json.dumps(entry)} in {marker}")
            elif key[0] in hosts:
                refusals.append(f"instance {instance}: container {key[1]} on host {key[0]} "
                                f"(removal unconfirmed; marker {marker})")
            else:
                print(f"note: instance {instance} has unconfirmed container {key[1]} on host {key[0]}, "
                      "which this launch does not use", file=sys.stderr)
    return refusals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--hosts", required=True, help="comma-separated hosts this launch may use")
    args = parser.parse_args()
    hosts = {host for host in args.hosts.split(",") if host}
    refusals = check(args.instances, hosts) if args.instances.is_dir() else []
    if refusals:
        print("; ".join(refusals))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
