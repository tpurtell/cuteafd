#!/usr/bin/env python3
"""Fail fast when a snapshot has files that only an unreachable SparkNest host holds.

  nest-availability.py DIR...

A checkpoint spread across the Sparks keeps some files on one host only. While
that host is down, reading such a file through /mnt/sparknest blocks, so the
launcher's CPU planner (which reads every safetensors header) hangs until its
caller's timeout instead of naming the host (#682). This asks SparkNest which
nodes it cannot reach (`nest status`) and, only when one is down, which hosts
hold each file of the given snapshot directories (`nest ls`, one call per blob
directory).

Exit 0: the snapshots are not on SparkNest (or there is no `nest`), or every
file has a copy on a reachable host. Exit 1, with the reason on stdout: some
file is held only by down hosts, or availability is unknown for a snapshot on
SparkNest (status or a listing failed, or the mount did not answer). Every step
shares one deadline (CUTEAFD_NEST_CHECK_SECONDS, default 60): the directory walk
runs in a daemon thread, so a hung mount cannot hang the launcher.
"""

from __future__ import annotations

import collections
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

DEADLINE = time.monotonic() + float(os.environ.get("CUTEAFD_NEST_CHECK_SECONDS", "60"))


class Unknown(Exception):
    """Availability cannot be established."""


def remaining() -> float:
    left = DEADLINE - time.monotonic()
    if left <= 0:
        raise Unknown("the check ran out of time")
    return left


def nest_json(*args: str) -> dict:
    command = " ".join(["nest", *args])
    try:
        done = subprocess.run(["nest", "--json", *args], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=remaining())
    except subprocess.TimeoutExpired:
        raise Unknown(f"`{command}` did not answer in time") from None
    except OSError as error:
        raise Unknown(f"`{command}` failed: {error}") from None
    if done.returncode != 0:
        tail = (done.stderr.strip().splitlines() or [f"exit status {done.returncode}"])[-1]
        raise Unknown(f"`{command}` failed: {tail}")
    try:
        answer = json.loads(done.stdout)
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        raise Unknown(f"`{command}` returned no JSON object")
    return answer


def bounded(what: str, work):
    """`work()` in a daemon thread, abandoned at the deadline (a blocked FUSE
    call cannot be interrupted, but it no longer holds the launcher)."""
    result: list = []
    errors: list = []

    def run():
        try:
            result.append(work())
        except BaseException as error:  # reported to the caller
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(remaining())
    if thread.is_alive():
        raise Unknown(f"{what} did not answer in time")
    if errors:
        raise Unknown(f"{what} failed: {errors[0]}")
    return result[0]


def host_name(holder: str) -> str:
    """A holder is a host or one of its extra disk stores ("raptor (D3)")."""
    return re.sub(r"\s*\(.*\)$", "", holder)


def under(path: str, mount: str) -> bool:
    return path == mount or path.startswith(mount + os.sep)


def resolve(directories: list[str], mount: str) -> dict[str, str]:
    """Each file's resolved path on the mount (walked and resolved through FUSE)."""
    files = {}

    def unreadable(error: OSError):
        raise error  # a partial walk would hide files: availability is unknown

    for directory in directories:
        for parent, _, names in os.walk(directory, onerror=unreadable):
            for name in names:
                real = os.path.realpath(os.path.join(parent, name))
                if under(real, mount):
                    files[real] = name
    return files


def problems(directories: list[str]) -> list[str]:
    if shutil.which("nest") is None:
        return []
    # The launcher passes resolved snapshot paths: no mount access to decide.
    fallback = os.path.realpath(os.environ.get("CUTEAFD_NAMESPACE_ROOT") or "/mnt/sparknest")
    on_nest = [d for d in directories if under(d, fallback)]
    down: dict[str, str] = {}
    try:
        status = nest_json("status")
        mount = os.path.realpath(status.get("mountpoint") or fallback)
        on_nest = [d for d in directories if under(d, mount)]
        if not on_nest:
            return []
        down = {node["name"]: node["error"] for node in status.get("nodes", [])
                if isinstance(node, dict) and node.get("error") and node.get("name")}
        if not down:
            return []
        files = bounded(f"reading {', '.join(on_nest)} on {mount}", lambda: resolve(on_nest, mount))
        by_directory = collections.defaultdict(set)
        for real in files:
            by_directory[os.path.dirname(real)].add(os.path.basename(real))
        stranded = collections.defaultdict(lambda: [0, 0])
        for directory, names in sorted(by_directory.items()):
            try:
                listing = nest_json("ls", directory)
            except Unknown as error:
                raise Unknown(f"{error}, so {len(names)} file(s) in {directory} may be held only by "
                              f"{', '.join(sorted(down))}") from None
            listed = set()
            for entry in listing.get("entries", []):
                listed.add(entry.get("name"))
                holders = {host_name(h) for h in entry.get("hosts") or []}
                if entry.get("name") in names and holders and holders <= down.keys():
                    key = ",".join(sorted(holders))
                    stranded[key][0] += 1
                    stranded[key][1] += int(entry.get("size") or 0)
            # A walked file the listing omits has no known holder: not available (#692).
            omitted = sorted(names - listed)
            if omitted:
                raise Unknown(f"`nest ls {directory}` did not list {len(omitted)} walked file(s) "
                              f"({', '.join(omitted[:3])}{', ...' if len(omitted) > 3 else ''}), "
                              f"so they may be held only by {', '.join(sorted(down))}")
    except Unknown as error:
        if not on_nest:
            return []
        down_note = f" ({', '.join(f'{h}: {e}' for h, e in sorted(down.items()))})" if down else ""
        return [f"SparkNest availability of {', '.join(on_nest)} is unknown: {error}{down_note}"]
    return [f"{count} file(s) ({size / 2**30:.1f} GiB) of {', '.join(on_nest)} are stored only on {hosts}, "
            f"which SparkNest cannot reach ({'; '.join(down[h] for h in hosts.split(','))}); wait for {hosts} "
            f"or copy them to a reachable host (nest replicate)"
            for hosts, (count, size) in sorted(stranded.items())]


def main() -> int:
    directories = [os.path.abspath(d) for d in sys.argv[1:] if d]
    if not directories:
        print("usage: nest-availability.py DIR...", file=sys.stderr)
        return 2
    found = problems(directories)
    sys.stdout.write("; ".join(found) + ("\n" if found else ""))
    sys.stdout.flush()
    # A walk abandoned on a hung mount must not hold the exit.
    os._exit(1 if found else 0)


if __name__ == "__main__":
    sys.exit(main())
