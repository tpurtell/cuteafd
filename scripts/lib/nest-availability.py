#!/usr/bin/env python3
"""Fail fast when a snapshot has files that no reachable fabric host holds.

  nest-availability.py DIR...

A checkpoint spread across the Sparks keeps some files on one host only. While
that host is down, reading such a file through /mnt/sparknest blocks, so the
launcher's CPU planner (which reads every safetensors header) hangs until its
caller's timeout instead of naming the host (#682). A file held only off the
fabric (the eyrie or aviary archive, the scratch store, or 10 GbE off-fabric hosts like
maxq) is read at archive speed (about 240 MB/s from
eyrie), so the push load misses the coordinator's readiness deadline and the
launch looks like a hang (#694). Every file needs a copy on a reachable fabric
host: one `nest status` names as on the fabric (`offgrid` false), which are the
Sparks and raptor. This asks SparkNest which nodes are down and which are on
the fabric (`nest status`), and which hosts hold each file of the given
snapshot directories (`nest ls`, one call per blob directory).

Exit 0: the snapshots are not on SparkNest (or there is no `nest`), or every
file has a copy on a reachable fabric host. Exit 1, with the reason on stdout:
some file is held only by down hosts; some file has no reachable fabric copy,
only off-fabric ones (listed with its size, any down fabric host that also
holds it, and the `nest replicate` command that gives it a fabric copy); or availability is unknown for a snapshot on SparkNest (status or a
listing failed or was malformed, a listing omitted a file or named no holder, a
holder's fabric membership is not reported, or the mount did not answer). Every finding is
reported: an unknown file never hides the confirmed ones. Every step shares one
deadline (CUTEAFD_NEST_CHECK_SECONDS, default 60): the directory walk runs in a
daemon thread, so a hung mount cannot hang the launcher.
"""

from __future__ import annotations

import collections
import json
import os
import re
import shlex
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


def listing_entries(directory: str, listing: dict) -> list[tuple[str, set[str], int]]:
    """(name, holder hosts, size) of each entry of a `nest ls --json` answer, checked whole: a
    malformed answer is unknown for its directory, never misread or raised past the caller."""
    entries = listing.get("entries")
    if not isinstance(entries, list):
        raise Unknown(f"`nest ls {directory}` returned no entries list")
    parsed = []
    for entry in entries:
        hosts = entry.get("hosts") if isinstance(entry, dict) else None
        size = entry.get("size") if isinstance(entry, dict) else None
        if (not isinstance(entry, dict) or not isinstance(entry.get("name"), str)
                or not (hosts is None or isinstance(hosts, list) and all(isinstance(h, str) for h in hosts))
                or not (size is None or isinstance(size, int) and not isinstance(size, bool) and size >= 0)):
            raise Unknown(f"`nest ls {directory}` returned a malformed entry: {str(entry)[:120]}")
        parsed.append((entry["name"], {host_name(h) for h in hosts or []}, size or 0))
    return parsed


def status_nodes(status: dict) -> dict[str, dict]:
    """Each node of a `nest status --json` answer by name, checked whole like `listing_entries`: a
    malformed node list makes the whole check unknown, never misread or raised past the caller. A
    node may omit `offgrid` (its fabric membership is then unreported); a present one is a bool."""
    nodes = status.get("nodes")
    if not isinstance(nodes, list):
        raise Unknown("`nest status` returned no nodes list")
    parsed: dict[str, dict] = {}
    for node in nodes:
        name = node.get("name") if isinstance(node, dict) else None
        number = node.get("node") if isinstance(node, dict) else None
        if (not isinstance(node, dict) or not isinstance(name, str) or not name or "\0" in name or name in parsed
                or not (node.get("error") is None or isinstance(node["error"], str))
                or not ("offgrid" not in node or isinstance(node["offgrid"], bool))
                or not (number is None or isinstance(number, int) and not isinstance(number, bool))):
            raise Unknown(f"`nest status` returned a malformed node: {str(node)[:120]}")
        parsed[name] = node
    return parsed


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


# A blob this small goes to the launching host (raptor): config, tokenizer and index files.
SMALL_BYTES = 1 << 30


def replicate_commands(blobs: list[tuple[str, int, str]], targets: list[str], local: str | None) -> list[str]:
    """One `nest replicate` per (path, size, note) blob: large ones spread evenly over the fabric
    hosts other than the launching host, small ones to the launching host (as #665 placed
    Inkling MXFP8). The note follows the size."""
    spread = [h for h in targets if h != local] or targets
    load = dict.fromkeys(spread, 0)
    commands = []
    for path, size, note in sorted(blobs, key=lambda blob: (-blob[1], blob[0])):
        if local in targets and size < SMALL_BYTES:
            host = local
        else:
            host = min(spread, key=lambda h: (load[h], spread.index(h)))
            load[host] += size
        commands.append(f"nest replicate --hosts {host} {shlex.quote(path)}  # {size / 2**30:.1f} GiB{note}")
    return commands


def problems(directories: list[str]) -> list[str]:
    if shutil.which("nest") is None:
        return []
    # The launcher passes resolved snapshot paths: no mount access to decide.
    fallback = os.path.realpath(os.environ.get("CUTEAFD_NAMESPACE_ROOT") or "/mnt/sparknest")
    on_nest = [d for d in directories if under(d, fallback)]
    down: dict[str, str] = {}
    try:
        status = nest_json("status")
        mountpoint = status.get("mountpoint")
        # A NUL would make realpath raise ValueError rather than Unknown.
        if not (mountpoint is None or isinstance(mountpoint, str) and "\0" not in mountpoint):
            raise Unknown(f"`nest status` returned a malformed mountpoint: {mountpoint!r:.120}")
        mount = os.path.realpath(mountpoint or fallback)
        on_nest = [d for d in directories if under(d, mount)]
        if not on_nest:
            return []
        nodes = status_nodes(status)
        down = {name: node["error"] for name, node in nodes.items() if node.get("error")}
        # Only a node `nest status` reports as on the fabric counts; a holder it does not name
        # is an archive store (scratch). A node without `offgrid` is unknown.
        fabric = {name for name, node in nodes.items() if node.get("offgrid") is False}
        unclassified = {name for name, node in nodes.items() if not isinstance(node.get("offgrid"), bool)}
        local = next((name for name, node in nodes.items() if node.get("node") == status.get("me")), None)
        at_risk = (f"may be held only by {', '.join(sorted(down))}" if down
                   else "may have no copy on a fabric host")
        files = bounded(f"reading {', '.join(on_nest)} on {mount}", lambda: resolve(on_nest, mount))
        by_directory = collections.defaultdict(set)
        for real in files:
            by_directory[os.path.dirname(real)].add(os.path.basename(real))
        stranded = collections.defaultdict(lambda: [0, 0])
        # (path, size, reachable holders, down fabric holders)
        off_fabric: list[tuple[str, int, set[str], set[str]]] = []
        undecided: list[str] = []
        # A file whose holders are unknown refuses too, but is reported beside the confirmed
        # findings rather than instead of them, so the operator still gets every fix.
        unknown: list[str] = []
        pending = sorted(by_directory.items())
        for index, (directory, names) in enumerate(pending):
            try:
                entries = listing_entries(directory, nest_json("ls", directory))
            except Unknown as error:
                unknown.append(f"{error}, so {len(names)} file(s) in {directory} {at_risk}")
                unchecked = sum(len(rest) for _, rest in pending[index + 1:])
                if unchecked and time.monotonic() >= DEADLINE:
                    unknown.append(f"the check ran out of time, so {unchecked} more file(s) {at_risk}")
                    break
                continue
            listed = set()
            for name, holders, size in entries:
                listed.add(name)
                if name not in names:
                    continue
                reachable = holders - down.keys()
                if not holders:
                    undecided.append(name)  # no known holder: not available (#692)
                elif not reachable:
                    key = ",".join(sorted(holders))
                    stranded[key][0] += 1
                    stranded[key][1] += size
                elif reachable & fabric:
                    continue
                elif reachable & unclassified:
                    undecided.append(name)
                else:
                    off_fabric.append((os.path.join(directory, name), size, reachable,
                                       holders & down.keys() & fabric))
            # A walked file the listing omits has no known holder: not available (#692).
            omitted = sorted(names - listed)
            if omitted:
                unknown.append(f"`nest ls {directory}` did not list {len(omitted)} walked file(s) "
                               f"({', '.join(omitted[:3])}{', ...' if len(omitted) > 3 else ''}), "
                               f"so they {at_risk}")
        if undecided:
            undecided.sort()
            unknown.append(f"SparkNest does not say whether {len(undecided)} file(s) "
                           f"({', '.join(undecided[:3])}{', ...' if len(undecided) > 3 else ''}) "
                           f"have a copy on a fabric host")
    except Unknown as error:
        if not on_nest:
            return []
        stranded, off_fabric, unknown = {}, [], [str(error)]
    down_note = f" ({', '.join(f'{h}: {e}' for h, e in sorted(down.items()))})" if down else ""
    found = [f"{count} file(s) ({size / 2**30:.1f} GiB) of {', '.join(on_nest)} are stored only on {hosts}, "
             f"which SparkNest cannot reach ({'; '.join(down[h] for h in hosts.split(','))}); wait for {hosts} "
             f"or copy them to a reachable host (nest replicate)"
             for hosts, (count, size) in sorted(stranded.items())]
    if off_fabric:
        total = sum(size for _, size, _, _ in off_fabric)
        holders = sorted(set().union(*(reachable for _, _, reachable, _ in off_fabric)))
        # A copy on a down fabric host does not count, but bringing that host back may avoid
        # replicating: name it.
        parked = sorted(set().union(*(fabric_down for _, _, _, fabric_down in off_fabric)))
        parked_note = (f". {sum(1 for *_, d in off_fabric if d)} of them also have a copy on {', '.join(parked)}, "
                       f"which SparkNest cannot reach: bringing {', '.join(parked)} back avoids replicating those. "
                       f"Otherwise" if parked else ";")
        targets = sorted(fabric - down.keys(), key=lambda h: (h != local, nodes[h].get("node") or 0, h))
        blobs = [(p, s, f", also on unreachable {', '.join(sorted(d))}" if d else "") for p, s, _, d in off_fabric]
        fix = (["give each a fabric copy, then relaunch:"]
               + [f"  {line}" for line in replicate_commands(blobs, targets, local)]
               if targets else ["no fabric host is reachable to copy them to"])
        found.append("\n".join(
            [f"{len(off_fabric)} file(s) ({total / 2**30:.1f} GiB) of {', '.join(on_nest)} have no reachable copy "
             f"on a fabric host (a Spark or raptor), only on {', '.join(holders)}: the load would read them at "
             f"archive speed and miss the readiness deadline{parked_note} {fix[0]}"]
            + fix[1:]))
    found += [f"SparkNest availability of {', '.join(on_nest)} is unknown: {reason}{down_note}" for reason in unknown]
    return found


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
