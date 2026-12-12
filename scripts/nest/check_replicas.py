#!/usr/bin/env python3
"""Alert on pinned snapshot files stored on fewer than two distinct SparkNest hosts.

Use --pins for checkout pins, --kept for refs/keep (reads small refs through
the mount), or pass explicit hf:ORG/NAME@SHA or hf-dataset:ORG/NAME@SHA selectors.
Only cluster hosts count toward redundancy. Archive copies are reported
separately. Estimated bytes to reach two hosts count each resolved blob path
once, excluding unknowns and filesystem overhead. Only placement metadata is checked. A recorded replica can still be offline or
corrupt. Exit 1 for single-host or archive-only files, 2 for any unknown coverage, 0 if clean.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path

if __package__:
    from . import pin_revisions as pins
else:
    import pin_revisions as pins


ERRORS = (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired)


def nest(*args):
    result = subprocess.run(["nest", "--json", *args], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"nest {args} failed ({result.returncode})")
    return json.loads(result.stdout)


def selector(text):
    match = re.fullmatch(rf"hf(-dataset)?:({pins.REPO})@([0-9a-f]{{40}})", text)
    if not match:
        raise argparse.ArgumentTypeError("expected hf:ORG/NAME@SHA or hf-dataset:ORG/NAME@SHA (full SHA)")
    dataset, repo, sha = match.groups()
    return ("dataset" if dataset else "model", repo, sha)


def kept(hub, unknown):
    for directory in hub.iterdir():
        prefix, _, slug = directory.name.partition("--")
        if prefix not in ("models", "datasets") or not slug:
            continue
        keep = directory / "refs/keep"
        try:
            keep.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            unknown(keep, exc)
            continue
        for root, _, files in os.walk(keep, onerror=lambda exc: unknown(keep, exc)):
            for name in files:
                path = Path(root, name)
                try:
                    sha = path.read_text().strip()
                    if not pins.FULL_SHA_RE.fullmatch(sha):
                        raise ValueError("invalid revision")
                    yield prefix[:-1], slug.replace("--", "/", 1), sha
                except (ValueError, OSError) as exc:
                    unknown(path, exc)


def audit(hub, revisions, counts, unknown):
    members = {node["name"] for node in nest("cluster", "ls")["nodes"]}

    blobs = set()

    @cache
    def archives():
        try:
            return {store["name"] for store in nest("store", "ls")["stores"]}
        except ERRORS as exc:
            # Avoid retrying a failed archive inventory for every shard.
            unknown("nest store ls", exc)
            return set()

    @cache
    def listing(path):
        # Each shared blobs/xx directory may serve many revisions. Cache errors
        # too, so a failed metadata query doesn't cause one retry per shard.
        try:
            data = nest("ls", str(path))
            if data["path"] != str(path):
                raise ValueError("unexpected listing path")
            entries = {}
            for entry in data["entries"]:
                name = entry["name"]
                if not isinstance(name, str) or not name or "/" in name or name in (".", "..") or name in entries:
                    raise ValueError(f"invalid directory entry {name!r}")
                entries[name] = entry
            return entries
        except ERRORS as exc:
            return f"cannot list {path}: {exc}"

    def check(path, entry):
        seen = set()
        while entry["kind"] == "symlink":
            if path in seen or len(seen) >= 40:
                raise ValueError(f"symlink loop at {path}")
            seen.add(path)
            if not entry["target"]:
                raise ValueError(f"missing symlink target at {path}")
            path = Path(os.path.normpath(path.parent / entry["target"]))
            if not path.is_relative_to(hub) or path == hub:
                raise ValueError(f"target outside hub {path}")
            entries = listing(path.parent)
            if isinstance(entries, str):
                raise ValueError(entries)
            entry = entries.get(path.name)
            if entry is None:
                raise ValueError(f"missing target {path}")
        if entry["kind"] != "regular" or entry["writing_on"] is not None:
            raise ValueError(f"unstable or unsupported file {path}")
        stores = entry["hosts"]
        if not isinstance(stores, list) or not stores:
            raise ValueError(f"no recorded hosts for {path}")
        size = entry["size"]
        if type(size) is not int or size < 0:
            raise ValueError(f"invalid size for {path}")
        hosts = set()
        archived = set()
        for store in stores:
            host = re.sub(r" \(D[0-9]+\)$", "", store)
            if host in members:
                hosts.add(host)
            elif store in archives():
                archived.add(store)
            else:
                raise ValueError(f"unrecognized store {store!r} for {path}")
        return path, hosts, archived, size

    def walk(directory):
        entries = listing(directory)
        if isinstance(entries, str):
            unknown(directory, entries)
            return
        if not entries:
            unknown(directory, "empty directory")
        for name, entry in entries.items():
            path = directory / name
            try:
                if entry["kind"] == "directory":
                    walk(path)
                    continue
                blob, hosts, archived, size = check(path, entry)
                state = "ok" if len(hosts) >= 2 else "single" if hosts else "archive_only"
                counts[state] += 1
                if blob not in blobs:
                    blobs.add(blob)
                    counts["unique_" + state] += 1
                    counts["bytes_" + state] += size
                if state != "ok":
                    source = next(iter(hosts), "-")
                    copies = f" archives={','.join(sorted(archived))}" if archived else ""
                    print(f"{state.upper()} {source} {path} -> {blob} bytes={size}{copies}")
            except ERRORS as exc:
                unknown(path, exc)

    for kind, repo, sha in sorted(revisions):
        snapshot = pins.repo_dir(hub, kind, repo) / "snapshots" / sha
        if not pins.FULL_SHA_RE.fullmatch(sha):
            unknown(snapshot, "unresolved short revision")
        else:
            walk(snapshot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selectors", type=selector, nargs="*")
    parser.add_argument("--pins", action="store_true", help="include checkout pins")
    parser.add_argument("--kept", action="store_true", help="include all refs/keep revisions")
    parser.add_argument("--root", type=Path, default=pins.ROOT, help="checkout for --pins")
    parser.add_argument("--hub", type=Path, default=pins.DEFAULT_HUB, help="mounted HF hub")
    parser.add_argument("--mount", type=Path, default=Path("/mnt/sparknest"))
    args = parser.parse_args(argv)
    if not (args.selectors or args.pins or args.kept):
        parser.error("specify --pins, --kept or explicit selectors")
    revisions = set(args.selectors)
    counts = Counter()

    def unknown(path, reason):
        counts["unknown"] += 1
        print(f"UNKNOWN {path} {reason}", file=sys.stderr)

    try:
        hub = Path("/") / Path(os.path.abspath(args.hub)).relative_to(os.path.abspath(args.mount))
        if (args.pins or args.kept) and not args.hub.is_dir():
            raise ValueError("missing mounted hub")
        if args.pins:
            checkout = pins.identify(pins.collect(args.root), args.hub)
            if not checkout:
                unknown(args.root, "no checkout pins found")
            revisions.update((p.kind, p.repo, p.revision) for p in checkout)
        if args.kept:
            revisions.update(kept(args.hub, unknown))
        if revisions:
            audit(hub, revisions, counts, unknown)
        else:
            unknown(args.hub, "no revisions selected")
    except ERRORS as exc:
        unknown(args.hub, exc)
    for state in ("ok", "single", "archive_only"):
        print(f"unique_{state}={counts['unique_' + state]} bytes_{state}={counts['bytes_' + state]}")
    needed = counts["bytes_single"] + 2 * counts["bytes_archive_only"]
    print(f"revisions={len(revisions)} ok={counts['ok']} single={counts['single']} unknown={counts['unknown']} "
          f"archive_only={counts['archive_only']} needed_bytes={needed}")
    return 2 if counts["unknown"] else int(bool(counts["single"] or counts["archive_only"]))


if __name__ == "__main__":
    sys.exit(main())
