#!/usr/bin/env python3
"""Prepare an offline placement collector update for review.

Capture each host with inventory --checkout ROOT > HOST.inventory.
Inventory uses only the standard library and Git. On older hosts stream
this reviewed script into python3 -IB - inventory --checkout ROOT. Pass
the directory of trusted observations and a full target commit to pack.
The tar contains ROLLOUT.json and one copy of each changed collector file
under files/. Prefer a coordinated clean checkout update to applying files.
Verify regenerates the tar byte for byte without extracting it. Neither an
inventory nor a verified package can replace fresh seed readiness reports.

For a rollout during a placement transition, pass --current-builds BUILDS
to both pack and verify on the coordinator. This binds both current links
and INPUTS.json digests to the target SparkInfer pin. Recheck immediately
before rollout. This observation does not lock or change the stores.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent.parent.parent

COLLECTOR = "scripts/lib/placement_groups/preflight.py"
PATHS = "scripts/lib/cuteafd_paths.py"
# The observed checkout may predate the manifest pin. Never import its
# collector to decide which files to observe. The packer checks this list
# against the reviewed collector before accepting any host observations.
NEST_KACHE = "scripts/lib/cache_gc_nest_kache.py"
FILES = sorted([NEST_KACHE, COLLECTOR, PATHS, "scripts/build/placement-parity-archives.json",
                "scripts/dev/cache-gc", "scripts/dev/prune-placement-inputs",
                "scripts/lib/cache_gc_host_agent.py", "scripts/lib/cache_gc_multihost.py"])
CONFIG = "peerswarm.toml"


def git(root, *args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)


def inventory(root):
    if Path(git(root, "rev-parse", "--show-toplevel").decode().rstrip("\n")) != root:
        raise ValueError("inventory requires the checkout root")
    head = git(root, "rev-parse", "HEAD")
    files = {}
    for name in [*FILES, CONFIG]:
        path = root / name
        if name == NEST_KACHE:
            try:
                path.lstat()
            except FileNotFoundError:
                continue  # The packer verifies absence against the observed commit.
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"indirect or non-file path {path}")
        with path.open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if git(root, "rev-parse", "HEAD") != head:
        raise ValueError("checkout changed during inspection")
    return dict(host=socket.gethostname().split(".")[0], head=head.decode().strip(), files=files)


def snapshot(root, commit, gate, *, baseline=False):
    gate.require(re.fullmatch("[0-9a-f]{40}", commit), "expected full commit")
    gate.require(git(root, "cat-file", "-t", commit) == b"commit\n", f"expected commit {commit}")
    data = {}
    modes = {}
    for line in git(root, "ls-tree", commit, "--", *FILES).decode().splitlines():
        meta, name = line.split("\t")
        mode, kind, oid = meta.split()
        gate.require(kind == "blob" and mode in ("100644", "100755"), f"unexpected mode for {name}")
        data[name] = git(root, "cat-file", "blob", oid)
        modes[name] = int(mode, 8) & 0o777
    required = [name for name in FILES if not (baseline and name == NEST_KACHE and name not in data)]
    gate.require(sorted(data) == required, f"incomplete collector at {commit}")
    return data, modes, {name: gate.digest(raw) for name, raw in data.items()}


def current_pair(root, target, builds, gate):
    from scripts.lib.placement_publications import STORES, recorded_fingerprint

    lock = gate.load(git(root, "show", target + ":third_party/sparkinfer.lock.json"))
    gate.require(re.fullmatch("[0-9a-f]{40}", lock["revision"])
                 and re.fullmatch("[0-9a-f]{64}", lock["source_tree_sha256"]), "invalid target lock")
    stores = [builds.resolve(strict=True) / name for name in STORES.values()]
    observed = {}
    for store in stores:
        link = store / "current"
        pointer = link.lstat()
        dest = link.readlink()
        publication = link.parent / dest
        gate.require(publication.resolve(strict=True) == publication and publication.parent == store,
                     f"indirect or external publication in {store}")
        inputs = publication / "INPUTS.json"
        gate.require(inputs.resolve(strict=True) == inputs and inputs.is_file(), f"invalid publication in {store}")
        observed[store] = (dest, inputs, pointer, inputs.stat())

    result = {}
    for store, (dest, inputs, pointer, _) in observed.items():
        fp = recorded_fingerprint(inputs.parent)
        gate.require(fp and fp["sparkinfer_revision"] == lock["revision"]
                     and fp["source_tree_sha256"] == lock["source_tree_sha256"]
                     and re.fullmatch("[0-9a-f]{40}", fp["engine_commit"] or ""),
                     f"{store.name}: current publication differs from target lock or lacks engine commit")
        result[store.name] = dict(link=str(dest), link_ctime_ns=pointer.st_ctime_ns,
                                  engine_commit=fp["engine_commit"],
                                  inputs_sha256=gate.file_sha(inputs))
    gate.require(len({row["engine_commit"] for row in result.values()}) == 1, "mixed current engine commits")

    def identity(info):
        return info.st_dev, info.st_ino, info.st_ctime_ns

    for store, (dest, inputs, pointer, before) in observed.items():
        link = store / "current"
        gate.require(link.readlink() == dest and identity(link.lstat()) == identity(pointer)
                     and inputs.resolve(strict=True) == inputs and identity(inputs.stat()) == identity(before),
                     f"{store.name}: current changed during inspection")
    return dict(revision=lock["revision"], source_tree_sha256=lock["source_tree_sha256"], stores=result)


def package(root, target, directory, builds=None):
    from scripts.lib.placement_groups import preflight as gate

    data, modes, expected = snapshot(root, target, gate)
    pins = {**gate.GC_FILES, COLLECTOR: gate.file_sha(Path(gate.__file__)), PATHS: gate.file_sha(ROOT / PATHS)}
    gate.require(sorted(pins) == FILES, "inventory differs from reviewed file list")
    gate.require(all(expected[k] == v for k, v in pins.items()), "target differs from reviewed collector")
    hosts = gate.required_hosts()
    paths = sorted(directory.glob("*.inventory"))
    gate.require({p.name for p in paths} == {h + ".inventory" for h in hosts}, "incomplete or unknown fleet")
    plans = {}
    baselines = {}
    payload = set()
    for path in paths:
        host = path.stem
        row = gate.load(path.read_bytes())
        gate.require(row["host"] == host, f"wrong inventory for {host}")
        head = row["head"]
        if head not in baselines:
            _, old_modes, old = snapshot(root, head, gate, baseline=True)
            baselines[head] = (old_modes, old)
        old_modes, old = baselines[head]
        files = row["files"]
        gate.require({k: v for k, v in files.items() if k != CONFIG} == old, f"{host}: modified collector")
        gate.require(re.fullmatch("[0-9a-f]{64}", files[CONFIG]), f"{host}: invalid configuration digest")
        changed = [name for name in FILES if old.get(name) != expected[name] or old_modes[name] != modes[name]]
        plans[host] = dict(head=head, preserve_config_sha256=files[CONFIG], update=changed)
        payload.update(changed)
    manifest = dict(schema=1, target=target, seed_ready=False, hosts=plans, files=expected,
                    modes=modes, baselines={head: files for head, (_, files) in baselines.items()})
    if builds is not None:
        manifest["current"] = current_pair(root, target, builds, gate)
    raw = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        entries = [("ROLLOUT.json", raw, 0o644)]
        entries.extend(("files/" + name, data[name], modes[name]) for name in sorted(payload))
        for name, content, mode in entries:
            info = tarfile.TarInfo(name)
            info.mode, info.size = mode, len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue(), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    inspect = commands.add_parser("inventory")
    inspect.add_argument("--checkout", type=Path, required=True)
    for action in ("pack", "verify"):
        command = commands.add_parser(action)
        command.add_argument("--target", required=True)
        command.add_argument("--inventories", type=Path, required=True)
        command.add_argument("--current-builds", type=Path, help="bind the coordinator's current publication pair")
        command.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "inventory":
            print(json.dumps(inventory(args.checkout.absolute()), sort_keys=True))
            return
        sys.path.insert(0, str(ROOT))
        raw, manifest = package(ROOT, args.target, args.inventories, args.current_builds)
        if args.action == "pack":
            with args.archive.open("xb") as stream:
                stream.write(raw)
        else:
            if args.archive.read_bytes() != raw:
                raise ValueError("rollout package differs from reviewed inputs")
        updates = sorted(h for h, plan in manifest["hosts"].items() if plan["update"])
        print(json.dumps(dict(target=args.target, sha256=hashlib.sha256(raw).hexdigest(),
                              updates=updates, seed_ready=False)))
    except (OSError, ValueError, TypeError, LookupError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
