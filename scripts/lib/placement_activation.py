"""Coordinator for paired grouped placement. Only land-pr calls the mutating operations."""
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile

if __package__:
    from . import placement_switch as switch
    from .placement_groups import assembly, declarations, selection, sources, store, toolchain
    from .placement_groups.identity import canonical, hexdigest, parse, xxh128
else:
    import placement_switch as switch
    from placement_groups import assembly, declarations, selection, sources, store, toolchain
    from placement_groups.identity import canonical, hexdigest, parse, xxh128

ROOT = Path(__file__).resolve().parents[2]


def candidate(args, fingerprints, head):
    """Rebind reviewed production declarations and compare every assembled byte, including PMUL."""
    # The plan anchors the discovery and offline directories. Refuse symlinks
    # anywhere in this path, just as the offline store does for its roots.
    plan = Path(args.placement_plan).absolute()
    if plan.resolve(strict=True) != plan:
        raise ValueError("placement plan requires a canonical path without symlinks")
    doc = switch.read(plan, args.plan_xxh128)
    offline = runpy.run_path(str(ROOT / "scripts/build/placement-offline.py"))
    raw = doc["declarations_json"].encode()
    declared = offline["reviewed"](raw, doc["declarations_xxh128"])
    discovery = runpy.run_path(str(ROOT / "scripts/build/placement-discovery-inputs.py"))
    trees = sources.snapshot(ROOT)
    evidence = discovery["validate"](plan.parent / "discovery", trees, args.discovery_sha256)
    if canonical(declarations.generate(trees, evidence)) != raw:
        raise ValueError("production declarations do not match the pinned discovery evidence")
    locked = parse((ROOT / "scripts/build/placement-toolchain.lock.json").read_bytes())
    if locked != declared["toolchain"] or locked["build_kind"] != "development":
        raise ValueError("placement activation requires the pinned development compiler")
    offline["attach_receipts"](declared, doc["receipts_json"].encode(), doc["receipts_xxh128"])
    if declared.pop("layout") != doc["selection"]["layout"] or doc["schema"] != 1 or set(doc) != {
            "schema", "selection", "declarations_json", "declarations_xxh128", "receipts_json", "receipts_xxh128"}:
        raise ValueError("invalid production plan")
    declared["selection"] = doc["selection"]
    selected, groups = offline["bind"](declared, False)
    if offline["bind"](declared, False, trees=sources.snapshot(ROOT, commit=head)) != (selected, groups):
        raise ValueError("working placement inputs differ from the landed tree")
    packets = (Path(args.pmul_root), Path(args.pmul_worker))
    if not selected.pmul_aot_inputs or selected.pmul_aot_inputs != selection.pmul(*packets):
        raise ValueError("both pinned PMUL packets and the worker union are required")
    source = plan.parent / "placement-offline"
    snapshot = store.read(source, selected, groups, args.receipt_xxh128)
    if snapshot.receipt_bytes > store.BUDGET:
        raise ValueError("placement receipt budget exceeded")
    fragments, _ = store._load_groups(source, groups)
    files, empty = assembly.assemble(selected, fragments, packets, ROOT)
    header = switch.read(snapshot.directory / "SET.json", args.receipt_xxh128)
    if files != snapshot.files or sorted(set(empty)) != header["empty"]:
        raise ValueError("staged planner views differ from independent assembly")
    if offline["bind"](declared, False) != (selected, groups):
        raise ValueError("placement sources changed during verification")
    return source, dict(schema=1, head=hexdigest(head, 40), set=snapshot.directory.name, receipt=hexdigest(args.receipt_xxh128),
                        plan=hexdigest(args.plan_xxh128), discovery=hexdigest(args.discovery_sha256, 64),
                        selection=selected.selection_xxh128,
                        toolchain=toolchain.host_identity(ROOT, locked, "development"),
                        pmul=selected.pmul_aot_inputs, fingerprints=fingerprints)


def remote(host, command, payload=None):
    """Use the same checked bytes on both hosts. Never import a remote checkout."""
    modules = (ROOT / "scripts/lib/placement_groups/identity.py", ROOT / "scripts/lib/placement_switch.py")
    script = "\n".join(path.read_text() for path in modules)
    argv = [host.transport.python, "-I", "-", str(host.builds), command, canonical(payload).decode()]
    result = host.transport.run(argv, script)
    if result.returncode:
        raise ValueError(f"{host.name} placement {command} failed: {result.stderr[-350:]}")
    return parse(result.stdout.encode())


def stage(hosts, source, doc):
    """Send exactly this release's closure, never the rest of a private cache."""
    token = xxh128(canonical(doc))
    header = switch.read(source / "placement-sets/sets" / doc["set"] / "SET.json", doc["receipt"])
    with tempfile.TemporaryDirectory(dir=source.parent) as scratch:
        folder = Path(scratch)
        for name, _, _ in [*switch.members(header), ("placement-sets/sets/" + doc["set"], None, None)]:
            # Hard links exist only in the private transfer bundle. Both
            # transports copy bytes and the installer rejects linked files.
            shutil.copytree(source / name, folder / name, symlinks=True, copy_function=os.link)
        releases = switch.directory(folder, "placement-sets/releases", create=True)
        (releases / token).write_bytes(canonical(doc))
        for host in hosts:
            incoming = remote(host, "scratch")
            request = dict(release=token, stage=incoming)
            try:
                host.transport.copy(folder, Path(incoming) / "bundle",
                                    transfer_lock=host.builds / "placement-sets/.activation.lock")
                if remote(host, "install", request) != doc:
                    raise ValueError(f"incorrect placement release on {host.name}")
            finally:
                try:
                    remote(host, "discard", request)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    # The next serialized scratch allocation reclaims the journal.
                    logging.warning("%s placement scratch cleanup deferred: %s", host.name, error)
    return token


def transaction(states, head, token, resume):
    """Every observed state must be the predecessor or an exact prefix of this transaction."""
    advanced = [s for s in states if s and s["head"] == head]
    if advanced:
        if not resume:
            raise ValueError("existing placement transaction requires --resume-promotion")
        prior = advanced[0]["prior"]
    else:
        prior = states[0]["release"] if states[0] else None
    tx = dict(schema=1, head=hexdigest(head, 40), prior=prior, release=hexdigest(token))
    for state in states:
        switch.successor(state, tx, "prepare")
    return tx


@dataclass
class Transition:
    hosts: list
    tx: dict

    def finish(self):
        """Called after confirmed branch push only. Retry through the same three barriers."""
        for phase in ("prepare", "commit", "ready"):
            for host in self.hosts:
                observed = remote(host, phase, self.tx)
                if (switch.state_identity(observed) != self.tx
                        or switch.successor(observed, self.tx, phase) != observed):
                    raise ValueError(f"wrong placement transaction on {host.name}")
        for host in self.hosts:
            if remote(host, "inspect") != dict(self.tx, phase="ready"):
                raise ValueError(f"placement readback failed on {host.name}")
        return [f"{host.name}: paired placement {self.tx['release']}" for host in self.hosts], []


def prepare(hosts, args, head, fingerprints):
    if [host.name for host in hosts] != ["raptor", "maxq"]:
        raise ValueError("grouped activation requires raptor and maxq")
    states = [remote(host, "inspect") for host in hosts]
    if args.resume_promotion:
        # Both hosts must already hold the exact verified pre-push release.
        # Never stage a new candidate through the recovery path. No dependency
        # on the lifespan of a private discovery or compiler scratch directory.
        parent = switch.directory(hosts[0].builds, "placement-sets/releases")
        matches = []
        for path in parent.iterdir():
            if path.name.startswith("."):
                continue
            doc = switch.release(hosts[0].builds, path.name)
            if (doc["head"], doc["plan"], doc["discovery"], doc["receipt"], doc["fingerprints"]) == (
                    head, args.plan_xxh128, args.discovery_sha256, args.receipt_xxh128, fingerprints):
                matches.append((path.name, doc))
        if len(matches) != 1:
            raise ValueError("missing or ambiguous prepared release")
        token, doc = matches[0]
        for host in hosts:
            if remote(host, "verify", token) != doc:
                raise ValueError(f"missing prepared release on {host.name}")
    else:
        source, doc = candidate(args, fingerprints, head)
        token = xxh128(canonical(doc))
    tx = transaction(states, head, token, args.resume_promotion)
    if not args.dry_run and not args.resume_promotion:
        stage(hosts, source, doc)
    return Transition(hosts, tx)


def unchanged(hosts, fingerprints):
    """An unrelated landing keeps the exact paired release on both hosts."""
    if [h.name for h in hosts] != ["raptor", "maxq"]:
        raise ValueError("cannot verify paired placement without both hosts")
    states = [remote(host, "inspect") for host in hosts]
    if not states[0] or states[0] != states[1] or states[0]["phase"] != "ready":
        raise ValueError("finish the pending placement switch before another landing")
    token = states[0]["release"]
    for host in hosts:
        if remote(host, "check", token)["fingerprints"] != fingerprints:
            raise ValueError("placement inputs changed, supply a reviewed grouped plan")
    return token
