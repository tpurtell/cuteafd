"""Exercise the paired activation barriers without touching live host stores."""
import os
from pathlib import Path

import pytest

from scripts.lib import placement_activation as activation, placement_switch as switch
from scripts.lib.placement_groups import identity, store
from scripts.tests.test_kernel_records import generic_job
from scripts.tests.test_land_pr import land, world, run_branch, seed_local_branch, git
from scripts.tests.test_placement_groups import _produce, pair


@pytest.fixture
def hosts(tmp_path):
    result = []
    for name in ("raptor", "maxq"):
        root = tmp_path / name
        root.mkdir()
        result.append(land.Host(name, root, land.LocalTransport()))
    return result


def test_placement_remote_transport(hosts):
    for host in hosts:
        assert activation.remote(host, "inspect") is None
        temporary = activation.remote(host, "scratch")
        assert Path(temporary).is_dir()
        unrelated = Path(temporary).parent / ".incoming-unowned"
        unrelated.mkdir()
        successor = activation.remote(host, "scratch")
        assert unrelated.is_dir() and Path(successor).is_dir()
        with pytest.raises(ValueError, match="unsafe"):
            activation.remote(host, "discard", {"stage": temporary})
        activation.remote(host, "discard", {"stage": successor})
        assert not os.path.lexists(temporary)
        with pytest.raises(ValueError, match="unsafe"):
            activation.remote(host, "discard", {"stage": str(host.builds)})


@pytest.mark.parametrize("lost", range(7))
def test_placement_resume_after_push_at_each_barrier(hosts, monkeypatch, pair, lost):
    selection, workers = pair
    groups = _produce(hosts[0].builds, workers)
    snapshot = store.publish(hosts[0].builds, selection, groups)
    token = snapshot.receipt_xxh128
    # Isolate the transaction protocol from the immutable object transfer.
    def installed(root, release):
        assert release == token
        return {"head": selection.revision}
    monkeypatch.setattr(switch, "install", installed)
    calls = []

    def run(host, command, payload=None):
        result = switch.host_op(host.builds, command, payload)
        if command != "inspect":
            calls.append((host.name, command))
            if len(calls) == lost:
                raise ConnectionError("reply lost after durable replace")
        return result

    monkeypatch.setattr(activation, "remote", run)
    tx = activation.transaction([None, None], selection.revision, token, False)
    if lost:
        with pytest.raises(ConnectionError):
            activation.Transition(hosts, tx).finish()
    states = [switch.state(h.builds) for h in hosts]
    with pytest.raises(ValueError):
        switch.successor(None, tx, "commit")
    if lost:
        with pytest.raises(ValueError):
            activation.transaction(states, selection.revision, groups[0].receipt_xxh128, True)
        assert not any(s and s["phase"] == "ready" for s in states) or lost >= 5
    recovered = activation.transaction(states, selection.revision, token, True)
    assert recovered == tx
    activation.Transition(hosts, recovered).finish()
    for host in hosts:
        assert switch.state(host.builds) == dict(tx, phase="ready")


def test_placement_transfer_checks_every_payload_and_rejects_links(tmp_path, pair):
    selection, workers = pair
    groups = _produce(tmp_path, workers)
    snapshot = store.publish(tmp_path, selection, groups)
    header = switch.inventory(snapshot.directory, "SET.json", snapshot.receipt_xxh128, durable=True)
    assert len(list(switch.members(header))) == len(groups)
    for path, marker, digest in switch.members(header):
        switch.inventory(tmp_path / path, marker, digest)
    target = snapshot.directory / "all/share/PROGRAMS.json"
    data = target.read_bytes()
    target.unlink()
    (tmp_path / "copy").write_bytes(data)
    target.symlink_to(tmp_path / "copy")
    with pytest.raises(ValueError, match="unexpected"):
        switch.inventory(snapshot.directory, "SET.json", snapshot.receipt_xxh128)
    target.unlink()
    target.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="corrupt"):
        switch.inventory(snapshot.directory, "SET.json", snapshot.receipt_xxh128)


def test_placement_rejects_bad_release_and_unsafe_switch(tmp_path, pair):
    selection, workers = pair
    groups = _produce(tmp_path, workers)
    snapshot = store.publish(tmp_path, selection, groups)
    folder = switch.directory(tmp_path, "placement-sets/releases", create=True)
    raw = (snapshot.directory / "SET.json").read_bytes()
    token = identity.xxh128(raw)
    (folder / token).write_bytes(raw)
    with pytest.raises(ValueError, match="incomplete"):
        switch.release(tmp_path, token)
    (folder.parent / "ACTIVE.json").symlink_to(folder / token)
    with pytest.raises(ValueError, match="invalid placement file"):
        switch.state(tmp_path)


def test_placement_activation_requires_every_independent_pin():
    args = ["--branch", "work/codex/example", "--placement-plan", "plan.json",
            "--plan-xxh128", "a" * 32, "--receipt-xxh128", "b" * 32, "--discovery-sha256", "c" * 64]
    parsed = land.parse_args(args + ["--stage-placement-only"])
    assert parsed.stage_placement_only
    for conflict in ("--dry-run", "--resume-promotion"):
        with pytest.raises(SystemExit):
            land.parse_args(args + ["--stage-placement-only", conflict])
    assert all(getattr(parsed, k) for k in land.GROUPED_OPTIONS)
    for pos in range(2, len(args), 2):
        with pytest.raises(SystemExit):
            land.parse_args(args[:pos] + args[pos+2:])
    with pytest.raises(SystemExit):
        land.parse_args(args + ["--publication", "old", "--inputs-sha256", "d" * 64])


def test_grouped_placement_pins_survive_switch_but_new_readers_wait(hosts, pair, monkeypatch):
    from scripts.lib import placement_publications as publications

    selected, workers = pair
    root = hosts[0].builds
    groups = _produce(root, workers)
    first = store.publish(root, selected, groups)
    token = first.receipt_xxh128
    fingerprints = publications.checkout_fingerprints(activation.ROOT)
    doc = dict(fingerprints=fingerprints, set=first.directory.name)
    monkeypatch.setattr(switch, "install", lambda path, pin: doc if (path, pin) == (root, token) else None)
    tx = activation.transaction([None, None], selected.revision, token, False)
    marker = root / "placement-sets/ACTIVE.json"
    switch.replace(marker, dict(tx, phase="ready"))
    record = publications.grouped(root, fingerprints)
    assert {r["release"] for r in record.values()} == {token}
    assert Path(record["all"]["path"]) == first.directory / "all/share/PROGRAMS.json"
    assert Path(record["v4"]["path"]) == first.directory / "v4"
    switch.replace(marker, dict(tx, phase="prepare", prior=token, release=groups[0].receipt_xxh128))
    with pytest.raises(ValueError, match="in progress"):
        publications.grouped(root, fingerprints)
    assert publications.grouped(root, fingerprints, token) == record
    with pytest.raises(ValueError, match="differs"):
        publications.grouped(root, {}, token)


def test_grouped_placement_cannot_restage_unapproved_inputs_on_resume(hosts, pair):
    from types import SimpleNamespace

    selected, workers = pair
    root = hosts[0].builds
    _produce(root, workers)
    switch.directory(root, "placement-sets/releases", create=True)
    with pytest.raises(ValueError, match="missing or ambiguous prepared release"):
        activation.prepare(hosts, SimpleNamespace(resume_promotion=True), selected.revision, {})


def test_grouped_placement_gc_protects_previous_and_pending(tmp_path, pair):
    from scripts.lib import cache_gc_host_agent as gc

    selected, workers = pair
    groups = _produce(tmp_path, workers)
    # Exercise the collector's minimum identity format. No compiler output is dispatched.
    folder = switch.directory(tmp_path, "placement-sets/releases", create=True)
    references = []
    for group in groups[:2]:
        identity_key = group.job.identity()
        tree = switch.directory(tmp_path, "placement-sets/sets/" + identity_key, create=True)
        pin = dict(schema=1, set=identity_key)
        token = identity.xxh128(identity.canonical(pin))
        switch.replace(folder / token, pin)
        switch.replace(tree / "SET.json", dict(schema=1, required_features=[], set_xxh128=identity_key,
                                              revision=selected.revision))
        references.append((token, tree))
    (old, predecessor), (pending, _) = references
    switch.replace(folder.parent / "ACTIVE.json", dict(schema=1, head=selected.revision, prior=old,
                                                       phase="prepare", release=pending))
    revisions = gc._sealed_set_references(tmp_path)
    assert revisions == {selected.revision}
    predecessor.rename(tmp_path / "missing")
    with pytest.raises(gc.LivenessError, match="previous placement set"):
        gc._sealed_set_references(tmp_path)


@pytest.fixture
def production(tmp_path, pair, monkeypatch):
    """Use generated Recorder output in place of compiler/discovery."""
    from dataclasses import asdict
    from types import SimpleNamespace
    from scripts.lib import placement_publications as publications

    selected, workers = pair
    source = tmp_path / "placement-offline"
    source.mkdir()
    groups = _produce(source, workers)
    snapshot = store.publish(source, selected, groups)
    locked = identity.parse((activation.ROOT / "scripts/build/placement-toolchain.lock.json").read_bytes())
    declarations = dict(schema=1, layout=selected.layout, toolchain=locked,
                        groups=[dict(request=asdict(g.job), phases=[], job_xxh128=g.job.identity()) for g in groups],
                        catalogs_xxh128=identity.key("catalogs", selected.layout))
    raw = identity.canonical(declarations)
    receipts = identity.canonical({g.job.identity(): g.receipt_xxh128 for g in groups})
    plan = tmp_path / "plan.json"
    switch.replace(plan, dict(schema=1, selection=asdict(selected), declarations_json=raw.decode(),
                              declarations_xxh128=identity.xxh128(raw), receipts_json=receipts.decode(),
                              receipts_xxh128=identity.xxh128(receipts)))
    offline = activation.runpy.run_path(str(activation.ROOT / "scripts/build/placement-offline.py"))
    offline["bind"] = lambda *args, **kwargs: (selected, groups)
    monkeypatch.setattr(activation.runpy, "run_path", lambda path: offline if "offline" in path else
                        {"validate": lambda *args: declarations})
    monkeypatch.setattr(activation.sources, "snapshot", lambda *args, **kwargs: workers)
    monkeypatch.setattr(activation.declarations, "generate", lambda trees, evidence: evidence)
    monkeypatch.setattr(activation.toolchain, "host_identity", lambda *args: identity.key("toolchain", locked))
    args = SimpleNamespace(placement_plan=plan, plan_xxh128=identity.xxh128(plan.read_bytes()),
                           receipt_xxh128=snapshot.receipt_xxh128, discovery_sha256=selected.source_tree_sha256)
    return args, publications.checkout_fingerprints(activation.ROOT), selected.revision


def test_candidate_and_real_stage_resume(hosts, production):
    args, fingerprints, head = production
    source, doc = activation.candidate(args, fingerprints, head)
    token = activation.stage(hosts, source, doc)
    assert activation.stage(hosts, source, doc) == token
    assert all(switch.state(h.builds) is None for h in hosts)
    args.resume_promotion = True
    args.dry_run = False
    activation.prepare(hosts, args, head, fingerprints).finish()
    assert activation.unchanged(hosts, fingerprints) == token
    tree = hosts[1].builds / "placement-sets/sets" / doc["set"]
    (tree / "all/share/PROGRAMS.json").unlink()
    with pytest.raises(ValueError, match="incomplete placement tree"):
        activation.unchanged(hosts, fingerprints)


def test_gate_staged_pin_relaxed_mismatch_and_switch(hosts, production):
    from scripts.tests.test_cpu_gate import REAL_PLACEMENT_INPUTS, gate, _placement_args

    args, fingerprints, head = production
    source, doc = activation.candidate(args, fingerprints, head)
    root = hosts[0].builds
    token = activation.stage(hosts[:1], source, doc)
    env = {"CUTEAFD_BUILD_ROOT": str(root)}
    checkout = activation.ROOT

    def resolve(options, **extra):
        return REAL_PLACEMENT_INPUTS(checkout, {**env, **extra}, options)

    options = _placement_args(source=checkout, placement_release=token)
    record, error = resolve(options)
    assert error is None and gate.apply_placement_inputs({}, record)["CUTEAFD_PLACEMENT_RELEASE"] == token
    changed = dict(fingerprints["all"], source_tree_sha256=args.discovery_sha256[::-1])
    other = dict(doc, fingerprints=dict(fingerprints, all=changed))
    previous = activation.stage(hosts[:1], source, other)
    tx = activation.transaction([None], head, previous, False)
    marker = root / "placement-sets/ACTIVE.json"
    switch.replace(marker, dict(tx, phase="ready"))
    assert "differs from checkout" in resolve(_placement_args())[1]
    def same_pair(options):
        found, error = resolve(options)
        assert error is None and found["seconds"] >= 0 and record["seconds"] >= 0
        assert all(found[k] == record[k] for k in gate.PLACEMENT_VARIABLES)

    same_pair(_placement_args(source=checkout, placement_release=token))
    assert "conflicts" in resolve(options, CUTEAFD_V4_PLACEMENT_INPUTS=str(root))[1]
    for relaxed in (dict(dev_mode=True), dict(cargo_filter="unit"), dict(skip_live_planners=True)):
        missing, error = resolve(_placement_args(**relaxed))
        assert error is None
        assert missing["seconds"] >= 0 and all(missing[k]["how"] == "unmatched" for k in gate.PLACEMENT_VARIABLES)
        applied = gate.apply_placement_inputs({"CUTEAFD_PLACEMENT_RELEASE": previous}, missing)
        assert "CUTEAFD_PLACEMENT_RELEASE" not in applied
        assert all(applied[v] == gate.NO_MATCHING_INPUTS[k] for k, v in gate.PLACEMENT_VARIABLES.items())
        assert resolve(_placement_args(source=checkout, placement_release=previous, **relaxed))[1]
    switch.replace(marker, dict(tx, phase="prepare", prior=previous, release=token))
    assert "switch in progress" in resolve(_placement_args(source=checkout, placement_release=token, dev_mode=True))[1]
    same_pair(options)


def test_land_stages_without_push_then_retains_pair(world, production, monkeypatch):
    import sys

    args, fingerprints, _ = production
    seed_local_branch(world)
    git(world.clone, "checkout", "-q", "work/agy/demo")
    monkeypatch.setitem(sys.modules, "placement_activation", activation)
    monkeypatch.setattr(land.parity, "coordinator", lambda: True)
    monkeypatch.setattr(land.parity, "authoritative",
                        lambda *args: '{"archive_revision":"same","active_revision":"same"}')
    options = dict(publication=None, inputs_sha256=None, fingerprints=fingerprints)
    assert run_branch(world, **options, **vars(args), stage_placement_only=True,
                      create_pr=lambda *args: pytest.fail("unexpected PR"),
                      push_dev=lambda *args: pytest.fail("unexpected push")) == 0
    assert all(switch.state(h.builds) is None for h in world.hosts)
    args.resume_promotion = True
    args.dry_run = False
    transition = activation.prepare(world.hosts, args, world.head, fingerprints)
    transition.finish()
    assert run_branch(world, **options, dry_run=True) == 0
    (world.remote / "placement-sets/ACTIVE.json").unlink()
    assert run_branch(world, **options, dry_run=True) == 2


def test_land_refuses_legacy_when_only_remote_is_grouped(world, capsys):
    seed_local_branch(world)
    store_path = world.remote / "placement-sets"
    store_path.mkdir()
    (store_path / "ACTIVE.json").touch()
    assert run_branch(world, dry_run=True) == 2
    assert "maxq has grouped placement" in capsys.readouterr().err


def test_grouped_receiver_lock_does_not_recreate_abandoned_scratch(tmp_path, monkeypatch):
    import shutil

    if not all(shutil.which(tool) for tool in ("rsync", "flock")):
        pytest.skip("rsync and flock required for receiver integration")
    shell = tmp_path / "receiver"
    shell.write_text('#!/bin/sh\n[ "$1" = local-receiver ] || exit 1\nshift\nexec /bin/sh -c "$*"\n')
    shell.chmod(0o700)
    monkeypatch.setenv("RSYNC_RSH", str(shell))
    transport = land.SshTransport("local-receiver")
    source, incoming = tmp_path / "source", tmp_path / "incoming"
    source.mkdir()
    (source / "activation.py").write_bytes(Path(activation.__file__).read_bytes())
    incoming.mkdir()
    transport.copy(source, incoming / "bundle", transfer_lock=tmp_path / ".activation.lock")
    assert (incoming / "bundle/activation.py").read_bytes() == (source / "activation.py").read_bytes()
    incoming.rename(tmp_path / "retired")
    with pytest.raises(land.Refused):
        transport.copy(source, incoming / "bundle", transfer_lock=tmp_path / ".activation.lock")
    assert not incoming.exists()


def test_placement_receipts_reuse_only_unchanged_payloads(hosts, production, monkeypatch):
    args, fingerprints, head = production
    source, doc = activation.candidate(args, fingerprints, head)
    token = activation.stage(hosts[:1], source, doc)
    root = hosts[0].builds
    name = Path("placement-sets/sets") / doc["set"]
    program = name / "all/share/PROGRAMS.json"
    target = root / program
    assert not target.samefile(source / program)
    original = target.read_bytes()
    (source / program).write_bytes(b"")
    assert target.read_bytes() == original
    stamps = root / "placement-sets/verified" / token
    header = switch.read(root / name / "SET.json", doc["receipt"])
    payloads = {root / name / child for child in header["files"]}
    for group, marker, digest in switch.members(header):
        group_header = switch.read(root / group / marker, digest)
        payloads.update(root / group / child for child in group_header["files"])
    opened = []
    open_path = Path.open

    def track(path, *args, **kwargs):
        if path in payloads:
            opened.append(path)
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    tx = activation.transaction([None], head, token, False)
    for phase in ("prepare", "commit", "ready"):
        switch.host_op(root, phase, tx)
    assert switch.host_op(root, "check", token) == doc
    assert not opened
    assert switch.host_op(root, "verify", token) == doc
    assert set(opened) == payloads
    opened.clear()
    # A broken hint cannot short-circuit even a single payload check.
    saved = switch.read(stamps)
    for raw in (b"{", b"[]", b"{}", identity.canonical(dict(saved, schema=True)),
                identity.canonical(dict(saved, release="0" * 32)),
                identity.canonical(dict(saved, files=[*saved["files"], "invalid"]))):
        stamps.write_bytes(raw)
        assert switch.host_op(root, "check", token) == doc
        assert set(opened) == payloads
        assert stamps.read_bytes() == raw
        opened.clear()
    switch.replace(stamps, saved)
    # A same-size write with mtime restored must invalidate the cached evidence.
    before = target.stat()
    target.write_bytes(original[::-1])
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    opened.clear()
    with pytest.raises(ValueError, match="corrupt placement file"):
        switch.install(root, token)
    assert opened == [target]
    switch.replace(stamps, dict(schema=1, release=token, files=["invalid"]))
    with pytest.raises(ValueError, match="corrupt placement file"):
        switch.install(root, token)
    stamps.unlink()
    with pytest.raises(ValueError, match="corrupt placement file"):
        switch.install(root, token)
    assert not stamps.exists(), "a reader must never publish verification records"


def test_placement_rejects_changed_receipts_and_linked_payloads(hosts, production):
    args, fingerprints, head = production
    source, doc = activation.candidate(args, fingerprints, head)
    root = hosts[0].builds
    token = activation.stage(hosts[:1], source, doc)
    tree = root / "placement-sets/sets" / doc["set"]
    alias = source / "alias"
    os.link(tree / "all/share/PROGRAMS.json", alias)
    with pytest.raises(ValueError, match="linked"):
        switch.install(root, token)
    alias.unlink()
    header = switch.read(tree / "SET.json")
    group, marker, _ = next(switch.members(header))
    (root / group / marker).write_bytes((tree / "SET.json").read_bytes())
    with pytest.raises(ValueError, match="incorrect placement digest"):
        switch.install(root, token)


def test_placement_cleanup_does_not_mask_install_outcome(hosts, production, monkeypatch, caplog):
    args, fingerprints, head = production
    source, doc = activation.candidate(args, fingerprints, head)
    remote = activation.remote
    fail_install = False

    def disconnect(host, command, payload=None):
        if command == "discard":
            raise ConnectionError("discard lost")
        if command == "install" and fail_install:
            raise ValueError("installation refused")
        return remote(host, command, payload)

    monkeypatch.setattr(activation, "remote", disconnect)
    assert activation.stage(hosts[:1], source, doc) == identity.xxh128(identity.canonical(doc))
    assert "cleanup deferred" in caplog.text
    fail_install = True
    with pytest.raises(ValueError, match="installation refused"):
        activation.stage(hosts[:1], source, doc)


def test_legacy_pmul_release_mismatches_cleanly_and_does_not_block_resume(hosts, production):
    from scripts.lib import placement_publications as publications
    from scripts.tests.test_cpu_gate import REAL_PLACEMENT_INPUTS, gate, _placement_args

    args, fingerprints, head = production
    source, doc = activation.candidate(args, fingerprints, head)
    assert "pmul" not in doc
    # Stage the valid post-#1478 release onto both hosts first.
    token = activation.stage(hosts, source, doc)
    root = hosts[0].builds
    # Write a historical pre-#1478 release containing the legacy "pmul" key directly
    # into placement-sets/releases (as hosts retain pre-upgrade releases across cutovers).
    stale_all = dict(fingerprints["all"], source_tree_sha256=args.discovery_sha256[::-1])
    legacy_pmul = {"sm120": "a" * 64, "sm121": "b" * 64, "worker_union": "c" * 64}
    legacy_doc = dict(doc, fingerprints=dict(fingerprints, all=stale_all), pmul=legacy_pmul)
    legacy_token = identity.xxh128(identity.canonical(legacy_doc))
    releases = switch.directory(root, "placement-sets/releases")
    switch.replace(releases / legacy_token, legacy_doc)
    assert switch.release(root, legacy_token) == legacy_doc

    # Newly staged releases must still omit "pmul".
    with pytest.raises(ValueError, match="legacy pmul"):
        activation.stage(hosts[:1], source, legacy_doc)

    # Malformed "pmul" payloads remain rejected.
    bad_pmul = dict(legacy_doc, pmul={"sm120": "a" * 64})
    bad_token = identity.xxh128(identity.canonical(bad_pmul))
    switch.replace(releases / bad_token, bad_pmul)
    with pytest.raises(ValueError, match="incomplete grouped placement release"):
        switch.release(root, bad_token)
    (releases / bad_token).unlink()

    # Pointing ACTIVE.json at the legacy release yields an ordinary PlacementMismatch
    # (not a plain ValueError), so cpu-gate relaxed mode degrades cleanly to unmatched.
    tx = activation.transaction([None], head, legacy_token, False)
    marker = root / "placement-sets/ACTIVE.json"
    switch.replace(marker, dict(tx, phase="ready"))
    with pytest.raises(publications.PlacementMismatch, match="differs from this checkout"):
        publications.grouped(root, fingerprints)
    env = {"CUTEAFD_BUILD_ROOT": str(root)}
    missing, error = REAL_PLACEMENT_INPUTS(activation.ROOT, env, _placement_args(dev_mode=True))
    assert error is None
    assert all(missing[k]["how"] == "unmatched" for k in gate.PLACEMENT_VARIABLES)

    # --resume-promotion scans every record in placement-sets/releases; the retained
    # legacy "pmul" record must not abort recovery of the valid new release.
    marker.unlink()
    args.resume_promotion = True
    args.dry_run = False
    transition = activation.prepare(hosts, args, head, fingerprints)
    assert transition.tx["release"] == token
    transition.finish()
    assert activation.unchanged(hosts, fingerprints) == token
