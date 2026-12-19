"""Exercise the paired activation barriers without touching live host stores."""
import os
from pathlib import Path

import pytest

from scripts.lib import placement_activation as activation, placement_switch as switch
from scripts.lib.placement_groups import identity, store
from scripts.tests.test_kernel_records import generic_job
from scripts.tests.test_land_pr import land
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
        activation.remote(host, "discard", {"stage": temporary})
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
            "--plan-xxh128", "a" * 32, "--receipt-xxh128", "b" * 32, "--discovery-sha256", "c" * 64,
            "--pmul-root", "packets", "--pmul-worker", "worker"]
    parsed = land.parse_args(args)
    assert all(getattr(parsed, k) for k in activation.OPTIONS)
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
    from scripts.tests.test_placement_groups import ARCHIVES

    selected, workers = pair
    groups = _produce(tmp_path, workers)
    # Exercise the collector's minimum identity format with the retained
    # archive's real external PMUL pins. No compiler output is dispatched.
    folder = switch.directory(tmp_path, "placement-sets/releases", create=True)
    references = []
    for group in groups[:2]:
        identity_key = group.job.identity()
        tree = switch.directory(tmp_path, "placement-sets/sets/" + identity_key, create=True)
        pin = dict(schema=1, set=identity_key, pmul=ARCHIVES["pmul"])
        token = identity.xxh128(identity.canonical(pin))
        switch.replace(folder / token, pin)
        switch.replace(tree / "SET.json", dict(schema=1, required_features=[], set_xxh128=identity_key,
                                              revision=selected.revision, pmul_aot_inputs=pin["pmul"]))
        references.append((token, tree))
    (old, predecessor), (pending, _) = references
    switch.replace(folder.parent / "ACTIVE.json", dict(schema=1, head=selected.revision, prior=old,
                                                       phase="prepare", release=pending))
    revisions, evidence = gc._sealed_set_references(tmp_path)
    assert revisions == {selected.revision}
    assert set(evidence) == set(ARCHIVES["pmul"].values())
    predecessor.rename(tmp_path / "missing")
    with pytest.raises(gc.LivenessError, match="previous placement set"):
        gc._sealed_set_references(tmp_path)
