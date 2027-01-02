"""Offline integration against both frozen collectors and the retained Batch 17 pair."""
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.lib.placement_groups import identity, preflight, store
from scripts.lib import placement_journal as journal
from scripts.tests.test_cache_gc import backdate, chosen
from scripts.lib.placement_parity_receipt import archive_spec
from scripts.tests.test_placement_groups import LOCK, _archive, _evidence_request, _measurements, _module
from scripts.tests.test_placement_seed_preflight import fleet, seed_inputs
from scripts.tests.test_placement_journal import _crash


def _die_in_worker(missing, root, directory, attempt, selection, workers, job):
    assert job == missing
    with pytest.raises(BlockingIOError):
        journal.abandon_producer(root, directory, attempt, selection, workers)
    os._exit(42)


def _crash_produce_on_sync(root, workers, pins, seed_inputs, selection, directory, group, when,
                           resume=True):
    sync = store._sync

    def crash(path):
        sync(path)
        if when == "pending-group" and path.parent == group.parent and (path / "GROUP.json").exists():
            os._exit(42)
        if when == "sealed-group" and path == group.parent and group.is_dir():
            os._exit(42)

    store._sync = crash
    journal.produce_journaled(root, workers, pins, *seed_inputs, selection,
                              worker=workers.__getitem__, directory=directory, resume=resume)


def _sandbox(repo):
    binary = os.environ.get("CUTEAFD_GROUP_TEST_PEERSWARM")
    if not binary:
        pytest.skip("requires freeze-capable PeerSwarm and retained Batch 17 inputs")
    (repo / "peerswarm.state/work").mkdir(parents=True)
    (repo / "peerswarm.toml").write_text(
        '[project]\nname="offline"\nmaster="agy"\n[peers.agy]\ncli="agy"\nvendor="google"\nmodel="neon"\n')
    tools = repo / "bin"
    tools.mkdir()
    for name in ("docker", "systemctl", "gh"):
        (tools / name).symlink_to("/usr/bin/true")

    def run(*args):
        proc = subprocess.run([binary, "--root", str(repo), *args, "--json"], cwd=repo,
                              env={"HOME": str(repo), "PATH": str(tools)}, text=True,
                              capture_output=True, timeout=45)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    assert preflight.FEATURE in run("worker-compat", "--require-feature", preflight.FEATURE)["features"]
    return run


def test_recovery_pins_external_evidence_until_last_retirement(tmp_path, seed_inputs, monkeypatch):
    repo = tmp_path / "repo"
    run = _sandbox(repo)
    cache = repo / "peerswarm.state/caches"
    root = cache / "builds"
    inputs = {
        "fork-" + LOCK["revision"][:8] + "/pin": Path(__file__).resolve().parents[2] / "third_party/sparkinfer.lock.json",
    }
    for name, source in inputs.items():
        (root / name).parent.mkdir(parents=True)
        shutil.copyfile(source, root / name)
    backdate(root)
    names = {name.split("/")[0] for name in inputs}

    # Python GC also retains the independent replay references, even after
    # the last sealed set retires. PeerSwarm here runs in an empty sandbox.
    spec = archive_spec()
    parity_names = {"fork-" + spec["revision"][:8]}

    def check(live):
        selected, kept = chosen(cache)
        rows = run("gc", "--plan", "--kinds", "builds")["categories"]["builds"]
        plans = {Path(row["path"]).name: row for row in rows}
        for name in names:
            path = "builds/" + name
            assert (path in selected) is not (live or name in parity_names), (selected, kept)
            if name in parity_names:
                assert "sparkinfer" in kept[path]
            assert plans[name]["live"] is live, plans[name]
            if live:
                assert "sparkinfer" in kept[path]
                assert any("placement-sets" in r for r in plans[name]["live_reasons"])

    check(False)
    hashes = {"all": "200ef81a4df5cac293dae1554e5a0631a294c9569b01bc9c9497d17aa4f72c89",
              "v4": "5c6b05b4e8b31f45ca40a1139025e39aa7494ca08bcd2ad29cc11385cd663576"}
    archives = {}
    for kind, digest in hashes.items():
        path = Path(os.environ["CUTEAFD_GROUP_TEST_" + kind.upper()])
        archives[kind] = path, _archive(path, digest)
    layout = {"packages": []}
    workers = {_evidence_request(*row): row[2:] for row in _measurements(archives, layout, None)}
    selection = store.Selection(LOCK["revision"], LOCK["source_tree_sha256"], layout,
                                identity.key("selection", {k: m["selection_sources_sha256"]
                                                           for k, (_, m) in archives.items()}))
    groups = [store.produce(root, job, workers.__getitem__) for job in workers]
    pins = {g.job.identity(): g.receipt_xxh128 for g in groups}
    directory = repo / "attempt"
    directory.mkdir(mode=0o700)

    def dispatch(resume=False):
        return journal.dispatch_journaled(root, workers, pins, *seed_inputs, selection,
                                           directory=directory, resume=resume,
                                           submit=lambda *a, **kw: pytest.fail("unexpected submit"))

    def interrupt(*args, **kwargs):
        raise InterruptedError

    # Simulate interruption after publishing the GC root but before journal creation.
    with monkeypatch.context() as patch:
        patch.setattr(journal, "_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            dispatch()
    check(True)
    assert dispatch() == dispatch(True) == pins
    with pytest.raises(ValueError, match="attempt"):
        journal.retire_journal(root, directory, "0" * 32)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(InterruptedError):
            journal.retire_journal(root, directory, seed_inputs[2])
    check(True)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_sync", interrupt)
        with pytest.raises(InterruptedError):
            journal.retire_journal(root, directory, seed_inputs[2])
    with pytest.raises(ValueError, match="retired"):
        dispatch(True)
    journal.retire_journal(root, directory, seed_inputs[2])
    check(False)

    # One missing group forces real production. Both GC plans must see the
    # evidence before the worker starts, throughout retries and after handoff.
    directory = repo / "abandoned"
    directory.mkdir(mode=0o700)
    missing = groups[-1].job
    group = root / "placement-groups" / missing.owner / missing.identity()
    group.rename(repo / "held")
    calls = []

    def generate(job):
        calls.append(job)
        check(True)
        return workers[job]

    def produce(resume=True):
        return journal.produce_journaled(root, workers, pins, *seed_inputs, selection, worker=generate,
                                         directory=directory, resume=resume)

    sets = root / "placement-sets/sets"
    sync = store._sync

    worker = partial(_die_in_worker, missing, root, directory, seed_inputs[2], selection, workers)
    _crash(journal.produce_journaled, root, workers, pins, *seed_inputs, selection,
           worker=worker, directory=directory)
    check(True)
    journal.abandon_producer(root, directory, seed_inputs[2], selection, workers)
    check(False)
    with pytest.raises(ValueError, match="retired"):
        produce()

    directory = repo / "retry"
    directory.mkdir(mode=0o700)

    _crash(_crash_produce_on_sync, root, workers, pins, seed_inputs, selection, directory, group,
           "pending-group", False)
    assert not group.exists() and list(group.parent.glob(".pending-*/GROUP.json"))
    check(True)
    report = seed_inputs[-1][0]
    original = report.read_bytes()
    report.unlink()
    with pytest.raises(FileNotFoundError):
        produce()
    report.write_bytes(original)

    _crash(_crash_produce_on_sync, root, workers, pins, seed_inputs, selection, directory, group,
           "sealed-group")
    assert (group / "GROUP.json").is_file()
    body = identity.parse((directory / "dispatch.json").read_bytes())["body"]
    assert missing.identity() not in body["completed"]
    check(True)

    def abort_pending(path):
        sync(path)
        if path.name.startswith(".pending-") and (path / "SET.json").exists():
            marker = identity.parse((path / "SET.json").read_bytes())
            if "recovery_sha256" not in marker:
                check(True)
                raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(store, "_sync", abort_pending)
        with pytest.raises(InterruptedError):
            produce()
    live, = sets.glob(".pending-recovery-*")
    check(True)
    with pytest.raises(ValueError, match="verified sealed set"):
        journal.retire_journal(root, directory, seed_inputs[2])

    # Interrupt after the readback but before retirement. Both identities
    # remain valid until retry verifies the sealed views from disk again.
    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(InterruptedError):
            produce()
    assert live.is_dir()
    check(True)
    with monkeypatch.context() as patch:
        patch.setattr(store, "publish", lambda *a, **kw: pytest.fail("unexpected republication"))
        snapshot = produce()
        assert produce() == snapshot
    assert not live.exists() and not calls  # The pinned winner survived the child process.
    check(True)
    assert store.read(root, selection, groups, snapshot.receipt_xxh128) == snapshot
