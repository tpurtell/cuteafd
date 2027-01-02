"""Private offline restart tests with real sealed placement group fixtures."""
from functools import partial
import os

import pytest

from scripts.lib.placement_groups import preflight, store
from scripts.lib.placement_journal import abandon_producer, dispatch_journaled
from scripts.tests.test_kernel_records import generic_job
from scripts.tests.test_placement_groups import pair
from scripts.tests.test_placement_seed_dispatch import mixed
from scripts.tests.test_placement_seed_preflight import fleet, seed_inputs


@pytest.fixture
def interrupted(mixed, pair, seed_inputs):
    root, workers, pins = mixed
    hit, first, last = workers
    directory = root / "journal"
    directory.mkdir(mode=0o700)
    args = dict(selection=pair[0], root=root, jobs=workers, receipts={hit.identity(): pins[hit.identity()]},
                directory=directory, policy_path=seed_inputs[0], policy_sha256=seed_inputs[1],
                attempt=seed_inputs[2], report_paths=seed_inputs[3])
    calls = []

    def submit(job, *, verify):
        calls.append((job, verify))
        if job == last and len(calls) == 2:
            raise InterruptedError
        return store.produce(root, job, workers.__getitem__, verify=verify).receipt_xxh128

    with pytest.raises(InterruptedError):
        dispatch_journaled(**args, submit=submit)
    assert calls == [(first, True), (last, True)]
    return args, calls, submit


def test_resume_unpinned_completion_and_refresh_observations(interrupted, mixed, monkeypatch):
    args, calls, submit = interrupted
    last = list(args["jobs"])[-1]
    with pytest.raises(FileExistsError):
        dispatch_journaled(**args, submit=submit)
    with monkeypatch.context() as patch:
        patch.setattr(preflight.time, "time", lambda: 1301)
        with pytest.raises(ValueError, match="stale"):
            dispatch_journaled(**args, submit=submit, resume=True)
    assert len(calls) == 2
    assert dispatch_journaled(**args, submit=submit, resume=True) == mixed[2]
    assert len(calls) == 3 and calls[-1] == (last, True)
    args["report_paths"][0].unlink()
    assert dispatch_journaled(**args, submit=submit, resume=True) == mixed[2]
    assert len(calls) == 3


@pytest.mark.parametrize("change", [
    "jobs", "order", "pins", "policy", "attempt", "verify", "missing", "hit", "damaged",
    "corrupt", "deleted", "symlink", "root",
])
def test_resume_refuses_changed_inputs_before_new_work(interrupted, change):
    args, calls, submit = interrupted
    hit, first, last = args["jobs"]
    path = args["directory"] / "dispatch.json"
    root = args["root"]
    if change == "jobs":
        args["jobs"] = [hit, first]
    elif change == "order":
        args["jobs"] = [last, first, hit]
    elif change == "pins":
        args["receipts"] = {}
    elif change == "policy":
        policy = args["policy_path"]
        policy.write_bytes(policy.read_bytes() + b"\n")
        args["policy_sha256"] = preflight.file_sha(policy)
    elif change == "attempt":
        args["attempt"] = "1" * 32
    elif change == "verify":
        args["verify_skips"] = True
    elif change in {"missing", "hit", "damaged"}:
        job = hit if change == "hit" else first
        group = root / "placement-groups" / job.owner / job.identity()
        if change == "damaged":
            (group / "RECORDS.zlib").write_bytes(b"{}")
        else:
            group.rename(root / "lost")
    elif change == "corrupt":
        path.write_bytes(b"{}")
    elif change == "deleted":
        path.unlink()
    elif change == "symlink":
        path.symlink_to(path.rename(root / "other"))
    else:
        args["root"] = root.parent
    with pytest.raises((ValueError, FileNotFoundError)):
        dispatch_journaled(**args, submit=submit, resume=True)
    assert len(calls) == 2


@pytest.mark.parametrize("failure", ["wrong-pin", "absent", "replace"])
def test_unconfirmed_completion_never_advances_checkpoint(interrupted, failure, monkeypatch):
    args, calls, submit = interrupted
    path = args["directory"] / "dispatch.json"
    before = path.read_bytes()

    def faulty(job, *, verify):
        if failure == "absent":
            return "0" * 32
        result = submit(job, verify=verify)
        if failure == "replace":
            def fail(*args):
                raise InterruptedError
            patch.setattr(os, "replace", fail)
            return result
        return "0" * 32

    with monkeypatch.context() as patch:
        with pytest.raises((InterruptedError, ValueError)):
            dispatch_journaled(**args, submit=faulty, resume=True)
    assert path.read_bytes() == before
    # Recompare any uncheckpointed winner before accepting it.
    calls.clear()
    dispatch_journaled(**args, submit=submit, resume=True)
    assert calls == [(list(args["jobs"])[-1], True)]


def test_private_exclusive_writer_and_forced_comparisons(mixed, pair, seed_inputs):
    root, workers, pins = mixed
    directory = root / "state"
    directory.mkdir(mode=0o700)
    args = (*mixed, *seed_inputs, pair[0])
    calls = []

    def publish(job, *, verify):
        with pytest.raises(BlockingIOError):
            dispatch_journaled(*args, directory=directory, submit=publish, resume=True, verify_skips=True)
        calls.append((job, verify))
        return store.produce(root, job, workers.__getitem__, verify=verify).receipt_xxh128

    for resume in (False, True):
        assert dispatch_journaled(*args, directory=directory, submit=publish,
                                  resume=resume, verify_skips=True) == pins
    assert calls[3:] == [(job, True) for job in workers]
    directory.chmod(0o777)
    with pytest.raises(ValueError, match="private directory"):
        dispatch_journaled(*args, directory=directory, submit=publish, resume=True, verify_skips=True)


def test_journal_never_authorizes_the_next_submission(mixed, pair, seed_inputs):
    root, workers, pins = mixed
    directory = root / "state"
    directory.mkdir(mode=0o700)
    report = seed_inputs[-1][0]
    raw = report.read_bytes()
    calls = []

    def publish(job, *, verify):
        calls.append(job)
        report.unlink()
        return store.produce(root, job, workers.__getitem__, verify=verify).receipt_xxh128

    for resume in (False, True):
        with pytest.raises(FileNotFoundError):
            dispatch_journaled(*mixed, *seed_inputs, pair[0], directory=directory, submit=publish, resume=resume)
    assert calls == list(workers)[1:2]
    report.write_bytes(raw)
    assert dispatch_journaled(*mixed, *seed_inputs, pair[0], directory=directory, submit=publish, resume=True) == pins
    assert calls == list(workers)[1:]


def _restore_fixture_clock(clock):
    # Spawn children re-import modules and lose pytest monkeypatches, including
    # the fleet fixture clock that keeps seed observations inside MAX_AGE.
    preflight.time.time = lambda: clock


def _run_crash_target(clock, target, args, kwargs):
    _restore_fixture_clock(clock)
    target(*args, **kwargs)


def _crash(target, *args, **kwargs):
    import multiprocessing
    clock = preflight.time.time()
    writer = multiprocessing.get_context("spawn").Process(
        target=_run_crash_target, args=(clock, target, args, kwargs))
    writer.start()
    writer.join(60)
    if writer.is_alive():
        writer.terminate()
        writer.join()
        pytest.fail("journal writer did not exit")
    assert writer.exitcode == 42


def _exit_after_first_publish(root, workers, pins, expected, job, *, verify):
    assert job == expected and not verify
    group = store.produce(root, job, workers.__getitem__, verify=verify)
    assert group.receipt_xxh128 == pins[expected.identity()]
    os._exit(42)  # No unwinding, checkpoint or explicit lock release.


def _die_before_checkpoint(root, workers, receipts, policy_path, policy_sha256, attempt,
                           report_paths, selection, directory, first_id):
    from scripts.lib import placement_journal as journal

    checkpoint = journal._checkpoint

    def crash(path, fd, context, completed, published=None):
        if first_id in completed:
            os._exit(42)
        checkpoint(path, fd, context, completed, published)

    journal._checkpoint = crash
    journal.produce_journaled(root, workers, receipts, policy_path, policy_sha256, attempt,
                              report_paths, selection, directory=directory,
                              worker=workers.__getitem__)


@pytest.fixture
def crashed(mixed, pair, seed_inputs):
    """Lose the writer after immutable publication, before it returns a receipt."""
    root, workers, pins = mixed
    hit, first, last = workers
    directory = root / "crash"
    directory.mkdir(mode=0o700)
    path = directory / "dispatch.json"
    submit = partial(_exit_after_first_publish, root, workers, pins, first)
    _crash(dispatch_journaled, *mixed, *seed_inputs, pair[0], directory=directory, submit=submit)
    assert preflight.load(path.read_bytes())["body"]["completed"] == {hit.identity(): pins[hit.identity()]}
    return path, root / "placement-groups" / first.owner / first.identity()


def test_recover_pinned_seal_before_next_dispatch(crashed, mixed, pair, seed_inputs):
    path, group = crashed
    root, workers, pins = mixed
    hit, first, last = workers
    calls = []

    def submit(job, *, verify):
        calls.append(job)
        return store.produce(root, job, workers.__getitem__, verify=verify).receipt_xxh128

    report = seed_inputs[-1][0]
    original = report.read_bytes()
    report.unlink()
    with pytest.raises(FileNotFoundError):
        dispatch_journaled(*mixed, *seed_inputs, pair[0], directory=path.parent, submit=submit, resume=True)
    assert not calls
    assert preflight.load(path.read_bytes())["body"]["completed"] == {
        job.identity(): pins[job.identity()] for job in (hit, first)
    }
    report.write_bytes(original)
    # The recovered seal is now mandatory, even if it disappears before retry.
    away = group.rename(root / "lost")
    with pytest.raises(ValueError, match="missing"):
        dispatch_journaled(*mixed, *seed_inputs, pair[0], directory=path.parent, submit=submit, resume=True)
    away.rename(group)
    assert dispatch_journaled(*mixed, *seed_inputs, pair[0], directory=path.parent, submit=submit, resume=True) == pins
    assert calls == [last]


@pytest.mark.parametrize("damage", ["marker", "records", "fragment", "attempt", "other-job"])
def test_crash_reconciliation_is_fail_closed(crashed, mixed, pair, seed_inputs, damage):
    path, group = crashed
    before = path.read_bytes()
    if damage == "marker":
        (group / "GROUP.json").unlink()
    elif damage == "records":
        (group / "RECORDS.zlib").write_bytes(b"{}")
    elif damage == "fragment":
        (group / "fragments/catalog.json").unlink()
    elif damage == "attempt":
        policy, sha, _, reports = seed_inputs
        seed_inputs = (policy, sha, "1" * 32, reports)
    else:
        # Complete and consistent, but sealed for a different key.
        group.rename(mixed[0] / "lost")
        (mixed[0] / "away-1").rename(group)

    with pytest.raises(ValueError, match="stale|damaged"):
        dispatch_journaled(*mixed, *seed_inputs, pair[0], directory=path.parent, resume=True,
                           submit=lambda *a, **kw: pytest.fail("unexpected dispatch"))
    assert path.read_bytes() == before


def test_first_checkpoint_requires_gc_evidence(mixed, pair, seed_inputs):
    root = mixed[0]
    directory = root / "journal"
    directory.mkdir(mode=0o700)
    seed_inputs[-1][0].unlink()
    with pytest.raises(FileNotFoundError):
        dispatch_journaled(*mixed, *seed_inputs, pair[0], directory=directory,
                           submit=lambda *a, **kw: pytest.fail("unexpected dispatch"))
    assert not (root / "placement-sets").exists()
    assert not list(directory.iterdir())


@pytest.mark.parametrize("damage", ["missing", "changed", "symlink"])
def test_recovery_marker_required_for_resume_and_retirement(interrupted, damage):
    from scripts.lib.placement_journal import retire_journal

    args, calls, submit = interrupted
    marker, = (args["root"] / "placement-sets/sets").glob(".pending-recovery-*/SET.json")
    if damage == "missing":
        marker.unlink()
    elif damage == "changed":
        marker.write_bytes(b"{}")
    else:
        marker.symlink_to(marker.rename(args["directory"] / "outside"))
    with pytest.raises(ValueError):
        dispatch_journaled(**args, submit=submit, resume=True)
    with pytest.raises(ValueError):
        retire_journal(args["root"], args["directory"], args["attempt"])
    assert len(calls) == 2


@pytest.fixture
def producer(mixed, pair, seed_inputs):
    from scripts.lib import placement_journal as journal

    root, workers, pins = mixed
    directory = root / "producer"
    directory.mkdir(mode=0o700)
    calls = []

    def generate(job):
        calls.append(job)
        return workers[job]

    def produce(resume=True):
        return journal.produce_journaled(root, workers, pins, *seed_inputs, pair[0],
                                         directory=directory, worker=generate, resume=resume)

    return produce, calls, root / "placement-sets/sets", directory / "dispatch.json"


def test_seal_before_receipt_requires_recomparison(producer, mixed, pair, monkeypatch, seed_inputs):
    from scripts.lib import placement_journal as journal

    produce, calls, sets, path = producer
    checkpoint = journal._checkpoint

    def interrupt(path, fd, context, completed, published=None):
        if published is not None:
            raise InterruptedError
        checkpoint(path, fd, context, completed)

    with monkeypatch.context() as patch:
        patch.setattr(journal, "_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            produce(False)
    live, = sets.glob(".pending-recovery-*")
    assert "published" not in preflight.load(path.read_bytes())["body"]
    # A checkout change cannot hide the original set from abandonment checks.
    implementation = store._implementation
    for changed, refusal in [("normalizer", "stale placement normalizer"), ("assembler", "existing placement set")]:
        with monkeypatch.context() as patch:
            patch.setattr(store, "_implementation",
                          lambda name, checkout: "1" * 32 if name == changed else implementation(name, checkout))
            with pytest.raises(ValueError, match=refusal):
                abandon_producer(mixed[0], path.parent, seed_inputs[2], pair[0], mixed[1])
    report = seed_inputs[-1][0]
    initial = report.read_bytes()
    report.unlink()
    with pytest.raises(FileNotFoundError):
        produce()
    assert live.is_dir()
    report.write_bytes(initial)
    publish = store.publish
    comparisons = []

    def compare(*args, **kwargs):
        comparisons.append(kwargs["verify"])
        return publish(*args, **kwargs)

    monkeypatch.setattr(store, "publish", compare)
    snapshot = produce()
    assert comparisons == [True]
    with pytest.raises(ValueError, match="published producer"):
        abandon_producer(mixed[0], path.parent, seed_inputs[2], pair[0], mixed[1])
    assert not live.exists() and len(calls) == 2
    assert preflight.load(path.read_bytes())["body"]["published"] == snapshot.receipt_xxh128


@pytest.mark.parametrize("damage", ["view", "receipt", "group"])
def test_corrupt_handoff_never_retires_recovery(producer, monkeypatch, damage):
    produce, calls, sets, _ = producer

    def interrupt(*args, **kwargs):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(store, "read", interrupt)
        with pytest.raises(InterruptedError):
            produce(False)
    live, = sets.glob(".pending-recovery-*")
    sealed, = [p for p in sets.iterdir() if not p.name.startswith(".")]
    if damage == "view":
        (sealed / "all/share/PROGRAMS.json").write_bytes(b"{}")
    elif damage == "receipt":
        (sealed / "SET.json").write_bytes(b"{}")
    else:
        job = calls[-1]
        (sets.parents[1] / "placement-groups" / job.owner / job.identity() / "RECORDS.zlib").unlink()
    with pytest.raises(ValueError):
        produce()
    assert live.is_dir() and len(calls) == 2


def test_retry_after_terminal_rename_is_read_only(producer, monkeypatch, seed_inputs):
    produce, calls, sets, _ = producer
    sync = store._sync

    def interrupt(path):
        if path == sets.parent and list(path.glob("retired-recovery-*")):
            raise InterruptedError
        sync(path)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_sync", interrupt)
        with pytest.raises(InterruptedError):
            produce(False)
    assert not list(sets.glob(".pending-recovery-*"))
    seed_inputs[-1][0].unlink()
    assert produce().directory.parent == sets and len(calls) == 2


def test_assembly_expiry_before_seal_keeps_recovery(producer, monkeypatch):
    produce, calls, sets, _ = producer
    assemble = store.assembly.assemble

    def expire(*args):
        result = assemble(*args)
        patch.setattr(preflight.time, "time", lambda: 1301)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(store.assembly, "assemble", expire)
        with pytest.raises(ValueError, match="stale"):
            produce(False)
    live, = sets.glob(".pending-recovery-*")
    assert not any(not p.name.startswith(".") for p in sets.iterdir())
    assert produce().directory.parent == sets
    assert not live.exists() and len(calls) == 2


def _competing_publisher(root, selection, groups, ready, release, seal):
    def before_seal():
        ready.set()
        assert release.wait(15)
        if not seal:
            raise InterruptedError

    try:
        store.publish(root, selection, groups, before_seal=before_seal)
    except InterruptedError:
        assert not seal


@pytest.mark.parametrize("seal", [False, True])
def test_abandon_requires_original_inputs_and_exclusive_set_lock(producer, mixed, pair, seed_inputs, monkeypatch, seal):
    import multiprocessing
    from scripts.lib.placement_groups.identity import key, xxh128

    produce, _, sets, path = producer
    root, workers, pins = mixed
    selection = pair[0]
    groups = [store.Group(job, pins[job.identity()]) for job in workers]
    target = key("set", selection.inputs(groups))

    def stop(*args, **kwargs):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(store, "publish", stop)
        with pytest.raises(InterruptedError):
            produce(False)
    live, = sets.glob(".pending-recovery-*")
    marker = live / "SET.json"
    original = marker.read_bytes(), path.read_bytes()
    args = (root, path.parent, seed_inputs[2], selection, workers)
    with pytest.raises(ValueError, match="wrong producer"):
        abandon_producer(*args[:-1], reversed(workers))

    # Pause a real publisher while it holds the key lock, before the final
    # directory exists. The retry must inspect the outcome under the same lock.
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()

    writer = ctx.Process(target=_competing_publisher, args=(root, selection, groups, ready, release, seal))
    writer.start()
    try:
        assert ready.wait(15)
        assert not (sets / target).exists()
        with pytest.raises(ValueError, match="set lock busy, retry later"):
            abandon_producer(*args)
        assert (marker.read_bytes(), path.read_bytes()) == original
    finally:
        release.set()
        writer.join(15)
        if writer.is_alive():
            writer.terminate()
            writer.join()
    assert writer.exitcode == 0
    if seal:
        receipt = xxh128((sets / target / "SET.json").read_bytes())
        with pytest.raises(ValueError, match="existing placement set"):
            abandon_producer(*args)
        assert (marker.read_bytes(), path.read_bytes()) == original
        snapshot = store.read(root, selection, groups, receipt)
        assert produce() == snapshot and not live.exists()
        return

    implementation = store._implementation
    monkeypatch.setattr(store, "_implementation",
                        lambda name, checkout: "1" * 32 if name == "assembler" else implementation(name, checkout))
    abandon_producer(*args)
    abandon_producer(*args)
    assert not live.exists()
    assert store.plan_reuse(root, workers, pins)["reusable"] == pins


def test_producer_recompares_unpinned_winner_after_crash(mixed, pair, seed_inputs):
    from scripts.lib import placement_journal as journal

    root, workers, pins = mixed
    hit, first, last = workers
    directory = root / "unpinned"
    directory.mkdir(mode=0o700)
    args = (root, workers, {hit.identity(): pins[hit.identity()]}, *seed_inputs, pair[0])
    _crash(_die_before_checkpoint, *args, directory, first.identity())
    assert first.identity() in store.plan_reuse(root, workers, pins)["reusable"]
    calls = []

    def generate(job):
        calls.append(job)
        return workers[job]

    journal.produce_journaled(*args, directory=directory, worker=generate, resume=True)
    assert calls == [first, last]


def test_seed_reassembles_pinned_groups_after_interrupted_handoff(tmp_path, pair, seed_inputs):
    from scripts.lib.placement_journal import seed_journaled
    from scripts.tests.test_placement_groups import _produce

    selection, workers = pair
    source = tmp_path / "stage/placement-offline"
    source.mkdir(parents=True)
    groups = _produce(source, workers)
    verified = store.publish(source, selection, groups)
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    args = (tmp_path, source, selection, groups, verified.receipt_xxh128, *seed_inputs)
    checks = []

    def validate():
        checks.append(True)
        if len(checks) == 2:
            raise ValueError("lost active pin")

    def seed(resume):
        return seed_journaled(*args, directory=directory, revalidate=validate, resume=resume)

    with pytest.raises(ValueError, match="lost active pin"):
        seed(False)
    sets = tmp_path / "placement-sets/sets"
    assert not (sets / verified.directory.name).exists()
    assert len(list(sets.glob(".pending-recovery-*"))) == 1
    assert len(list((tmp_path / "placement-groups").glob("*/*/GROUP.json"))) == len(groups)
    result = seed(True)
    assert result.files == verified.files and result.receipt_xxh128 == verified.receipt_xxh128
    assert len(checks) == 4
    assert not list(sets.glob(".pending-recovery-*"))
    assert not os.path.lexists(sets.parent / "current")
    assert seed(True) == result


def test_seed_rejects_reassembly_drift_before_exposing_set(tmp_path, pair, seed_inputs, monkeypatch):
    from scripts.lib.placement_journal import seed_journaled
    from scripts.tests.test_placement_groups import _produce

    selection, workers = pair
    source = tmp_path / "stage/placement-offline"
    source.mkdir(parents=True)
    groups = _produce(source, workers)
    verified = store.publish(source, selection, groups)
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    assemble = store.assembly.assemble

    def changed(*args):
        files, empty = assemble(*args)
        files["all/share/PROGRAMS.json"] += b"\n"
        return files, empty

    monkeypatch.setattr(store.assembly, "assemble", changed)
    with pytest.raises(ValueError, match="differs from the pinned receipt"):
        seed_journaled(tmp_path, source, selection, groups, verified.receipt_xxh128, *seed_inputs,
                       directory=directory, revalidate=lambda: None)
    assert not (tmp_path / "placement-sets/sets" / verified.directory.name).exists()


@pytest.mark.parametrize("fault", ["group", "admission", "group-admission"])
def test_seed_rechecks_after_staging_before_rename(tmp_path, pair, seed_inputs, monkeypatch, fault):
    from scripts.lib.placement_journal import seed_journaled
    from scripts.tests.test_placement_groups import _produce

    selection, workers = pair
    source = tmp_path / "stage/placement-offline"
    source.mkdir(parents=True)
    groups = _produce(source, workers)
    verified = store.publish(source, selection, groups)
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    sets = tmp_path / "placement-sets/sets"
    job = groups[0].job
    marker = tmp_path / "placement-groups" / job.owner / job.identity() / "GROUP.json"
    read = store._read

    def interrupt(path, name, *args):
        result = read(path, name, *args)
        if not path.name.startswith(".pending-"):
            return result
        if fault == "group-admission" and path.parent == marker.parent.parent:
            patch.setattr(preflight.time, "time", lambda: 1301)
        elif path.parent == sets and "all/share/PROGRAMS.json" in result[1]:
            if fault == "group":
                marker.write_bytes(b"damaged")
            else:
                patch.setattr(preflight.time, "time", lambda: 1301)
        return result

    def seed(resume):
        return seed_journaled(tmp_path, source, selection, groups, verified.receipt_xxh128, *seed_inputs,
                              directory=directory, revalidate=lambda: None, resume=resume)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_read", interrupt)
        with pytest.raises(ValueError, match="modified GROUP.json" if fault == "group" else "stale"):
            seed(False)
    assert not (sets / verified.directory.name).exists()
    live, = sets.glob(".pending-*")
    assert live.name.startswith(".pending-recovery-")
    if fault == "group-admission":
        assert not marker.parent.exists()
    if fault == "group":
        marker.write_bytes((source / marker.relative_to(tmp_path)).read_bytes())
    assert seed(True).files == verified.files
    assert not live.exists()
