"""Local checkpoints for the offline, synchronous placement dispatch adapter.

Use a dedicated trusted private directory per attempt, outside immutable stores.
A checkpoint authenticates no fleet observations and grants no permission to seed.
"""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import os
import stat
import tempfile

from .placement_groups import preflight, store
from .placement_groups.identity import canonical, hexdigest, key, parse
from .placement_seed import check_seed_gc, dispatch_rebuilds


def _encode(context, completed, published=None):
    body = dict(context=context, completed=completed)
    if published is not None:
        body["published"] = hexdigest(published)
    return canonical(dict(body=body, sha256=preflight.digest(canonical(body))))


def _checkpoint(path, directory_fd, context, completed, published=None):
    payload = _encode(context, completed, published)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, path)
            os.fsync(directory_fd)
        finally:
            if os.path.exists(stream.name):
                os.unlink(stream.name)


def _restore(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("invalid placement journal file")
    raw = path.read_bytes()
    doc = parse(raw)
    if not isinstance(doc, dict) or not isinstance(doc.get("body"), dict):
        raise ValueError("invalid placement journal")
    context = doc["body"].get("context")
    completed = doc["body"].get("completed")
    published = doc["body"].get("published")
    if (not isinstance(context, dict) or context.get("schema") != 2
            or not isinstance(completed, dict) or raw != _encode(context, completed, published)):
        raise ValueError("stale or corrupt placement journal")
    return context, completed, published


def _validate(root, jobs, completed, pins, *, verify_skips=False):
    for key, digest in completed.items():
        if key not in jobs or pins.get(key, digest) != hexdigest(digest):
            raise ValueError("unexpected placement journal receipt")
    plan = store.plan_reuse(root, jobs.values(), pins | completed, verify_skips=verify_skips)
    if plan["counts"]["blocked"] or any(
        row["action"] == "build" and row["job_xxh128"] in completed for row in plan["decisions"]
    ):
        raise ValueError("missing or damaged placement group")
    return plan["reusable"]


@contextmanager
def _writer(directory):
    path = directory / "dispatch.json"
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("placement journal requires a private directory")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield path, fd
    finally:
        os.close(fd)


def _recovery(root, context, *, create=False, retire=False):
    # Both frozen collectors already trace pending SET.json identities. Keep
    # each attempt separate, including identical selections in other journals.
    sets = store._parent(root, "placement-sets", "sets", create=create)
    identity = key("recovery", context["journal"])
    live = sets / (".pending-recovery-" + identity)
    retired = sets.parent / ("retired-recovery-" + identity)
    header = dict(schema=1, required_features=[], set_xxh128=identity,
                  revision=context["revision"],
                  recovery_sha256=preflight.digest(canonical(context)))
    if os.path.lexists(retired):
        if not retire or os.path.lexists(live):
            raise ValueError("retired placement recovery")
        store._read(retired, "SET.json", header)
    else:
        if create and not os.path.lexists(live):
            store._install(live, "SET.json", header, {}, [])
        store._read(live, "SET.json", header)
        if create:
            store._sync(sets)  # Also cover a prior interruption after rename.
        if retire:
            # Single atomic terminal transition. Leave a tombstone outside
            # sets so a restart can distinguish retirement from lost state.
            live.rename(retired)
    if retire:
        store._sync(sets.parent)
        store._sync(sets)


def retire_journal(root, directory, attempt):
    """Abandon a dispatch-only attempt or finish after independent publication.

    Never remove groups, sets, or external evidence. Other active references
    remain effective. A retired journal can no longer dispatch.
    """
    with _writer(directory) as (path, _):
        context, _, _ = _restore(path)
        if "assembler_xxh128" in context:
            raise ValueError("producer recovery requires a verified sealed set")
        if (context["root"] != str(root.resolve(strict=True)) or context["attempt"] != attempt
                or context["journal"] != str(directory.resolve(strict=True))):
            raise ValueError("wrong placement recovery attempt")
        _recovery(root, context, retire=True)


def abandon_producer(root, directory, attempt, selection, jobs):
    """Explicitly stop an unpublished private producer. Keep all immutable outputs.

    Supply the original selection and ordered jobs. The original assembler
    digest survives checkout changes. Stale jobs require the original normalizer.
    A possibly published attempt must resume through verified handoff.
    """
    with _writer(directory) as (path, _):
        context, completed, published = _restore(path)
        jobs = tuple(jobs)
        ids = [job.identity() for job in jobs]
        if ("assembler_xxh128" not in context or context["attempt"] != attempt
                or context["root"] != str(root.resolve(strict=True))
                or context["journal"] != str(directory.resolve(strict=True))
                or context["selection_sha256"] != preflight.digest(canonical(asdict(selection)))
                or ids != context["jobs"] or not completed.keys() <= set(ids)):
            raise ValueError("wrong producer recovery inputs")
        if published is not None:
            raise ValueError("cannot abandon a published producer")

        receipts = context["pins"] | completed
        if not set(ids) <= receipts.keys():
            # Publication always follows a durable checkpoint of every group.
            # There is no target set yet for this incomplete attempt.
            _recovery(root, context, retire=True)
            return

        groups = [store.Group(job, receipts[i]) for job, i in zip(jobs, ids, strict=True)]
        inputs = selection.inputs(groups)
        inputs["assembler_xxh128"] = context["assembler_xxh128"]
        target = key("set", inputs)
        sets = store._parent(root, "placement-sets", "sets")
        # Use the same stable lock inode and lock order as store.publish.
        fd = os.open(sets / f".{target}.lock", os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("placement set lock busy, retry later") from None
            try:
                (sets / target).lstat()
            except FileNotFoundError:
                _recovery(root, context, retire=True)
            else:
                raise ValueError("cannot abandon an existing placement set")
        finally:
            os.close(fd)


def dispatch_journaled(root, jobs, receipts, policy_path, policy_sha256, attempt, report_paths, selection,
                       *, directory, submit, resume=False, verify_skips=False):
    """Checkpoint only sealed receipts. Resume explicitly, with the original inputs.

    submit must return the GROUP.json digest after synchronous publication.
    Release and verify-skips comparisons are repeated even across a restart.
    """
    return _run(root, jobs, receipts, policy_path, policy_sha256, attempt, report_paths, selection,
                directory, resume, verify_skips, submit=submit)


def produce_journaled(root, jobs, receipts, policy_path, policy_sha256, attempt, report_paths, selection,
                      *, directory, worker, resume=False, verify_skips=False):
    """Build a private grouped snapshot and transfer protection to its verified seal.

    Supply the original inputs again on resume. A durable publication receipt
    permits readback and retirement only, never another worker invocation.
    The caller supplies a synchronous offline worker, as for store.produce.
    Use abandon_producer to stop an unpublished attempt explicitly.
    """
    if not callable(worker):
        raise ValueError("expected an offline group worker")
    return _run(root, jobs, receipts, policy_path, policy_sha256, attempt, report_paths, selection,
                directory, resume, verify_skips, worker=worker)


def seed_journaled(root, source, selection, groups, receipt, policy_path, policy_sha256, attempt, report_paths,
                   *, directory, revalidate, resume=False):
    """Import pinned development groups and independently assemble the paired set.

    The caller binds reviewed declarations and active parity before
    submission and again under the set lock. No unpinned or release builds.
    """
    groups = tuple(groups)
    if any(group.job.build_kind != "development" for group in groups):
        raise ValueError("seeding a release requires verified rebuilds")
    if (source.name != "placement-offline" or source.resolve(strict=True) != source.absolute()
            or root.resolve(strict=True) != root.absolute()
            or directory.resolve(strict=True).is_relative_to(source.absolute())
            or any(path.is_relative_to(root.absolute() / name)
                   for path in (source.absolute(), directory.resolve(strict=True))
                   for name in ("placement-groups", "placement-sets"))
            or root.absolute().is_relative_to(source.absolute())):
        raise ValueError("expected separate real source and destination stores")
    revalidate()
    snapshot = store.read(source, selection, groups, receipt)
    if snapshot.receipt_bytes > store.BUDGET:
        raise ValueError("placement receipts exceed 5 MiB")
    pins = {group.job.identity(): group.receipt_xxh128 for group in groups}
    return _run(root, [group.job for group in groups], pins, policy_path, policy_sha256, attempt,
                report_paths, selection, directory, resume, False,
                source=source, receipt=receipt, revalidate=revalidate)


def _run(root, jobs, receipts, policy_path, policy_sha256, attempt, report_paths, selection,
         directory, resume, verify_skips, *, submit=None, worker=None,
         source=None, receipt=None, revalidate=None):
    jobs = tuple(jobs)
    by_id = {job.identity(): job for job in jobs}
    pins = dict(receipts)
    if not jobs or len(by_id) != len(jobs):
        raise ValueError("empty or duplicate placement inventory")
    raw = policy_path.read_bytes()
    if preflight.digest(raw) != policy_sha256:
        raise ValueError("policy differs from the reviewed SHA256")
    selection.validate_jobs(jobs)
    context = dict(schema=2, journal=str(directory.resolve(strict=True)), attempt=attempt,
                   selection_sha256=preflight.digest(canonical(asdict(selection))),
                   revision=selection.revision,
                   root=str(root.resolve(strict=True)), jobs=list(by_id), pins=pins,
                   verify_skips=verify_skips, policy_sha256=policy_sha256,
                   fleet=preflight.fleet_context(preflight.load(raw), attempt))
    producer = worker is not None or source is not None
    if source is not None:
        context["expected_receipt"] = hexdigest(receipt)
    if producer:
        context["assembler_xxh128"] = store._implementation("assembler", store.CHECKOUT)
    report_paths = tuple(report_paths)

    def check():
        if context["selection_sha256"] != preflight.digest(canonical(asdict(selection))):
            raise ValueError("changed placement selection")
        check_seed_gc(policy_path, policy_sha256, attempt, report_paths)

    def admitted():
        _recovery(root, context)
        check()  # Waiting for the build lease can outlive the admission check.

    def generate(job):
        admitted()
        return worker(job)

    with _writer(directory) as (path, fd):
        published = None
        if resume:
            restored, completed, published = _restore(path)
            if canonical(restored) != canonical(context):
                raise ValueError("stale placement journal")
        elif os.path.lexists(path):
            raise FileExistsError(path)
        else:
            completed = {}

        # A process may have died after sealing a group but before journaling it.
        # Recover only independently pinned hits. Unpinned and mandatory
        # comparisons still require a fresh, guarded submission.
        reusable = _validate(root, by_id, completed, pins, verify_skips=verify_skips)
        if published is not None:
            if not producer or completed.keys() != by_id.keys():
                raise ValueError("incomplete placement handoff")
            groups = [store.Group(job, completed[job.identity()]) for job in jobs]
            return _handoff(root, context, selection, groups, published, fd)
        if not resume:
            check()
        _recovery(root, context, create=not resume)
        if not resume or reusable.keys() - completed.keys():
            completed.update(reusable)
            _checkpoint(path, fd, context, completed)

        def publish(job, *, verify):
            key = job.identity()
            # Compare even a winner that appeared after planning an unpinned miss.
            compare = verify or key not in pins
            if source is not None:
                if compare:
                    raise ValueError("cannot substitute a seed for a required rebuild")
                digest = pins[key]
                store._transfer(source, root, ("placement-groups", job.owner), key, "GROUP.json",
                                store._group_header(job), digest, admitted)
            elif worker is None:
                digest = submit(job, verify=compare)
            else:
                digest = store.produce(root, job, generate, verify=compare).receipt_xxh128
            _validate(root, {key: job}, {key: digest}, pins | completed)
            completed[key] = digest
            _checkpoint(path, fd, context, completed)
            return digest

        dispatch_rebuilds(root, jobs, pins | completed, policy_path, policy_sha256, attempt,
                          report_paths, submit=publish, verify_skips=verify_skips)
        # A formerly absent pinned group may have appeared before the retry.
        for key in by_id.keys() - completed.keys():
            completed[key] = pins[key]
        _validate(root, by_id, completed, pins)
        _checkpoint(path, fd, context, completed)
        if not producer:
            return completed

        groups = [store.Group(job, completed[job.identity()]) for job in jobs]

        def before_seal():
            if revalidate is not None:
                revalidate()
            check()
            if store._implementation("assembler", store.CHECKOUT) != context["assembler_xxh128"]:
                raise ValueError("changed placement assembler")
            _recovery(root, context)

        check()
        snapshot = store.publish(root, selection, groups, verify=True, before_seal=before_seal,
                                 expected_receipt=receipt)
        published = snapshot.receipt_xxh128
        _checkpoint(path, fd, context, completed, published)
        return _handoff(root, context, selection, groups, published, fd)


def _handoff(root, context, selection, groups, published, fd):
    # Verify both views and all group payloads from disk. Repeating this after
    # interruption is safe on either side of the recovery marker rename.
    if published != context.get("expected_receipt", published):
        raise ValueError("unexpected seed receipt")
    snapshot = store.read(root, selection, groups, published)
    if snapshot.receipt_bytes > store.BUDGET:
        raise ValueError("placement receipts exceed 5 MiB")
    os.fsync(fd)
    store._sync(snapshot.directory.parent)
    _recovery(root, context, retire=True)
    return snapshot
