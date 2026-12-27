"""Single-host placement switch. land-pr sends this module and identity.py over stdin.

The only mutable record is placement-sets/ACTIVE.json. Each generation names
one sealed pair. Until both hosts have committed, a prepared or committed
host admits no new readers. Existing readers use immutable release keys.
"""
import fcntl
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

if __name__ != "__main__":
    if __package__:
        from .placement_groups.identity import canonical, hexdigest, parse, relative, xxh128
    else:
        from placement_groups.identity import canonical, hexdigest, parse, relative, xxh128


def directory(root, name, create=False):
    path = Path(root)
    for part in relative(name).split("/"):
        path /= part
        if create:
            try:
                path.mkdir()
            except FileExistsError:
                pass
            else:
                sync(path.parent)
        if not stat.S_ISDIR(path.lstat().st_mode):
            raise ValueError(f"invalid placement directory {path}")
    return path


def sync(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path, digest=None):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"invalid placement file {path}")
    raw = path.read_bytes()
    if digest is not None and xxh128(raw) != hexdigest(digest):
        raise ValueError(f"incorrect placement digest for {path}")
    doc = parse(raw)
    if canonical(doc) != raw:
        raise ValueError(f"noncanonical placement file {path}")
    return doc


def replace(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(canonical(record))
            out.flush()
            os.fsync(out.fileno())
            os.replace(temporary, path)
            sync(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def state(root):
    try:
        store = directory(root, "placement-sets")
        record = read(store / "ACTIVE.json")
    except FileNotFoundError:
        return None
    if (set(record) != {"schema", "phase", "head", "prior", "release"}
            or type(record["schema"]) is not int or record["schema"] != 1
            or record["phase"] not in ("prepare", "commit", "ready")):
        raise ValueError("invalid placement transaction")
    hexdigest(record["head"], 40)
    hexdigest(record["release"])
    if record["prior"] is not None:
        hexdigest(record["prior"])
    return record


def release(root, token):
    doc = read(directory(root, "placement-sets/releases") / hexdigest(token), token)
    # Releases sealed before #1478 also carry "pmul". Keep them parseable (shape-checked
    # only; PMUL artifacts are retired and not verified here) so callers such as
    # placement_publications.grouped() and --resume-promotion can read historical records
    # and reject them via ordinary `fingerprints` mismatch instead of crashing with ValueError.
    if (set(doc) - {"pmul"} != {"schema", "head", "set", "receipt", "selection", "toolchain", "plan", "discovery", "fingerprints"}
            or type(doc["schema"]) is not int or doc["schema"] != 1
            or set(doc["fingerprints"]) != {"all", "v4"}):
        raise ValueError("incomplete grouped placement release")
    for name in ("set", "receipt", "selection", "toolchain", "plan"):
        hexdigest(doc[name])
    hexdigest(doc["head"], 40)
    hexdigest(doc["discovery"], 64)
    if "pmul" in doc:
        if type(doc["pmul"]) is not dict or set(doc["pmul"]) != {"sm120", "sm121", "worker_union"}:
            raise ValueError("incomplete grouped placement release")
        for digest in doc["pmul"].values():
            hexdigest(digest, 64)
    return doc


def payload_stamp(info, digest, name):
    # Bind the observed inode to the authenticated receipt (including the
    # expected output hash) and its member. Renaming the parent preserves it.
    return xxh128(canonical([digest, name, info.st_dev, info.st_ino, info.st_size,
                             info.st_mtime_ns, info.st_ctime_ns]))


def verified_payloads(root, token):
    """Host-local hint from the serialized installer, never supplied by a bundle.

    As for ACTIVE, trust the local store writer and filesystem change tracking.
    Missing, stale or malformed hints cost a rehash. Always verify the release, all
    receipt digests and exact tree shape. Resume and Rust consumption verify
    bytes independently, including changes invisible to filesystem metadata.
    """
    try:
        folder = directory(root, "placement-sets/verified")
    except FileNotFoundError:
        return set()
    try:
        record = read(folder / token)
        if (type(record) is not dict or type(record.get("schema")) is not int
                or record["schema"] != 1 or record.get("release") != token
                or type(record.get("files")) is not list):
            return set()
        return {hexdigest(stamp) for stamp in record["files"]}
    except (FileNotFoundError, ValueError):
        # Discard the entire hint, including any valid stamps before a bad one.
        return set()


def inventory(path, marker, digest, durable=False, *, verified=None, observed=None):
    header = read(path / marker, digest)
    expected = {marker, *map(relative, header["files"])}
    directories = set(map(relative, header["empty"]))
    for name in expected | directories.copy():
        directories.update(str(p) for p in Path(name).parents if p.parts)
    found = set()
    children = set()

    def visit(folder):
        for child in folder.iterdir():
            name = child.relative_to(path).as_posix()
            info = child.lstat()
            mode = info.st_mode
            if stat.S_ISDIR(mode) and name in directories:
                children.add(name)
                visit(child)
            elif stat.S_ISREG(mode) and name in expected:
                found.add(name)
                # Offline assembly may deduplicate outputs. Both transports
                # must have detached each installed file from its source.
                if info.st_nlink != 1 and (observed is not None or verified is not None):
                    raise ValueError(f"linked placement file {child}")
                if name == marker:
                    if durable:
                        with child.open("rb") as stream:
                            os.fsync(stream.fileno())
                    continue
                stamp = payload_stamp(info, digest, name)
                if durable or not verified or stamp not in verified:
                    with child.open("rb") as stream:
                        data = stream.read()
                        if (header["files"][name] != [len(data), xxh128(data)]
                                or payload_stamp(os.fstat(stream.fileno()), digest, name) != stamp):
                            raise ValueError(f"corrupt placement file {child}")
                        if durable:
                            os.fsync(stream.fileno())
                if observed is not None:
                    observed.add(stamp)
            else:
                raise ValueError(f"unexpected placement entry {child}")
        if durable:
            sync(folder)

    visit(path)
    if found != expected or children != directories:
        raise ValueError("incomplete placement tree")
    return header


def members(header):
    for owner, _, identity, digest in header["groups"]:
        if "/" in relative(owner):
            raise ValueError("invalid placement owner")
        yield f"placement-groups/{owner}/{hexdigest(identity)}", "GROUP.json", hexdigest(digest)


def install(root, token, stage=None, *, deep=False):
    """Install groups first, then the set, then its release. Conflicts never replace a winner."""
    source = stage or root
    doc = release(source, token)
    # Never stage a new release containing retired "pmul" metadata; non-staged install()
    # still reads historical ACTIVE releases so grouped() can compare doc["fingerprints"].
    if stage and "pmul" in doc:
        raise ValueError("legacy pmul placement release cannot be staged")
    name = "placement-sets/sets/" + doc["set"]
    header = read(directory(source, name) / "SET.json", doc["receipt"])
    if (header["set_xxh128"] != doc["set"]
            or header["selection_xxh128"] != doc["selection"] or not header["groups"]):
        raise ValueError("placement release and set disagree")
    verified = () if stage or deep else verified_payloads(root, token)
    observed = set() if stage else None
    for path, marker, digest in [*members(header), (name, "SET.json", doc["receipt"])]:
        parent, leaf = path.rsplit("/", 1)
        dest = directory(root, parent, create=bool(stage)) / leaf
        if stage and not os.path.lexists(dest):
            src = directory(stage, path)
            inventory(src, marker, digest, durable=True, observed=observed)
            # Serialized by the host transaction lock. No other writer owns live roots.
            os.rename(src, dest)
            sync(dest.parent)
        else:
            inventory(directory(root, path), marker, digest, verified=verified, observed=observed)
    if stage:
        stamps = directory(root, "placement-sets/verified", create=True) / token
        replace(stamps, dict(schema=1, release=token, files=sorted(observed)))
        target = directory(root, "placement-sets/releases", create=True) / token
        if not os.path.lexists(target):
            replace(target, doc)
        if release(root, token) != doc:
            raise ValueError("conflicting placement release")
    return doc


def successor(current, transaction, phase):
    """Compare and swap. A stale, crossed or skipped transition cannot advance a host."""
    target = dict(transaction, phase=phase)
    if state_identity(current) == transaction:
        order = ("prepare", "commit", "ready")
        distance = order.index(phase) - order.index(current["phase"])
        if distance <= 0:
            return current
        if distance == 1:
            return target
    elif phase == "prepare":
        if (current is None and transaction["prior"] is None
                or current and current["phase"] == "ready" and current["release"] == transaction["prior"]):
            return target
    raise ValueError("stale or out-of-order placement transaction")


def state_identity(record):
    return None if record is None else {k: v for k, v in record.items() if k != "phase"}


def host_op(root, operation, request):
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError("placement switch requires a real builds root")
    if operation == "inspect":
        return state(root)
    if operation in ("verify", "check"):
        return install(root, request, deep=operation == "verify")
    store = directory(root, "placement-sets", create=True)
    with open_lock(store / ".activation.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if operation in ("scratch", "install", "discard"):
            # land-pr serializes coordinators. The receiver holds this host lock
            # while copying, even if its coordinator dies. Reclaim only our exact
            # journaled scratch directory, never a glob of unfamiliar entries.
            journal = store / ".transfer.json"
            previous = None
            if os.path.lexists(journal):
                previous = store / (".incoming-" + hexdigest(read(journal)["nonce"]))
            if operation != "scratch" and previous != Path(request["stage"]):
                raise ValueError("unsafe placement staging path")
            if previous is not None and previous.is_symlink():
                raise ValueError("unsafe placement staging path")
            if operation == "install":
                return install(root, request["release"], directory(previous, "bundle"))
            if previous is not None and previous.exists():
                shutil.rmtree(previous)
            if operation == "discard":
                journal.unlink()
                sync(store)
                return None
            directory(root, "placement-sets/sets", create=True)
            nonce = os.urandom(16).hex()
            stage = store / (".incoming-" + nonce)
            if os.path.lexists(stage):
                raise ValueError("placement scratch conflict")
            replace(journal, {"nonce": nonce})
            stage.mkdir(mode=0o700)
            return str(stage)
        if operation not in ("prepare", "commit", "ready"):
            raise ValueError("unknown placement operation")
        current = state(root)
        updated = successor(current, request, operation)
        if install(root, updated["release"])["head"] != updated["head"]:
            raise ValueError("release was prepared for a different branch head")
        if current != updated:
            replace(store / "ACTIVE.json", updated)
        return state(root)


def open_lock(path):
    return os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600), "r+b")


if __name__ == "__main__":
    # identity.py is prepended by the coordinator, identical on both hosts.
    print(canonical(host_op(Path(sys.argv[1]), sys.argv[2], parse(sys.argv[3].encode()))).decode())
