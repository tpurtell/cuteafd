"""Private immutable publication. The builds root and its store directories must be real directories.

Do not wire produce() to production before discovery verifies the complete closure
(including environment, hash seed and lookup order) and the worker image content.
"""
from __future__ import annotations

import ctypes as c
from dataclasses import asdict, dataclass
import errno
import fcntl
import os
from pathlib import Path
import stat
import tempfile
import time
import warnings

from . import assembly, catalog, normalizer
from .identity import canonical, hexdigest, key, parse, relative, xxh128
from .records import labels, labels_xxh128, pack, source_results

CHECKOUT = Path(__file__).resolve().parents[3]
MODULES = Path("scripts/lib/placement_groups")
LOCK_TIMEOUT = 2 * 60 * 60
GROUP_SCHEMA = 1
BUDGET = 5 * 1024**2
TARGETS = [[12, 0, 170], [12, 0, 188]]


def _implementation(domain, checkout):
    if domain == "normalizer":
        files = [MODULES / f"{name}.py" for name in ("identity", "normalizer", "records")]
    else:
        files = [MODULES / path.name for path in (CHECKOUT / MODULES).glob("*.py")]
        if checkout != CHECKOUT and set(files) != {MODULES / p.name for p in (checkout / MODULES).glob("*.py")}:
            raise ValueError("placement module inventory differs from selected checkout")
        files.extend(map(Path, assembly.PMUL_MODULES))
    hashes = {}
    for path in files:
        data = (checkout / path).read_bytes()
        if checkout != CHECKOUT and data != (CHECKOUT / path).read_bytes():
            raise ValueError(f"placement implementation differs from selected checkout: {path}")
        hashes[path.as_posix()] = xxh128(data)
    return key(domain, hashes)


@dataclass(frozen=True)
class Job:
    owner: str
    name: str
    recipe_xxh128: str
    closure_xxh128: str
    reads_xxh128: str
    toolchain_xxh128: str
    build_kind: str
    labels_xxh128: str
    normalizer_xxh128: str

    @classmethod
    def request(cls, owner, name, recipe, closure, reads, toolchain, build_kind, labels=None, *, checkout=CHECKOUT):
        """Key normalizer.recipe(fragment, exporter, args) or [exporter, args, package name]."""
        recipe_id = key("recipe", recipe)
        # Generic labels come from catalog_only. Package paths exist only after
        # dispatch, so the receipt binds them through the ordered RECORDS.json.
        if "/programs/" in name:
            label_id = labels_xxh128(labels)
        else:
            if labels is not None:
                raise ValueError("package requests cannot contain measured labels")
            label_id = key("package-labels", recipe_id)
        return cls(owner, name, recipe_id, key("closure", closure),
                   key("read-results", reads), key("toolchain", toolchain), build_kind, label_id,
                   _implementation("normalizer", checkout))

    def identity(self):
        if self.build_kind not in ("development", "release"):
            raise ValueError("invalid placement build kind")
        if self.owner not in catalog.FAMILIES:
            raise ValueError("invalid owner")
        if self.normalizer_xxh128 != _implementation("normalizer", CHECKOUT):
            raise ValueError("stale placement normalizer")
        relative(self.name)
        if "/programs/" in self.name and catalog.local_owner(self.name) != self.owner:
            raise ValueError("program group owner differs")
        for value in (self.recipe_xxh128, self.closure_xxh128, self.reads_xxh128,
                      self.toolchain_xxh128, self.labels_xxh128):
            hexdigest(value)
        if "/programs/" not in self.name and self.labels_xxh128 != key("package-labels", self.recipe_xxh128):
            raise ValueError("invalid package label domain")
        return key("job", dict(**asdict(self), targets=TARGETS, group_schema=GROUP_SCHEMA))

    def accepts_labels(self, labels):
        ordered = labels_xxh128(labels)  # Always require nonempty, distinct relative paths.
        return "/programs/" not in self.name or ordered == self.labels_xxh128


@dataclass(frozen=True)
class Group:
    job: Job
    receipt_xxh128: str


@dataclass(frozen=True)
class Selection:
    revision: str
    source_tree_sha256: str
    layout: dict
    selection_xxh128: str
    pmul_aot_inputs: dict

    def validate_jobs(self, jobs):
        hexdigest(self.revision, 40)
        hexdigest(self.source_tree_sha256, 64)
        hexdigest(self.selection_xxh128)
        if self.pmul_aot_inputs:
            if set(self.pmul_aot_inputs) != {"sm120", "sm121", "worker_union"}:
                raise ValueError("incomplete PMUL evidence")
            for v in self.pmul_aot_inputs.values():
                hexdigest(v, 64)
        names = {job.name for job in jobs}
        if not names or len(names) != len(jobs):
            raise ValueError("empty or duplicate group inventory")
        expected = {name for scope in ("all", *catalog.CONTEXTS) for name, _ in self.layout[scope]["runs"]}
        packages = self.layout["packages"]
        if (set(self.layout) != {"all", *catalog.CONTEXTS, "packages"}
                or len(set(packages)) != len(packages) or expected.intersection(packages)
                or names != expected.union(packages)):
            raise ValueError("assembly and group inventories differ")

    def inputs(self, groups, *, checkout=CHECKOUT):
        self.validate_jobs([g.job for g in groups])
        refs = [[g.job.owner, g.job.name, g.job.identity(), hexdigest(g.receipt_xxh128)] for g in groups]
        return dict(**asdict(self), groups=refs, assembly_xxh128=key("assembly", self.layout),
                    assembler_xxh128=_implementation("assembler", checkout))


@dataclass(frozen=True)
class Snapshot:
    directory: Path
    receipt_xxh128: str
    receipt_bytes: int
    files: dict[str, bytes]


def _directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"not a real directory: {path}")


def _parent(root, *parts, create=False):
    path = Path(root)
    _directory(path)
    for part in parts:
        path /= part
        if create:
            try:
                path.mkdir()
            except FileExistsError:
                pass
            else:
                _sync(path.parent)
        _directory(path)
    return path


def _inventory(files):
    return {relative(name): [len(data), xxh128(data)] for name, data in sorted(files.items())}


def _directories(files, empty):
    dirs = {relative(d) for d in empty}
    for name in [*files, *dirs]:
        dirs.update(str(p) for p in Path(relative(name)).parents if p != Path("."))
    if dirs.intersection(files):
        raise ValueError("file shadows directory")
    return dirs


def _read(directory, marker, expected, digest=None):
    _directory(directory)
    files, dirs = {}, set()
    # The writer hard-links identical payloads. Share bytes only within
    # this walk of one immutable tree, never across validation passes.
    links = {}

    def collect(path):
        for child in path.iterdir():
            name = str(child.relative_to(directory))
            info = child.lstat()
            mode = info.st_mode
            if stat.S_ISDIR(mode):
                dirs.add(name)
                collect(child)
            elif stat.S_ISREG(mode):
                if info.st_nlink == 1:
                    files[name] = child.read_bytes()
                    continue
                inode = info.st_dev, info.st_ino
                stamp = info.st_size, info.st_ctime_ns, info.st_mtime_ns
                if inode not in links:
                    links[inode] = stamp, child.read_bytes()
                previous, files[name] = links[inode]
                if previous != stamp:
                    raise ValueError(f"placement hard link changed during validation: {name}")
            else:
                raise ValueError(f"non-regular placement entry {name}")
    collect(directory)
    raw = files.pop(marker, None)
    if raw is None or (digest is not None and xxh128(raw) != hexdigest(digest)):
        raise ValueError(f"missing or modified {marker}")
    metadata = parse(raw)
    if (set(metadata) != {*expected, "files", "empty"} or canonical(metadata) != raw
            or canonical({k: metadata[k] for k in expected}) != canonical(expected)
            or not isinstance(metadata["empty"], list)
            or metadata["empty"] != sorted(set(metadata["empty"]))
            or dirs != _directories(files, metadata["empty"])
            or canonical(_inventory(files)) != canonical(metadata["files"])):
        raise ValueError(f"{marker}: placement content or inventory mismatch")
    return raw, files


def _sync(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _install(directory, marker, expected, files, empty, before_rename=None, *, expected_receipt=None):
    """Stage next to the final directory. A racing writer must agree byte for byte.

    Readers resolve only exact keys and never accept .pending-* directories.
    GC alone reads the pending identity before the views are complete.
    """
    if marker in files:
        raise ValueError(f"unexpected {marker} in payload")
    raw = canonical(dict(**expected, files=_inventory(files), empty=sorted(set(empty))))
    if expected_receipt is not None and xxh128(raw) != hexdigest(expected_receipt):
        raise ValueError("rebuilt placement receipt differs from pin")
    dirs = _directories(files, empty)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".pending-") as tmp:
        root = Path(tmp)
        for name in sorted(dirs):
            (root / name).mkdir()
        links = {}
        # Publish the complete pending identity before any views so GC can
        # retain external evidence throughout staging. Only rename seals a set.
        for name, data in [(marker, raw), *files.items()]:
            path = root / name
            if data in links:
                os.link(links[data], path)
            else:
                with path.open("xb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                links[data] = path
                if name == marker:
                    _sync(root)
        for name in sorted(dirs, reverse=True):
            _sync(root / name)
        _sync(root)
        _read(root, marker, expected, xxh128(raw))
        if before_rename is not None:
            before_rename()
        rename = c.CDLL(None, use_errno=True).renameat2
        rename.argtypes = [c.c_int, c.c_char_p, c.c_int, c.c_char_p, c.c_uint]
        rename.restype = c.c_int
        # AT_FDCWD, RENAME_NOREPLACE. Never replace an existing immutable key.
        if rename(-100, os.fsencode(root), -100, os.fsencode(directory), 1):
            code = c.get_errno()
            if code != errno.EEXIST:
                raise OSError(code, os.strerror(code), directory)
            _read(directory, marker, expected, xxh128(raw))
        _sync(directory.parent)
    return xxh128(raw)


def _locked(parent, identity, check, build, force):
    # Keep the inode stable across waiters. Only a quiescent collector under
    # exclusive placement leases may retire stale locks and abandoned staging.
    fd = os.open(parent / ("." + identity + ".lock"), os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
    try:
        deadline = time.monotonic() + LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for placement key {identity}") from None
                time.sleep(min(remaining, 0.25))
        if not force and os.path.lexists(parent / identity):
            return check(None)
        return check(build())
    finally:
        os.close(fd)


def _group_header(job):
    return dict(schema=GROUP_SCHEMA, required_features=[], job=asdict(job), job_xxh128=job.identity(),
                targets=TARGETS, cuda_initialized=False)


def _group(root, job, digest):
    header = _group_header(job)
    path = _parent(root, "placement-groups", job.owner) / job.identity()
    raw, files = _read(path, "GROUP.json", header, digest)
    records = files.pop("RECORDS.json", None)
    if not records or not files or not all(n.startswith("fragments/") and n.endswith(".json") for n in files):
        raise ValueError("missing records or invalid group fragment")
    index = parse(records)
    source_results(index)
    if (index["sources_xxh128"] != job.reads_xxh128 or canonical(index.get("schema")) != b"3"
            or canonical(index) != records
            or not job.accepts_labels(labels(index))
            or any(len(row) != 9 or type(row[8]) is not int or row[8] != 1 for row in index["rows"])):
        raise ValueError("invalid recorded labels or SM parity")
    return Group(job, xxh128(raw)), len(raw) + len(records), {
        path.removeprefix("fragments/"): data for path, data in files.items()}


def plan_reuse(root, jobs, receipts, *, verify_skips=False):
    """Inspect only target keys. A caller must recheck the winner under the build lease.

    An unpinned existing key is never a hit. Rebuild it with produce(verify=True)
    to compare against the immutable directory. Never replace damaged content.
    """
    for identity, digest in receipts.items():
        hexdigest(identity)
        hexdigest(digest)
    decisions, reusable = [], {}
    counts = dict(build=0, reuse=0, verify=0, blocked=0)
    size = 0
    for job in jobs:
        identity = job.identity()
        digest = receipts.get(identity)
        try:
            try:
                _parent(root, "placement-groups", job.owner, identity)
            except FileNotFoundError:
                action, reason = "build", "missing" if digest else "new-key"
            else:
                # Validate even an unpinned local directory before recommending
                # an expensive rebuild. Its contents cannot authorize reuse.
                _, cost, _ = _group(root, job, digest)
                size += cost
                if digest is None:
                    action, reason = "verify", "unpinned"
                elif job.build_kind == "release" or verify_skips:
                    action, reason = "verify", "release" if job.build_kind == "release" else "verify-skips"
                else:
                    action, reason = "reuse", "verified"
                    reusable[identity] = digest
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            # A missing child, mismatched receipt, malformed record or unsafe
            # path under an existing key must not be treated as a cache miss.
            action, reason = "blocked", "invalid-content"
        counts[action] += 1
        decisions.append(dict(owner=job.owner, name=job.name, job_xxh128=identity, action=action, reason=reason))
    if size > BUDGET:
        raise ValueError("placement group receipts exceed 5 MiB")
    return dict(decisions=decisions, counts=counts, reusable=reusable, group_receipt_bytes=size,
                pinned_missing=sum(row["reason"] == "missing" for row in decisions))


def produce(root, job, worker, *, verify=False, expected_receipt=None):
    """Dispatch only on a miss, or verify a rebuild against the existing seal."""
    identity = job.identity()
    parent = _parent(root, "placement-groups", job.owner, create=True)
    def build():
        context, records, fragments = worker(job)
        if (context.get("cuda_initialized") is not False or canonical(context.get("sms")) != b"188"
                or canonical(context.get("capability")) != b"[12,0]"):
            raise ValueError("invalid placement worker target or initialized CUDA")
        if (context.get("build_kind") != job.build_kind
                or key("toolchain", context["toolchain"]) != job.toolchain_xxh128):
            raise ValueError("worker toolchain or build kind differs from request")
        if "/programs/" in job.name:
            if set(fragments) != {"catalog.json"}:
                raise ValueError("unexpected generic payload")
            fragment = parse(fragments["catalog.json"])
            if normalizer.payload(fragment) != fragments["catalog.json"]:
                raise ValueError("noncanonical generic worker payload")
            recipe = normalizer.recipe(fragment, context["exporter"], context["args"])
            if list(normalizer.measured_records(fragment, records)) != list(records):
                raise ValueError("measured labels differ from local catalog")
        else:
            name = job.name.split("/", 1)[-1]
            if catalog.package_owner((name, context["exporter"], context["args"])) != job.owner:
                raise ValueError("package owner differs from request")
            recipe = [context["exporter"], context["args"], name]
            normalizer.check_package(name, records, fragments, context["args"])
        if key("recipe", recipe) != job.recipe_xxh128:
            raise ValueError("worker recipe differs from request")
        if not job.accepts_labels(records) or not fragments:
            raise ValueError("incomplete or reordered worker output")
        files = {"fragments/" + relative(k): data for k, data in fragments.items()}
        files["RECORDS.json"] = pack(records)
        for path, data in files.items():
            normalizer._no_pin(path.encode() + b"\0" + data, context["sparkinfer_revision"], context["source_tree_sha256"])
        if parse(files["RECORDS.json"])["sources_xxh128"] != job.reads_xxh128:
            raise ValueError("worker source reads differ from the declared inputs")
        return _install(parent / identity, "GROUP.json", _group_header(job), files, [],
                        expected_receipt=expected_receipt)
    def check(digest):
        return _group(root, job, expected_receipt if digest is None else digest)[0]
    return _locked(parent, identity, check, build,
                   verify or job.build_kind == "release")


def _set_header(selection, groups, checkout=CHECKOUT):
    inputs = selection.inputs(groups, checkout=checkout)
    return dict(schema=1, required_features=[], set_xxh128=key("set", inputs), **inputs)


def _check_views(files, pmul):
    required = {"all/share/PROGRAMS.json"}
    required.update(f"v4/{family}-{tp}-{context}/PROGRAMS.json" for family in ("flash", "pro")
                    for tp in (1, 2) for context in (131072, 1048576))
    if not required <= set(files) or not all(k.startswith(("all/", "v4/")) for k in files):
        raise ValueError("incomplete placement views")
    worker = files.get("all/share/PROGRAMS.spark.json")
    if (worker is not None) != bool(pmul):
        raise ValueError("inconsistent PMUL worker")
    if pmul:
        import hashlib
        if hashlib.sha256(worker).hexdigest() != pmul["worker_union"]:
            raise ValueError("PMUL worker checksum differs")


def _load_groups(root, groups):
    payloads, size = {}, 0
    for group in groups:
        _, cost, fragments = _group(root, group.job, group.receipt_xxh128)
        size += cost
        payloads[group.job.name] = fragments
    return payloads, size


def _snapshot(path, header, digest, size):
    raw, files = _read(path, "SET.json", header, digest)
    _check_views(files, header["pmul_aot_inputs"])
    if size + len(raw) > 0.8 * BUDGET:
        warnings.warn(f"placement receipts use {size + len(raw)} bytes (over 80% of {BUDGET})",
                      RuntimeWarning, stacklevel=2)
    return Snapshot(path, xxh128(raw), size + len(raw), files)


def read(root, selection, groups, receipt_xxh128, *, checkout=CHECKOUT):
    """Verify both views and all referenced groups against independently supplied roots."""
    header = _set_header(selection, groups, checkout)
    directory = _parent(root, "placement-sets", "sets") / header["set_xxh128"]
    _, size = _load_groups(root, groups)
    return _snapshot(directory, header, hexdigest(receipt_xxh128), size)


def publish(root, selection, groups, *, packets=None, verify=False, checkout=CHECKOUT, before_seal=None,
            expected_receipt=None):
    header = _set_header(selection, groups, checkout)
    identity = header["set_xxh128"]
    if expected_receipt is not None and not verify:
        raise ValueError("expected set receipt requires verified assembly")
    parent = _parent(root, "placement-sets", "sets", create=True)

    def validate():
        # Assembly, fsync and parity checks can outlive admission or a
        # previously verified group. Never expose either view on failure.
        if before_seal is not None:
            before_seal()
        if _implementation("assembler", checkout) != header["assembler_xxh128"]:
            raise ValueError("placement assembler changed during publication")
        for group in groups:
            _group(root, group.job, group.receipt_xxh128)

    def build():
        fragments, size = _load_groups(root, groups)
        files, empty = assembly.assemble(selection, fragments, packets, checkout)
        _check_views(files, selection.pmul_aot_inputs)
        raw = canonical(dict(**header, files=_inventory(files), empty=sorted(set(empty))))
        if expected_receipt is not None and xxh128(raw) != hexdigest(expected_receipt):
            raise ValueError("assembled set differs from the pinned receipt")
        if size + len(raw) > BUDGET:
            raise ValueError("placement receipts exceed 5 MiB")
        return _install(parent / identity, "SET.json", header, files, empty, validate), size

    def check(result):
        if result is None:
            # Verify a winner only after acquiring the set lock.
            _, size = _load_groups(root, groups)
            digest = None
        else:
            digest, size = result
        return _snapshot(parent / identity, header, digest, size)

    return _locked(parent, identity, check, build, verify)


def _transfer(root, destination, parts, identity, marker, expected, digest, validate=None):
    parent = _parent(destination, *parts, create=True)

    def build():
        directory = _parent(root, *parts) / identity
        raw, files = _read(directory, marker, expected, digest)
        # A seed may have queued behind another writer. Require admission
        # both before staging its group and after flushing it to disk.
        if marker == "GROUP.json" and validate is not None:
            validate()
        return _install(parent / identity, marker, expected, files, parse(raw)["empty"], validate)

    def check(installed):
        if installed is None and validate is not None:
            validate()
        _read(parent / identity, marker, expected, digest)
        return installed is not None

    return _locked(parent, identity, check, build, False)


def replicate(root, destination, selection, groups, receipt_xxh128, *, checkout=CHECKOUT, before_seal=None):
    """Copy sealed content between private stores. No refs, workers or promotion.

    The source and destination are separate offline staging roots. A failed
    attempt may leave complete groups for the next attempt. The paired set
    is always last, and only becomes visible under its verified identity.
    """
    for path in (root, destination):
        if path.name != "placement-offline" or path.resolve() != path.absolute():
            raise ValueError("replication requires real placement-offline roots")
    if root.absolute().is_relative_to(destination.absolute()) or destination.absolute().is_relative_to(root.absolute()):
        raise ValueError("overlapping placement stores")
    source = read(root, selection, groups, receipt_xxh128, checkout=checkout)
    if source.receipt_bytes > BUDGET:
        raise ValueError("placement receipts exceed 5 MiB")
    header = _set_header(selection, groups, checkout)
    if source.directory.name != header["set_xxh128"]:
        raise ValueError("placement assembler changed during replication")
    _parent(destination.parent, destination.name, create=True)

    copied = 0
    for group in groups:
        job = group.job
        copied += _transfer(root, destination, ("placement-groups", job.owner), job.identity(), "GROUP.json",
                           _group_header(job), group.receipt_xxh128)

    def validate_set():
        # The lock may have queued behind a previous attempt. Rebind inputs
        # and verify earlier group hits under that lock before either view.
        if before_seal is not None:
            before_seal()
        if _implementation("assembler", checkout) != header["assembler_xxh128"]:
            raise ValueError("placement assembler changed during replication")
        _load_groups(destination, groups)

    installed = _transfer(root, destination, ("placement-sets", "sets"), source.directory.name, "SET.json", header,
                         receipt_xxh128, validate_set)
    snapshot = read(destination, selection, groups, receipt_xxh128, checkout=checkout)
    return snapshot, dict(groups_copied=copied, set_copied=installed)
