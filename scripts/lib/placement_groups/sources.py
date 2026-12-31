"""Verified engine and SparkInfer snapshots for scoped placement queries."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import importlib.util
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tomllib

from .identity import hexdigest, parse, relative, xxh128

ROOT = Path(__file__).resolve().parents[3]
FORK = "third_party/sparkinfer"
LOCK = FORK + ".lock.json"
REPOSITORY = "https://github.com/tpurtell/sparkinfer-glmrt"
_spec = importlib.util.spec_from_file_location(
    "placement_fork_source", ROOT / "scripts/build/verify-sparkinfer-source.py")
_verifier = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_verifier)


def _git(repository, *args):
    return subprocess.check_output(["git", "-C", str(repository), *args])


def _ignored(name):
    return "__pycache__" in name.split("/") or name.endswith((".pyc", ".pyo"))


@dataclass(frozen=True)
class File:
    mode: str
    data: bytes

    @cached_property
    def xxh128(self):
        return xxh128(self.data)

    @cached_property
    def sha256(self):
        return hashlib.sha256(self.data).hexdigest()


class Tree:
    def __init__(self, files):
        self.files, self.directories = {}, {""}
        for name, entry in files.items():
            relative(name)
            if entry.mode not in ("100644", "100755", "120000") or _ignored(name):
                raise ValueError(f"unsupported source {name}")
            self.files[name] = entry
            self.directories.update(p.as_posix() for p in PurePosixPath(name).parents if p.parts)
        if self.directories.intersection(files):
            raise ValueError("source shadows a directory")
        for name, entry in self.files.items():
            if entry.mode == "120000":
                self.resolve(name)

    def resolve(self, name, follow=True):
        parts, chain, todo = [], [], relative(name).split("/")
        while todo:
            part = todo.pop(0)
            if part in ("", "."):
                continue
            if part == "..":
                if not parts:
                    raise ValueError("source symlink escapes its repository")
                parts.pop()
                continue
            here = "/".join([*parts, part])
            entry = self.files.get(here)
            if entry and entry.mode == "120000" and (follow or todo):
                target = entry.data.decode()
                if len(chain) >= 40 or not target or target.startswith("/") or "\0" in target:
                    raise ValueError(f"invalid source symlink {here}")
                chain.append([here, target])
                todo[:0] = target.split("/")
            else:
                parts.append(part)
        final = "/".join(parts)
        item = self.files.get(final)
        kind = ("symlink" if item.mode == "120000" else "file") if item else (
            "directory" if final in self.directories else "absent")
        return final, kind, chain

    def project(self, root, selected=None):
        root = Path(root)
        root.mkdir()
        names = self.files if selected is None else selected
        for name in sorted(names):
            path = root / relative(name)
            if name in self.directories:
                path.mkdir(parents=True, exist_ok=True)
                continue
            item = self.files[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            if item.mode == "120000":
                path.symlink_to(item.data.decode())
            else:
                path.write_bytes(item.data)
                path.chmod(0o555 if item.mode == "100755" else 0o444)
        for path in [*root.rglob("*"), root]:
            if not path.is_symlink() and path.is_dir():
                path.chmod(0o555)


def _entries(repository, commit):
    hexdigest(commit, 40)
    for line in _git(repository, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if not line:
            continue
        header, name = line.split(b"\t", 1)
        mode, kind, oid = header.decode().split()
        yield relative(name.decode()), mode, kind, oid


def _blobs(repository, entries):
    """One cat-file process per immutable tree. Archive export-ignore rules never run."""
    objects, files = {}, {}
    command = ["git", "-C", str(repository), "cat-file", "--batch"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        for name, mode, kind, oid in entries:
            if kind != "blob":
                raise ValueError(f"not a source blob: {name}")
            if oid not in objects:
                process.stdin.write(oid.encode() + b"\n")
                process.stdin.flush()
                result = process.stdout.readline().decode().split()
                if len(result) != 3 or result[:2] != [oid, "blob"]:
                    raise ValueError(f"unavailable source blob {oid}")
                size = int(result[2])
                data = process.stdout.read(size)
                if len(data) != size or process.stdout.read(1) != b"\n":
                    raise ValueError("short Git blob")
                objects[oid] = data
            files[name] = File(mode, objects[oid])
        process.stdin.close()
        if process.wait():
            raise ValueError("git cat-file failed")
    return Tree(files)


def _working(repository, fork):
    root = Path(repository)
    entries = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    # A Git-ignored helper can still shadow an import. Do not discard it unless
    # the source verifier itself ignores that path (e.g. __pycache__).
    ignored = _git(root, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--",
                   *((".",) if fork else ("python", "scripts", "docker")))
    paths = (entries + ignored).split(b"\0")
    # The native planner enumerates every direct config, even if ignored by Git.
    if not fork:
        directory = root / "examples/configs"
        if directory.parent.is_symlink() or directory.is_symlink():
            raise ValueError("linked examples/configs directory")
        if directory.is_dir():
            for path in directory.iterdir():
                if path.suffix == ".config":
                    if path.is_dir():
                        raise ValueError(f"unexpected config directory {path}")
                    paths.append(os.fsencode(path.relative_to(root)))
    files = {}
    for data in paths:
        if not data:
            continue
        name = relative(data.decode())
        if name in files or _ignored(name) or fork and _verifier._ignored(Path(name)):
            continue
        path = root / name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(mode):  # gitlink, resolved independently
            continue
        if stat.S_ISLNK(mode):
            files[name] = File("120000", os.readlink(path).encode())
        elif stat.S_ISREG(mode):
            files[name] = File("100755" if mode & 0o111 else "100644", path.read_bytes())
        else:
            raise ValueError(f"unsupported source {path}")
    return Tree(files)


def _validate_fork(tree, lock):
    for name in ("LICENSE", "pyproject.toml", "b12x/__init__.py"):
        if name not in tree.files or tree.files[name].mode == "120000":
            raise ValueError(f"missing fork source {name}")
    if tomllib.loads(tree.files["pyproject.toml"].data.decode())["project"]["name"] != "b12x":
        raise ValueError("unexpected fork package")
    digest = hashlib.sha256()
    for name, f in sorted(tree.files.items()):
        digest.update(f.mode.encode() + b" " + name.encode() + b"\0")
        digest.update(f.data)
        digest.update(b"\0")
    if digest.hexdigest() != hexdigest(lock["source_tree_sha256"], 64):
        raise ValueError("SparkInfer Git tree does not match source lock")


def snapshot(root, commit=None, *, fork_repository=None):
    """Resolve a commit and exact gitlink, or capture working bytes including untracked inputs.

    An explicit fork repository may be the verified bare mirror. Missing commits fail here
    so the caller can populate the mirror before staging or running any compiler.
    """
    root = Path(root)
    fork = Path(fork_repository) if fork_repository else root / FORK
    revision = commit or _git(root, "rev-parse", "HEAD").decode().strip()
    entries = list(_entries(root, revision))
    links = {name: oid for name, mode, kind, oid in entries if (mode, kind) == ("160000", "commit")}
    if commit:
        engine = _blobs(root, (row for row in entries if row[2] == "blob" and not _ignored(row[0])))
    else:
        engine = _working(root, False)
    if engine.files[LOCK].mode != "100644":
        raise ValueError("unexpected source lock mode")
    lock = parse(engine.files[LOCK].data)
    try:
        _verifier.validate_lock(lock, LOCK)
    except _verifier.VerificationError as exc:
        raise ValueError("invalid source lock") from exc
    if (_verifier._normalized_repository(lock["repository"]) != REPOSITORY
            or _verifier._normalized_repository(_git(fork, "remote", "get-url", "origin").decode()) != REPOSITORY
            or links.get(FORK) != hexdigest(lock["revision"], 40)):
        raise ValueError("source lock, repository or gitlink differs")
    if commit:
        source = _blobs(fork, (row for row in _entries(fork, lock["revision"])
                               if not _verifier._ignored(Path(row[0]))))
    else:
        if (fork.resolve() != (root / FORK).resolve()
                or _git(fork, "rev-parse", "HEAD").decode().strip() != lock["revision"]
                or _git(fork, "status", "--porcelain", "--untracked-files=all")):
            raise ValueError("working fork not at clean target revision")
        source = _working(fork, True)
    _validate_fork(source, lock)
    return {"engine": engine, "fork": source}
