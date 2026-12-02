"""Portable, content-authenticated checkpoint handoff for supervised Colab jobs.

The caller supplies only the new frontier/group files after local durability.
A bundle is a transport artifact, not a second MC package. Unlike inode-based
scratch receipts, its identity survives a VM restart or transport to NVMe.
No existing receipt or imported file is rewritten or removed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile

from .source_manifest import canonical, sha

CHUNK = 8 << 20


def safe_relative(name):
    p = PurePosixPath(name)
    if (not isinstance(name, str) or not name or p.is_absolute() or p.as_posix() != name
            or any(x in ("", ".", "..") for x in p.parts) or "\\" in name
            or any(c in name for c in "\0\r\n")):
        raise ValueError(f"unsafe bundle path: {name!r}")
    return p


def regular(root, name):
    p = root.joinpath(*safe_relative(name).parts)
    for p0 in (p, *p.parents):
        if p0 == root:
            break
        if p0.is_symlink():
            raise ValueError(f"bundle refuses symlink: {name}")
    if not p.is_file():
        raise ValueError(f"bundle source is not a regular file: {name}")
    return p


class DigestReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes = 0

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        self.bytes += len(data)
        return data


def stat_identity(path):
    s = path.stat()
    return {"bytes": s.st_size, "inode": s.st_ino, "mtime_ns": s.st_mtime_ns}


def fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seal(root, paths, archive, manifest, *, identity, generation, max_payload_bytes):
    """Write exact new immutable files into a bounded tar and content manifest."""
    root, archive, manifest = (Path(x).absolute() for x in (root, archive, manifest))
    if root.resolve() != root or root.is_symlink() or not root.is_dir():
        raise ValueError("bundle root must be a real directory")
    if archive.exists() or manifest.exists() or archive == manifest:
        raise ValueError("bundle output already exists")
    paths = list(paths)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("empty or duplicate bundle inputs")
    files = {n: regular(root, n) for n in sorted(paths)}
    if archive in files.values() or manifest in files.values():
        raise ValueError("bundle outputs overlap source")
    planned = sum(p.stat().st_size for p in files.values())
    if planned > max_payload_bytes:
        raise ValueError("bundle exceeds explicit payload budget")
    records = {}
    with archive.open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            for name, p in files.items():
                before = stat_identity(p)
                info = tarfile.TarInfo(name)
                info.size, info.mode = before["bytes"], 0o600
                with p.open("rb") as inp:
                    reader = DigestReader(inp)
                    tar.addfile(info, reader)
                if stat_identity(p) != before or reader.bytes != info.size:
                    raise ValueError(f"source changed during bundle write: {name}")
                records[name] = {"bytes": info.size, "sha256": reader.digest.hexdigest(),
                                  "producer_file_identity": before}
        stream.flush()
        os.fsync(stream.fileno())
    result = {"schema": "inkling2-colab-bundle-v1", "identity": identity,
              "generation": generation, "payload_bytes": planned, "files": records}
    with manifest.open("xb") as stream:
        stream.write(canonical(result) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(archive.parent)
    if manifest.parent != archive.parent:
        fsync_dir(manifest.parent)
    return result


def receive(archive, manifest, destination, *, expected_identity, expected_generation,
            max_payload_bytes):
    """Verify each transported byte, write a new destination and import receipt.

    An interrupted or invalid import leaves a separate incomplete destination;
    it never claims success or changes an existing frontier. The caller may
    publish the frontier only after the returned receipt is durable.
    """
    archive, manifest, destination = (Path(x).absolute() for x in (archive, manifest, destination))
    raw = manifest.read_bytes()
    doc = json.loads(raw)
    if (doc.get("schema") != "inkling2-colab-bundle-v1"
            or doc.get("identity") != expected_identity
            or doc.get("generation") != expected_generation):
        raise ValueError("bundle identity/generation differs")
    entries = doc["files"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("empty bundle manifest")
    for n, info in entries.items():
        safe_relative(n)
        if (type(info["bytes"]) is not int or info["bytes"] < 0
                or len(info["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in info["sha256"])):
            raise ValueError("invalid bundle record")
    size = sum(x["bytes"] for x in entries.values())
    if size != doc["payload_bytes"] or size > max_payload_bytes:
        raise ValueError("bundle payload exceeds declared budget")
    if destination.exists() or destination.parent.resolve() != destination.parent:
        raise ValueError("destination must be new and have real parent")
    destination.mkdir(mode=0o700)
    imported = {}
    with tarfile.open(archive, mode="r|*") as tar:
        for member in tar:
            name = member.name
            safe_relative(name)
            if not member.isfile() or name not in entries or name in imported:
                raise ValueError(f"unexpected tar member: {name}")
            expected = entries[name]
            if member.size != expected["bytes"]:
                raise ValueError(f"tar size differs: {name}")
            path = destination.joinpath(*safe_relative(name).parts)
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            digest = hashlib.sha256()
            written = 0
            with tar.extractfile(member) as source, path.open("xb") as out:
                while block := source.read(CHUNK):
                    written += len(block)
                    if written > expected["bytes"]:
                        raise ValueError(f"tar member exceeds declared size: {name}")
                    out.write(block)
                    digest.update(block)
                out.flush()
                os.fsync(out.fileno())
            if written != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"transported content differs: {name}")
            imported[name] = {"sha256": expected["sha256"],
                              "producer_file_identity": expected["producer_file_identity"],
                              "received_file_identity": stat_identity(path)}
    if set(imported) != set(entries):
        raise ValueError("bundle omitted declared files")
    receipt = {"schema": "inkling2-colab-import-v1", "manifest_sha256": sha(raw),
               "identity": expected_identity, "generation": expected_generation,
               "files": imported}
    reserved = destination / "bundle-import-receipt.json"
    with reserved.open("xb") as stream:
        stream.write(canonical(receipt) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    for directory in sorted({p.parent for p in destination.rglob("*") if p.is_file()}, key=lambda p: len(p.parts), reverse=True):
        fsync_dir(directory)
    fsync_dir(destination)
    fsync_dir(destination.parent)
    return receipt


def seal_manifest(root, paths, manifest, *, identity, generation, max_payload_bytes):
    """Seal an existing direct-file transfer set without a second tar copy.

    Use when an approved transport can copy exact named files independently.
    The producer keeps the immutable files until a receipt for this exact
    manifest is returned. This function performs no transport or eviction.
    """
    root, manifest = (Path(x).absolute() for x in (root, manifest))
    if root.resolve() != root or not root.is_dir() or manifest.exists():
        raise ValueError("manifest source must be a real directory and output new")
    paths = list(paths)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("empty or duplicate manifest inputs")
    files = {n: regular(root, n) for n in sorted(paths)}
    if manifest in files.values() or "bundle-import-receipt.json" in files:
        raise ValueError("manifest output overlaps source or reserved receipt")
    planned = sum(p.stat().st_size for p in files.values())
    if planned > max_payload_bytes:
        raise ValueError("manifest exceeds explicit payload budget")
    records = {}
    for name, p in files.items():
        before = stat_identity(p)
        digest = hashlib.sha256()
        total = 0
        with p.open("rb") as stream:
            while block := stream.read(CHUNK):
                digest.update(block)
                total += len(block)
        if stat_identity(p) != before or total != before["bytes"]:
            raise ValueError(f"source changed during manifest sealing: {name}")
        records[name] = {"bytes": total, "sha256": digest.hexdigest(),
                         "producer_file_identity": before}
    if sum(v["bytes"] for v in records.values()) != planned:
        raise ValueError("manifest file sizes changed before sealing")
    result = {"schema": "inkling2-colab-bundle-v1", "identity": identity,
              "generation": generation, "payload_bytes": planned, "files": records}
    with manifest.open("xb") as stream:
        stream.write(canonical(result) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(manifest.parent)
    return result


def attest_files(destination, manifest, *, expected_identity, expected_generation, max_payload_bytes):
    """Verify a direct-file transfer in place and commit a portable receipt.

    Unlike receive(tar), all declared files must already exist in a dedicated
    receiver directory. No second payload copy is produced. Unexpected leaves
    or failed checks never publish a receipt.
    """
    destination, manifest = (Path(x).absolute() for x in (destination, manifest))
    if destination.resolve() != destination or not destination.is_dir():
        raise ValueError("direct import root must be a real directory")
    raw = manifest.read_bytes()
    doc = json.loads(raw)
    if (doc.get("schema") != "inkling2-colab-bundle-v1"
            or doc.get("identity") != expected_identity
            or doc.get("generation") != expected_generation):
        raise ValueError("direct import identity/generation differs")
    entries = doc["files"]
    if not isinstance(entries, dict) or not entries or "bundle-import-receipt.json" in entries:
        raise ValueError("invalid direct import inventory")
    for n, info in entries.items():
        safe_relative(n)
        if (type(info["bytes"]) is not int or info["bytes"] < 0
                or not isinstance(info["sha256"], str) or len(info["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in info["sha256"])):
            raise ValueError("invalid direct import record")
    size = sum(x["bytes"] for x in entries.values())
    if doc["payload_bytes"] != size or size > max_payload_bytes:
        raise ValueError("direct import exceeds declared payload budget")
    found = set()
    for path in destination.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and not path.is_file()):
            raise ValueError("unexpected direct import leaf")
        if path.is_file():
            found.add(path.relative_to(destination).as_posix())
    if found != set(entries):
        raise ValueError("direct import file inventory differs")
    imported = {}
    for name, expected in entries.items():
        path = regular(destination, name)
        before = stat_identity(path)
        if before["bytes"] != expected["bytes"]:
            raise ValueError(f"direct import file size differs: {name}")
        h = hashlib.sha256()
        seen = 0
        with path.open("rb") as stream:
            while block := stream.read(CHUNK):
                seen += len(block)
                h.update(block)
            os.fsync(stream.fileno())
        if seen != before["bytes"] or h.hexdigest() != expected["sha256"] or stat_identity(path) != before:
            raise ValueError(f"direct import content differs: {name}")
        imported[name] = {"sha256": expected["sha256"],
                          "producer_file_identity": expected["producer_file_identity"],
                          "received_file_identity": before}
    receipt = {"schema": "inkling2-colab-import-v1", "manifest_sha256": sha(raw),
               "identity": expected_identity, "generation": expected_generation,
               "files": imported}
    for directory in sorted({p.parent for p in destination.rglob("*") if p.is_file()},
                            key=lambda p: len(p.parts), reverse=True):
        fsync_dir(directory)
    reserved = destination / "bundle-import-receipt.json"
    with reserved.open("xb") as stream:
        stream.write(canonical(receipt) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(destination)
    fsync_dir(destination.parent)
    return receipt
