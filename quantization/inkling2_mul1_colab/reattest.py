"""Rebind a received stage to its new inode without editing producer evidence.

The bundle receiver already validates SHA-256 of every transported file. A
derived StageStore manifest additionally validates each original record extent
and checksum. Original manifests and receiver receipts remain at the immutable
import root. The working stage uses hard links, not another activation copy.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

from kimi_k3.core_k6.storage import StageStore
from kimi_k3.uniform_k2.storage import atomic_json, verify_receipt
from .bundle import fsync_dir, regular, safe_relative, stat_identity
from .shard_cache import digest_file
from .source_manifest import sha


def restore_stage(imported, bundle_manifest, source_stage, store, *, identity, generation):
    imported = Path(imported).absolute()
    if imported.resolve() != imported or not imported.is_dir():
        raise ValueError("import root must be a real directory")
    raw = Path(bundle_manifest).read_bytes()
    declared = json.loads(raw)
    receipt = json.loads(regular(imported, "bundle-import-receipt.json").read_text())
    if (declared.get("schema") != "inkling2-colab-bundle-v1"
            or receipt.get("schema") != "inkling2-colab-import-v1"
            or receipt.get("manifest_sha256") != sha(raw)
            or any(x.get("identity") != identity or x.get("generation") != generation
                   for x in (declared, receipt))):
        raise ValueError("stage import bundle identity differs")
    if set(declared["files"]) != set(receipt["files"]):
        raise ValueError("stage import file inventory differs")
    stage_path = safe_relative(source_stage)
    stage = stage_path.name

    def received(name):
        name = (stage_path / safe_relative(name)).as_posix()
        producer = declared["files"][name]
        observed = receipt["files"][name]
        p = regular(imported, name)
        if (producer["sha256"] != observed["sha256"]
                or producer["producer_file_identity"] != observed["producer_file_identity"]
                or producer["bytes"] != observed["received_file_identity"]["bytes"]
                or stat_identity(p) != observed["received_file_identity"]):
            raise ValueError(f"stage import receipt differs: {name}")
        return p, observed

    original_path, original_record = received("manifest.json")
    if digest_file(original_path) != original_record["sha256"]:
        raise ValueError("producer stage manifest changed after receive")
    original = json.loads(original_path.read_text())
    if original.get("identity") != identity or original.get("stage") != stage or store.identity != identity:
        raise ValueError("stage producer or working identity differs")
    StageStore._validate_entries(original["entries"])
    result = deepcopy(original)
    files = {}
    # Validate every original extent before creating any consumer files.
    for entry in result["entries"]:
        filename = entry["filename"]
        p, observed = received(filename)
        if entry["file_identity"] != observed["producer_file_identity"]:
            raise ValueError(f"producer stage file stat disagrees with bundle: {filename}")
        entry["file_identity"] = observed["received_file_identity"]
        verify_receipt(p, entry, checksum=True)
        files[filename] = p

    dst = store.directory(stage)
    if dst.exists():
        raise FileExistsError(dst)
    dst.mkdir(mode=0o700)
    # A partially constructed working stage has no manifest and is never
    # advertised as complete. Keep the immutable original import for retry.
    for filename, path in files.items():
        target = dst / filename
        os.link(path, target, follow_symlinks=False)
        if stat_identity(target) != stat_identity(path):
            raise ValueError("working stage hard link differs")
    fsync_dir(dst)
    fsync_dir(store.root)
    atomic_json(dst / "manifest.json", result)
    loaded = store.load(stage)
    if loaded != result:
        raise ValueError("restored stage failed committed-store validation")
    return loaded
