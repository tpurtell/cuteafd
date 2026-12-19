"""``python -m quantization.mcq postpublish-inputs --root RUN_ROOT``

Turns a finished ``mcq publish`` into the two inputs ``mc_postpublish stage``
takes: the packet and the publication audit. The audit is the result of a check
made here, without a token: the Hub tree at the receipt's revision holds exactly
the receipt's files plus the Hub's ``.gitattributes``, and every file's size and
identity (LFS SHA256, or Git blob id for a regular file) equals the receipt's.
The audit, with the status ``stage`` requires, is written only when that check
passes; on any difference nothing is left for ``stage`` to accept.

Reads ``RUN_ROOT/publish-receipt.json``; writes ``packet.json``, ``audit.json``
and ``gitattributes`` (the Hub's attributes file, fetched without a token, the
one file ``stage`` cannot take from the package) into ``RUN_ROOT/postpublish``.
No package file is read. Environment: as ``publish`` (the gate venv, network,
``HF_HUB_OFFLINE`` unset); no torch.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

from . import hub_lfs
from .publish import SCHEMA as RECEIPT_SCHEMA

AUDIT_STATUS = "anonymous-exact-tree-sizes-and-payload-identities-verified"  # mc_postpublish.verified_inputs
ATTRIBUTES = ".gitattributes"
PACKET_SCHEMA, AUDIT_SCHEMA = "cuteafd-mcq-postpublish-packet-v1", "cuteafd-mcq-postpublish-audit-v1"


def _atomic(path, data):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _document(value):
    return (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()


def _git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def read_receipt(path):
    """The files a passed public ``mcq publish`` verified: (repo, revision, {name: {bytes, blob, sha256}})."""
    receipt = json.loads(Path(path).read_text())
    if receipt.get("schema") != RECEIPT_SCHEMA or receipt.get("status") != "passed":
        raise ValueError(f"postpublish-inputs needs a passed mcq publish receipt ({path})")
    if receipt.get("private") is not False:
        raise ValueError("a private repository has no tree to check without a token")
    repo, revision, manifest = receipt["repo"], receipt["revision"], receipt["manifest"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("the receipt does not pin a published commit")
    if not manifest or len(manifest) != receipt.get("files") or ATTRIBUTES in manifest:
        raise ValueError("the receipt's manifest differs from its file count")
    for name, row in manifest.items():
        if (type(row.get("bytes")) is not int or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256")))
                or not isinstance(row.get("blob"), str)):
            raise ValueError(f"malformed receipt row: {name}")
    return repo, revision, manifest


def check_tree(tree, manifest):
    """The published tree against the receipt: {name: {bytes, sha256, storage[, git_blob]}} or a refusal."""
    remote = set(tree) - {ATTRIBUTES}
    if remote != set(manifest):
        raise ValueError(f"the Hub tree differs from the receipt: missing {sorted(set(manifest) - remote)[:4]}, "
                         f"unexpected {sorted(remote - set(manifest))[:4]}")
    if ATTRIBUTES not in tree:
        raise ValueError("the Hub tree has no .gitattributes")
    files = {}
    for name, row in sorted(manifest.items()):
        published = tree[name]
        if published.get("bytes") != row["bytes"]:
            raise ValueError(f"published size differs from the receipt: {name}")
        if published.get("blob") != row["blob"]:
            raise ValueError(f"published identity differs from the receipt: {name}")
        if published["blob"] == row["sha256"]:
            files[name] = dict(bytes=row["bytes"], sha256=row["sha256"], storage="lfs")
        elif name.endswith(".safetensors"):
            raise ValueError(f"published shard is not an LFS object: {name}")
        else:
            files[name] = dict(bytes=row["bytes"], sha256=row["sha256"], storage="git", git_blob=published["blob"])
    return files


def fetch_attributes(repo, revision):
    """The Hub's own attributes file at the pinned revision, without a token."""
    import tempfile
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory() as scratch:
        path = hf_hub_download(repo, ATTRIBUTES, revision=revision, repo_type="model", token=False,
                               local_dir=scratch)
        return Path(path).read_bytes()


def build(root, *, api=None, fetch=None):
    """Check the publication without a token and write the packet, the audit and the attributes file."""
    root = Path(root).resolve()
    receipt_path, target = root / "publish-receipt.json", root / "postpublish"
    packet_path, audit_path, attributes_path = target / "packet.json", target / "audit.json", target / "gitattributes"
    # Before anything is read: an earlier packet and audit never outlive a run that does not pass,
    # whether the receipt is missing, malformed or refused, or the Hub check fails.
    for stale in (audit_path, packet_path):
        stale.unlink(missing_ok=True)
    repo, revision, manifest = read_receipt(receipt_path)
    target.mkdir(parents=True, exist_ok=True)
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=False)
    tree = hub_lfs.remote_tree(api, repo, revision)
    files = check_tree(tree, manifest)
    attributes = (fetch or fetch_attributes)(repo, revision)
    if len(attributes) != tree[ATTRIBUTES]["bytes"] or _git_blob(attributes) != tree[ATTRIBUTES]["blob"]:
        raise ValueError("the fetched .gitattributes differs from the published tree")
    files[ATTRIBUTES] = dict(bytes=len(attributes), sha256=hashlib.sha256(attributes).hexdigest(), storage="git",
                             git_blob=tree[ATTRIBUTES]["blob"])
    receipt_sha256 = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    packet = _document(dict(
        schema=PACKET_SCHEMA, repo_id=repo, revision=revision, receipt_sha256=receipt_sha256,
        new_files={name: dict(bytes=row["bytes"], sha256=row["sha256"]) for name, row in files.items()},
        copy_files={}, copies={}))
    audit = dict(schema=AUDIT_SCHEMA, status=AUDIT_STATUS, repo_id=repo, commit=revision, token=False,
                 packet_sha256=hashlib.sha256(packet).hexdigest(), receipt_sha256=receipt_sha256, files=files)
    _atomic(attributes_path, attributes)
    _atomic(packet_path, packet)
    _atomic(audit_path, _document(audit))
    return dict(status=AUDIT_STATUS, repo_id=repo, commit=revision, files=len(files),
                lfs_files=sum(row["storage"] == "lfs" for row in files.values()),
                total_bytes=sum(row["bytes"] for row in files.values()),
                packet=str(packet_path), audit=str(audit_path), attributes=str(attributes_path))


def main(args):
    if os.environ.get("HF_HUB_OFFLINE"):
        raise ValueError("postpublish-inputs checks the Hub: unset HF_HUB_OFFLINE")
    return build(args.root)
