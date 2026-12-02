"""Private-HF checkpoint staging: one verified commit per finished layer.

This module never creates a repository, changes visibility, publishes model
metadata, or removes files on the Hub. The caller must have an explicitly
approved private placeholder and a run identity. Only the local generated
weight shards may be retired, after a durable acknowledgement of the exact
private commit and its complete remote tree.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from kimi_k3.uniform_k2.storage import atomic_json, file_identity, fsync_directory
from .bundle import regular
from .source_manifest import canonical, sha

GROUP = re.compile(r"(?:layer-(?:0[0-3][0-9]|04[0-7])|mtp-00[0-4]|head|native)")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
DIGEST = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
PREFIX = "inkling-private-staging"


class HubTransport:
    """Existing qualified HTTP LFS SDK; caller supplies auth without logging it."""

    def __init__(self, api):
        from hub_requirements import require_qualified_hub, use_http_lfs
        use_http_lfs()
        require_qualified_hub()
        self.api = api

    def head(self, repo):
        info = self.api.repo_info(repo, repo_type="model")
        return info.sha, info.private

    def tree(self, repo, revision):
        from hub_lfs import remote_tree
        return remote_tree(self.api, repo, revision)

    def commit(self, repo, rows, parent):
        from hub_lfs import receipt_operation, DEFAULT_WORKERS, MAX_BATCH_FILES
        if len(rows) > MAX_BATCH_FILES:
            raise ValueError("group exceeds atomic LFS commit file ceiling")
        operations = [receipt_operation(n, dict(row, path=str(row["path"]))) for n, row in sorted(rows.items())]
        return self.api.create_commit(repo, operations, repo_type="model", revision="main",
                                      parent_commit=parent, num_threads=DEFAULT_WORKERS,
                                      commit_message="Stage verified private Inkling group").oid


def _blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _json_row(data):
    return {"bytes": len(data), "sha256": sha(data), "git_blob": _blob(data)}


def _match(remote, row, *, weight):
    return (remote.get("bytes") == row["bytes"] and
            remote.get("blob") in ({row["sha256"]} if weight else {row["sha256"], row.get("git_blob")}))


def _validate_label(label):
    if not isinstance(label, str) or not GROUP.fullmatch(label):
        raise ValueError("unreviewed Inkling group name")
    return label


def _weight_name(label, name):
    expected = rf"(?:native|shared|original|k8-compact|k6-compact)-{re.escape(label)}-[0-9]{{4}}\.safetensors"
    if not isinstance(name, str) or not re.fullmatch(expected, name):
        raise ValueError("not a generated shard for this exact group")


def _sealed_group(label, group, identity):
    """Translate a complete DirectMCWriter receipt without reading weight bytes."""
    _validate_label(label)
    if group.get("complete") is not True or not group.get("shards"):
        raise ValueError("private staging requires a complete generated group")
    files = {}
    for row in group["shards"]:
        name = row["filename"]
        _weight_name(label, name)
        if name in files:
            raise ValueError("duplicate generated shard")
        receipt = row["receipt"]
        if (receipt.get("identity", {}).get("producer") != identity
                or receipt.get("identity", {}).get("group") != label
                or receipt.get("identity", {}).get("kind") != row["kind"]
                or receipt.get("tensors") != sorted(row["names"])
                or receipt.get("hash_algorithm", "sha256") != "sha256"
                or not DIGEST.fullmatch(receipt.get("sha256", ""))
                or type(receipt["file_identity"]["bytes"]) is not int
                or receipt["file_identity"]["bytes"] <= 0):
            raise ValueError("generated shard lacks sealed streaming SHA-256")
        files[name] = {"bytes": receipt["file_identity"]["bytes"], "sha256": receipt["sha256"],
                       "producer_file_identity": receipt["file_identity"]}
    return files


class PrivateStage:
    """One owner, one private placeholder, immutable group receipts.

    The coordinator must pass explicit confirmation and the approved initial
    commit. On a recovered VM, restore the small `journal/base.json` and
    acknowledgements, or import exact remote group receipts using
    `adopt_committed_group`; no unauthenticated directory is treated as ours.
    """

    def __init__(self, transport, repo, identity, journal, output, *, initial_commit,
                 confirmed_private=False, recover_existing=False):
        if confirmed_private is not True or not REPO.fullmatch(repo) or not COMMIT.fullmatch(initial_commit):
            raise ValueError("explicit approved private repository and initial commit required")
        self.transport, self.repo, self.identity = transport, repo, json.loads(canonical(identity))
        self.run_id = sha(canonical(self.identity))
        self.journal, self.output = Path(journal).absolute(), Path(output).absolute()
        self.journal.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.journal.resolve() != self.journal or self.output.resolve() != self.output:
            raise ValueError("staging roots must be real paths")
        self.acks = self.journal / "acks"
        self.drafts = self.journal / "drafts"
        for directory in (self.acks, self.drafts):
            directory.mkdir(mode=0o700, exist_ok=True)
            if directory.is_symlink():
                raise ValueError("staging journal refuses symlink")
        self.base_path = self.journal / "base.json"
        base = {"schema": "inkling-private-staging-v1", "repo": repo, "identity": self.identity,
                "run_id": self.run_id, "initial_commit": initial_commit}
        head, tree = self._read_private()
        if self.base_path.exists():
            if json.loads(self.base_path.read_text()) != base:
                raise ValueError("private staging run identity differs")
        else:
            if head != initial_commit or set(tree) - {".gitattributes"}:
                if not recover_existing or set(self.transport.tree(repo, initial_commit)) - {".gitattributes"}:
                    raise ValueError("private placeholder is not at the approved empty commit")
                # Do not bless current content merely from its path. Every
                # recovered group is independently adopted and the full remote
                # inventory is checked before the next upload/retirement.
                prefix = f"{PREFIX}/{self.run_id}/groups/"
                for name in set(tree) - {".gitattributes"}:
                    if name.startswith(prefix):
                        if not name.endswith(".json"):
                            raise ValueError("foreign private staging receipt")
                        _validate_label(name[len(prefix):-5])
                    else:
                        match = re.fullmatch(r"(?:native|shared|original|k8-compact|k6-compact)-(.*)-[0-9]{4}\.safetensors", name)
                        if not match:
                            raise ValueError("foreign private staging file")
                        _validate_label(match[1])
            atomic_json(self.base_path, base)

    def _read_private(self):
        revision, private = self.transport.head(self.repo)
        if private is not True or not COMMIT.fullmatch(revision):
            raise ValueError("staging destination must remain private")
        return revision, self.transport.tree(self.repo, revision)

    def _remote_receipt_path(self, label):
        return f"{PREFIX}/{self.run_id}/groups/{_validate_label(label)}.json"

    def _document(self, label, group):
        group = json.loads(canonical(group))
        return {"schema": "inkling-private-group-v1", "repo": self.repo,
                "identity": self.identity, "run_id": self.run_id, "label": label,
                "files": _sealed_group(label, group, self.identity), "producer_group": group}

    def _validate_document(self, doc, label):
        if doc != self._document(label, doc["producer_group"]):
            raise ValueError("private group receipt identity differs")

    def _expected_rows(self, doc, raw):
        label = doc["label"]
        self._validate_document(doc, label)
        return doc["files"] | {self._remote_receipt_path(label): _json_row(raw)}

    def _committed(self, *, except_label=None):
        rows = {}
        for p in sorted(self.acks.glob("*.json")):
            if p.is_symlink() or not p.is_file():
                raise ValueError("invalid staging acknowledgement path")
            ack = json.loads(p.read_text())
            label = _validate_label(p.stem)
            raw = canonical(ack["document"]) + b"\n"
            if (ack.get("schema") != "inkling-private-ack-v1" or ack.get("repo") != self.repo
                    or ack.get("label") != label or not COMMIT.fullmatch(ack.get("commit", ""))
                    or ack.get("receipt_sha256") != sha(raw)):
                raise ValueError("staging acknowledgement provenance differs")
            expected = self._expected_rows(ack["document"], raw)
            if label != except_label:
                if rows.keys() & expected.keys():
                    raise ValueError("duplicate remote group ownership")
                rows.update(expected)
        return rows

    @staticmethod
    def _verify_tree(tree, rows):
        if set(tree) - {".gitattributes"} != set(rows):
            raise ValueError("private remote tree contains missing or foreign paths")
        for name, row in rows.items():
            if not _match(tree[name], row, weight=name.endswith(".safetensors")):
                raise ValueError(f"private remote size/digest differs: {name}")

    def _ack(self, label, doc, raw, revision):
        result = {"schema": "inkling-private-ack-v1", "repo": self.repo, "label": label,
                  "commit": revision, "receipt_sha256": sha(raw), "document": doc}
        p = self.acks / (label + ".json")
        if p.exists():
            old = json.loads(p.read_text())
            if old.get("document") != doc or old.get("receipt_sha256") != sha(raw):
                raise ValueError("cannot replace a different committed acknowledgement")
            return old
        atomic_json(p, result)
        return result

    def stage_group(self, label, group):
        """Stage exact finished local group, or reconcile an interrupted commit."""
        doc = self._document(label, group)
        raw = canonical(doc) + b"\n"
        draft = self.drafts / (label + ".json")
        if draft.exists():
            if draft.read_bytes() != raw:
                raise ValueError("pending group changed")
        else:
            # Atomic durable group descriptor before any external side effect.
            from .shard_cache import atomic_json as write_canonical
            write_canonical(draft, doc)
        known = self._committed(except_label=label)
        expected = self._expected_rows(doc, raw)
        if known.keys() & expected.keys():
            raise ValueError("private group overlaps a confirmed group")
        head, tree = self._read_private()
        union = known | expected
        if set(tree) - {".gitattributes"} == set(union):
            self._verify_tree(tree, union)
            return self._ack(label, doc, raw, head)
        self._verify_tree(tree, known)
        if (self.acks / (label + ".json")).exists():
            raise ValueError("remote acknowledged group disappeared")
        if self.output.resolve() != self.output or not self.output.is_dir():
            raise ValueError("generated payload root changed")
        uploads = {}
        for name, row in doc["files"].items():
            path = regular(self.output, name)
            if file_identity(path) != row["producer_file_identity"]:
                raise ValueError("generated payload changed before staging")
            uploads[name] = dict(row, path=path)
        uploads[self._remote_receipt_path(label)] = dict(_json_row(raw), path=draft)
        commit = self.transport.commit(self.repo, uploads, head)
        current, new_tree = self._read_private()
        if commit != current or not COMMIT.fullmatch(commit):
            raise ValueError("private commit was not acknowledged at current head")
        # The returned commit must contain every prior group unchanged and
        # every new weight and private receipt byte; no partial group is allowed.
        self._verify_tree(new_tree, union)
        for name, row in doc["files"].items():
            if file_identity(regular(self.output, name)) != row["producer_file_identity"]:
                raise ValueError("generated payload changed during staging")
        if draft.read_bytes() != raw:
            raise ValueError("private group receipt changed during staging")
        return self._ack(label, doc, raw, commit)

    def adopt_committed_group(self, label, raw):
        """Restore a downloaded, exact private group receipt on a recycled VM.

        The caller must import all remote group descriptors together before
        running further computation. This helper verifies the named group's
        own receipt and all weight hashes without accepting partial commits.
        No deletion or new commit occurs.
        """
        doc = json.loads(raw)
        self._validate_document(doc, label)
        if raw != canonical(doc) + b"\n":
            raise ValueError("remote receipt not canonical")
        expected = self._expected_rows(doc, raw)
        revision, tree = self._read_private()
        for name, row in expected.items():
            if name not in tree or not _match(tree[name], row, weight=name.endswith(".safetensors")):
                raise ValueError("remote recovered group differs or is incomplete")
        return self._ack(label, doc, raw, revision)

    def all_groups_verified(self, labels):
        """Check exact intended completed group set, not model publish readiness."""
        expected_labels = {_validate_label(x) for x in labels}
        if len(expected_labels) != len(labels):
            raise ValueError("duplicate expected group labels")
        found = {p.stem for p in self.acks.glob("*.json")}
        if found != expected_labels:
            raise ValueError("not all expected groups have durable acknowledgements")
        rows = self._committed()
        revision, tree = self._read_private()
        self._verify_tree(tree, rows)
        return {"private": True, "commit": revision, "groups": sorted(found),
                "weight_bytes": sum(x["bytes"] for n, x in rows.items() if n.endswith(".safetensors")),
                "model_ready": False}

    def retire_group_payload(self, label):
        """Delete only exact generated local weights after rechecking private ACK."""
        _validate_label(label)
        path = self.acks / (label + ".json")
        if not path.is_file() or path.is_symlink():
            raise ValueError("retirement requires durable group acknowledgement")
        ack = json.loads(path.read_text())
        doc = ack["document"]
        self._validate_document(doc, label)
        _, tree = self._read_private()
        self._verify_tree(tree, self._committed())
        if self.output.resolve() != self.output or not self.output.is_dir():
            raise ValueError("generated payload root changed")
        removed = []
        # Check every still-present weight before removing any, preserving failed
        # evidence if a local filename has been reused/replaced.
        for name, row in doc["files"].items():
            target = self.output / name
            if not target.exists() and not target.is_symlink():
                continue
            if file_identity(regular(self.output, name)) != row["producer_file_identity"]:
                raise ValueError("refuse retirement of changed local payload")
            removed.append(target)
        for target in removed:
            target.unlink()
        fsync_directory(self.output)
        return [p.name for p in removed]


class StagedWriter:
    """Bind existing DirectMCWriter groups to the private durability barrier.

    Do not call the original writer's group_complete/finalize after payload
    retirement: those APIs intentionally require every local shard. This
    adapter owns only per-group staging and explicit metadata recovery.
    """

    def __init__(self, writer, stager):
        self.writer, self.stager = writer, stager
        if (writer.identity != stager.identity or Path(writer.output).absolute() != stager.output):
            raise ValueError("private staging and direct writer identities differ")

    def group_complete(self, label):
        label = _validate_label(label)
        path = self.stager.acks / (label + ".json")
        group = self.writer.state["groups"].get(label)
        if not path.exists():
            return False
        if path.is_symlink() or not group:
            raise ValueError("remote acknowledgement lacks matching producer group")
        ack = json.loads(path.read_text())
        expected = self.stager._document(label, group)
        if ack.get("document") != expected:
            raise ValueError("remote acknowledgement differs from direct group")
        _, tree = self.stager._read_private()
        self.stager._verify_tree(tree, self.stager._committed())
        return True

    def stage_completed(self, label, *, retire_payload):
        """Resume after the local writer completed but upload/retirement did not."""
        group = self.writer.state["groups"].get(_validate_label(label))
        if not group:
            raise ValueError("missing local direct writer group")
        ack = self.stager.stage_group(label, group)
        if retire_payload:
            self.stager.retire_group_payload(label)
        return ack

    def write_group(self, label, *, retire_payload, **entries):
        if self.group_complete(label):
            # Only a previously verified immutable group can skip local input
            # validation. Its exact source/packed entries remain in the receipt.
            return self.stage_completed(label, retire_payload=retire_payload)
        self.writer.write_group(label, **entries)
        return self.stage_completed(label, retire_payload=retire_payload)

    def restore_writer_groups(self, receipts):
        """Restore local writer group metadata from exact remote descriptors.

        Use only after the caller has reacquired its approved private repo and
        original identity. Never rewrite producer file identities or invent
        local shard files; all absent payloads remain verified remote groups.
        """
        restored = {}
        for label, raw in sorted(receipts.items()):
            ack = self.stager.adopt_committed_group(label, raw)
            restored[label] = ack["document"]["producer_group"]
        self.stager.all_groups_verified(list(restored))
        existing = self.writer.state["groups"]
        if any(label not in restored or group != restored[label] for label, group in existing.items()):
            raise ValueError("cannot replace existing direct writer group metadata")
        self.writer.state["groups"] = restored
        atomic_json(self.writer.state_path, self.writer.state)
        return restored

    def finalize(self, **_kwargs):
        raise RuntimeError("private staged payloads require separate full-package validation before metadata publication")
