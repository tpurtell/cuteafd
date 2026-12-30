"""Unit tests for HTTP LFS enforcement in ``scripts/corpus/long_context_bank.py``."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import huggingface_hub
from huggingface_hub import constants
from huggingface_hub.hf_api import RepoFile
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.corpus import long_context_bank as lcb


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeDatasetHub:
    """Minimal HfApi double for ``long_context_bank.cmd_publish``."""

    def __init__(self, *, v2_files: dict[str, bytes], v3_private: bool | None = None):
        self.v2_head = lcb.HF_V2_REVISION
        self.v2_private = False
        self.v3_private = v3_private
        self.v3_head = "0" * 40
        self.v2_tree = {
            rel: dict(bytes=len(data), git=_git_blob(data), lfs=None)
            for rel, data in v2_files.items()
        }
        self.v3_tree = {
            ".gitattributes": dict(bytes=10, git=_git_blob(b"*.parquet\n"), lfs=None),
        }
        self.create_repo_calls = []
        self.commit_calls = []

    def repo_info(self, repo_id, *, repo_type):
        assert repo_type == "dataset"
        if repo_id == lcb.HF_V2_REPO:
            return SimpleNamespace(sha=self.v2_head, private=self.v2_private)
        return SimpleNamespace(sha=self.v3_head, private=bool(self.v3_private))

    def create_repo(self, *, repo_id, repo_type, private, exist_ok):
        self.create_repo_calls.append((repo_id, repo_type, private, exist_ok))
        if self.v3_private is None:
            self.v3_private = private

    def list_repo_tree(self, repo_id, *, revision=None, recursive=False, repo_type=None):
        assert repo_type == "dataset"
        tree = self.v2_tree if repo_id == lcb.HF_V2_REPO else self.v3_tree
        return [
            RepoFile(
                path=rel,
                size=row["bytes"],
                oid=row["git"],
                lfs=dict(oid=row["lfs"], size=row["bytes"], pointerSize=130) if row["lfs"] else None,
            )
            for rel, row in tree.items()
        ]

    def create_commit(self, *, repo_id, repo_type, operations, parent_commit, commit_message, num_threads=None):
        assert repo_type == "dataset"
        assert parent_commit == self.v3_head
        for op in operations:
            data = Path(op.path_or_fileobj).read_bytes()
            lfs = hashlib.sha256(data).hexdigest() if op.path_in_repo.endswith(".parquet") else None
            self.v3_tree[op.path_in_repo] = dict(bytes=len(data), git=_git_blob(data), lfs=lfs)
        self.v3_head = f"{len(self.commit_calls) + 1:040x}"
        self.commit_calls.append(
            dict(
                repo_id=repo_id,
                repo_type=repo_type,
                files=[op.path_in_repo for op in operations],
                num_threads=num_threads,
                commit_message=commit_message,
            )
        )
        return SimpleNamespace(oid=self.v3_head)


def _publish_args(work_root: Path, v2_snapshot: Path, *, confirm_upload: bool = True, repo_id: str = lcb.HF_DATASET_REPO):
    return SimpleNamespace(
        work_root=work_root,
        v2_snapshot=v2_snapshot,
        repo_id=repo_id,
        confirm_upload=confirm_upload,
    )


def _stage_minimal_v3(tmp_path: Path) -> tuple[Path, Path, dict[str, bytes]]:
    work_root = tmp_path / "work"
    stage_dir = work_root / "staged_dataset"
    v2_snapshot = tmp_path / "v2_snapshot"
    stage_dir.mkdir(parents=True)
    v2_snapshot.mkdir(parents=True)

    inherited = {
        "calibration.jsonl": b'{"id": 1}\n',
        "README.md": b"# v2\n",
        "panel.json": b'{"schema": "v2"}\n',
        "SHA256SUMS": b"0" * 64 + b"  calibration.jsonl\n",
    }
    for rel, data in inherited.items():
        (v2_snapshot / rel).write_bytes(data)

    staged_files = {
        ".gitattributes": b"*.parquet filter=lfs diff=lfs merge=lfs -text\n",
        "calibration.jsonl": inherited["calibration.jsonl"],
        "README.md": b"# v3\n",
        "panel.json": b'{"schema": "agentic-quant-panel-v3"}\n',
        "SHA256SUMS": b"1" * 64 + b"  calibration.jsonl\n",
        "long_context/16k.jsonl": b'{"id": "lc1"}\n',
        "data/long_context_16k.parquet": b"PAR1fake-parquet-bytesPAR1",
    }
    for rel, data in staged_files.items():
        path = stage_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return work_root, v2_snapshot, inherited


def test_cmd_publish_requires_confirm_upload_and_env_disable_xet(tmp_path, monkeypatch):
    work_root, v2_snapshot, _ = _stage_minimal_v3(tmp_path)

    with pytest.raises(SystemExit, match="--confirm-upload"):
        lcb.cmd_publish(_publish_args(work_root, v2_snapshot, confirm_upload=False))

    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    with pytest.raises(SystemExit, match="HF_HUB_DISABLE_XET=1"):
        lcb.cmd_publish(_publish_args(work_root, v2_snapshot))

    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    with pytest.raises(SystemExit, match="HF_HUB_DISABLE_XET=1"):
        lcb.cmd_publish(_publish_args(work_root, v2_snapshot))


def test_cmd_publish_rejects_constants_xet_enabled_fail_closed(tmp_path, monkeypatch):
    work_root, v2_snapshot, _ = _stage_minimal_v3(tmp_path)
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setattr(huggingface_hub, "__version__", "1.33.0")
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", False)

    called = []
    monkeypatch.setattr(lcb, "validate_staged_dataset", lambda *a, **k: called.append("validate"))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: called.append("api"))

    with pytest.raises(SystemExit, match="HF_HUB_DISABLE_XET must be True"):
        lcb.cmd_publish(_publish_args(work_root, v2_snapshot))
    assert called == []


def test_cmd_publish_rejects_wrong_huggingface_hub_version(tmp_path, monkeypatch):
    work_root, v2_snapshot, _ = _stage_minimal_v3(tmp_path)
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setattr(huggingface_hub, "__version__", "2.2.0")
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", True)

    with pytest.raises(SystemExit, match="huggingface-hub==1.33.0"):
        lcb.cmd_publish(_publish_args(work_root, v2_snapshot))


def test_cmd_publish_uses_http_lfs_and_16_workers(tmp_path, monkeypatch, capsys):
    work_root, v2_snapshot, inherited = _stage_minimal_v3(tmp_path)
    hub = FakeDatasetHub(v2_files=inherited)

    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setattr(huggingface_hub, "__version__", "1.33.0")
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", True)
    monkeypatch.setattr(lcb, "validate_staged_dataset", lambda stage, v2: {"ok": True, "errors": []})
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: hub)

    rc = lcb.cmd_publish(_publish_args(work_root, v2_snapshot))
    assert rc == 0
    assert hub.create_repo_calls == [(lcb.HF_DATASET_REPO, "dataset", False, True)]
    assert len(hub.commit_calls) == 1
    assert hub.commit_calls[0]["repo_type"] == "dataset"
    assert hub.commit_calls[0]["num_threads"] == 16
    assert hub.commit_calls[0]["files"][0] == ".gitattributes"

    receipt = json.loads((work_root / "publish_receipt.json").read_text(encoding="utf-8"))
    assert receipt["ok"] is True
    assert receipt["v3_revision"] == hub.v3_head
    assert receipt["inherited_v2_files_verified"] == 1
    assert capsys.readouterr().out


def test_cmd_publish_rejects_visibility_mismatch(tmp_path, monkeypatch):
    work_root, v2_snapshot, inherited = _stage_minimal_v3(tmp_path)
    hub = FakeDatasetHub(v2_files=inherited, v3_private=True)

    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setattr(huggingface_hub, "__version__", "1.33.0")
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", True)
    monkeypatch.setattr(lcb, "validate_staged_dataset", lambda stage, v2: {"ok": True, "errors": []})
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: hub)

    with pytest.raises(SystemExit, match="target visibility"):
        lcb.cmd_publish(_publish_args(work_root, v2_snapshot))
    assert hub.commit_calls == []


def test_sanitized_reproduction_script_preserves_http_lfs_and_has_no_privacy_leaks():
    src = (REPO_ROOT / "scripts/corpus/long_context_bank.py").read_text(encoding="utf-8")
    sanitized = lcb.sanitize_reproduction_script("long_context_bank.py", src)
    assert "constants.HF_HUB_DISABLE_XET is not True" in sanitized
    assert "num_threads=HTTP_LFS_WORKERS" in sanitized
    assert "HTTP_LFS_WORKERS = 16" in sanitized
    assert lcb.scan_text_for_privacy_and_secrets(sanitized) == []
