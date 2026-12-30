"""Unit tests for ``quantization.mcq.hub_lfs`` across model and dataset repositories."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from huggingface_hub import constants
from huggingface_hub.hf_api import RepoFile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import hub_lfs, hub_requirements


def _blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHub:
    """In-memory HfApi double that records repo_type, num_threads, and committed trees."""

    def __init__(self, *, private=None, initial_gitattributes: bytes = b"*.safetensors filter=lfs\n"):
        self.private = private
        self.head = "0" * 40
        self.tree = {}
        if initial_gitattributes is not None:
            self.tree[".gitattributes"] = dict(
                bytes=len(initial_gitattributes),
                git=_blob(initial_gitattributes),
                lfs=None,
            )
        self.create_repo_calls = []
        self.repo_info_calls = []
        self.list_tree_calls = []
        self.commit_calls = []
        self.fail_at = None

    def create_repo(self, repo_id, *, repo_type, exist_ok, private):
        self.create_repo_calls.append((repo_id, repo_type, exist_ok, private))
        if self.private is None:
            self.private = private

    def repo_info(self, repo_id, *, repo_type):
        self.repo_info_calls.append((repo_id, repo_type))
        return SimpleNamespace(sha=self.head, private=bool(self.private))

    def list_repo_tree(self, repo_id, *, revision=None, recursive=False, repo_type=None):
        self.list_tree_calls.append((repo_id, revision, recursive, repo_type))
        return [
            RepoFile(
                path=name,
                size=row["bytes"],
                oid=row["git"],
                lfs=dict(oid=row["lfs"], size=row["bytes"], pointerSize=130) if row["lfs"] else None,
            )
            for name, row in self.tree.items()
        ]

    def create_commit(self, repo_id, operations, *, repo_type, revision, parent_commit, num_threads, commit_message):
        assert revision == "main"
        assert parent_commit == self.head
        if self.fail_at is not None and len(self.commit_calls) == self.fail_at:
            raise OSError("simulated interruption")
        for op in operations:
            assert op.upload_info.is_hashed
            data = Path(op.path_or_fileobj).read_bytes()
            lfs = hashlib.sha256(data).hexdigest() if op.path_in_repo.endswith(".safetensors") else None
            self.tree[op.path_in_repo] = dict(bytes=len(data), git=_blob(data), lfs=lfs)
        self.head = f"{len(self.commit_calls) + 1:040x}"
        self.commit_calls.append(
            dict(
                repo_id=repo_id,
                repo_type=repo_type,
                files=[op.path_in_repo for op in operations],
                num_threads=num_threads,
                commit_message=commit_message,
                revision=self.head,
            )
        )
        return SimpleNamespace(oid=self.head)


def _sdk_is_qualified() -> bool:
    return importlib.metadata.version("huggingface_hub") == hub_requirements.HUB_VERSION


needs_sdk = pytest.mark.skipif(not _sdk_is_qualified(), reason="needs the pinned huggingface_hub")


def _make_folder(tmp_path: Path, name: str = "payload") -> Path:
    folder = tmp_path / name
    (folder / "hout").mkdir(parents=True)
    (folder / "meta").mkdir(parents=True)
    (folder / "hout" / "layer_00.safetensors").write_bytes(b"A" * 2048)
    (folder / "hout" / "layer_01.safetensors").write_bytes(b"B" * 4096)
    (folder / "sensitivity.json").write_text('{"schema": "fitq-sensitivity-v1"}\n', encoding="utf-8")
    (folder / "meta" / "info.json").write_text('{"version": "2.0.3"}\n', encoding="utf-8")
    return folder


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
def test_remote_tree_forwards_repo_type(repo_type):
    hub = FakeHub()
    tree = hub_lfs.remote_tree(hub, "org/repo", hub.head, repo_type=repo_type)
    assert ".gitattributes" in tree
    assert hub.list_tree_calls == [("org/repo", hub.head, True, repo_type)]


def test_remote_tree_defaults_to_model_and_rejects_invalid_repo_type():
    hub = FakeHub()
    hub_lfs.remote_tree(hub, "org/model", hub.head)
    assert hub.list_tree_calls == [("org/model", hub.head, True, "model")]
    with pytest.raises(ValueError, match="unsupported repo_type"):
        hub_lfs.remote_tree(hub, "org/space", hub.head, repo_type="space")
    assert len(hub.list_tree_calls) == 1


@needs_sdk
@pytest.mark.parametrize("repo_type", ["model", "dataset"])
def test_upload_folder_forwards_repo_type_uses_16_workers_and_resumes(tmp_path, repo_type):
    folder = _make_folder(tmp_path)
    state = tmp_path / "state"
    hub = FakeHub(private=False)

    # Default UploadOptions uses 16 workers and works with state=None too.
    rev_no_state = hub_lfs.upload_folder(
        hub,
        "org/target",
        folder,
        commit_message=f"Upload {repo_type}",
        repo_type=repo_type,
    )
    assert rev_no_state == hub.head
    assert hub.repo_info_calls == [("org/target", repo_type)]
    assert all(call[3] == repo_type for call in hub.list_tree_calls)
    assert len(hub.commit_calls) == 1
    assert hub.commit_calls[0]["repo_type"] == repo_type
    assert hub.commit_calls[0]["num_threads"] == 16
    assert hub.commit_calls[0]["files"][:2] == ["hout/layer_01.safetensors", "hout/layer_00.safetensors"]

    # Interrupted multi-batch upload with persistent state resumes cleanly for the same repo_type.
    resumed_hub = FakeHub(private=False)
    resumed_hub.fail_at = 1
    options = hub_lfs.UploadOptions(workers=16, batch_files=2)
    with pytest.raises(OSError, match="simulated interruption"):
        hub_lfs.upload_folder(
            resumed_hub,
            "org/resumed",
            folder,
            state=state,
            commit_message="Resumable batch",
            options=options,
            repo_type=repo_type,
        )
    assert (state / "upload-hashes.json").is_file()
    assert len(resumed_hub.commit_calls) == 1
    resumed_hub.fail_at = None
    final_rev = hub_lfs.upload_folder(
        resumed_hub,
        "org/resumed",
        folder,
        state=state,
        commit_message="Resumable batch",
        options=options,
        repo_type=repo_type,
    )
    assert final_rev == resumed_hub.head
    assert len(resumed_hub.commit_calls) == 2
    assert {c["repo_type"] for c in resumed_hub.commit_calls} == {repo_type}
    assert {c["num_threads"] for c in resumed_hub.commit_calls} == {16}
    sent = [name for call in resumed_hub.commit_calls for name in call["files"]]
    assert len(sent) == len(set(sent)) == 4


@needs_sdk
@pytest.mark.parametrize("repo_type", ["model", "dataset"])
def test_upload_files_and_commit_batches_forward_repo_type(tmp_path, repo_type):
    folder = _make_folder(tmp_path)
    paths = hub_lfs.folder_files(folder, ())
    rows = hub_lfs.hashed_rows(paths, tmp_path / "hashes.json", workers=4)

    hub = FakeHub(private=False)
    rev = hub_lfs.upload_files(
        hub,
        "org/direct-files",
        rows,
        commit_message="Direct upload_files",
        repo_type=repo_type,
    )
    assert rev == hub.head
    assert hub.repo_info_calls == [("org/direct-files", repo_type)]
    assert all(call[3] == repo_type for call in hub.list_tree_calls)
    assert [c["repo_type"] for c in hub.commit_calls] == [repo_type]
    assert [c["num_threads"] for c in hub.commit_calls] == [16]

    batch_hub = FakeHub(private=False)
    verified = []
    batch_rev = hub_lfs.commit_batches(
        batch_hub,
        "org/direct-batches",
        rows,
        hub_lfs.upload_order(rows),
        revision=batch_hub.head,
        commit_message="Direct commit_batches",
        check_sources=lambda batch: None,
        verify=lambda commit, batch, ops: verified.extend(batch),
        options=hub_lfs.UploadOptions(workers=16, batch_files=2),
        repo_type=repo_type,
    )
    assert batch_rev == batch_hub.head
    assert len(verified) == 4
    assert {c["repo_type"] for c in batch_hub.commit_calls} == {repo_type}
    assert {c["num_threads"] for c in batch_hub.commit_calls} == {16}


@needs_sdk
@pytest.mark.parametrize("repo_type", ["model", "dataset"])
@pytest.mark.parametrize("remote_private,requested_private,match", [
    (True, False, "is not public"),
    (False, True, "is not private"),
])
def test_upload_folder_visibility_mismatch_fails_closed(tmp_path, repo_type, remote_private, requested_private, match):
    folder = _make_folder(tmp_path)
    hub = FakeHub(private=remote_private)
    with pytest.raises(ValueError, match=f"published {repo_type} repository {match}"):
        hub_lfs.upload_folder(
            hub,
            "org/mismatch",
            folder,
            commit_message="Visibility check",
            private=requested_private,
            repo_type=repo_type,
        )
    assert hub.commit_calls == []


@needs_sdk
def test_invalid_repo_type_rejected_fail_closed_before_hub_calls(tmp_path):
    folder = _make_folder(tmp_path)
    paths = hub_lfs.folder_files(folder, ())
    rows = hub_lfs.hashed_rows(paths, tmp_path / "hashes.json", workers=2)
    hub = FakeHub(private=False)

    with pytest.raises(ValueError, match="unsupported repo_type"):
        hub_lfs.upload_folder(hub, "org/x", folder, commit_message="bad", repo_type="space")
    with pytest.raises(ValueError, match="unsupported repo_type"):
        hub_lfs.upload_files(hub, "org/x", rows, commit_message="bad", repo_type="space")
    with pytest.raises(ValueError, match="unsupported repo_type"):
        hub_lfs.commit_batches(
            hub,
            "org/x",
            rows,
            list(rows),
            revision=hub.head,
            commit_message="bad",
            check_sources=lambda batch: None,
            verify=lambda commit, batch, ops: None,
            options=hub_lfs.UploadOptions(),
            repo_type="space",
        )
    assert hub.repo_info_calls == [] and hub.list_tree_calls == [] and hub.commit_calls == []


@needs_sdk
def test_xet_enabled_is_rejected_fail_closed(tmp_path, monkeypatch):
    folder = _make_folder(tmp_path)
    paths = hub_lfs.folder_files(folder, ())
    rows = hub_lfs.hashed_rows(paths, tmp_path / "hashes.json", workers=2)
    hub = FakeHub(private=False)

    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", False)

    with pytest.raises(ValueError, match="qualified huggingface_hub 1.33.0 over HTTP LFS"):
        hub_lfs.upload_folder(hub, "org/x", folder, commit_message="xet", repo_type="dataset")
    with pytest.raises(ValueError, match="qualified huggingface_hub 1.33.0 over HTTP LFS"):
        hub_lfs.upload_files(hub, "org/x", rows, commit_message="xet", repo_type="dataset")
    with pytest.raises(ValueError, match="qualified huggingface_hub 1.33.0 over HTTP LFS"):
        hub_lfs.commit_batches(
            hub,
            "org/x",
            rows,
            list(rows),
            revision=hub.head,
            commit_message="xet",
            check_sources=lambda batch: None,
            verify=lambda commit, batch, ops: None,
            options=hub_lfs.UploadOptions(),
            repo_type="dataset",
        )
    assert hub.repo_info_calls == [] and hub.list_tree_calls == [] and hub.commit_calls == []


@needs_sdk
@pytest.mark.parametrize("repo_type,private_flag", [("dataset", False), ("model", False), ("dataset", True)])
def test_cli_enforces_http_lfs_and_uploads_via_fake_api(tmp_path, monkeypatch, capsys, repo_type, private_flag):
    folder = _make_folder(tmp_path)
    (folder / "skip.tmp").write_text("ignore me\n", encoding="utf-8")
    state = tmp_path / "cli-state"
    hub = FakeHub()

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", False)

    argv = [
        "--repo", "wrldsuksgo2mars/test-upload",
        "--repo-type", repo_type,
        "--folder", str(folder),
        "--state", str(state),
        "--commit-message", f"Publish {repo_type}",
        "--ignore", "*.tmp",
    ]
    if private_flag:
        argv.append("--private")

    result = hub_lfs.main(argv, api=hub)
    captured = capsys.readouterr()
    printed = json.loads(captured.out)
    assert "HTTP LFS batch:" in captured.err and "HTTP LFS committed:" in captured.err

    assert result == printed
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"
    assert constants.HF_HUB_DISABLE_XET is True
    assert result["status"] == "passed"
    assert result["repo_type"] == repo_type
    assert result["private"] is private_flag
    assert result["workers"] == 16
    assert result["xet"] is False
    assert hub.create_repo_calls == [("wrldsuksgo2mars/test-upload", repo_type, True, private_flag)]
    assert hub.repo_info_calls == [("wrldsuksgo2mars/test-upload", repo_type)]
    assert all(call[3] == repo_type for call in hub.list_tree_calls)
    assert len(hub.commit_calls) == 1
    assert hub.commit_calls[0]["repo_type"] == repo_type
    assert hub.commit_calls[0]["num_threads"] == 16
    assert "skip.tmp" not in hub.commit_calls[0]["files"]
    assert len(hub.commit_calls[0]["files"]) == 4
    assert (state / "upload-hashes.json").is_file()


@needs_sdk
def test_cli_custom_workers_and_batch_files_without_state(tmp_path, monkeypatch, capsys):
    folder = _make_folder(tmp_path)
    hub = FakeHub()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    result = hub_lfs.main(
        [
            "--repo", "org/ds",
            "--repo-type", "dataset",
            "--folder", str(folder),
            "--workers", "8",
            "--batch-files", "2",
        ],
        api=hub,
    )
    assert result["workers"] == 8 and result["batch_files"] == 2
    assert len(hub.commit_calls) == 2
    assert {c["num_threads"] for c in hub.commit_calls} == {8}
    assert {c["repo_type"] for c in hub.commit_calls} == {"dataset"}
    assert capsys.readouterr().out


@needs_sdk
def test_cli_argument_and_guard_validation(tmp_path, monkeypatch):
    folder = _make_folder(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    for bad_argv in (
        [],
        ["--repo", "org/ds", "--folder", str(folder)],
        ["--repo", "org/ds", "--repo-type", "space", "--folder", str(folder)],
        ["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(folder), "--workers", "0"],
        ["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(folder), "--workers", "65"],
        ["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(folder), "--batch-files", "0"],
        ["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(folder), "--batch-files", "257"],
    ):
        with pytest.raises(SystemExit):
            hub_lfs.main(bad_argv, api=FakeHub())

    hub = FakeHub()
    with pytest.raises(ValueError, match="invalid Hub repository id"):
        hub_lfs.main(["--repo", "missing-slash", "--repo-type", "dataset", "--folder", str(folder)], api=hub)
    with pytest.raises(ValueError, match="not an existing directory"):
        hub_lfs.main(["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(tmp_path / "nope")], api=hub)
    with pytest.raises(ValueError, match="must lie outside --folder"):
        hub_lfs.main(
            ["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(folder), "--state", str(folder / "state")],
            api=hub,
        )
    with pytest.raises(ValueError, match="empty folder"):
        hub_lfs.main(["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(empty)], api=hub)
    assert hub.create_repo_calls == [] and hub.commit_calls == []

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ValueError, match="unset HF_HUB_OFFLINE"):
        hub_lfs.main(["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(folder)], api=hub)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    assert hub.create_repo_calls == []

    # Existing private repo cannot be uploaded without --private.
    private_hub = FakeHub(private=True)
    with pytest.raises(ValueError, match="published dataset repository is not public"):
        hub_lfs.main(["--repo", "org/private-ds", "--repo-type", "dataset", "--folder", str(folder)], api=private_hub)
    assert private_hub.commit_calls == []

    # Wrong huggingface_hub version fails closed before creating any repo.
    monkeypatch.setattr(hub_requirements.importlib.metadata, "version", lambda _: "2.0.0")
    wrong_sdk_hub = FakeHub()
    with pytest.raises(ValueError, match="qualified huggingface_hub 1.33.0 over HTTP LFS"):
        hub_lfs.main(["--repo", "org/ds", "--repo-type", "dataset", "--folder", str(folder)], api=wrong_sdk_hub)
    assert wrong_sdk_hub.create_repo_calls == []


def test_cli_module_invocation_help():
    proc = subprocess.run(
        [sys.executable, "-m", "quantization.mcq.hub_lfs", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--repo-type" in proc.stdout and "dataset" in proc.stdout and "model" in proc.stdout


def test_agents_md_documents_universal_http_lfs_rule():
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for token in (
        "HuggingFace Hub uploads (HTTP LFS only, never Xet)",
        "HF_HUB_DISABLE_XET=1",
        "huggingface_hub.constants.HF_HUB_DISABLE_XET = True",
        "quantization.mcq.hub_lfs",
        "python -m quantization.mcq.hub_lfs",
        'repo_type="model"|"dataset"',
    ):
        assert token in agents, f"AGENTS.md missing required HTTP LFS rule token: {token}"
