"""``mcq publish`` against a fake Hub: resume, baseline mismatch, dry run, privacy, verification, receipt."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
from huggingface_hub.hf_api import RepoFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hub_lfs
from mcq import cli, publish

REPO = "org/model"


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHub:
    """Just the HfApi calls the shared uploader makes; commits are parent-guarded and in memory."""

    def __init__(self):
        self.private, self.created, self.tree, self.head = None, [], {}, "0" * 40
        self.batches, self.workers, self.fail_at, self.tamper = [], [], None, None

    def create_repo(self, repo, repo_type, exist_ok, private):
        self.created.append((repo, private))
        self.private = private if self.private is None else self.private

    def repo_info(self, repo, **kwargs):
        return SimpleNamespace(sha=self.head, private=self.private)

    def list_repo_tree(self, repo, revision=None, **kwargs):
        return [RepoFile(path=n, size=r["bytes"], oid=r["git"],
                         lfs=dict(oid=r["lfs"], size=r["bytes"], pointerSize=130) if r["lfs"] else None)
                for n, r in self.tree.items()]

    def create_commit(self, repo, operations, *, parent_commit, num_threads, **kwargs):
        assert parent_commit == self.head
        if self.fail_at is not None and len(self.batches) == self.fail_at:
            raise OSError("interrupted")
        for op in operations:
            assert op.upload_info.is_hashed and op.path_in_repo not in self.tree
            data = Path(op.path_or_fileobj).read_bytes()
            lfs = hashlib.sha256(data).hexdigest() if op.path_in_repo.endswith(".safetensors") else None
            if self.tamper == op.path_in_repo:
                lfs = "f" * 64
            self.tree[op.path_in_repo] = dict(bytes=len(data), git=blob(data), lfs=lfs)
        self.batches.append([op.path_in_repo for op in operations])
        self.workers.append(num_threads)
        self.head = f"{len(self.batches):040x}"
        return SimpleNamespace(oid=self.head)


def _sdk_is_qualified():
    import importlib.metadata
    import hub_requirements
    return importlib.metadata.version("huggingface_hub") == hub_requirements.HUB_VERSION


# The MCQ dev image carries an older SDK without the pinned upload API; those tests run in the
# pinned quantization environment (gate venv) with the rest of quantization/tests.
needs_sdk = pytest.mark.skipif(not _sdk_is_qualified(), reason="needs the pinned huggingface_hub")


@pytest.fixture
def package(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "config.json").write_text('{"a": 1}\n')
    (output / "cuteafd-mc.json").write_text('{"schema": "x"}\n')
    for i in range(5):
        (output / f"experts-{i:05d}.safetensors").write_bytes(bytes([i]) * (100 + i))
    baseline = tmp_path / "output.sha256"
    baseline.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                for p in sorted(output.iterdir())))
    root = tmp_path / "run"
    root.mkdir()
    (root / "verification.json").write_text(json.dumps(
        dict(status="passed", output=str(output), inventory=publish.inventory(output, baseline))))
    return SimpleNamespace(output=output, baseline=baseline, root=root)


def run(package, hub, **kwargs):
    options = kwargs.pop("options", hub_lfs.UploadOptions(workers=16, batch_files=2))
    return publish.publish(package.output, REPO, package.baseline, package.root, api=hub, options=options, **kwargs)


@needs_sdk
def test_failed_batch_resumes_without_resending_committed_files(package):
    hub = FakeHub()
    hub.fail_at = 1
    with pytest.raises(OSError, match="interrupted"):
        run(package, hub)
    committed = [name for batch in hub.batches for name in batch]
    assert len(committed) == 2
    hub.fail_at = None
    receipt = run(package, hub)
    sent = [name for batch in hub.batches for name in batch]
    assert len(sent) == len(set(sent)) == 7 and sent[:2] == committed
    assert set(hub.workers) == {16} and all(len(batch) <= 2 for batch in hub.batches)
    assert receipt["status"] == "passed" and receipt["files"] == 7 and not receipt["xet"]
    saved = json.loads((package.root / "publish-receipt.json").read_text())
    assert saved["revision"] == hub.head and saved["manifest"]["experts-00000.safetensors"]["blob"]
    # A third run commits nothing and still verifies.
    count = len(hub.batches)
    assert run(package, hub)["status"] == "passed" and len(hub.batches) == count


@needs_sdk
def test_weights_are_never_hashed_by_publish(package, monkeypatch):
    hashed = []
    real = hub_lfs.hashed_rows
    monkeypatch.setattr(hub_lfs, "hashed_rows", lambda paths, *a, **k: hashed.extend(paths) or real(paths, *a, **k))
    run(package, FakeHub())
    assert sorted(set(hashed)) == ["config.json", "cuteafd-mc.json"]


@needs_sdk
def test_baseline_mismatch_refuses_before_any_hub_call(package):
    hub = FakeHub()
    lines = package.baseline.read_text().replace("  config.json", "  config.json").splitlines()
    lines = [("0" * 64 + "  config.json") if line.endswith("  config.json") else line for line in lines]
    package.baseline.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="differs from the baseline: config.json"):
        run(package, hub)
    assert hub.created == [] and hub.batches == []


@needs_sdk
def test_weight_without_baseline_row_is_refused(package):
    hub = FakeHub()
    package.baseline.write_text("".join(l + "\n" for l in package.baseline.read_text().splitlines()
                                        if "experts-00003" not in l))
    with pytest.raises(ValueError, match="without a baseline sha256"):
        run(package, hub)
    assert hub.created == []


@needs_sdk
def test_hub_side_oid_mismatch_fails_verification(package):
    hub = FakeHub()
    hub.tamper = "experts-00002.safetensors"
    with pytest.raises(ValueError, match="identity differs|inventory differs"):
        run(package, hub)
    assert not (package.root / "publish-receipt.json").exists()


@needs_sdk
def test_repositories_are_created_public_and_a_private_one_is_refused(package):
    hub = FakeHub()
    assert run(package, hub)["private"] is False
    assert hub.created == [(REPO, False)] and hub.private is False
    private = FakeHub()
    private.private = True  # A pre-existing private repo cannot be filled.
    with pytest.raises(ValueError, match="not public"):
        run(package, private)
    assert private.batches == []
    with pytest.raises(SystemExit):
        cli.main(["publish", str(package.output), "--repo", REPO, "--baseline", str(package.baseline),
                  "--root", str(package.root), "--private"])


def test_dry_run_prints_plan_and_touches_nothing(package, capsys, monkeypatch):
    monkeypatch.setattr(publish, "publish", lambda *a, **k: pytest.fail("dry run uploaded"))
    cli.main(["publish", str(package.output), "--repo", REPO, "--baseline", str(package.baseline),
              "--root", str(package.root), "--dry-run", "--upload-batch-files", "32"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "dry-run" and plan["workers"] == 16
    assert [f["name"] for f in plan["files"]][:5] == [f"experts-{i:05d}.safetensors" for i in (4, 3, 2, 1, 0)]
    assert [b["files"] for b in plan["batches"]] == [7]
    small = publish.plan(package.output, package.baseline, hub_lfs.UploadOptions(batch_files=4))[0]
    assert [b["files"] for b in small["batches"]] == [4, 3]
    assert plan["total_bytes"] == sum(f["bytes"] for f in plan["files"])
    assert not (package.root / "publish").exists()


def test_cli_defaults_pin_http_lfs_16_workers_and_batch_range(package, monkeypatch, capsys):
    seen = {}
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.setattr(publish, "publish", lambda *a, **k: seen.update(k) or dict(status="passed"))
    cli.main(["publish", str(package.output), "--repo", REPO, "--baseline", str(package.baseline),
              "--root", str(package.root)])
    assert (seen["options"].workers, seen["options"].batch_files) == (16, 48) and "private" not in seen
    with pytest.raises(ValueError, match="32 to 64"):
        cli.main(["publish", str(package.output), "--repo", REPO, "--baseline", str(package.baseline),
                  "--root", str(package.root), "--upload-batch-files", "8"])


@needs_sdk
def test_publish_sets_xet_off(package, monkeypatch):
    import os
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    run(package, FakeHub())
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


@pytest.mark.parametrize("status", ["pilot-passed", "failed", None])
def test_unverified_package_is_refused_before_the_hub(package, status):
    path = package.root / "verification.json"
    if status is None:
        path.unlink()
    else:
        path.write_text(json.dumps(dict(status=status, output=str(package.output),
                                        inventory=publish.inventory(package.output, package.baseline))))
    hub = FakeHub()
    with pytest.raises(ValueError, match="every package check passed"):
        run(package, hub)
    assert hub.created == [] and hub.batches == []


def loader_pending(run_package, **changes):
    """The report ``verify`` writes without ``--planner``: every package check passed, loader not run."""
    report = dict(status="loader-pending", output=str(run_package.output), loader="not run",
                  heldout=[dict(module="m", heldout_nmse=1e-3, heldout_bar=1e-2)], package=dict(kind="plain"),
                  golden_decode=[dict(module="m")], inventory=publish.inventory(run_package.output, run_package.baseline))
    report.update(changes)
    (run_package.root / "verification.json").write_text(json.dumps(
        {name: value for name, value in report.items() if value is not None}))


@needs_sdk
def test_loader_pending_verification_is_accepted_and_recorded(package):
    loader_pending(package)
    hub = FakeHub()
    receipt = run(package, hub)
    assert receipt["status"] == "passed" and receipt["verification"] == dict(status="loader-pending", loader="not run")
    assert sum(len(batch) for batch in hub.batches) == 7 and receipt["files"] == 7


def test_loader_pending_dry_run_is_accepted_without_the_hub(package):
    loader_pending(package)
    args = SimpleNamespace(dry_run=True, root=package.root, output=package.output, baseline=package.baseline,
                           repo=REPO, upload_workers=16, upload_batch_files=32)
    result = publish.main(args)
    assert result["status"] == "dry-run" and result["verification"]["loader"] == "not run"


@pytest.mark.parametrize("changes", [dict(package=None), dict(golden_decode=None), dict(heldout=None),
                                     dict(heldout=[]), dict(loader="failed: not servable"),
                                     dict(status="package-failed")],
                         ids=["no-package-check", "no-golden-decode", "no-heldout", "empty-heldout",
                              "loader-ran-and-failed", "failed-status"])
def test_a_failed_or_missing_package_check_is_refused(package, changes):
    loader_pending(package, **changes)
    hub = FakeHub()
    with pytest.raises(ValueError, match="every package check passed|not a complete package verification"):
        run(package, hub)
    assert hub.created == [] and hub.batches == []


@pytest.mark.parametrize("change", ["weight-size", "add", "no-inventory"])
def test_loader_pending_inventory_mismatch_is_refused(package, change):
    loader_pending(package)
    if change == "weight-size":
        weight = package.output / "experts-00001.safetensors"
        weight.write_bytes(weight.read_bytes() + b"x")
    elif change == "add":
        (package.output / "extra.json").write_text("{}")
    else:
        loader_pending(package, inventory=None)
    hub = FakeHub()
    with pytest.raises(ValueError, match="differs from the one verified"):
        run(package, hub)
    assert hub.created == []


def test_baseline_names_are_normalized_before_duplicate_check(package):
    package.baseline.write_text(f"{'a' * 64}  shard.safetensors\n{'b' * 64}  ./shard.safetensors\n")
    with pytest.raises(ValueError, match="repeated baseline name"):
        publish.read_baseline(package.baseline)


@pytest.mark.parametrize("change", ["add", "replace-small-cp-p", "weight-size", "missing", "no-inventory"])
def test_package_changed_after_verification_is_refused(package, change):
    import os
    import shutil
    weight, small = package.output / "experts-00001.safetensors", package.output / "config.json"
    if change == "add":
        (package.output / "extra.json").write_text("{}")
    elif change == "replace-small-cp-p":
        stat = small.stat()
        other = package.root / "other.json"
        other.write_text('{"a": 2}\n')  # Same size, different bytes, original mtime restored.
        os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        shutil.copy2(other, small)
        assert small.stat().st_size == stat.st_size and small.stat().st_mtime_ns == stat.st_mtime_ns
    elif change == "weight-size":
        stat = weight.stat()
        weight.write_bytes(weight.read_bytes() + b"x")
        os.utime(weight, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    elif change == "missing":
        small.unlink()
    else:
        (package.root / "verification.json").write_text(json.dumps(dict(status="passed", output=str(package.output))))
    hub = FakeHub()
    with pytest.raises(ValueError, match="differs from the one verified"):
        run(package, hub)
    assert hub.created == []
