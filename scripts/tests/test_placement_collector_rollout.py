"""Offline collector packages with actual checkout sources and isolated local Git history."""
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from scripts.lib.placement_groups import preflight as gate

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("rollout", ROOT / "scripts/build/placement-collector-rollout.py")
rollout = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rollout)


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    observed = tmp_path / "observations"
    observed.mkdir()
    repo.mkdir()
    monkeypatch.setattr(rollout, "ROOT", repo)
    monkeypatch.setattr(gate, "required_hosts", lambda: {"raptor", "moa"})

    def git(*args):
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org",
                        "-c", "commit.gpgsign=false", *args], cwd=repo, check=True, capture_output=True)

    def capture(host):
        monkeypatch.setattr(rollout.socket, "gethostname", lambda: host + ".example.org")
        row = rollout.inventory(repo)
        (observed / (host + ".inventory")).write_text(json.dumps(row))
        return row["head"]

    git("init")
    for name in [*rollout.FILES, rollout.CONFIG, "third_party/sparkinfer.lock.json"]:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, repo / name)
    with (repo / rollout.COLLECTOR).open("a") as stream:
        stream.write("\n# prior collector\n")
    (repo / rollout.NEST_KACHE).unlink()
    git("add", ".")
    git("commit", "-m", "Prior collector")
    capture("moa")
    shutil.copy(ROOT / rollout.COLLECTOR, repo / rollout.COLLECTOR)
    shutil.copy(ROOT / rollout.NEST_KACHE, repo / rollout.NEST_KACHE)
    git("add", rollout.NEST_KACHE)
    git("commit", "-am", "Refresh collector")
    with (repo / rollout.CONFIG).open("a") as stream:
        stream.write("\n# local settings\n")
    target = capture("raptor")
    return repo, target, observed


def test_reproducible_minimal_delta_preserves_local_settings(fleet):
    raw, plan = rollout.package(*fleet)
    assert rollout.package(*fleet)[0] == raw
    assert not plan["seed_ready"]
    assert plan["hosts"]["raptor"]["update"] == []
    assert plan["hosts"]["moa"]["update"] == [rollout.NEST_KACHE, rollout.COLLECTOR]
    assert plan["hosts"]["raptor"]["preserve_config_sha256"] == gate.file_sha(fleet[0] / rollout.CONFIG)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        name = "files/" + rollout.COLLECTOR
        assert archive.getnames() == ["ROLLOUT.json", "files/" + rollout.NEST_KACHE, name]
        assert archive.extractfile(name).read() == (ROOT / rollout.COLLECTOR).read_bytes()
        assert json.load(archive.extractfile("ROLLOUT.json")) == plan


@pytest.mark.parametrize("failure", ["head", "host", "drift", "missing", "extra", "target"])
def test_unverified_inputs_never_produce_delta(fleet, failure):
    repo, target, directory = fleet
    path = directory / "moa.inventory"
    row = json.loads(path.read_bytes())
    if failure == "head":
        row["head"] = "HEAD"
    elif failure == "host":
        row["host"] = "raptor"
    elif failure == "drift":
        row["files"][rollout.COLLECTOR] = gate.file_sha(ROOT / rollout.COLLECTOR)
    elif failure == "extra":
        path = directory / "unknown.inventory"
    elif failure == "target":
        target = row["head"]
    path.write_text(json.dumps(row))
    if failure == "missing":
        path.unlink()
    with pytest.raises(ValueError):
        rollout.package(repo, target, directory)


def test_verify_rejects_trailing_payload_and_pack_refuses_overwrite(fleet, monkeypatch, tmp_path, capsys):
    _, target, directory = fleet
    archive = tmp_path / "bundle.tar"

    def invoke(action):
        monkeypatch.setattr(sys, "argv", ["collector", action, "--target", target,
                                         "--inventories", str(directory), str(archive)])
        rollout.main()

    invoke("pack")
    invoke("verify")
    assert len(set(capsys.readouterr().out.splitlines())) == 1
    with archive.open("ab") as stream:
        stream.write(b"unexpected payload")
    for action in ("pack", "verify"):
        with pytest.raises(SystemExit) as error:
            invoke(action)
        assert error.value.code == 2
        assert archive.read_bytes().endswith(b"unexpected payload")


def test_streamed_inventory_works_without_importing_the_host_collector(fleet, tmp_path):
    repo, _, _ = fleet
    collector = repo / rollout.COLLECTOR
    collector.write_text('raise AssertionError("old collector executed")')
    result = subprocess.run(
        [sys.executable, "-IB", "-", "inventory", "--checkout", repo],
        input=Path(rollout.__file__).read_bytes(), cwd=tmp_path, capture_output=True, check=True)
    observed = json.loads(result.stdout)
    assert observed["files"][rollout.COLLECTOR] == gate.file_sha(collector)
    assert observed["files"][gate.PARITY_MANIFEST] == gate.file_sha(repo / gate.PARITY_MANIFEST)


@pytest.fixture
def current(fleet, tmp_path):
    from scripts.lib.placement_publications import STORES, checkout_fingerprints

    builds = tmp_path / "builds"
    fingerprints = checkout_fingerprints(ROOT)
    for role, name in STORES.items():
        store = builds / name
        publication = store / "published"
        publication.mkdir(parents=True)
        metadata = dict(fingerprints[role], engine_commit=fleet[1])
        (publication / "INPUTS.json").write_text(json.dumps(metadata))
        (store / "current").symlink_to(publication.name)
    return builds


def test_bound_rollout_rejects_a_moved_pointer_even_with_identical_bytes(fleet, current, monkeypatch, tmp_path):
    _, target, directory = fleet
    archive = tmp_path / "bound.tar"
    args = ["--target", target, "--inventories", str(directory), str(archive)]
    bound = ["--current-builds", str(current), *args]

    def invoke(action, argv):
        monkeypatch.setattr(sys, "argv", ["collector", action, *argv])
        rollout.main()

    invoke("pack", bound)
    invoke("verify", bound)
    with pytest.raises(SystemExit):
        invoke("verify", args)
    link = current / "v4-placement-inputs/current"
    shutil.copytree(link.resolve(), link.parent / "successor")
    link.unlink()
    link.symlink_to("successor")
    with pytest.raises(SystemExit):
        invoke("verify", bound)


@pytest.mark.parametrize("field", ["engine_commit", "sparkinfer_revision", "source_tree_sha256"])
def test_mixed_current_pair_fails_closed(fleet, current, field):
    path = current / "placement-inputs/current/INPUTS.json"
    metadata = json.loads(path.read_bytes())
    metadata[field] = gate.digest(path.read_bytes())[:len(metadata[field])]
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="target lock|mixed current"):
        rollout.package(*fleet, current)


def test_recheck_first_store_when_second_is_hashed(fleet, current, monkeypatch):
    first = current / "placement-inputs/current"
    original = gate.file_sha

    def digest(path):
        if path.name == "INPUTS.json" and "v4-placement-inputs" in path.parts:
            first.unlink()
            first.symlink_to("successor")
        return original(path)

    monkeypatch.setattr(gate, "file_sha", digest)
    with pytest.raises(ValueError, match="changed during inspection"):
        rollout.package(*fleet, current)
