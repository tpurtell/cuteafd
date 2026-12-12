"""Offline checks using filtered ERNIE snapshot, repo and shared nest --json ls listings."""
import json
import subprocess
from pathlib import Path

import pytest

from scripts.nest import check_replicas as audit

SHA = "09ff8d43b2f40f687082bb4b6e5eb316bc7ee423"
REPO = "wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC"
SELECTOR = f"hf:{REPO}@{SHA}"
ARGS = ["--hub", "/mnt/sparknest/hf-home/hub"]


@pytest.fixture
def listings(monkeypatch):
    rows = json.loads(Path(__file__).with_name("fixtures").joinpath("nest-ernie-ls.json").read_text())
    remaining = {row["path"]: row for row in rows}

    def run(command, **kwargs):
        assert command[:2] == ["nest", "--json"]
        assert kwargs["timeout"] > 0
        if command[2:] == ["cluster", "ls"]:
            data = {"nodes": [{"name": name} for name in ("raptor", "rhea", "dodo")]}
        elif command[2:] == ["store", "ls"]:
            data = {"stores": [{"name": "scratch", "gateways": [["raptor", {"healthy": True}]]}]}
        else:
            assert command[2] == "ls" and command[3] in remaining
            data = remaining.pop(command[3])  # one call per directory
            if data.get("fail"):
                return subprocess.CompletedProcess(command, 1, "", "EIO")
        return subprocess.CompletedProcess(command, 0, json.dumps(data), "")

    monkeypatch.setattr(audit.subprocess, "run", run)
    return [row["entries"] for row in rows], remaining


def test_ernie_real_placements(listings, capsys):
    assert audit.main([*ARGS, SELECTOR, SELECTOR]) == 1
    out, err = capsys.readouterr()
    assert not err and not listings[1]
    assert out.count("SINGLE dodo ") == 3
    assert "SINGLE rhea " in out and "/config.json -> " in out
    assert "SINGLE raptor " in out and " -> /hf-home/hub/blobs/0a/" in out
    assert "revisions=1 ok=0 single=5 unknown=0" in out


@pytest.mark.parametrize("selection", [["--pins"], ["--kept"], ["--pins", "--kept"]])
def test_pins_and_kept_dedup(tmp_path, listings, capsys, selection):
    hub = tmp_path / "hf-home/hub"
    keep = audit.pins.repo_dir(hub, "model", REPO) / "refs/keep"
    keep.mkdir(parents=True)
    (keep / "existing").write_text(SHA)
    configs = tmp_path / "examples/configs"
    configs.mkdir(parents=True)
    (configs / "model.config").write_text(f"MODEL_ID={REPO}\nMODEL_REVISION={SHA}\n")
    for directory in listings[0]:
        for entry in directory:
            if entry["kind"] == "regular":
                entry["hosts"] = ["raptor (D3)", "rhea"]
    assert audit.main(["--root", str(tmp_path), "--hub", str(hub), "--mount", str(tmp_path),
                       *selection]) == 0
    assert "revisions=1 ok=5 single=0 unknown=0" in capsys.readouterr().out
    assert list(keep.iterdir()) == [keep / "existing"]


@pytest.mark.parametrize("change", [
    {"hosts": []}, {"hosts": "rhea"}, {"hosts": ["archive", "rhea"]},
    {"writing_on": "rhea"}, {"kind": "symlink", "target": "missing"},
    {"kind": "symlink", "target": "/outside"},
])
def test_unknown_overrides_single(listings, capsys, change):
    listings[0][2][0].update(change)
    assert audit.main([*ARGS, SELECTOR]) == 2
    out, err = capsys.readouterr()
    assert "single=4 unknown=1" in out
    assert "UNKNOWN" in err and "k6-compact-outer-0001.safetensors" in err


def test_same_host_disks_and_nested_file(listings, capsys):
    snapshot = listings[0][0]
    snapshot.append({"name": "nested", "kind": "directory"})
    nested = next(iter(listings[1])) + "/nested"
    listings[1][nested] = {"path": nested, "entries": [
        {"kind": "regular", "name": "index.json", "size": 543, "hosts": ["raptor", "raptor (D2)"], "writing_on": None}
    ]}
    assert audit.main([*ARGS, SELECTOR]) == 1
    assert f"SINGLE raptor {nested}/index.json" in capsys.readouterr().out


def test_unreadable_snapshot(listings, capsys):
    next(iter(listings[1].values()))["fail"] = True
    assert audit.main([*ARGS, SELECTOR]) == 2
    assert "EIO" in capsys.readouterr().err


def test_cyclic_shared_link(listings, capsys):
    shared = listings[0][2][0]
    shared.update(kind="symlink", target=shared["name"])
    assert audit.main([*ARGS, SELECTOR]) == 2
    assert "symlink loop" in capsys.readouterr().err


def test_bad_keep_does_not_hide_findings(tmp_path, listings, capsys):
    hub = tmp_path / "hf-home/hub"
    keep = audit.pins.repo_dir(hub, "model", REPO) / "refs/keep"
    keep.mkdir(parents=True)
    (keep / "truncated").write_text(SHA[:8])
    assert audit.main(["--hub", str(hub), "--mount", str(tmp_path), "--kept", SELECTOR]) == 2
    out, err = capsys.readouterr()
    assert "invalid revision" in err and "single=5 unknown=1" in out


@pytest.mark.parametrize("stores, state, copies", [
    (["scratch", "raptor (D3)"], "single", 1),
    (["scratch"], "archive_only", 2),
    (["scratch", "raptor (D2)", "rhea"], "ok", 0),
])
def test_archives_and_unique_resolved_sizes(listings, capsys, stores, state, copies):
    snapshot, _, shared = listings[0]
    shard = next(row for row in snapshot if row["name"].endswith(".safetensors"))
    snapshot[:] = [shard, dict(shard, name="alias.safetensors")]
    shared[0]["hosts"] = stores
    assert audit.main([*ARGS, SELECTOR]) == int(copies > 0)
    out, err = capsys.readouterr()
    assert not err
    assert f"unique_{state}=1 bytes_{state}=37781900" in out
    assert f"needed_bytes={37781900 * copies}" in out
    if copies:
        assert out.count("archives=scratch") == 2
