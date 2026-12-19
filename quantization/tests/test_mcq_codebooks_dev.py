"""Dev-tier multi-codebook MCQ stress tests (all-3 single-vs-triple parity + 3-package SIGKILL subprocess restart).

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev quantization/tests/test_mcq_codebooks_dev.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import source as sourcing
from mcq.adapters import glm5_flash
import mcq_glm5_flash_tiny as tiny
from test_mcq_codebooks import (
    CODEBOOKS,
    NAMES,
    PROVENANCE_FILES,
    TOOL_COMMIT,
    beam,
    complete,
    files,
    normalized,
)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source-dev")))


@pytest.fixture(scope="module")
def triple(snapshot, tmp_path_factory):
    return complete(tmp_path_factory.mktemp("triple-dev"), snapshot, CODEBOOKS, workers=2)


@pytest.fixture(scope="module")
def all_singles(snapshot, tmp_path_factory):
    return {codebook: complete(tmp_path_factory.mktemp(codebook), snapshot, (codebook,), workers=1)
            for codebook in CODEBOOKS}


def test_every_codebook_package_matches_its_single_codebook_run(triple, all_singles):
    _, triple_root, output, _, _ = triple
    joint = {path.stem: json.loads(path.read_text()) for path in (triple_root / "journal/layers").iterdir()}
    for codebook in CODEBOOKS:
        _, root, single_output, result, _ = all_singles[codebook]
        assert list(result["packages"]) == [NAMES[codebook]]
        ours, theirs = files(single_output / NAMES[codebook]), files(output / NAMES[codebook])
        assert ours.keys() == theirs.keys()
        differing = {name for name in ours if ours[name] != theirs[name]}
        assert differing <= PROVENANCE_FILES and not any(name.endswith(".safetensors") for name in differing)
        assert {"per-module-errors.csv", "config.json", "model.safetensors.index.json"} <= ours.keys() - differing
        single_provenance = json.loads((root / "run.json").read_text())["provenance"]
        joint_provenance = json.loads((triple_root / "run.json").read_text())["provenance"]
        assert single_provenance["recipe"]["codebooks"] == [codebook]
        assert joint_provenance["recipe"]["codebooks"] == list(CODEBOOKS)
        for name in PROVENANCE_FILES:
            single, both = json.loads(ours[name]), json.loads(theirs[name])
            if name != "cuteafd-mc.json":
                assert single["meta"]["provenance"] == dict(single_provenance, codebook=codebook, expert_bits=4, **beam(codebook))
                assert both["meta"]["provenance"] == dict(joint_provenance, codebook=codebook, expert_bits=4, **beam(codebook))
            assert normalized(single, files=differing) == normalized(both, files=differing), name
        for path in sorted((root / "journal/layers").iterdir()):
            layer = json.loads(path.read_text())["evidence"]
            other = joint[path.stem]["evidence"]
            for key in ("hessians", "routes", "route_rows", *(["frontier"] if codebook == "fitq" else [])):
                assert layer.get(key) == other.get(key), (path.stem, key)
            assert layer["modules"] == {key: value for key, value in other["modules"].items()
                                        if key.startswith(codebook + ":")}
            assert all(key.startswith(codebook + ":") for key in layer["modules"])


def test_kill_mid_layer_then_restart_writes_all_three_packages_byte_identically(triple, snapshot, tmp_path):
    _, reference_root, reference_output, _, _ = triple
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebooks=list(CODEBOOKS))
    command = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(tmp_path / "root"),
               "--workers", "3"]
    environment = dict(minimal_env(), PYTHONPATH=os.pathsep.join(sys.path), MCQ_TOOL_COMMIT=TOOL_COMMIT)
    unit = "layer-04"
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", "1"], capture_output=True,
                            env=environment)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "root/journal/frontier.json").read_text())
    units = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), []).units()
    assert frontier["units"] == units[:units.index(unit)]
    assert sorted({name.split("/")[0] for name in frontier["files"]}) == sorted(NAMES.values())
    for name in NAMES.values():
        experts = [file for file in frontier["files"] if file.startswith(f"{name}/experts-")]
        assert any((tmp_path / "output" / file).stat().st_size > frontier["files"][file] for file in experts)
        assert not (tmp_path / "output" / name / "cuteafd-mc.json").exists()
    assert not (tmp_path / "root/run.json").exists()
    resumed = subprocess.run(command, capture_output=True, env=environment)
    assert resumed.returncode == 0, resumed.stderr.decode()
    for name in NAMES.values():
        assert files(tmp_path / "output" / name) == files(reference_output / name), name
    layers = lambda r: [json.loads(path.read_text()) | dict(evidence=None)
                        for path in sorted((r / "journal/layers").iterdir())]
    assert layers(tmp_path / "root") == layers(reference_root)
    assert json.loads((tmp_path / "root/journal/frontier.json").read_text())["files"] == \
        json.loads((reference_root / "journal/frontier.json").read_text())["files"]
    for name in NAMES.values():
        assert sorted(path.name for path in (tmp_path / "root/journal/metrics" / name).iterdir()) == \
            sorted(path.name for path in (reference_root / "journal/metrics" / name).iterdir())
