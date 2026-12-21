"""Dev-tier NemoChonk MCQ stress tests (multi-layer SIGKILL subprocess restarts).

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev quantization/tests/test_mcq_nemochonk_dev.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import cli, naming
import mcq_nemochonk_tiny as tiny
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

UNITS = ["embed", *[f"layer-{i:02d}" for i in range(tiny.BLOCKS)], "head", f"layer-{tiny.BLOCKS:02d}"]
NAME = naming.package_name("test/nemochonk-tiny", "mul1", 4, mc=True)


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("nemochonk-dev")))


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    base = tmp_path_factory.mktemp("reference-dev")
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output))
    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(root, patch.setattr)
        result = cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert result["status"] == "complete" and list(result["packages"]) == [NAME]
    return recipe, root, output / NAME, result["packages"][NAME]


def package_files(output):
    return {path.name: path.read_bytes() for path in sorted(output.iterdir())}


@pytest.mark.parametrize("unit,groups", [("layer-02", 0), ("layer-05", 0)])
def test_kill_mid_layer_then_restart_is_byte_identical_subprocess(reference, snapshot, tmp_path, unit, groups):
    _, _, reference_output, _ = reference
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output")
    command = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(tmp_path / "root")]
    environment = dict(minimal_env(), PYTHONPATH=os.pathsep.join(sys.path))
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups + 1)], capture_output=True,
                            env=environment)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "root/journal/frontier.json").read_text())
    assert frontier["units"] == UNITS[:UNITS.index(unit)]
    resumed = subprocess.run(command, capture_output=True, env=environment)
    assert resumed.returncode == 0, resumed.stderr.decode()
    assert package_files(tmp_path / "output" / NAME) == package_files(reference_output)
