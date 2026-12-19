"""Dev-tier Ling-3.2-flash MCQ stress tests (multi-layer SIGKILL subprocess restarts + extra FP8 peak shape).

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev quantization/tests/test_mcq_ling3_dev.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, grouped, naming, source as sourcing
from mcq.adapters import ling3
import mcq_ling3_tiny as tiny
from test_mcq_ling3 import package_files, package_name, peak_bytes
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("ling3-dev")))


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    base = tmp_path_factory.mktemp("reference-dev")
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output))
    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(root, patch.setattr)
        result = cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    name = package_name(snapshot)
    assert result["status"] == "complete" and list(result["packages"]) == [name]
    return recipe, root, output / name, result["packages"][name]


def test_fp8_dequantization_peaks_at_one_fp32_matrix_whole_blocks():
    rows, columns = 4096, 8192
    matrix = rows * columns * 4
    before, after = peak_bytes(rows, columns, "expanded"), peak_bytes(rows, columns, "in-place")
    assert before >= 2 * matrix, (before, matrix)
    assert 0.9 * matrix <= after <= 1.2 * matrix, (after, matrix)


@pytest.mark.parametrize("unit,groups,workers", [("layer-02", 1, 1), ("layer-05", 1, 2)])
def test_kill_mid_layer_then_restart_is_byte_identical_subprocess(reference, snapshot, tmp_path, unit, groups, workers):
    _, reference_root, reference_output, _ = reference
    name = reference_output.name
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output")
    command = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(tmp_path / "root"),
               "--workers", str(workers)]
    environment = dict(minimal_env(), PYTHONPATH=os.pathsep.join(sys.path))
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)], capture_output=True,
                            env=environment)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "root/journal/frontier.json").read_text())
    units = ling3.Adapter(sourcing.SnapshotSource(snapshot), []).units()
    assert frontier["units"] == units[:units.index(unit)]
    assert not (tmp_path / "output" / name / "quantize_config.json").exists()
    assert not (tmp_path / "root/run.json").exists()
    resumed = subprocess.run(command, capture_output=True, env=environment)
    assert resumed.returncode == 0, resumed.stderr.decode()
    assert package_files(tmp_path / "output" / name) == package_files(reference_output)
    layers = lambda r: [json.loads(path.read_text()) | dict(evidence=None)
                        for path in sorted((r / "journal/layers").iterdir())]
    assert layers(tmp_path / "root") == layers(reference_root)
    default, ours = calibrate.CANDIDATE_GAMMA_CONTRACT.encode(), grouped.CANDIDATE_GAMMA_CONTRACT
    for run_root, run_output in ((tmp_path / "root", tmp_path / "output" / name), (reference_root, reference_output)):
        metrics = {path.stem: json.loads(path.read_text()) for path in (run_root / "journal/metrics" / name).iterdir()}
        routed = [f"layer-{index:02d}" for index in range(1, 6)]
        assert all(len(metrics[n]) == 3 * 32 for n in routed) and unit in routed
        assert {row["candidate_gamma_contract"] for n in routed for row in metrics[n]} == {ours}
        assert ours in (run_output / "per-module-errors.csv").read_text()
        persisted = [path for base in (run_root, run_output) for path in base.rglob("*")
                     if path.is_file() and path.suffix != ".safetensors"]
        assert len(persisted) > 20 and not any(default in path.read_bytes() for path in persisted)
