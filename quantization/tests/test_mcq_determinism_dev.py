"""Dev-tier determinism matrix tests (extra worker counts, single-codec scratch parity, extra SIGKILL points).

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev quantization/tests/test_mcq_determinism_dev.py
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_synthetic as synthetic
from test_mcq_determinism import evidence, outputs


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return synthetic.write_snapshot(tmp_path_factory.mktemp("source-dev") / "snapshot")


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    root = tmp_path_factory.mktemp("reference-dev")
    journal, _ = synthetic.run(root, snapshot, workers=1)
    assert journal.sealed == ["embed", "layer-0", "layer-1", "layer-2"]
    return root


@pytest.mark.parametrize("workers", [2, 6])
def test_worker_count_does_not_change_any_byte_matrix(reference, snapshot, tmp_path, workers):
    synthetic.run(tmp_path, snapshot, workers=workers)
    assert outputs(tmp_path) == outputs(reference)
    assert evidence(tmp_path) == evidence(reference)


def test_hessian_fed_during_the_forward_is_the_scratch_round_trip_single_codec(snapshot, tmp_path):
    codecs = (synthetic.Codec(),)
    synthetic.run(tmp_path / "rows", snapshot, workers=1, cache=False, codecs=codecs)
    synthetic.run(tmp_path / "taps", snapshot, workers=1, cache=False, codecs=codecs, taps=True)
    assert outputs(tmp_path / "taps", codecs) == outputs(tmp_path / "rows", codecs)
    assert evidence(tmp_path / "taps") == evidence(tmp_path / "rows")


@pytest.mark.parametrize("unit,groups,workers", [("layer-0", 1, 3), ("layer-2", 5, 2)])
def test_kill_mid_layer_then_restart_is_byte_identical_single_codec_matrix(
        reference, snapshot, tmp_path, unit, groups, workers):
    command = [sys.executable, str(Path(synthetic.__file__)), "--root", str(tmp_path), "--snapshot", str(snapshot),
               "--workers", str(workers)]
    codecs, name = (synthetic.Codec(),), "synthetic"
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)], capture_output=True)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "journal" / "frontier.json").read_text())
    sealed = synthetic.Adapter.units(None)[:synthetic.Adapter.units(None).index(unit)]
    assert frontier["units"] == sealed
    partial = tmp_path / "output" / name / f"experts/{unit}.bin"
    assert partial.stat().st_size > frontier["files"][f"{name}/experts/{unit}.bin"] == 0
    assert (tmp_path / "output" / name / "k8/core.bin").stat().st_size > frontier["files"][f"{name}/k8/core.bin"]
    assert (tmp_path / "journal" / "scratch").exists()
    resumed = subprocess.run(command, capture_output=True)
    assert resumed.returncode == 0, resumed.stderr.decode()
    events = map(json.loads, (tmp_path / "journal/events.jsonl").read_text().splitlines())
    first, retry = (row["pre_group"] for row in events
                    if row["event"] == "group" and row["unit"] == unit and row["done"] == 1)
    assert first["after_seal"] is True
    assert retry["after_seal"] is False and retry["transition_ns"] == 0
    assert outputs(tmp_path, codecs) == outputs(reference, codecs)
    assert evidence(tmp_path) == evidence(reference)
    assert json.loads((tmp_path / "journal" / "frontier.json").read_text())["files"] == \
        json.loads((reference / "journal" / "frontier.json").read_text())["files"]
    # Bounded rolling edge: one committed boundary, no scratch, no prefetch leftovers.
    assert len(list((tmp_path / "journal" / "edge").iterdir())) == 1
    assert not (tmp_path / "journal" / "scratch").exists() and list((tmp_path / "prefetch").iterdir()) == []
