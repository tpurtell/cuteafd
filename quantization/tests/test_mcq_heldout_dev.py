"""Dev-tier held-out MCQ matrix tests (single-worker parity + early-layer SIGKILL restart).

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev quantization/tests/test_mcq_heldout_dev.py
"""
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_synthetic as synthetic
from test_mcq_determinism import evidence, outputs
from test_mcq_heldout import files


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return synthetic.write_snapshot(tmp_path_factory.mktemp("source-dev") / "snapshot")


@pytest.fixture(scope="module")
def carried(snapshot, tmp_path_factory):
    root = tmp_path_factory.mktemp("carried-dev")
    synthetic.run(root, snapshot, cache=False, carried=True, reply_ref=True)
    return root


def test_a_pass_writes_the_same_bytes_with_and_without_them_single_worker(carried, snapshot, tmp_path):
    synthetic.run(tmp_path, snapshot, cache=False, reply_ref=True, workers=1)
    assert outputs(tmp_path) == outputs(carried) and evidence(tmp_path) == evidence(carried)
    assert files(tmp_path / "reply-ref") == files(carried / "reply-ref") and files(carried / "reply-ref")
    assert not (tmp_path / "heldout").exists()


def test_a_killed_run_goes_on_with_them_layer_0(carried, snapshot, tmp_path):
    command = [sys.executable, str(Path(synthetic.__file__)), "--root", str(tmp_path), "--snapshot", str(snapshot), "--carried"]
    assert subprocess.run([*command, "--kill-unit", "layer-0", "--kill-groups", "2"]).returncode == 137
    assert subprocess.run(command).returncode == 0
    assert outputs(tmp_path) == outputs(carried) and files(tmp_path / "heldout") == files(carried / "heldout")
