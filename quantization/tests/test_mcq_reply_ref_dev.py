"""Dev-tier reply-reference MCQ matrix tests (extra worker/codec and double-subprocess kill cases).

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev quantization/tests/test_mcq_reply_ref_dev.py
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import mcq_synthetic as synthetic  # noqa: E402
import reply_ref  # noqa: E402
from test_mcq_reply_ref import encode, encoded_files, finalize, run_pass  # noqa: E402


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return synthetic.write_snapshot(tmp_path_factory.mktemp("reply-ref-dev") / "snapshot")


@pytest.fixture(scope="module")
def whole(snapshot, tmp_path_factory):
    root = tmp_path_factory.mktemp("whole-dev")
    return root, run_pass(root, snapshot, window_tokens=1 << 20)


def test_the_encode_writes_the_stand_alone_pass_s_file_single_worker(tmp_path, snapshot, whole):
    root, receipt = whole
    codecs = (synthetic.Codec(),)
    assert encode(tmp_path / "with", snapshot, workers=1, codecs=codecs) == receipt
    for name in (reply_ref.SIDECAR, reply_ref.RECEIPT):
        assert (tmp_path / "with/reply-ref/output" / name).read_bytes() == (root / "output" / name).read_bytes()
    synthetic.run(tmp_path / "without", snapshot, workers=1, codecs=codecs)
    assert encoded_files(tmp_path / "with", codecs) == encoded_files(tmp_path / "without", codecs)


@pytest.mark.parametrize("unit,groups", [("layer-0", 2), ("layer-2", 5)])
def test_a_killed_encode_resumes_to_the_same_file_subprocess(tmp_path, snapshot, whole, unit, groups):
    command = [sys.executable, str(Path(synthetic.__file__)), "--root", str(tmp_path), "--snapshot", str(snapshot),
               "--workers", "2", "--reply-ref"]
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)], capture_output=True)
    assert killed.returncode == 137, killed.stderr.decode()
    sealed = int(unit[-1])
    assert len(json.loads((tmp_path / "journal/frontier.json").read_text())["units"]) == 1 + sealed
    saved = sorted((tmp_path / "reply-ref/layers").iterdir())
    assert [path.name for path in saved] == [f"layer-{layer:05d}.safetensors" for layer in range(sealed)]
    kept = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in saved}
    resumed = subprocess.run(command, capture_output=True)
    assert resumed.returncode == 0, resumed.stderr.decode()
    assert all((path.read_bytes(), path.stat().st_mtime_ns) == was for path, was in kept.items())
    assert finalize(tmp_path) == whole[1]
    assert (tmp_path / "reply-ref/output" / reply_ref.SIDECAR).read_bytes() == \
        (whole[0] / "output" / reply_ref.SIDECAR).read_bytes()
