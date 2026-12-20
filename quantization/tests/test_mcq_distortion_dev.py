"""Dev-tier: the whole FITQ 2.0 distortion table measured again on a GPU (#1058).

Excluded from standard/full ``cpu-gate`` runs; run explicitly on a CUDA host (maxq, in the dev container):
  python3 -m pytest quantization/tests/test_mcq_distortion_dev.py
"""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import distortion  # noqa: E402

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.dev, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")]


@pytest.mark.parametrize("code", distortion.trellis_codes())
def test_the_table_reproduces_on_a_gpu(code):
    torch.cuda.set_per_process_memory_fraction(0.5, 0)
    row = json.loads(distortion.TABLE.read_text())["codes"][code]
    got = distortion.measure(code, device="cuda:0")
    assert got["nmse"] == pytest.approx(row["nmse"], rel=1e-12)
    assert got["plain_nmse"] == pytest.approx(row["plain_nmse"], rel=1e-12)
    assert got["probe_nmse"] == row["probe_nmse"]
