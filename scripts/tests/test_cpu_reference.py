"""Probe actual Linux THP state before any large reference imports."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux prctl")


def probe(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python/reference"), NUMPY_MADVISE_HUGEPAGE="1")
    return subprocess.check_output([sys.executable, "-S", *args], cwd=ROOT, env=env, text=True).strip()


def test_cpu_reference_exec():
    output = probe("-m", "cpu_reference", "-S", "-c", """
import ctypes, os, sys
print(ctypes.CDLL(None).prctl(42, 0, 0, 0, 0), os.environ['NUMPY_MADVISE_HUGEPAGE'], sys.argv[1:])
""", "two words", "--flag")
    assert output == "1 0 ['two words', '--flag']"


@pytest.mark.parametrize("script, args, expected", [
    ("scripts/qualify/media/ling-clip.py", ["out"], "1 0"),
    ("scripts/qualify/media/ling-clip.py", ["out", "--backend=cuda"], "0 1"),
    ("scripts/dev/ling505_owner_oracle.py", ["--out", "out", "--fork", ".", "--inputs", "."], "1 0"),
])
def test_ling_before_tensor_import(script, args, expected):
    output = probe("-c", """
import ctypes, os, runpy, sys
prctl = ctypes.CDLL(None).prctl
assert prctl(41, 0, 0, 0, 0) == 0  # Reset any inherited THP disable in this child.
class StopAtTensorImport:
    def find_spec(self, name, *args):
        if name in ("numpy", "torch"):
            print(prctl(42, 0, 0, 0, 0), os.environ["NUMPY_MADVISE_HUGEPAGE"])
            sys.exit(0)
sys.meta_path.insert(0, StopAtTensorImport())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
""", script, *args)
    assert output == expected
