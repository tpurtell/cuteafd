"""The INT8 decode check never compares results of an earlier run (#1057)."""
import importlib.util
from pathlib import Path
import sys
import types

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "dev/qwen4_int8_decode_oracle.py"


@pytest.fixture
def oracle(monkeypatch):
    # The folder rule needs no tensors: the gate's Python has no PyTorch.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    spec = importlib.util.spec_from_file_location("qwen4_int8_decode_oracle", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_rerun_starts_from_an_empty_case_folder(oracle, tmp_path):
    case = tmp_path / "case"
    oracle.fresh(case)
    for name in ("case.json", "dense.0.q.64.out.bin", "routed.0.experts.pt"):
        (case / name).write_text("old")
    oracle.fresh(case)
    assert case.is_dir() and not list(case.iterdir())


def test_a_folder_of_something_else_is_left_alone(oracle, tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit, match="is not a case folder"):
        oracle.fresh(tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "mine"
