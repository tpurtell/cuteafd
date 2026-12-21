"""#1053 (a3): the engine's FITQ 2.0 slot tables mirror the pinned SparkInfer source.

``rust/crates/cuteafd-loader-io/src/formats/fitq2/slots.rs`` copies SparkInfer's code ladder
(``fitq2_slots.FITQ2_CODE_LADDER``), class menus (``fitq2_slots_a8_decode.A8S_CLASSES``) and
default dispatch table (``fitq2_slots.FITQ2_SLOTS_BASE_CELLS``). When the pinned tree ships the
slot ABI, all three must match it exactly (a pin bump that changes a table fails here until the
mirror follows). A pin without the slot ABI has nothing to compare (no slot-class binary can be
exported from it).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
SLOTS_RS = ROOT / "rust/crates/cuteafd-loader-io/src/formats/fitq2/slots.rs"
STORAGE_RS = ROOT / "rust/crates/cuteafd-loader-io/src/formats/exl3_storage.rs"
W4A16 = Path("b12x/moe/_shared/kernels/w4a16")


def _pinned_source() -> Path:
    # The tree _pinned_sparkinfer verifies (same override), read here without importing it.
    return Path(os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR", ROOT / "third_party/sparkinfer")).expanduser()


def _assignment(path: Path, name: str) -> ast.expr:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = [node.target] if isinstance(node, ast.AnnAssign) else getattr(node, "targets", [])
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return node.value
    raise AssertionError(f"{path} defines no {name}")


def _rust_tables() -> tuple[list[str], dict[str, list[str]], set[tuple]]:
    source = SLOTS_RS.read_text(encoding="utf-8")
    ladder_block = re.search(r"FITQ2_CODE_LADDER: \[\(&str, usize\); 15\] = \[(.*?)\];", source, re.S)[1]
    ladder = re.findall(r'\("(fq\w+)", (\w+)\)', ladder_block)
    names = [name for name, _ in ladder]
    by_symbol = {symbol: name for name, symbol in ladder}
    classes = {}
    for cls in ("L", "M", "H"):
        block = re.search(rf"const CLASS_{cls}: \[usize; \d+\] = \[(.*?)\];", source, re.S)[1]
        classes[cls] = [by_symbol[s.strip()] for s in block.split(",") if s.strip()]
    cells = set()
    for compute, kinds, hidden, intermediate, capacity in re.findall(
            r"BaseCell \{ compute: \[12, (\d)\], kinds: &\[([^\]]*)\], hidden: (\d+), intermediate: (\d+), "
            r"capacity: (\d+),", source):
        cells.add((f"sm_12{compute}", tuple(re.findall(r'"(\w+)"', kinds)), (int(hidden), int(intermediate)),
                   int(capacity)))
    return names, classes, cells


def test_rust_tables_are_well_formed() -> None:
    names, classes, cells = _rust_tables()
    assert len(names) == 15 and len(set(names)) == 15
    assert classes["L"] == names[:8] and classes["M"] == names[:10]
    assert classes["H"] == [n for n in names if n not in ("fq5", "fq5p5")]
    assert len(cells) == 6
    assert re.search(r'SPARKINFER_SOURCE: &str = "[0-9a-f]{12}"', SLOTS_RS.read_text(encoding="utf-8"))


def test_slot_tables_match_the_pinned_sparkinfer() -> None:
    source = _pinned_source()
    slots_py = source / W4A16 / "fitq2_slots.py"
    if not slots_py.is_file():
        pytest.skip(f"the pinned SparkInfer tree {source} predates the FITQ 2.0 slot ABI")
    assert "def compile_fitq2_slots(" in slots_py.read_text(encoding="utf-8")
    names, classes, cells = _rust_tables()
    assert list(ast.literal_eval(_assignment(slots_py, "FITQ2_CODE_LADDER"))) == names
    decode_py = source / W4A16 / "fitq2_slots_a8_decode.py"
    codes = ast.literal_eval(_assignment(source / W4A16 / "fitq2_routed_a8_decode.py", "A8R_CODES"))
    pinned_classes = eval(compile(ast.Expression(_assignment(decode_py, "A8S_CLASSES")), str(decode_py), "eval"),
                          {"__builtins__": {}}, {"A8R_CODES": tuple(codes)})
    assert {k: list(v) for k, v in pinned_classes.items()} == classes
    assert set(ast.literal_eval(_assignment(slots_py, "FITQ2_SLOTS_BASE_CELLS"))) == cells
