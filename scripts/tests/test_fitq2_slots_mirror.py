"""#1053 (a3): the engine's FITQ 2.0 slot tables mirror the pinned SparkInfer source.

``rust/crates/cuteafd-loader-io/src/formats/fitq2/slots.rs`` copies SparkInfer's code ladder
(``fitq2_slots.FITQ2_CODE_LADDER``), the class menus of every slot kernel (``KERNELS`` below) and
default dispatch (``fitq2_slots.SLOT_DISPATCH_PATHS`` and ``FITQ2_SLOTS_FASTER_CELLS``; TJ Ask #336: the old
programs stay the default for one and two codes). When the pinned tree ships the
slot ABI, they must match it exactly (a pin bump that changes a table fails here until the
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
# Every kernel's Rust (L, M, H) menus, and the SparkInfer module and table they copy.
KERNELS = {
    "a8_decode": (("CLASS_L", "CLASS_M", "CLASS_H"), "fitq2_slots_a8_decode.py", "A8S_CLASSES"),
    "a16_decode c6": (("C6_L", "C6_M", "C6_H"), "fitq2_slots_c6_decode.py", "C6S_CLASSES"),
    "a16_decode generic": (("CLASS_L", "CLASS_M", "A16_H"), "fitq2_slots_a16_decode.py", "A16G_CLASSES"),
    "a8_prefill": (("CLASS_L", "WS_M", "A16_H"), "fitq2_slots_ws_a8.py", "WS8S_CLASSES"),
    "a16_prefill": (("CLASS_L", "WS_M", "A16_H"), "fitq2_slots_ws_a16.py", "WS16S_CLASSES"),
}


def _pinned_source() -> Path:
    # The tree _pinned_sparkinfer verifies (same override), read here without importing it.
    return Path(os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR", ROOT / "third_party/sparkinfer")).expanduser()


def _assignment(path: Path, name: str) -> ast.expr:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = [node.target] if isinstance(node, ast.AnnAssign) else getattr(node, "targets", [])
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return node.value
    raise AssertionError(f"{path} defines no {name}")


def _rust_paths(name: str) -> tuple[str, ...]:
    block = re.search(rf"const {name}: \[&str; \d+\] = \[(.*?)\];", SLOTS_RS.read_text(encoding="utf-8"), re.S)[1]
    return tuple(re.findall(r'"(\w+)"', block))


def _rust_tables() -> tuple[list[str], dict[str, dict[str, list[str]]], set[tuple]]:
    source = SLOTS_RS.read_text(encoding="utf-8")
    ladder_block = re.search(r"FITQ2_CODE_LADDER: \[\(&str, usize\); 15\] = \[(.*?)\];", source, re.S)[1]
    ladder = re.findall(r'\("(fq\w+)", (\w+)\)', ladder_block)
    names = [name for name, _ in ladder]
    by_symbol = {symbol: name for name, symbol in ladder}
    classes = {}
    for kernel, (tables, _, _) in KERNELS.items():
        classes[kernel] = {}
        for cls, table in zip("LMH", tables):
            block = re.search(rf"const {table}: \[usize; \d+\] = \[(.*?)\];", source, re.S)[1]
            classes[kernel][cls] = [by_symbol[s.strip()] for s in block.split(",") if s.strip()]
    count, block = re.search(r"FITQ2_SLOTS_FASTER_CELLS: \[FasterCell; (\d+)\] = \[(.*?)\];", source, re.S).groups()
    cells = set()
    for path, compute, kinds, hidden, intermediate, capacity in re.findall(
            r'FasterCell \{ path: "(\w+)", compute: \[12, (\d)\], kinds: &\[([^\]]*)\], hidden: (\d+), '
            r"intermediate: (\d+), capacity: (\d+) \}", block):
        cells.add((path, f"sm_12{compute}", tuple(re.findall(r'"(\w+)"', kinds)), (int(hidden), int(intermediate)),
                   int(capacity)))
    assert len(cells) == int(count), "a FITQ2_SLOTS_FASTER_CELLS row this parser cannot read"
    return names, classes, cells


def test_rust_tables_are_well_formed() -> None:
    names, classes, cells = _rust_tables()
    assert len(names) == 15 and len(set(names)) == 15
    int8 = classes["a8_decode"]
    assert int8["L"] == names[:8] and int8["M"] == names[:10]
    assert int8["H"] == [n for n in names if n not in ("fq5", "fq5p5")]
    paths = _rust_paths("SLOT_DISPATCH_PATHS")
    assert len(set(paths)) == 4 and {kernel.split()[0] for kernel in KERNELS} == set(paths)
    assert all(path in paths and len(kinds) <= 2 for path, _, kinds, _, _ in cells)
    assert re.search(r'SPARKINFER_SOURCE: &str = "[0-9a-f]{12}"', SLOTS_RS.read_text(encoding="utf-8"))


def test_slot_tables_match_the_pinned_sparkinfer() -> None:
    source = _pinned_source()
    slots_py = source / W4A16 / "fitq2_slots.py"
    if not slots_py.is_file():
        pytest.skip(f"the pinned SparkInfer tree {source} predates the FITQ 2.0 slot ABI")
    assert "def compile_fitq2_slots(" in slots_py.read_text(encoding="utf-8")
    names, classes, cells = _rust_tables()
    assert list(ast.literal_eval(_assignment(slots_py, "FITQ2_CODE_LADDER"))) == names
    codes = ast.literal_eval(_assignment(source / W4A16 / "fitq2_routed_a8_decode.py", "A8R_CODES"))
    generic = ast.literal_eval(_assignment(source / W4A16 / "fitq2_slots_a16_decode.py", "A16G_MARKERS"))
    low = ast.literal_eval(_assignment(source / W4A16 / "fitq2_slots_c6_decode.py", "_LOW_KINDS"))
    known = {"A8R_CODES": tuple(codes), "A16G_CODES": tuple(generic), "_LOW_KINDS": tuple(low)}
    for kernel, (_, module, table) in KERNELS.items():
        path = source / W4A16 / module
        pinned = eval(compile(ast.Expression(_assignment(path, table)), str(path), "eval"), {"__builtins__": {}}, known)
        assert {k: list(v) for k, v in pinned.items()} == classes[kernel], kernel
    assert set(ast.literal_eval(_assignment(slots_py, "FITQ2_SLOTS_FASTER_CELLS"))) == cells
    assert ast.literal_eval(_assignment(slots_py, "SLOT_DISPATCH_PATHS")) == _rust_paths("SLOT_DISPATCH_PATHS")
    # Every path this engine binds has a slot kernel in the pinned tree (the pin may hold more).
    kernels = {ast.literal_eval(key) for key in _assignment(slots_py, "_DISPATCH_KINDS").keys}
    assert set(_rust_paths("SLOT_DISPATCH_PATHS")) <= kernels
