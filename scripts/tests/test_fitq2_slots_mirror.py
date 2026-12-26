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
import importlib.util
import os
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
SLOTS_RS = ROOT / "rust/crates/cuteafd-loader-io/src/formats/fitq2/slots.rs"
STORAGE_RS = ROOT / "rust/crates/cuteafd-loader-io/src/formats/exl3_storage.rs"
W4A16 = Path("b12x/moe/_shared/kernels/w4a16")
FITQ_WS_A8_RS = ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/exl3/fitq_ws_a8.rs"
# Every kernel's Rust (L, M, H, X) menus, and the SparkInfer module and table they copy. C6 has no X.
KERNELS = {
    "a8_decode": (("CLASS_L", "CLASS_M", "CLASS_H", "CLASS_X"), "fitq2_slots_a8_decode.py", "A8S_CLASSES"),
    "a16_decode c6": (("C6_L", "C6_M", "C6_H"), "fitq2_slots_c6_decode.py", "C6S_CLASSES"),
    "a16_decode generic": (("CLASS_L", "CLASS_M", "A16_H", "CLASS_X"), "fitq2_slots_a16_decode.py", "A16G_CLASSES"),
    "a8_prefill": (("CLASS_L", "WS_M", "A16_H", "CLASS_X"), "fitq2_slots_ws_a8.py", "WS8S_CLASSES"),
    "a16_prefill": (("CLASS_L", "WS_M", "A16_H", "CLASS_X"), "fitq2_slots_ws_a16.py", "WS16S_CLASSES"),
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
        for cls, table in zip("LMHX", tables):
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
    assert all(menus["X"] == names for menus in classes.values() if "X" in menus)
    paths = _rust_paths("SLOT_DISPATCH_PATHS")
    assert len(set(paths)) == 4 and {kernel.split()[0] for kernel in KERNELS} == set(paths)
    assert all(path in paths and len(kinds) <= 2 for path, _, kinds, _, _ in cells)
    assert re.search(r'SPARKINFER_SOURCE: &str = "[0-9a-f]{12}"', SLOTS_RS.read_text(encoding="utf-8"))


def _registry():
    path = ROOT / "python/tools/lib/_fitq_aot.py"
    spec = importlib.util.spec_from_file_location("fitq_aot_mirror", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _symbols() -> dict[str, int]:
    """The marker of every FITQ_* name the Rust tables use."""
    source = STORAGE_RS.read_text(encoding="utf-8")
    markers = {name: int(value) for name, value in re.findall(r"pub const (FITQ_\w+): usize = (\d+);", source)}
    fitq2 = (SLOTS_RS.parent / "transform.rs").read_text(encoding="utf-8")
    low = dict(re.findall(r"pub const (FITQ2_\w+_MARKER): u32 = ([\d_]+);", fitq2))
    for name, target in re.findall(r"pub const (FITQ_\w+): usize = super::fitq2::(\w+) as usize;", source):
        markers[name] = int(low[target].replace("_", ""))
    return markers


def test_exporter_registry_has_the_engines_classes_names_and_families() -> None:
    """The package `bits` and the families of each class (#1160): one table in Python, one in Rust."""
    registry, source = _registry(), SLOTS_RS.read_text(encoding="utf-8")
    symbols = {**_symbols(), "4": 4}
    menu = re.search(r"pub const fn menu\(self\) -> &'static \[usize\] \{(.*?)\n    \}", source, re.S)[1]
    families = re.search(r"pub const fn families\(self\) .*?\{(.*?)\n    \}", source, re.S)[1]
    tables, geometries = dict(re.findall(r"Self::(\w) => &(\w+)", menu)), {}
    for classes, names in re.findall(r"((?:Self::\w(?: \| )?)+) => &\[([^\]]*)\]", families):
        geometries.update({cls: set(re.findall(r'"(\w+)"', names)) for cls in re.findall(r"Self::(\w)", classes)})
    assert list(registry.FITQ_SLOT_CLASSES) == list(registry.FITQ_SLOT_CLASS_GEOMETRIES) == sorted(tables, key="LMHX".index)
    package = {"glmf": "glm5_flash", "qwen4moe": "qwen4_moe", "nemochonk_nano": "nemochonk",
               "nemochonk_flash": "nemochonk", "hy4f": "hy4_flash", "glm": "glm54",
               "ling33_unclamped": "ling33", "ling33_clamp10": "ling33"}
    for cls, bits in registry.FITQ_SLOT_CLASSES.items():
        block = re.search(rf"const {tables[cls]}: \[usize; \d+\] = \[(.*?)\];", source, re.S)[1]
        assert tuple(symbols[s.strip()] for s in block.split(",") if s.strip()) == bits, cls
        assert {package[geometry] for geometry in registry.FITQ_SLOT_CLASS_GEOMETRIES[cls]} == geometries[cls], cls
    # A name per class.
    assert len(set(registry.FITQ_SLOT_TAGS.values())) == len(registry.FITQ_SLOT_CLASSES)
    # The classes of the families without X, whose package lists must not grow with it.
    for geometry in ("qwen4moe", "nemochonk_nano", "nemochonk_flash", "glm"):
        assert list(registry.fitq_slot_classes(geometry)) == ["L", "M", "H"]
    int8 = _rust_tables()[1]["a8_decode"]
    assert registry.FITQ_SLOT_A8_DECODE_CLASSES == tuple(int8)
    # The INT8 decode in a package of class H is X's, whose menu has fq5, for the families that have X; the engine
    # reads `SlotClass::holds` by the same rule.
    for geometry in registry.FITQ_SLOT_A8_DECODE_GEOMETRIES["coordinator"]:
        for cls, bits in registry.fitq_slot_classes(geometry).items():
            program = registry.fitq_slot_a8_decode(geometry, cls)
            assert program == ("X" if cls == "H" and geometry in ("glmf", "hy4f", *registry.LING33_EXPERTS) else cls)
            assert registry.fitq_slot_bits("a8_decode", program, bits)
    assert not registry.fitq_slot_bits("a16_decode", "X", registry.FITQ_SLOT_CLASSES["H"])
    assert "(Self::H, SlotKernel::A8Decode, Self::X)" in source


def test_code_centres_and_units_match_the_pinned_sparkinfer() -> None:
    """The INT8 prefill's overflow bound takes the centre from the engine's own table."""
    source = _pinned_source()
    layouts_py = source / "b12x/moe/_shared/trellis_codebooks.py"
    mixed_py = source / W4A16 / "mixed_trellis.py"
    if not (source / W4A16 / "fitq2_slots.py").is_file():
        pytest.skip(f"the pinned SparkInfer tree {source} predates the FITQ 2.0 slot ABI")
    pinned = {}
    for table in ("FITQ_A16_LAYOUTS", "FITQ_LOW_LAYOUTS"):
        value = _assignment(layouts_py, table)
        pinned.update({key.value: (ast.literal_eval(call.args[0]), ast.literal_eval(call.args[7]))
                       for key, call in zip(value.keys, value.values)})
    symbols = _symbols()
    bound = re.search(r"let centre2 = match bits \{(.*?)_ => bail", FITQ_WS_A8_RS.read_text(encoding="utf-8"), re.S)[1]
    centres = {symbols[name]: int(value) for names, value in re.findall(r"((?:FITQ_\w+(?: \| )?)+) => (\d+)", bound)
               for name in names.split(" | ")}
    assert {key: centres[key] for key in pinned} == {key: centre for key, (_, centre) in pinned.items()}
    factors = re.search(r"fn fitq_fixed_factor.*?match bits \{(.*?)_ => return None", STORAGE_RS.read_text(encoding="utf-8"),
                        re.S)[1]
    units = {symbols[name]: int(value.replace("_", ""), 16)
             for name, value in re.findall(r"(FITQ_\w+) => (0x[0-9a-f_]+)", factors)}
    text = mixed_py.read_text(encoding="utf-8")
    for key, (code, _) in pinned.items():
        assert units[key] == int(re.search(rf'"{code}": (0x[0-9A-F]+)', text)[1], 16), code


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
        pinned_lists = {k: list(v) for k, v in pinned.items()}
        if kernel == "a8_decode" and "X" in pinned_lists and "X" not in classes[kernel]:
            # SparkInfer #1193 added class X to A8S_CLASSES ahead of CuteAFD #1193 engine wiring;
            # verify X matches the full code ladder while holding every engine-bound class exact.
            assert pinned_lists.pop("X") == names
        assert pinned_lists == classes[kernel], kernel
    assert set(ast.literal_eval(_assignment(slots_py, "FITQ2_SLOTS_FASTER_CELLS"))) == cells
    assert ast.literal_eval(_assignment(slots_py, "SLOT_DISPATCH_PATHS")) == _rust_paths("SLOT_DISPATCH_PATHS")
    # Every path this engine binds has a slot kernel in the pinned tree (the pin may hold more).
    kernels = {ast.literal_eval(key) for key in _assignment(slots_py, "_DISPATCH_KINDS").keys}
    assert set(_rust_paths("SLOT_DISPATCH_PATHS")) <= kernels
