"""Family-only private BMS export worklist (no CUDA or compiler import)."""
import dataclasses
import importlib.util
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def exporter(monkeypatch):
    class DType:
        def __init__(self, label):
            self.label = label

        def __str__(self):
            return "torch." + self.label

    torch = types.SimpleNamespace(dtype=DType, bfloat16=DType("bfloat16"),
                                  float32=DType("float32"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer",
                        types.SimpleNamespace(REVISION="test"))

    @dataclasses.dataclass(frozen=True)
    class Geometry:
        heads: int
        kv_heads: int

    names = ("b12x", "b12x.integration", "b12x.integration.cuteafd",
             "b12x.integration.cuteafd.inkling2_attention",
             "b12x.integration.cuteafd.inkling2_glue",
             "b12x.attention._shared.gqa_int_cache")
    modules = {name: types.ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent in modules:
            setattr(modules[parent], child, module)
    package = modules[names[2]]
    package.INKLING2_SMALL = Geometry(48, 8)
    package.INKLING2_MINI = Geometry(24, 8)
    attention, glue, cache = (modules[name] for name in names[3:])

    def stub(label):
        return lambda *args, **kwargs: (label, args, kwargs)

    glue.compile_inkling2_kv_pack_aot = stub("pack")
    attention.compile_inkling2_attention_aot = stub("attention")
    attention.compile_inkling2_bms_seal_aot = stub("seal")
    attention.compile_inkling2_bms_seal_from_launch_rows_aot = stub("seal_rows")
    cache.GQA_BMS_FORMATS = ("i4m", "i8:i4m")
    path = Path(__file__).resolve().parents[2] / "python/tools/aot/export_b12x_inkling_bms.py"
    spec = importlib.util.spec_from_file_location("inkling_bms_export_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, cache, attention


def test_inkling_bms_exact_family_roles(exporter):
    module, _, _ = exporter
    jobs = [job for family in ("inkling2", "inkling2_mini")
            for job in module.programs(family, 64, 4096)]
    actual = {}
    for family, stem, op, metadata, thunk in jobs:
        assert (family, stem) not in actual
        actual[family, stem] = (op, metadata, thunk())
    expected = set()
    for family, suffix, heads, kv_heads in (
        ("inkling2", "", 48, 8), ("inkling2", "_tp2", 24, 4),
        ("inkling2_mini", "", 24, 8),
    ):
        for fmt in ("i4m", "i8:i4m"):
            tag = fmt.replace(":", "_")
            for precision, dtype in (("bf16", "bfloat16"), ("f32", "float32")):
                stem = f"kv_pack_{tag}_{precision}_v2{suffix}"
                expected.add((family, stem))
                op, meta, (call, args, kwargs) = actual[family, stem]
                assert op == "kv_pack" and call == "pack" and not args
                assert meta == dict(heads=kv_heads, dim=128, input_dtype=dtype,
                                    max_rows=4096, kv_format=fmt)
                assert kwargs["kv_format"] == fmt
            for route, rows in (("decode", 64), ("decode", 128), ("prefill", 4096)):
                stem = f"global_attention_{route}_{tag}_v2_m{rows}{suffix}"
                expected.add((family, stem))
                op, meta, (call, (owner,), kwargs) = actual[family, stem]
                assert op == call == "attention"
                assert (owner.heads, owner.kv_heads) == (heads, kv_heads)
                params = dict(kind="global", route=route, max_rows=rows, kv_format=fmt)
                if route == "prefill":
                    params["split_prefill"] = True
                assert meta == kwargs == params
            for op, call in (("bms_seal_kv", "seal"), ("bms_seal_from_kv", "seal_rows")):
                stem = f"{op}_{tag}{suffix}"
                expected.add((family, stem))
                actual_op, meta, (actual_call, (owner,), kwargs) = actual[family, stem]
                assert (actual_op, actual_call) == (op, call)
                assert (owner.heads, owner.kv_heads) == (heads, kv_heads)
                assert meta == kwargs == dict(kv_format=fmt, name=f"{family}_{stem}")
    assert actual.keys() == expected and len(actual) == 42


def test_inkling_bms_old_pin_omits_roles_and_partial_pin_refuses(exporter):
    module, cache, attention = exporter
    del cache.GQA_BMS_FORMATS
    assert module.programs("inkling2", 64, 4096) == []
    cache.GQA_BMS_FORMATS = ("i4m", "i8:i4m")
    del attention.compile_inkling2_bms_seal_from_launch_rows_aot
    with pytest.raises(AttributeError):
        module.programs("inkling2", 64, 4096)


def test_p3d_file_import_without_aot_on_sys_path(exporter, monkeypatch):
    """The real sibling import must resolve in spec/package-loader mode too."""
    module, _, _ = exporter
    aot = Path(module.__file__).resolve().parent
    monkeypatch.setattr(sys, "path", [path for path in sys.path
                                      if Path(path).resolve() != aot])
    monkeypatch.delitem(sys.modules, "export_b12x_inkling_bms", raising=False)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer",
                        types.SimpleNamespace(REVISION="test"))
    assert importlib.util.find_spec("export_b12x_inkling_bms") is None
    spec = importlib.util.spec_from_file_location("p3d_under_test",
                                                   aot / "export_b12x_p3d_k3.py")
    p3d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p3d)
    try:
        jobs = p3d.programs(("inkling2", "inkling2_mini"), 64, 4096)
        expected = {(family, stem) for family in ("inkling2", "inkling2_mini")
                    for _, stem, *_ in module.programs(family, 64, 4096)}
        bms = [(family, stem) for family, stem, *_ in jobs
               if "_i4m" in stem or stem.startswith("bms_")]
        assert len(bms) == len(expected) == 42
        assert set(bms) == expected
        # Ordinary global/SWA integer programs still use their own branches.
        assert ("inkling2", "local_attention_decode_i8_v2_m64") in {
            (family, stem) for family, stem, *_ in jobs}
    finally:
        sys.modules.pop("export_b12x_inkling_bms", None)
