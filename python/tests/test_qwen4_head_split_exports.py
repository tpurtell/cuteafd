"""CPU-only worklist of ``qwen42``, one GPU of Flash Next's two-GPU head split (#863). No compilation."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"
WHOLE, HALF = object(), object()


@pytest.fixture
def exporter(monkeypatch):
    """The exporter over compilers that record their call; ``_common`` starts without the half geometry (older pin)."""
    def module(name, **attrs):
        stub = ModuleType(name)
        stub.__path__ = []
        vars(stub).update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)
        return stub

    class Recorder(ModuleType):
        __path__ = []

        def __getattr__(self, name):
            if not name.startswith("compile_"):
                raise AttributeError(name)
            return lambda g, **params: (name, g, params)

    prefix = "b12x.integration.cuteafd"
    module("_pinned_sparkinfer", REVISION="test-pin")
    module("b12x")
    module("b12x.integration")
    package = module(prefix, QWEN38_FLASH_NEXT=WHOLE)
    module(prefix + "._common")
    for name in ("qwen4", "qwen4_gdn", "qwen4_attention", "qwen4_index_tail"):
        setattr(package, name, Recorder(f"{prefix}.{name}"))
        monkeypatch.setitem(sys.modules, f"{prefix}.{name}", getattr(package, name))
    monkeypatch.syspath_prepend(str(AOT))
    spec = importlib.util.spec_from_file_location("qwen42_exporter", AOT / "export_b12x_dsv4_aot.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def live_work(*geometries):
    from live_programs import LiveExportContext
    from live_programs.qwen4 import append_live_work

    work = []
    append_live_work(work, LiveExportContext(
        geometries=geometries, decode_rows=64, prefill_rows=4096, max_context=1 << 20, context_split="off", kv_caches={},
        dense_families=(), glmf_wide_decode_rows=128, geometry_context=lambda name, requested: requested, page_rows=64,
        args=SimpleNamespace(context_split_only=False), props=None))
    return work


def test_head_split_programs(exporter):
    work = exporter.qwen4_head_split_programs(HALF, 64, 4096, 1 << 18)
    assert sorted(item[0] for item in work) == sorted([
        "shared", "gdn_commit", "attn_post_c", "attn_post_c_kv_fp8",
        *(f"{op}_m{rows}" for rows in (64, 4096)
          for op in ("gdn", "attn_projection", "sparse_gqa", "sparse_gqa_kv_fp8", "attn_o"))])
    for suffix, op, params, build in work:
        name, g, called = build()
        assert name == f"compile_qwen4_{op}_aot" and g is HALF, suffix
        want = "float32" if op in ("gdn", "attn_o", "shared") else None  # the partial sums
        assert called.get("output_dtype") == params.get("output_dtype") == want, suffix
        assert not called.get("fp8") and called.get("fp8_only") is None, suffix


def test_live_twins_of_the_decode_programs(exporter):
    whole = [(*item[:4], item[4]()) for item in live_work("qwen4")]  # an older pin still exports it
    sys.modules["b12x.integration.cuteafd._common"].qwen4_tp2_half = lambda: HALF
    both = [(*item[:4], item[4]()) for item in live_work("qwen4", "qwen42")]
    half = [item for item in both if item[0] == "qwen42"]
    assert [item for item in both if item[0] == "qwen4"] == whole
    assert sorted(item[1] for item in half) == sorted([
        "attn_post_c_live", "attn_post_c_kv_fp8_live",
        *(f"{op}_m64_live" for op in ("gdn", "attn_projection", "sparse_gqa", "sparse_gqa_kv_fp8", "attn_o"))])
    exact = {item[0]: item[2] for item in exporter.qwen4_head_split_programs(HALF, 64, 4096, 1 << 18)}
    for _, suffix, op, params, (name, g, called) in half:
        assert name == f"compile_qwen4_{op}_aot" and g is HALF and called == params
        want = {"route": "decode", "kv_format": "bf16", "live_rows": True, **exact[suffix.removesuffix("_live")]}
        assert {**want, **params} == want, suffix  # the twin of exactly that program


def test_registration(exporter):
    assert "qwen42" in exporter.VALID_GEOMETRIES
    assert exporter.geometry_context("qwen42", 1 << 20) == exporter.geometry_context("qwen4", 1 << 20) == 262144
    sys.path.insert(0, str(ROOT / "scripts" / "lib"))
    try:
        from placement_groups.catalog import OWNERS
    finally:
        sys.path.pop(0)
    assert OWNERS["qwen42"] == OWNERS["qwen4"] == "qwen"


def test_native_builds_export_the_half_programs_with_qwen4s():
    cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text()
    block = cmake.split("if(CUTEAFD_ENABLE_QWEN4_AOT)", 1)[1].split("if(CUTEAFD_ENABLE_QWEN_DENSE_AOT)", 1)[0]
    assert block.count("qwen4,qwen42\")") == 2
