"""CPU-only exporter worklist tests: do not import or execute native GPU kernels."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

AOT = Path(__file__).resolve().parents[1] / "tools" / "aot"


def load_exporter(monkeypatch, filename):
    # A builder-list mock only; actual export continues to verify the pinned tree.
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    spec = importlib.util.spec_from_file_location(filename, AOT / (filename + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_compilers(monkeypatch):
    def fake(name):
        return lambda *args, **kw: (name, kw)

    cuteafd = ModuleType("b12x.integration.cuteafd")
    for module, names in {
        "mimo_attention": ("compile_mimo_qkv_post_aot", "compile_mimo_attention_aot"),
        "muse": ("compile_qk_norm_rope_aot",),
        "_muse_attention": ("compile_attention_aot", "compile_swa_commit_aot"),
        "region_attention": ("compile_selected_gqa_aot",),
        "pointwise": ("compile_pack_int_kv_plane_aot",),
    }.items():
        setattr(cuteafd, module, SimpleNamespace(**{name: fake(name) for name in names}))
    for module in ("b12x", "b12x.integration"):
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", cuteafd)


def test_p3c_mimo_candidate_names_and_legacy_separation(monkeypatch):
    fake_compilers(monkeypatch)
    m = load_exporter(monkeypatch, "export_b12x_dsv4_aot")
    work = m.mimo_k3_kv_programs(object(), 1, 64)
    assert len(work) == len({x[0] for x in work}) == 15
    for name, _, geometry, build in work:
        _, kwargs = build()
        assert kwargs["kv"] == geometry["kv"]
        assert ("_kvint8" not in name)
        if geometry["kind"] == "swa":
            assert kwargs["kv"] == "i8"
    assert any(x[0] == "full_qkv_post_kvfp8" for x in work)


def test_p3c_muse_candidate_row_formats(monkeypatch):
    fake_compilers(monkeypatch)
    m = load_exporter(monkeypatch, "export_b12x_muse_aot")
    for heads in (64, 128):
        work = m.k3_kv_programs(heads, 64)
        assert len(work) == len({x[0] for x in work}) == 13
        for stem, _, geometry, build in work:
            _, kwargs = build()
            assert kwargs["heads"] == heads and kwargs["kv_cache"] == geometry["kv_cache"]
            if "swa" in stem:
                assert kwargs["kv_cache"] == "i8"


def test_p3c_step5_independent_plane_formats(monkeypatch):
    fake_compilers(monkeypatch)
    m = load_exporter(monkeypatch, "export_b12x_step5_aot")
    for heads in (32, 64):
        work = m.k3_kv_programs(heads, 64)
        assert len(work) == len({x[0] for x in work}) == 6
        for stem, _, geometry, build in work:
            _, kwargs = build()
            assert kwargs["kv_heads"] == heads // 16
            assert kwargs["kv_format"] == geometry["kv_format"]
            if stem.startswith("swa"):
                assert kwargs["kv_format"] == "i8"
                assert kwargs["selection_width"] == 512
        assert {x[0] for x in work if x[0].startswith("pack")} == {
            "pack_int_kv_plane_i8", "pack_int_kv_plane_i4"
        }
