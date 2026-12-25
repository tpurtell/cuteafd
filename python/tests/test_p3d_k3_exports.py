"""CPU worklist contract for opt-in P3-D target candidates; no GPU compilation."""
import dataclasses
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


@dataclasses.dataclass
class Geometry:
    name: str
    heads: int
    kv_heads: int
    head_dim: int = 128
    full_kv_heads: int = 8
    swa_kv_heads: int = 8
    dense_inter: int = 4096
    moe_inter: int = 2048
    kda_heads: int = 64
    o_groups: int = 8

    def kv_record_bytes(self, fmt):
        if fmt not in ("bf16", "fp8", "i8", "i8:i4", "i4"):
            raise ValueError(fmt)
        return self.kv_heads * self.head_dim


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools" / "aot"))

    def legacy(*args, **kwargs):
        pytest.fail("legacy compiler must not execute while building a worklist")

    def legacy_attr(name):
        if name.startswith("compile_") and name.endswith("_aot"):
            return legacy
        raise AttributeError(name)

    def stub(name, **attrs):
        module = ModuleType(name)
        module.__getattr__ = legacy_attr
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def qwen_post(g, *, max_rows, kv_format):
        return (g.name, max_rows, kv_format)

    def qwen_sparse(g, *, max_rows, kv_format, route):
        return (g.name, max_rows, kv_format, route)

    def dense_reader(g, *, max_rows, max_splits, kv_format, split_chunk=0):
        return (g.name, max_rows, max_splits, split_chunk, kv_format)

    def inkling_attn(g, *, kind, route, max_rows, kv_format):
        return (g.name, g.heads, g.kv_heads, kind, route, max_rows, kv_format)

    def inkling_pack(*, heads, dim, input_dtype, max_rows, kv_format):
        return (heads, dim, input_dtype, max_rows, kv_format)

    def minimax_attention(*, max_rows, max_batch, mode, query_heads, kv_heads, kv_format):
        return (max_rows, max_batch, mode, query_heads, kv_heads, kv_format)

    def minimax_pack(*, heads, kv_format):
        return (heads, kv_format)

    stub("b12x")
    integration = stub("b12x.integration")
    prefix = "b12x.integration.cuteafd"
    c = stub(prefix, QWEN38_FLASH_NEXT=Geometry("qwen4", 32, 4),
             QWEN35_9B=Geometry("qwen35", 16, 4), QWEN38_27B=Geometry("qwen38", 24, 4),
             INKLING2_SMALL=Geometry("inkling2", 48, 8), INKLING2_MINI=Geometry("mini", 24, 8))
    integration.cuteafd = c
    c.qwen_dense_fp8 = stub(prefix + ".qwen_dense_fp8")
    for name in ("FLASH", "PRO", "GLM53", "GLM53_FLASH", "MIMO_V2_FLASH", "MIMO_V26_FLASH", "MIMO_V26_PRO"):
        setattr(c, name, Geometry(name, 128, 8))
    c.qwen4_attention = stub(prefix + ".qwen4_attention",
                             compile_qwen4_sparse_gqa_aot=qwen_sparse)
    c.qwen4_index_tail = stub(prefix + ".qwen4_index_tail", compile_qwen4_attn_post_c_aot=qwen_post)
    c.qwen_dense = stub(prefix + ".qwen_dense", compile_qwen_dense_post_aot=qwen_post,
                        compile_qwen_dense_full_gqa_aot=dense_reader)
    for name in (
        "qwen4", "qwen4_gdn", "inkling2_convolution", "inkling2_clip",
        "inkling2_residual", "inkling2_router", "inkling2_loop_controller",
        "inkling2_mini_glue", "inkling2_mini_projections", "inkling_drafter",
        "fir_history", "inkling2_convolution_replay", "inkling2_convolution_strided",
        "minimax_indexer", "minimax_producer", "index_cache", "nvfp4_wire", "dense_mxfp8",
    ):
        setattr(c, name, stub(prefix + "." + name))
    stub(prefix + ".inkling2_attention", compile_inkling2_attention_aot=inkling_attn,
         record_bytes=lambda g, fmt: g.kv_record_bytes(fmt))
    stub(prefix + ".inkling2_glue", compile_inkling2_kv_pack_aot=inkling_pack)
    stub(prefix + ".minimax", compile_minimax_kv_pack_aot=minimax_pack)
    stub(prefix + ".minimax_attention", compile_minimax_attention_aot=minimax_attention)
    stub(prefix + ".pointwise", PackBf16KvPlane=lambda *args, **kwargs: None)
    stub("b12x.attention")
    stub("b12x.attention._shared")
    formats = stub("b12x.attention._shared.gqa_int_cache",
                   GQA_INT_FORMATS=("i8", "i8:i4", "i4"), SWA_INT_FORMATS=("i8",))
    class Dtype(str):
        pass
    stub("torch", dtype=Dtype, bfloat16=Dtype("bf16"), float32=Dtype("f32"))
    stub("_pinned_sparkinfer", REVISION="test-pin")
    def load(name):
        source = Path(__file__).resolve().parents[1] / "tools" / "aot" / (name + ".py")
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    module = load("export_b12x_p3d_k3")
    load("export_b12x_dense_trellis_k6_aot")
    load("export_b12x_exlr8_dense_aot")
    exporter = load("export_b12x_dsv4_aot")
    return module, exporter, c, formats


def test_p3d_exact_candidate_matrix(modules):
    m, exporter, _, _ = modules
    m.require_p3d_k3(m.FAMILIES)
    work = m.programs(m.FAMILIES, 64, 4096)
    stems = {exporter.program_stem(*row[:3]): row for row in work}
    assert len(stems) == len(work)
    expected = {}
    for fmt in ("i8", "i8:i4", "i4"):
        tag = fmt.replace(":", "_")
        expected[f"qwen4_attn_post_c_kv_{tag}"] = ("qwen4", 4096, fmt)
        for rows, route in ((64, "decode"), (4096, "prefill"), (128, "decode")):
            expected[f"qwen4_sparse_gqa_kv_{tag}_m{rows}"] = ("qwen4", rows, fmt, route)
        for family in ("qwen35", "qwen38"):
            expected[f"{family}_attn_post_kv_{tag}"] = (family, 4096, fmt)
            for rows in (64, 4096):
                splits = (32, 512) if family == "qwen38" and fmt == "i8" and rows <= 64 else (1, 0)
                expected[f"{family}_full_gqa_kv_{tag}_m{rows}"] = (family, rows, *splits, fmt)
        for family, name, heads, kv_heads, suffix in (
            ("inkling2", "inkling2", 48, 8, ""), ("inkling2", "inkling2", 24, 4, "_tp2"),
            ("inkling2_mini", "mini", 24, 8, ""),
        ):
            for dtype in ("bf16", "f32"):
                expected[f"{family}_kv_pack_{tag}_{dtype}_v2{suffix}"] = (kv_heads, 128, dtype, 4096, fmt)
            for route, rows in (("decode", 64), ("prefill", 4096), ("decode", 128)):
                for kind in ("global", "local") if fmt == "i8" else ("global",):
                    expected[f"{family}_{kind}_attention_{route}_{tag}_v2_m{rows}{suffix}"] = (
                        name, heads, kv_heads, kind, route, rows, fmt)
    for fmt in ("i8", "i8:i4", "i4", "bf16"):
        tag = fmt.replace(":", "_")
        for heads, kv, suffix in ((64, 4, ""), (32, 2, "_h32")):
            pack_suffix = "_h2" if kv == 2 else ""
            expected[f"minimax_kv_pack{pack_suffix}_kv_{tag}"] = (kv, fmt)
            for mode, rows in (("decode", 64), ("extend", 4096)):
                expected[f"minimax_attention_{mode}{suffix}_kv_{tag}"] = (rows, 64, mode, heads, kv, fmt)
            expected[f"minimax_attention_decode{suffix}_kv_{tag}_m128"] = (128, 128, "decode", heads, kv, fmt)
    assert {stem: row[-1]() for stem, row in stems.items()} == expected
    assert [row for row in work if row[0] not in m.FAMILIES] == []
    assert m.programs(("mimo", "muse"), 64, 4096) == []


@pytest.mark.parametrize("failure", [
    "missing_module", "gqa_formats", "swa_formats", "qwen_record",
    "inkling_record", "dense35_record", "dense38_record", "dense_reader",
    "minimax_bf16_pack", "minimax_pack", "minimax_attention",
])
def test_old_and_incomplete_pin_rejected_before_catalog(modules, monkeypatch, failure):
    m, exporter, c, formats = modules
    family = "qwen4"
    if failure == "missing_module":
        monkeypatch.setitem(sys.modules, formats.__name__, None)
    elif failure == "gqa_formats":
        monkeypatch.setattr(formats, "GQA_INT_FORMATS", ("i8",))
    elif failure == "swa_formats":
        monkeypatch.setattr(formats, "SWA_INT_FORMATS", ())
    elif failure == "qwen_record":
        monkeypatch.setattr(c.QWEN38_FLASH_NEXT, "kv_record_bytes", lambda fmt: 0)
    elif failure in ("dense35_record", "dense38_record"):
        family = "qwen35" if failure == "dense35_record" else "qwen38"
        g = c.QWEN35_9B if family == "qwen35" else c.QWEN38_27B
        def old_record(fmt):
            if fmt not in ("bf16", "fp8"):
                raise ValueError("pre-#54 pin")
            return 1
        monkeypatch.setattr(g, "kv_record_bytes", old_record)
    elif failure == "dense_reader":
        family = "qwen35"
        monkeypatch.setattr(c.qwen_dense, "compile_qwen_dense_full_gqa_aot",
                            lambda g, *, max_rows, kv_format: None)
    elif failure == "minimax_bf16_pack":
        family = "minimax"
        monkeypatch.delattr(sys.modules["b12x.integration.cuteafd.pointwise"], "PackBf16KvPlane")
    elif failure == "inkling_record":
        family = "inkling2"
        def record_bytes(g, fmt):
            raise ValueError("old pin")
        monkeypatch.setattr(sys.modules["b12x.integration.cuteafd.inkling2_attention"],
                            "record_bytes", record_bytes)
    else:
        family = "minimax"
        suffix = failure
        name = "minimax" if suffix == "minimax_pack" else "minimax_attention"
        fn = "compile_minimax_kv_pack_aot" if suffix == "minimax_pack" else "compile_minimax_attention_aot"
        def old_compiler(*, heads=4):
            pytest.fail("old compiler must not execute")
        monkeypatch.setattr(sys.modules["b12x.integration.cuteafd." + name], fn, old_compiler)
    args = exporter.parse_args(["--geometry", family, "--output-dir", "/unused"])
    with pytest.raises(SystemExit, match="need the K3 kernels"):
        exporter.build_worklist(args, SimpleNamespace(major=12, minor=0))


@pytest.mark.parametrize("geometry", ("qwen4", "inkling2", "inkling2_mini", "minimax", "qwen35", "qwen38",
                                      "qwen4,inkling2,inkling2_mini,minimax,qwen35,qwen38"))
def test_build_worklist_contains_native_kv_for_selected_geometries(modules, monkeypatch, geometry):
    m, exporter, _, formats = modules
    # Only shared projection shape enumerations unrelated to target KV are
    # stubbed; every actual family builder runs, using the mock compiler imports.
    monkeypatch.setattr(exporter, "draft_bf16_shapes", lambda: {})
    for name in ("native_attention_bf16_f32_shapes",
                 "native_attention_programs", "native_attention_prefill_programs"):
        monkeypatch.setattr(exporter, name, lambda: [])
    raw = ["--geometry", geometry, "--output-dir", "/unused"]
    props = SimpleNamespace(major=12, minor=0)
    _, new = exporter.build_worklist(exporter.parse_args(raw), props)
    native = m.programs(geometry.split(","), 64, 4096)
    assert native
    narrow = [row for row in new if not (row[0] in ("qwen35", "qwen38") and "_m128" in row[1])]
    assert [row[:4] for row in narrow[-len(native):]] == [row[:4] for row in native]
    assert len({exporter.program_stem(*row[:3]) for row in new}) == len(new)


def test_pin_2b_family_scoped_probe(modules, monkeypatch):
    m, _, c, _ = modules
    monkeypatch.setattr(c.QWEN38_FLASH_NEXT, "kv_record_bytes", lambda fmt: 0)
    m.require_p3d_k3(("minimax",))
    m.require_p3d_k3(("qwen35", "qwen38"))
    monkeypatch.setattr(c.QWEN35_9B, "kv_record_bytes", lambda fmt: 0)
    m.require_p3d_k3(("qwen38",))
    m.require_p3d_k3(("minimax",))
    with pytest.raises(SystemExit, match="need the K3 kernels"):
        m.require_p3d_k3(("qwen35",))


def test_minimax_bms_pages_export_only_on_a_pin_with_their_kernels(modules, monkeypatch):
    """A pin with the MiniMax BMS kernels adds, per BMS value and rank geometry, the plane writer,
    the decode and extend readers (no `_m128`: BMS caps DECODE_ROWS at 64) and both seals, exactly
    the names the daemon binds (`minimax_m3/bms.rs` `program_names`); a pin without them adds none."""
    m, exporter, _, _ = modules
    before = m.programs(("minimax",), 64, 4096)
    assert not any("i4m" in row[1] for row in before)

    def seals(*, heads):
        prefix = "minimax_h2" if heads == 2 else "minimax"
        return {f"{prefix}_{stem}_kv_{tag}": (lambda stem=stem, tag=tag: (heads, stem, tag))
                for tag in ("i4m", "i8_i4m") for stem in ("bms_seal", "bms_seal_from")}

    monkeypatch.setattr(sys.modules["b12x.integration.cuteafd.minimax"], "minimax_bms_seal_programs", seals,
                        raising=False)
    work = m.programs(("minimax",), 64, 4096)
    assert [row[:4] for row in work[:len(before)]] == [row[:4] for row in before]
    added = {exporter.program_stem(*row[:3]): row for row in work[len(before):]}
    assert len(added) == len(work) - len(before)
    expected = {}
    for fmt in ("i4m", "i8:i4m"):
        tag = fmt.replace(":", "_")
        for heads, kv, suffix, pack, seal in ((64, 4, "", "", "minimax"), (32, 2, "_h32", "_h2", "minimax_h2")):
            expected[f"minimax_kv_pack{pack}_kv_{tag}"] = (kv, fmt)
            for mode, rows in (("decode", 64), ("extend", 4096)):
                expected[f"minimax_attention_{mode}{suffix}_kv_{tag}"] = (rows, 64, mode, heads, kv, fmt)
            for stem in ("bms_seal", "bms_seal_from"):
                expected[f"{seal}_{stem}_kv_{tag}"] = (kv, stem, tag)
    assert {name: row[-1]() for name, row in added.items()} == expected
    assert all(row[0] == "minimax" for row in added.values())
    assert not any(name.endswith("_m128") for name in added)
    # Another family's selection never pulls them in.
    assert [row[:4] for row in m.programs(("qwen4",), 64, 4096)] == [
        row[:4] for row in m.programs(m.FAMILIES, 64, 4096) if row[0] == "qwen4"]


def test_qwen4_and_dense_qwen_bms_pages_export_only_on_a_pin_with_their_kernels(modules, monkeypatch):
    """#412: a pin with Qwen4 and dense Qwen BMS layouts and shared GQA BMS sealers exports, per
    unrotated BMS format (`i4m`, `i8:i4m`), the writer, `m64`/`m4096` readers (no `_m128`), and
    both seals (`bms_seal` at capacity 64, `bms_seal_from` at capacity 4096); an older pin exports
    none, and a BMS pin lacking `gqa_bms_seal` fails closed."""
    m, exporter, c, _ = modules
    for family in ("qwen4", "qwen35", "qwen38"):
        before = m.programs((family,), 64, 4096)
        assert not any("i4m" in row[1] or "bms_seal" in row[1] for row in before), family

    bms_supported = ("bf16", "fp8", "i8", "i8:i4", "i4", "i4m", "i8:i4m")
    for g in (c.QWEN38_FLASH_NEXT, c.QWEN35_9B, c.QWEN38_27B):
        monkeypatch.setattr(g, "kv_record_bytes",
                            lambda fmt, _g=g: _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)))
        monkeypatch.setattr(g, "kv_page_stride_bytes",
                            lambda fmt, _g=g: 64 * _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)),
                            raising=False)

    # Geometry claims BMS support without gqa_bms_seal -> fail closed.
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.gqa_bms_seal", None)
    with pytest.raises(ImportError):
        m.programs(("qwen4",), 64, 4096)
    with pytest.raises(ImportError):
        m.programs(("qwen35",), 64, 4096)

    seal_mod = ModuleType("b12x.integration.cuteafd.gqa_bms_seal")
    seal_mod.compile_gqa_bms_seal_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal", kv_heads, head_dim, kv_format, name)
    seal_mod.compile_gqa_bms_seal_from_launch_rows_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal_from", kv_heads, head_dim, kv_format, name)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.gqa_bms_seal", seal_mod)
    monkeypatch.setattr(c, "gqa_bms_seal", seal_mod, raising=False)

    # Check qwen4, qwen35, qwen38 at both decode_rows=64 and decode_rows=128 (BMS stays capped at m64).
    for decode_rows in (64, 128):
        q4_work = m.programs(("qwen4",), decode_rows, 4096)
        q4_bms = {exporter.program_stem(*row[:3]): row for row in q4_work if "i4m" in row[1] or "bms_seal" in row[1]}
        assert len(q4_bms) == 10
        assert not any(name.endswith("_m128") for name in q4_bms)
        q4_expected = {}
        for fmt in ("i4m", "i8:i4m"):
            tag = fmt.replace(":", "_")
            q4_expected[f"qwen4_attn_post_c_kv_{tag}"] = ("attn_post_c", {"max_rows": 4096, "kv_format": fmt}, ("qwen4", 4096, fmt))
            q4_expected[f"qwen4_sparse_gqa_kv_{tag}_m64"] = ("sparse_gqa", {"max_rows": 64, "kv_format": fmt, "route": "decode"}, ("qwen4", 64, fmt, "decode"))
            q4_expected[f"qwen4_sparse_gqa_kv_{tag}_m4096"] = ("sparse_gqa", {"max_rows": 4096, "kv_format": fmt, "route": "prefill"}, ("qwen4", 4096, fmt, "prefill"))
            q4_expected[f"qwen4_bms_seal_kv_{tag}"] = ("bms_seal", {"max_rows": 64, "kv_format": fmt, "mode": "staging"},
                                                       ("seal", c.QWEN38_FLASH_NEXT.kv_heads, c.QWEN38_FLASH_NEXT.head_dim, fmt, f"qwen4_bms_seal_kv_{tag}"))
            q4_expected[f"qwen4_bms_seal_from_kv_{tag}"] = ("bms_seal_from", {"max_rows": 4096, "kv_format": fmt, "mode": "launch_rows"},
                                                            ("seal_from", c.QWEN38_FLASH_NEXT.kv_heads, c.QWEN38_FLASH_NEXT.head_dim, fmt, f"qwen4_bms_seal_from_kv_{tag}"))
        assert {name: (row[2], row[3], row[-1]()) for name, row in q4_bms.items()} == q4_expected

        for family, geom in (("qwen35", c.QWEN35_9B), ("qwen38", c.QWEN38_27B)):
            dense_work = m.programs((family,), decode_rows, 4096)
            dense_bms = {exporter.program_stem(*row[:3]): row for row in dense_work if "i4m" in row[1] or "bms_seal" in row[1]}
            assert len(dense_bms) == 10
            assert not any(name.endswith("_m128") for name in dense_bms)
            dense_expected = {}
            for fmt in ("i4m", "i8:i4m"):
                tag = fmt.replace(":", "_")
                dense_expected[f"{family}_attn_post_kv_{tag}"] = ("attn_post", {"max_rows": 4096, "kv_format": fmt}, (family, 4096, fmt))
                for rows in (64, 4096):
                    dense_expected[f"{family}_full_gqa_kv_{tag}_m{rows}"] = (
                        "full_gqa", {"max_rows": rows, "max_splits": 1, "kv_format": fmt}, (family, rows, 1, 0, fmt))
                dense_expected[f"{family}_bms_seal_kv_{tag}"] = (
                    "bms_seal", {"max_rows": 64, "kv_format": fmt, "mode": "staging"},
                    ("seal", geom.kv_heads, geom.head_dim, fmt, f"{family}_bms_seal_kv_{tag}"))
                dense_expected[f"{family}_bms_seal_from_kv_{tag}"] = (
                    "bms_seal_from", {"max_rows": 4096, "kv_format": fmt, "mode": "launch_rows"},
                    ("seal_from", geom.kv_heads, geom.head_dim, fmt, f"{family}_bms_seal_from_kv_{tag}"))
            assert {name: (row[2], row[3], row[-1]()) for name, row in dense_bms.items()} == dense_expected
            assert all("route" not in row[3] for row in dense_bms.values())

    # No cross-family leakage: requesting minimax alone exports zero qwen BMS programs.
    assert not any(row[0] in ("qwen4", "qwen35", "qwen38") for row in m.programs(("minimax",), 64, 4096))


def test_qwen4_bms_refuses_non_distinct_or_inverted_prefill_decode_capacities(modules, monkeypatch):
    """I1 (#1337/#1341): qwen4_bms_programs emits route-specific decode/prefill sparse_gqa symbols
    keyed only by `m{rows}`, so prefill_rows <= min(decode_rows, 64) must fail closed rather than
    colliding or silently dropping the prefill-route reader; valid prefill_rows > min(decode_rows, 64)
    keeps both distinct route symbols."""
    m, exporter, c, _ = modules
    bms_supported = ("bf16", "fp8", "i8", "i8:i4", "i4", "i4m", "i8:i4m")
    for g in (c.QWEN38_FLASH_NEXT, c.QWEN35_9B, c.QWEN38_27B):
        monkeypatch.setattr(g, "kv_record_bytes",
                            lambda fmt, _g=g: _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)))
        monkeypatch.setattr(g, "kv_page_stride_bytes",
                            lambda fmt, _g=g: 64 * _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)),
                            raising=False)
    seal_mod = ModuleType("b12x.integration.cuteafd.gqa_bms_seal")
    seal_mod.compile_gqa_bms_seal_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal", kv_heads, head_dim, kv_format, name)
    seal_mod.compile_gqa_bms_seal_from_launch_rows_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal_from", kv_heads, head_dim, kv_format, name)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.gqa_bms_seal", seal_mod)
    monkeypatch.setattr(c, "gqa_bms_seal", seal_mod, raising=False)

    # Equal or inverted capacities must fail closed so decode/prefill route symbols never collide or drop.
    for decode_rows, prefill_rows in ((64, 64), (128, 64), (32, 32), (64, 32)):
        with pytest.raises(ValueError, match="prefill_rows"):
            m.qwen4_bms_programs(c.QWEN38_FLASH_NEXT, c.qwen4_attention, c.qwen4_index_tail, decode_rows, prefill_rows)

    # Valid distinct capacities (prefill_rows > min(decode_rows, 64)) emit all 10 unique stems.
    for decode_rows, prefill_rows, expected_decode in ((64, 128, 64), (128, 4096, 64), (32, 64, 32)):
        q4_bms = m.qwen4_bms_programs(c.QWEN38_FLASH_NEXT, c.qwen4_attention, c.qwen4_index_tail, decode_rows, prefill_rows)
        stems = [exporter.program_stem(*row[:3]) for row in q4_bms]
        assert len(stems) == len(set(stems)) == 10, (decode_rows, prefill_rows, stems)
        by_stem = {exporter.program_stem(*row[:3]): row for row in q4_bms}
        for fmt in ("i4m", "i8:i4m"):
            tag = fmt.replace(":", "_")
            assert by_stem[f"qwen4_sparse_gqa_kv_{tag}_m{expected_decode}"][3] == {
                "max_rows": expected_decode, "kv_format": fmt, "route": "decode"}
            assert by_stem[f"qwen4_sparse_gqa_kv_{tag}_m{prefill_rows}"][3] == {
                "max_rows": prefill_rows, "kv_format": fmt, "route": "prefill"}


@pytest.mark.parametrize("family_attr", (("qwen4", "QWEN38_FLASH_NEXT"), ("qwen35", "QWEN35_9B"), ("qwen38", "QWEN38_27B")))
def test_qwen_bms_broken_layout_raises_instead_of_silently_skipping(modules, monkeypatch, family_attr):
    """I2 (#1337): only missing kv_page_stride_bytes (pre-BMS pin) returns False/empty; a broken
    kv_record_bytes or kv_page_stride_bytes on a BMS-capable pin raises instead of returning False."""
    m, _, c, _ = modules
    family, attr = family_attr
    g = getattr(c, attr)

    # Pre-BMS geometry without kv_page_stride_bytes returns False cleanly.
    assert not hasattr(g, "kv_page_stride_bytes")
    assert m._supports_qwen_bms(g) is False

    # Expose kv_page_stride_bytes (BMS-capable pin), but leave kv_record_bytes broken for BMS formats -> ValueError propagates!
    monkeypatch.setattr(g, "kv_page_stride_bytes", lambda fmt: 64 * g.kv_heads * g.head_dim, raising=False)
    with pytest.raises(ValueError, match="i4m"):
        m._supports_qwen_bms(g)
    with pytest.raises(ValueError, match="i4m"):
        m.programs((family,), 64, 4096)

    # Non-positive kv_record_bytes on a BMS-capable pin also fails loudly.
    monkeypatch.setattr(g, "kv_record_bytes", lambda fmt: 0 if "i4m" in fmt else g.kv_heads * g.head_dim)
    with pytest.raises(ValueError, match="broken Qwen BMS layout"):
        m._supports_qwen_bms(g)

    # TypeError in kv_record_bytes propagates loudly too.
    monkeypatch.setattr(g, "kv_record_bytes", lambda fmt: (_ for _ in ()).throw(TypeError("bad layout signature")))
    with pytest.raises(TypeError, match="bad layout signature"):
        m._supports_qwen_bms(g)

    # Broken kv_page_stride_bytes propagates loudly too.
    monkeypatch.setattr(g, "kv_record_bytes", lambda fmt: g.kv_heads * g.head_dim)
    monkeypatch.setattr(g, "kv_page_stride_bytes", lambda fmt: (_ for _ in ()).throw(ValueError("bad stride")), raising=False)
    with pytest.raises(ValueError, match="bad stride"):
        m._supports_qwen_bms(g)


def test_qwen4_and_dense_qwen_rht128_i4mr_pages_export_only_on_rht_pin_without_duplicate_sealers(modules, monkeypatch):
    """#493 PR 1: on an S1-capable pin (`qwen4_rht128` + `qwen_dense` RHT builders), `qwen4`,
    `qwen35`, and `qwen38` each append +3 exact-row `i4mr` programs (the writer, `m64`, `m4096`),
    keeping `max_splits=1` on dense, zero duplicate `bms_seal*_i4mr` cubins, zero `i8:i4mr`,
    zero `_m128`, and zero leakage on pre-RHT pins or unrelated families."""
    m, exporter, c, _ = modules
    bms_supported = ("bf16", "fp8", "i8", "i8:i4", "i4", "i4m", "i8:i4m")
    for g in (c.QWEN38_FLASH_NEXT, c.QWEN35_9B, c.QWEN38_27B):
        monkeypatch.setattr(
            g, "kv_record_bytes",
            lambda fmt, _g=g: _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)),
        )
        monkeypatch.setattr(
            g, "kv_page_stride_bytes",
            lambda fmt, _g=g: 64 * _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)),
            raising=False,
        )
    seal_mod = ModuleType("b12x.integration.cuteafd.gqa_bms_seal")
    seal_mod.compile_gqa_bms_seal_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal", kv_heads, head_dim, kv_format, name)
    seal_mod.compile_gqa_bms_seal_from_launch_rows_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal_from", kv_heads, head_dim, kv_format, name)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.gqa_bms_seal", seal_mod)
    monkeypatch.setattr(c, "gqa_bms_seal", seal_mod, raising=False)

    # Pre-RHT BMS pin: still exactly 10 unrotated BMS programs per family, 0 i4mr.
    for family in ("qwen4", "qwen35", "qwen38"):
        work = m.programs((family,), 64, 4096)
        bms = [exporter.program_stem(*r[:3]) for r in work if "i4m" in r[1] or "bms_seal" in r[1]]
        assert len(bms) == 10 and not any("i4mr" in n for n in bms), (family, bms)

    # Incomplete RHT modules fail closed rather than silently skipping.
    broken_q4 = ModuleType("b12x.integration.cuteafd.qwen4_rht128")
    broken_q4.compile_qwen4_rht128_post_aot = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4_rht128", broken_q4)
    with pytest.raises(AttributeError, match="lacks exact-row RHT compilers"):
        m.programs(("qwen4",), 64, 4096)

    monkeypatch.setattr(c.qwen_dense, "compile_qwen_dense_rht128_post_aot", lambda *a, **kw: None, raising=False)
    with pytest.raises(AttributeError, match="incomplete RHT_128 compilers"):
        m.programs(("qwen35",), 64, 4096)

    # Wire full S1 RHT-128 stubs.
    q4_rht = ModuleType("b12x.integration.cuteafd.qwen4_rht128")
    q4_rht.compile_qwen4_rht128_post_aot = lambda g, *, max_rows, kv_format, live_rows=False: (
        "q4_rht_post", g.name, max_rows, kv_format, live_rows)
    q4_rht.compile_qwen4_rht128_selected_attention_aot = lambda g, *, max_rows, kv_format, route, live_rows=False: (
        "q4_rht_gqa", g.name, max_rows, kv_format, route, live_rows)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4_rht128", q4_rht)
    monkeypatch.setattr(c, "qwen4_rht128", q4_rht, raising=False)
    monkeypatch.setattr(
        c.qwen_dense, "compile_qwen_dense_rht128_post_aot",
        lambda g, *, max_rows, kv_format, live_rows=False: ("dense_rht_post", g.name, max_rows, kv_format, live_rows),
        raising=False,
    )
    monkeypatch.setattr(
        c.qwen_dense, "compile_qwen_dense_rht128_full_gqa_aot",
        lambda g, *, max_rows, max_splits, kv_format, split_chunk=0, live_rows=False: (
            "dense_rht_gqa", g.name, max_rows, max_splits, split_chunk, kv_format, live_rows),
        raising=False,
    )

    for decode_rows in (64, 128):
        q4_work = m.programs(("qwen4",), decode_rows, 4096)
        q4_rht_rows = {exporter.program_stem(*r[:3]): r for r in q4_work if "i4mr" in r[1]}
        assert set(q4_rht_rows) == {
            "qwen4_attn_post_c_kv_i4mr",
            "qwen4_sparse_gqa_kv_i4mr_m64",
            "qwen4_sparse_gqa_kv_i4mr_m4096",
        }
        assert {k: (r[2], r[3], r[-1]()) for k, r in q4_rht_rows.items()} == {
            "qwen4_attn_post_c_kv_i4mr": (
                "attn_post_c", {"max_rows": 4096, "kv_format": "i4mr"}, ("qwen4", 4096, "i4mr")),
            "qwen4_sparse_gqa_kv_i4mr_m64": (
                "sparse_gqa", {"max_rows": 64, "kv_format": "i4mr", "route": "decode"}, ("q4_rht_gqa", "qwen4", 64, "i4mr", "decode", False)),
            "qwen4_sparse_gqa_kv_i4mr_m4096": (
                "sparse_gqa", {"max_rows": 4096, "kv_format": "i4mr", "route": "prefill"}, ("q4_rht_gqa", "qwen4", 4096, "i4mr", "prefill", False)),
        }
        assert not any("bms_seal" in k and "i4mr" in k for k in q4_rht_rows)
        assert not any("i8_i4mr" in exporter.program_stem(*r[:3]) for r in q4_work)

        for family in ("qwen35", "qwen38"):
            dense_work = m.programs((family,), decode_rows, 4096)
            dense_rht_rows = {exporter.program_stem(*r[:3]): r for r in dense_work if "i4mr" in r[1]}
            assert set(dense_rht_rows) == {
                f"{family}_attn_post_kv_i4mr",
                f"{family}_full_gqa_kv_i4mr_m64",
                f"{family}_full_gqa_kv_i4mr_m4096",
            }
            assert {k: (r[2], r[3], r[-1]()) for k, r in dense_rht_rows.items()} == {
                f"{family}_attn_post_kv_i4mr": (
                    "attn_post", {"max_rows": 4096, "kv_format": "i4mr"}, ("dense_rht_post", family, 4096, "i4mr", False)),
                f"{family}_full_gqa_kv_i4mr_m64": (
                    "full_gqa", {"max_rows": 64, "max_splits": 1, "kv_format": "i4mr"}, ("dense_rht_gqa", family, 64, 1, 0, "i4mr", False)),
                f"{family}_full_gqa_kv_i4mr_m4096": (
                    "full_gqa", {"max_rows": 4096, "max_splits": 1, "kv_format": "i4mr"}, ("dense_rht_gqa", family, 4096, 1, 0, "i4mr", False)),
            }
            assert not any("i8_i4mr" in exporter.program_stem(*r[:3]) for r in dense_work)

    # Zero cross-family leakage.
    assert not any("i4mr" in r[1] for r in m.programs(("minimax",), 64, 4096))


def test_qwen_dense_bms_emits_fixed_m64_and_m4096_even_with_non_4096_prefill_rows(modules, monkeypatch):
    """I1 (#1438): dense Qwen BMS inventory (both unrotated i4m/i8:i4m and rotated i4mr) always
    emits runtime-required `m64`/`m4096` readers and `max_rows=4096` writers/sealers even when the
    caller passes non-4096 `prefill_rows` (e.g. 2048, 64) or non-64 `decode_rows` (e.g. 32, 128)."""
    m, exporter, c, _ = modules
    bms_supported = ("bf16", "fp8", "i8", "i8:i4", "i4", "i4m", "i8:i4m")
    for g in (c.QWEN35_9B, c.QWEN38_27B):
        monkeypatch.setattr(
            g, "kv_record_bytes",
            lambda fmt, _g=g: _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)),
        )
        monkeypatch.setattr(
            g, "kv_page_stride_bytes",
            lambda fmt, _g=g: 64 * _g.kv_heads * _g.head_dim if fmt in bms_supported else (_ for _ in ()).throw(ValueError(fmt)),
            raising=False,
        )
    seal_mod = ModuleType("b12x.integration.cuteafd.gqa_bms_seal")
    seal_mod.compile_gqa_bms_seal_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal", kv_heads, head_dim, kv_format, name)
    seal_mod.compile_gqa_bms_seal_from_launch_rows_aot = lambda *, kv_heads, head_dim, kv_format, name: ("seal_from", kv_heads, head_dim, kv_format, name)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.gqa_bms_seal", seal_mod)
    monkeypatch.setattr(c, "gqa_bms_seal", seal_mod, raising=False)
    monkeypatch.setattr(
        c.qwen_dense, "compile_qwen_dense_rht128_post_aot",
        lambda g, *, max_rows, kv_format, live_rows=False: ("dense_rht_post", g.name, max_rows, kv_format, live_rows),
        raising=False,
    )
    monkeypatch.setattr(
        c.qwen_dense, "compile_qwen_dense_rht128_full_gqa_aot",
        lambda g, *, max_rows, max_splits, kv_format, split_chunk=0, live_rows=False: (
            "dense_rht_gqa", g.name, max_rows, max_splits, split_chunk, kv_format, live_rows),
        raising=False,
    )

    for family, geom in (("qwen35", c.QWEN35_9B), ("qwen38", c.QWEN38_27B)):
        for decode_rows, prefill_rows in ((64, 2048), (64, 64), (128, 64), (32, 2048)):
            bms_work = m.qwen_dense_bms_programs(family, geom, c.qwen_dense, decode_rows, prefill_rows)
            stems = [exporter.program_stem(*r[:3]) for r in bms_work]
            assert len(stems) == len(set(stems)) == 13, (family, decode_rows, prefill_rows, stems)
            by_stem = {exporter.program_stem(*r[:3]): r for r in bms_work}
            assert {
                f"{family}_attn_post_kv_i4mr",
                f"{family}_full_gqa_kv_i4mr_m64",
                f"{family}_full_gqa_kv_i4mr_m4096",
                f"{family}_attn_post_kv_i4m",
                f"{family}_full_gqa_kv_i4m_m64",
                f"{family}_full_gqa_kv_i4m_m4096",
                f"{family}_bms_seal_kv_i4m",
                f"{family}_bms_seal_from_kv_i4m",
                f"{family}_attn_post_kv_i8_i4m",
                f"{family}_full_gqa_kv_i8_i4m_m64",
                f"{family}_full_gqa_kv_i8_i4m_m4096",
                f"{family}_bms_seal_kv_i8_i4m",
                f"{family}_bms_seal_from_kv_i8_i4m",
            } == set(by_stem)
            assert by_stem[f"{family}_attn_post_kv_i4mr"][3] == {"max_rows": 4096, "kv_format": "i4mr"}
            assert by_stem[f"{family}_full_gqa_kv_i4mr_m64"][3] == {"max_rows": 64, "max_splits": 1, "kv_format": "i4mr"}
            assert by_stem[f"{family}_full_gqa_kv_i4mr_m4096"][3] == {"max_rows": 4096, "max_splits": 1, "kv_format": "i4mr"}
            assert by_stem[f"{family}_full_gqa_kv_i4mr_m4096"][-1]() == ("dense_rht_gqa", family, 4096, 1, 0, "i4mr", False)
            assert by_stem[f"{family}_bms_seal_from_kv_i4m"][3]["max_rows"] == 4096


def test_minimax_rht128_i4mr_pages_export_only_on_s2_pin_without_duplicate_sealers(modules, monkeypatch):
    """#493 Wave 2: on an S2-capable pin (`_KvPackBmsRht` + `_AttentionRht` + `live_rows=False`),
    `minimax` appends +6 exact-row `i4mr` programs across h64/4 and h32/2 (`kv_pack`, `decode`,
    `extend`), reusing base `i4m` sealers with zero duplicate `bms_seal*_i4mr`, zero `i8_i4mr`,
    zero `_m128`, and failing closed on partial S2 pins."""
    m, exporter, _, _ = modules
    minimax_mod = sys.modules["b12x.integration.cuteafd.minimax"]
    attn_mod = sys.modules["b12x.integration.cuteafd.minimax_attention"]

    def seals(*, heads):
        prefix = "minimax_h2" if heads == 2 else "minimax"
        return {f"{prefix}_{stem}_kv_{tag}": (lambda stem=stem, tag=tag: (heads, stem, tag))
                for tag in ("i4m", "i8_i4m") for stem in ("bms_seal", "bms_seal_from")}

    monkeypatch.setattr(minimax_mod, "minimax_bms_seal_programs", seals, raising=False)

    # Pre-S2 BMS pin: 0 rotated i4mr programs.
    pre = m.programs(("minimax",), 64, 4096)
    assert not any("i4mr" in r[1] for r in pre)

    # Partial S2 pin (only _KvPackBmsRht without _AttentionRht) fails closed.
    monkeypatch.setattr(minimax_mod, "_KvPackBmsRht", object, raising=False)
    with pytest.raises(AttributeError, match="incomplete _KvPackBmsRht / _AttentionRht"):
        m.programs(("minimax",), 64, 4096)

    # Both markers present but compilers lack live_rows=False ABI -> fails closed.
    monkeypatch.setattr(attn_mod, "_AttentionRht", object, raising=False)
    with pytest.raises(AttributeError, match="live_rows=False"):
        m.programs(("minimax",), 64, 4096)

    # Full S2 compilers accepting live_rows=False.
    def pack_s2(*, heads, kv_format, live_rows=False):
        return (heads, kv_format, live_rows)

    def attn_s2(*, max_rows, max_batch, mode, query_heads, kv_heads, kv_format, live_rows=False):
        return (max_rows, max_batch, mode, query_heads, kv_heads, kv_format, live_rows)

    monkeypatch.setattr(minimax_mod, "compile_minimax_kv_pack_aot", pack_s2)
    monkeypatch.setattr(attn_mod, "compile_minimax_attention_aot", attn_s2)

    for decode_rows in (64, 128):
        work = m.programs(("minimax",), decode_rows, 4096)
        rht = {exporter.program_stem(*r[:3]): r for r in work if "i4mr" in r[1]}
        assert set(rht) == {
            "minimax_kv_pack_kv_i4mr",
            "minimax_attention_decode_kv_i4mr",
            "minimax_attention_extend_kv_i4mr",
            "minimax_kv_pack_h2_kv_i4mr",
            "minimax_attention_decode_h32_kv_i4mr",
            "minimax_attention_extend_h32_kv_i4mr",
        }
        assert {k: (r[2], r[3], r[-1]()) for k, r in rht.items()} == {
            "minimax_kv_pack_kv_i4mr": (
                "minimax_kv_pack", {"heads": 4, "kv_format": "i4mr", "max_rows": 4096},
                (4, "i4mr", False)),
            "minimax_attention_decode_kv_i4mr": (
                "minimax_attention", {"max_rows": 64, "max_batch": 64, "mode": "decode",
                                      "query_heads": 64, "kv_heads": 4, "kv_format": "i4mr"},
                (64, 64, "decode", 64, 4, "i4mr", False)),
            "minimax_attention_extend_kv_i4mr": (
                "minimax_attention", {"max_rows": 4096, "max_batch": 64, "mode": "extend",
                                      "query_heads": 64, "kv_heads": 4, "kv_format": "i4mr"},
                (4096, 64, "extend", 64, 4, "i4mr", False)),
            "minimax_kv_pack_h2_kv_i4mr": (
                "minimax_kv_pack", {"heads": 2, "kv_format": "i4mr", "max_rows": 4096},
                (2, "i4mr", False)),
            "minimax_attention_decode_h32_kv_i4mr": (
                "minimax_attention", {"max_rows": 64, "max_batch": 64, "mode": "decode",
                                      "query_heads": 32, "kv_heads": 2, "kv_format": "i4mr"},
                (64, 64, "decode", 32, 2, "i4mr", False)),
            "minimax_attention_extend_h32_kv_i4mr": (
                "minimax_attention", {"max_rows": 4096, "max_batch": 64, "mode": "extend",
                                      "query_heads": 32, "kv_heads": 2, "kv_format": "i4mr"},
                (4096, 64, "extend", 32, 2, "i4mr", False)),
        }
        assert not any("bms_seal" in k and "i4mr" in k for k in rht)
        assert not any("i8_i4mr" in exporter.program_stem(*r[:3]) for r in work)
        assert not any(k.endswith("_m128") for k in rht)

    # Zero cross-family leakage.
    assert not any("i4mr" in r[1] for r in m.programs(("qwen4",), 64, 4096))


def test_dense_wide_gqa_preserves_stock_and_split_recipe(modules, monkeypatch):
    _, exporter, c, _ = modules
    monkeypatch.setattr(exporter, "draft_bf16_shapes", lambda: {})
    for name in ("native_attention_bf16_f32_shapes", "native_attention_programs",
                 "native_attention_prefill_programs"):
        monkeypatch.setattr(exporter, name, lambda: [])
    monkeypatch.setattr(c.qwen_dense, "compile_qwen_dense_full_gqa_aot",
                        lambda g, *, max_rows, max_splits, kv_format="bf16", split_chunk=0,
                        decode=None, live_rows=False:
                        (g.name, max_rows, max_splits, kv_format, split_chunk, decode, live_rows))
    fp8_ops = {"gdn", "attn_projection", "attn_o", "ffn"}
    native = SimpleNamespace()
    for op in fp8_ops:
        name = "projection" if op == "attn_projection" else op
        setattr(native, f"compile_qwen_dense_{name}_fp8_aot",
                lambda g, op=op, **kwargs: (g.name, op, kwargs))
    monkeypatch.setattr(c, "qwen_dense_fp8", native, raising=False)
    raw = ["--geometry", "qwen35,qwen38", "--output-dir", "/unused"]
    props = SimpleNamespace(major=12, minor=0)
    monkeypatch.setenv("CUTEAFD_BUILD_KIND", "release")
    _, wide = exporter.build_worklist(exporter.parse_args(raw), props)
    extra = [row for row in wide if "_m128" in row[1]]
    assert wide[-len(extra):] == extra
    _, diagnostic = exporter.build_worklist(exporter.parse_args([*raw, "--prefill-rows", "128"]), props)
    assert not any(row[1].endswith("_m128_live") for row in diagnostic)
    assert len({row[:2] for row in diagnostic}) == len(diagnostic)
    readers = {exporter.program_stem(*row[:3]): row[4]() for row in extra if row[2] == "full_gqa"}
    assert len(readers) == 20 and len(extra) == 32
    assert {row[1] for row in extra[-4:]} == {f"{op}_fp8_m128" for op in fp8_ops}
    for family, stem, op, params, compile_op in extra[-4:]:
        assert family == "qwen38" and stem == f"{op}_fp8_m128"
        assert params == {"max_rows": 128, "decode": True, "fp8_weights": "only"}
        assert compile_op() == ("qwen38", op, {"max_rows": 128, "decode": True})
    extra = extra[:-4]
    for op in ("gdn", "gdn_commit", "attn_o", "ffn"):
        monkeypatch.setattr(c.qwen_dense, f"compile_qwen_dense_{op}_aot",
                            lambda g, **kwargs: (g.name, kwargs), raising=False)
    for family, stem, op, params, compile_op in extra:
        if op == "full_gqa":
            continue
        assert stem == f"{op}_m128" and params["max_rows"] == 128
        geometry, kwargs = compile_op()
        assert geometry == family
        if op == "gdn_commit":
            assert kwargs == {"replay_rows": 128}
        elif op == "gdn":
            assert kwargs["decode"] is True and kwargs["max_rows"] == 128
            assert str(kwargs["norm_dtype"]) == params["norm_dtype"]
        else:
            assert kwargs == {"max_rows": 128}
    for family in ("qwen35", "qwen38"):
        for fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
            tag = "" if fmt == "bf16" else "_kv_" + fmt.replace(":", "_")
            split = family == "qwen38" and fmt == "i8"
            for live in (False, True):
                name = f"{family}_full_gqa{tag}_m128" + ("_live" if live else "")
                assert readers[name] == (family, 128, 32 if split else 1, fmt, 512 if split else 0, True, live)
