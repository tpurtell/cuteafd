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
        if (fmt not in ("bf16", "fp8", "i8", "i8:i4", "i4")
                or (self.name in ("qwen35", "qwen38") and fmt not in ("bf16", "fp8"))):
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
    for name in ("FLASH", "PRO", "GLM53", "GLM53_FLASH", "MIMO_V2_FLASH", "MIMO_V26_FLASH", "MIMO_V26_PRO"):
        setattr(c, name, Geometry(name, 128, 8))
    c.qwen4_attention = stub(prefix + ".qwen4_attention",
                             compile_qwen4_attn_post_aot=qwen_post,
                             compile_qwen4_sparse_gqa_aot=qwen_sparse)
    c.qwen_dense = stub(prefix + ".qwen_dense")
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
        expected[f"qwen4_attn_post_kv_{tag}"] = ("qwen4", 4096, fmt)
        for rows, route in ((64, "decode"), (4096, "prefill"), (128, "decode")):
            expected[f"qwen4_sparse_gqa_kv_{tag}_m{rows}"] = ("qwen4", rows, fmt, route)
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
    "inkling_record", "minimax_pack", "minimax_attention",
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
    assert not args.p3d_k3_kv
    enabled = exporter.parse_args(["--geometry", family, "--output-dir", "/unused", "--p3d-k3-kv"])
    assert enabled.p3d_k3_kv
    with pytest.raises(SystemExit, match="needs the K3 kernels"):
        exporter.build_worklist(enabled, SimpleNamespace(major=12, minor=0))


@pytest.mark.parametrize("geometry", ("qwen4", "inkling2", "inkling2_mini", "minimax",
                                      "qwen4,inkling2,inkling2_mini,minimax"))
def test_build_worklist_default_off_and_append_only(modules, monkeypatch, geometry):
    m, exporter, _, formats = modules
    # Only shared projection shape enumerations unrelated to target KV are
    # stubbed; every actual family builder runs, using the mock compiler imports.
    for name in ("draft_bf16_shapes", "native_attention_bf16_f32_shapes",
                 "native_attention_programs", "native_attention_prefill_programs"):
        monkeypatch.setattr(exporter, name, lambda: [])
    raw = ["--geometry", geometry, "--output-dir", "/unused"]
    props = SimpleNamespace(major=12, minor=0)
    monkeypatch.setattr(formats, "GQA_INT_FORMATS", ())
    old_manifest, old = exporter.build_worklist(exporter.parse_args(raw), props)
    monkeypatch.setattr(formats, "GQA_INT_FORMATS", m.INTEGER_FORMATS)
    new_manifest, new = exporter.build_worklist(exporter.parse_args(raw + ["--p3d-k3-kv"]), props)
    assert old_manifest == new_manifest
    assert [row[:4] for row in old] == [row[:4] for row in new[:len(old)]]
    assert [row[:4] for row in new[len(old):]] == [
        row[:4] for row in m.programs(geometry.split(","), 64, 4096)]
    assert len({exporter.program_stem(*row[:3]) for row in new}) == len(new)


def test_dense_qwen_gap_and_family_scoped_probe(modules, monkeypatch):
    m, _, c, _ = modules
    for g in (c.QWEN35_9B, c.QWEN38_27B):
        with pytest.raises(ValueError):
            g.kv_record_bytes("i8")
    assert m.programs(("qwen35", "qwen38"), 64, 4096) == []
    monkeypatch.setattr(c.QWEN38_FLASH_NEXT, "kv_record_bytes", lambda fmt: 0)
    m.require_p3d_k3(("minimax",))
    m.require_p3d_k3(("qwen35", "qwen38"))
