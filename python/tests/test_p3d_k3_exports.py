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
        if fmt not in ("i8", "i8:i4", "i4"):
            raise ValueError(fmt)
        return self.kv_heads * self.head_dim


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools" / "aot"))

    def stub(name, **attrs):
        module = ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def qwen_post(g, *, max_rows, kv_format):
        return (g.name, max_rows, kv_format)

    def qwen_sparse(g, *, max_rows, kv_format, route):
        return (g.name, max_rows, kv_format, route)

    def dense_gqa(g, *, max_rows, max_splits, kv_format):
        return (g.name, max_rows, max_splits, kv_format)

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
    c.qwen_dense = stub(prefix + ".qwen_dense", compile_qwen_dense_post_aot=qwen_post,
                        compile_qwen_dense_full_gqa_aot=dense_gqa)
    stub(prefix + ".inkling2_attention", compile_inkling2_attention_aot=inkling_attn,
         record_bytes=lambda g, fmt: g.kv_record_bytes(fmt))
    stub(prefix + ".inkling2_glue", compile_inkling2_kv_pack_aot=inkling_pack)
    stub(prefix + ".minimax", compile_minimax_kv_pack_aot=minimax_pack)
    stub(prefix + ".minimax_attention", compile_minimax_attention_aot=minimax_attention)
    stub("b12x.attention")
    stub("b12x.attention._shared")
    formats = stub("b12x.attention._shared.gqa_int_cache",
                   GQA_INT_FORMATS=("i8", "i8:i4", "i4"), SWA_INT_FORMATS=("i8",))
    stub("torch", bfloat16="bf16", float32="f32")
    stub("_pinned_sparkinfer", REVISION="test-pin")
    def load(name):
        source = Path(__file__).resolve().parents[1] / "tools" / "aot" / (name + ".py")
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    module = load("export_b12x_p3d_k3")
    exporter = load("export_b12x_dsv4_aot")
    return module, exporter, c, formats


def test_p3d_exact_candidate_matrix(modules):
    m, exporter, _, _ = modules
    m.require_p3d_k3()
    work = m.programs(m.FAMILIES, 64, 4096)
    stems = {exporter.program_stem(*row[:3]): row for row in work}
    assert len(stems) == len(work)
    expected = {}
    for fmt in ("i8", "i8:i4", "i4"):
        tag = fmt.replace(":", "_")
        for family in ("qwen4", "qwen35", "qwen38"):
            expected[f"{family}_attn_post_kv_{tag}"] = (family, 4096, fmt)
            if family == "qwen4":
                for rows, route in ((64, "decode"), (4096, "prefill"), (128, "decode")):
                    expected[f"{family}_sparse_gqa_kv_{tag}_m{rows}"] = (family, rows, fmt, route)
            else:
                for rows in (64, 4096):
                    expected[f"{family}_full_gqa_kv_{tag}_m{rows}"] = (family, rows, 1, fmt)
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


def test_old_and_incomplete_pin_rejected_before_catalog(modules, monkeypatch):
    m, exporter, c, formats = modules
    args = exporter.parse_args(["--geometry", "qwen4", "--output-dir", "/unused"])
    assert not args.p3d_k3_kv
    enabled = exporter.parse_args(["--geometry", "qwen4", "--output-dir", "/unused", "--p3d-k3-kv"])
    assert enabled.p3d_k3_kv
    monkeypatch.setattr(formats, "GQA_INT_FORMATS", ("i8",))
    with pytest.raises(SystemExit, match="needs the K3 kernels"):
        exporter.build_worklist(enabled, SimpleNamespace(major=12, minor=0))
    monkeypatch.setattr(formats, "GQA_INT_FORMATS", m.INTEGER_FORMATS)
    monkeypatch.setattr(c.QWEN38_FLASH_NEXT, "kv_record_bytes", lambda fmt: 0)
    with pytest.raises(SystemExit, match="needs the K3 kernels"):
        exporter.build_worklist(enabled, SimpleNamespace(major=12, minor=0))


def test_build_worklist_default_off_and_append_only(modules, monkeypatch):
    m, exporter, _, formats = modules
    # Stub unrelated shared packages; retain the real CLI, family worklist
    # dispatch and candidate append, without importing GPU kernels.
    for name in ("draft_bf16_shapes", "native_attention_bf16_f32_shapes",
                 "native_attention_programs", "native_attention_prefill_programs"):
        monkeypatch.setattr(exporter, name, lambda: [])
    for builder in ("qwen4_programs", "qwen_dense_programs"):
        monkeypatch.setattr(exporter, builder, lambda *args, **kw: [
            ("legacy", "legacy", {"max_rows": 64}, lambda: None)])
    raw = ["--geometry", "qwen4,qwen35,qwen38", "--output-dir", "/unused"]
    props = SimpleNamespace(major=12, minor=0)
    # A pre-K3 pin must remain usable when the flag is absent.
    monkeypatch.setattr(formats, "GQA_INT_FORMATS", ())
    old_manifest, old = exporter.build_worklist(exporter.parse_args(raw), props)
    monkeypatch.setattr(formats, "GQA_INT_FORMATS", m.INTEGER_FORMATS)
    new_manifest, new = exporter.build_worklist(exporter.parse_args(raw + ["--p3d-k3-kv"]), props)
    assert old_manifest == new_manifest
    assert [row[:4] for row in old] == [row[:4] for row in new[:len(old)]]
    assert [row[:4] for row in new[len(old):]] == [
        row[:4] for row in m.programs(("qwen4", "qwen35", "qwen38"), 64, 4096)]
    assert len({exporter.program_stem(*row[:3]) for row in new}) == len(new)
