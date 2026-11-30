"""CPU-only worklist tests: strict compiler signatures, no GPU compilation."""
import dataclasses
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

AOT = Path(__file__).resolve().parents[1] / "tools" / "aot"
FAMILIES = ("mimo", "mimo2", "mimop2", "muse", "muse2", "step5", "step52")


def load_exporter(monkeypatch, filename):
    monkeypatch.syspath_prepend(str(AOT))
    pin = ModuleType("_pinned_sparkinfer")
    pin.REVISION = "test-pin"
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pin)
    spec = importlib.util.spec_from_file_location(filename, AOT / (filename + ".py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, filename, module)
    spec.loader.exec_module(module)
    return module


@dataclasses.dataclass
class Geometry:
    name: str = "test"
    heads: int = 128
    full_kv_heads: int = 8
    swa_kv_heads: int = 8
    dense_inter: int = 4096
    moe_inter: int = 2048
    kda_heads: int = 64
    o_groups: int = 8


def fake_compilers(monkeypatch):
    def unused(*args, **kwargs):
        pytest.fail("legacy compiler must not execute during worklist construction")

    def module(name, names=(), **attrs):
        stub = ModuleType(name)
        for symbol in names:
            setattr(stub, symbol, unused)
        for symbol, value in attrs.items():
            setattr(stub, symbol, value)
        monkeypatch.setitem(sys.modules, name, stub)
        return stub

    def mimo_post(g, *, kind, max_rows, kv):
        return (g.heads, kind, max_rows, kv)

    def mimo_attention(g, *, kind, route, max_rows, kv):
        return (g.heads, kind, route, max_rows, kv)

    def muse_post(*, heads, kind, kv_cache="bf16"):
        return (heads, kind, kv_cache)

    def muse_attention(*, heads, kind, route, max_rows, ring_rows, kv_cache="bf16"):
        return (heads, kind, route, max_rows, ring_rows, kv_cache)

    def muse_commit(*, heads, max_rows, ring_rows, kv_cache="bf16"):
        return (heads, max_rows, ring_rows, kv_cache)

    def selected(*, query_heads, kv_heads, page_rows=64, selection_width=4104,
                 selection_groups=None, head_dim=192, kv_format="bf16"):
        return (query_heads, kv_heads, page_rows, selection_width, selection_groups, head_dim, kv_format)

    def pack(*, kv_heads, head_dim=192, kv_format="i8"):
        return (kv_heads, head_dim, kv_format)

    for name in ("b12x", "b12x.integration", "b12x.attention", "b12x.attention._shared"):
        module(name)
    module("torch", bfloat16="bf16", float32="f32")
    prefix = "b12x.integration.cuteafd"
    cuteafd = module(prefix)
    for name in ("FLASH", "PRO", "GLM53", "GLM53_FLASH", "MIMO_V2_FLASH",
                 "MIMO_V26_FLASH", "MIMO_V26_PRO", "QWEN35_9B", "QWEN38_27B", "QWEN38_FLASH_NEXT"):
        setattr(cuteafd, name, Geometry(name))
    modules = {
        "mimo_attention": module(prefix + ".mimo_attention",
                                 compile_mimo_qkv_post_aot=mimo_post,
                                 compile_mimo_attention_aot=mimo_attention),
        "mimo_ffn": module(prefix + ".mimo_ffn"),
        "muse": module(prefix + ".muse", ("compile_norm_aot", "compile_residual_gate_aot",
                          "compile_route_select_aot", "compile_softcap_aot", "compile_attention_output_aot",
                          "compile_router_aot"), NORMS=("hidden_norm",), compile_qk_norm_rope_aot=muse_post),
        "_muse_attention": module(prefix + "._muse_attention", compile_attention_aot=muse_attention,
                                   compile_swa_commit_aot=muse_commit),
        "rope": module(prefix + ".rope", ("compile_rope_tables_aot",)),
        "muse_tp": module(prefix + ".muse_tp", ("compile_tp_combine_aot",)),
        "region_attention": module(prefix + ".region_attention", ("compile_region_compress_aot",
                                      "compile_region_scores_aot"), compile_selected_gqa_aot=selected),
        "pointwise": module(prefix + ".pointwise", ("compile_post_silu_split_aot",
                             "compile_bf16_projection_aot"), compile_pack_int_kv_plane_aot=pack),
        "cache_transactions": module(prefix + ".cache_transactions"),
        "region_selection": module(prefix + ".region_selection", ("compile_sliding_positions_aot",)),
        "dsv4_ffn": module(prefix + ".dsv4_ffn", ("compile_dsv4_expert_input_quant_aot",)),
    }
    for name, stub in modules.items():
        setattr(cuteafd, name, stub)
    return module("b12x.attention._shared.gqa_int_cache",
                  GQA_INT_FORMATS=("i8", "i8:i4", "i4"), SWA_INT_FORMATS=("i8",))


@pytest.fixture
def exporter(monkeypatch):
    formats = fake_compilers(monkeypatch)
    m = load_exporter(monkeypatch, "export_b12x_dsv4_aot")
    load_exporter(monkeypatch, "export_b12x_muse_aot")
    load_exporter(monkeypatch, "export_b12x_step5_aot")
    # Independent shared projection packages are outside this test's scope.
    for name in ("draft_bf16_shapes", "native_attention_bf16_f32_shapes",
                 "native_attention_programs", "native_attention_prefill_programs"):
        monkeypatch.setattr(m, name, lambda: [])
    return m, formats


def worklist(m, geometry, enabled):
    args = m.parse_args(["--geometry", geometry, "--output-dir", "/unused",
                         "--decode-rows", "1", "--prefill-rows", "64",
                         *(["--p3c-k3-kv"] if enabled else [])])
    assert args.p3c_k3_kv == enabled
    return m.build_worklist(args, SimpleNamespace(major=12, minor=0))


def expected(family):
    out = {}
    if family.startswith("mimo"):
        heads = 128 if family == "mimo" else 64
        for kind, formats in (("full", ("fp8", "i8", "i8:i4", "i4")), ("swa", ("i8",))):
            for kv in formats:
                tag = "_kvfp8" if kv == "fp8" else "_kv_" + kv.replace(":", "_")
                out[f"{kind}_qkv_post{tag}"] = (heads, kind, 64, kv)
                for route, rows in (("decode", 1), ("prefill", 64)):
                    out[f"{kind}_attention{tag}_{route}_m{rows}"] = (heads, kind, route, rows, kv)
    elif family.startswith("muse"):
        heads = 64 if family == "muse2" else 128
        for kind, formats in (("full", ("i8", "i8:i4", "i4")), ("swa", ("i8",))):
            for kv in formats:
                tag = "_kv_" + kv.replace(":", "_")
                producer = "qk_norm_nope_full" if kind == "full" else "qk_norm_rope_swa"
                out[producer + tag] = (heads, kind, kv)
                for route in ("decode", "prefill"):
                    out[f"attention_{kind}_{route}{tag}"] = (heads, kind, route, 64, 2112, kv)
        out["swa_commit_kv_i8"] = (heads, 64, 2112, "i8")
    else:
        heads = 32 if family == "step52" else 64
        for kv in ("i8", "i4"):
            out[f"pack_int_kv_plane_{kv}"] = (heads // 16, 192, kv)
        for kind, formats in (("csa", ("i8", "i8:i4", "i4")), ("swa", ("i8",))):
            for kv in formats:
                out[f"{kind}_attention_kv_{kv.replace(':', '_')}"] = (
                    heads, heads // 16, 64, 512 if kind == "swa" else 4104,
                    1 if kind == "swa" else None, 192, kv)
    return out


@pytest.mark.parametrize("geometry", (*FAMILIES, ",".join(FAMILIES)))
def test_cli_worklist_adds_exact_candidates(exporter, geometry):
    m, _ = exporter
    legacy_manifest, legacy = worklist(m, geometry, False)
    enabled_manifest, enabled = worklist(m, geometry, True)
    stem = lambda entry: m.program_stem(*entry[:3])
    old = {stem(entry): entry for entry in legacy}
    new = {stem(entry): entry for entry in enabled}
    assert legacy_manifest == enabled_manifest
    assert len(old) == len(legacy) and len(new) == len(enabled)
    assert [entry[:4] for entry in enabled if stem(entry) in old] == [entry[:4] for entry in legacy]
    actual = {}
    for key in new.keys() - old.keys():
        family, name, _, _, build = new[key]
        actual[key] = build()
        if family.startswith("step5") and name.startswith("csa_"):
            assert "selection_groups" not in build.keywords
            assert "selection_width" not in build.keywords
    assert actual == {f"{family}_{name}": args for family in geometry.split(",")
                      for name, args in expected(family).items()}


@pytest.mark.parametrize("missing", ("module", "pack", "formats", "swa"))
def test_old_pin_rejected_before_worklist(exporter, monkeypatch, missing):
    m, formats = exporter
    if missing == "module":
        monkeypatch.setitem(sys.modules, formats.__name__, None)
    elif missing == "pack":
        monkeypatch.delattr(sys.modules["b12x.integration.cuteafd.pointwise"], "compile_pack_int_kv_plane_aot")
    elif missing == "formats":
        monkeypatch.setattr(formats, "GQA_INT_FORMATS", ("i8",))
    else:
        monkeypatch.setattr(formats, "SWA_INT_FORMATS", ())
    # The shipping worklist remains usable with the older pin.
    worklist(m, ",".join(FAMILIES), False)
    with pytest.raises(SystemExit, match="--p3c-k3-kv needs the K3 kernels"):
        worklist(m, ",".join(FAMILIES), True)
