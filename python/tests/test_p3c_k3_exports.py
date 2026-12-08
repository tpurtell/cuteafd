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

    def muse_attention(*, heads, kind, route, max_rows, ring_rows, kv_cache="bf16", max_splits=1, split_chunk=0):
        return (heads, kind, route, max_rows, ring_rows, kv_cache, max_splits, split_chunk)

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
        "mimo_attention": module(prefix + ".mimo_attention", ("compile_mimo_head_fp8_aot", "compile_mimo_o_aot",
                                 "compile_mimo_qkv_projection_aot"),
                                 compile_mimo_qkv_post_aot=mimo_post,
                                 compile_mimo_attention_aot=mimo_attention),
        "mimo_ffn": module(prefix + ".mimo_ffn", ("compile_mimo_norm_aot", "compile_mimo_router_scores_aot",
                           "compile_mimo_expert_input_quant_aot", "compile_mimo_ffn_aot")),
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
                    splits = (32, 1024) if route == "decode" and kv == "i8" else (1, 0)
                    out[f"attention_{kind}_{route}{tag}"] = (heads, kind, route, 64, 2112, kv, *splits)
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


@pytest.mark.parametrize("family", ("muse", "muse2"))
def test_muse_decode_splits_restricted_to_bf16_and_i8(exporter, family):
    m, _ = exporter
    heads = 64 if family == "muse2" else 128
    _, entries = worklist(m, family, True)
    by_name = {name: (meta, build) for _, name, _, meta, build in entries}
    for kind in ("full", "swa"):
        # BF16 and i8 decode enable per-row split-K (32 splits, chunk 1024).
        for suffix, kv in (("", "bf16"), ("_kv_i8", "i8")):
            name = f"attention_{kind}_decode{suffix}"
            meta, build = by_name[name]
            assert meta["max_splits"] == 32 and meta["split_chunk"] == 1024
            assert build() == (heads, kind, "decode", 64, 2112, kv, 32, 1024)
        # FP8 decode and all prefill paths stay single-split.
        fp8_meta, fp8_build = by_name[f"attention_{kind}_decode_kv_fp8"]
        assert "max_splits" not in fp8_meta and "split_chunk" not in fp8_meta
        assert fp8_build() == (heads, kind, "decode", 64, 2112, "fp8", 1, 0)
        for suffix, kv in (("", "bf16"), ("_kv_fp8", "fp8"), ("_kv_i8", "i8")):
            pre_meta, pre_build = by_name[f"attention_{kind}_prefill{suffix}"]
            assert "max_splits" not in pre_meta and "split_chunk" not in pre_meta
            assert pre_build() == (heads, kind, "prefill", 64, 2112, kv, 1, 0)
    # Unqualified integer full-attention formats (i8:i4, i4) stay single-split.
    for suffix, kv in (("_kv_i8_i4", "i8:i4"), ("_kv_i4", "i4")):
        meta, build = by_name[f"attention_full_decode{suffix}"]
        assert "max_splits" not in meta and "split_chunk" not in meta
        assert build() == (heads, "full", "decode", 64, 2112, kv, 1, 0)


@pytest.mark.parametrize("family", ("mimo", "mimo2", "mimop", "mimop2", "mimof", "mimof2"))
def test_mimo_bms_pages_export_only_on_a_pin_with_their_kernels(exporter, monkeypatch, family):
    """A pin with the MiMo BMS kernels adds, per BMS value, the full-layer writer and both readers
    under the value's tag and both seals of the geometry family, exactly the names the daemon
    binds (`mimo_v2/bms.rs` `program_names`); a pin without them, and the legacy worklist, add
    none, and no BMS entry gets a live twin."""
    m, _ = exporter
    heads = 128 if family in ("mimo", "mimop", "mimof") else 64
    _, without = worklist(m, family, True)
    assert not any("i4m" in name for _, name, *_ in without)

    prefixes = []

    def seals(g, *, prefix):
        prefixes.append(prefix)
        return {f"{prefix}_{stem}_kv_{kv.replace(':', '_')}": (lambda stem=stem, kv=kv: (g.heads, stem, kv))
                for kv in ("i4m", "i8:i4m") for stem in ("bms_seal", "bms_seal_from")}

    monkeypatch.setattr(sys.modules["b12x.integration.cuteafd.mimo_attention"], "mimo_bms_seal_programs", seals,
                        raising=False)
    _, entries = worklist(m, family, True)
    # The seals compile under the program family that names them, never a geometry guess.
    assert prefixes == [family]
    added = {name: (fam, op, meta, build) for fam, name, op, meta, build in entries if "i4m" in name}
    expected = {}
    for kv in ("i4m", "i8:i4m"):
        tag = "_kv_" + kv.replace(":", "_")
        expected[f"full_qkv_post{tag}"] = (heads, "full", 64, kv)
        for route, rows in (("decode", 1), ("prefill", 64)):
            expected[f"full_attention{tag}_{route}_m{rows}"] = (heads, "full", route, rows, kv)
        for stem in ("bms_seal", "bms_seal_from"):
            expected[stem + tag] = (heads, stem, kv)
    assert {name: build() for name, (*_, build) in added.items()} == expected
    assert all(meta["kv"] in ("i4m", "i8:i4m") and meta["kind"] == "full" for _, _, meta, _ in added.values())
    # Installed names: the daemon's `{family}_full_qkv_post{tag}`, `..._decode_m64` /
    # `..._prefill_m4096` at the shipping rows, and `{family}_bms_seal[_from]{tag}`.
    assert {m.program_stem(fam, name, op) for name, (fam, op, _, _) in added.items()} == {
        f"{family}_{name}" for name in expected}
    # The legacy shipping worklist never carries them.
    _, legacy = worklist(m, family, False)
    assert not any("i4m" in name for _, name, *_ in legacy)
    # BMS launches stay exact-row: the live namespace twins none of them.
    from live_programs import mimo as live
    work = list(entries)
    live.append_live_work(work, SimpleNamespace(geometries=(family,), decode_rows=1))
    twins = {name for _, name, *_ in work[len(entries):]}
    assert not any("i4m" in name for name in twins)
    if family in ("mimop", "mimop2"):
        assert "full_qkv_post_kv_i4_live" in twins


@pytest.mark.parametrize("family", ("step5", "step52"))
def test_step5_bms_pages_export_only_on_a_pin_with_their_kernels(exporter, monkeypatch, family):
    """#417: a pin with the Step-5 BMS kernels adds, per BMS value, the CSA selected reader and
    both seals, exactly the names the daemon binds (`step5/bms.rs` `programs`), on the 64-head
    whole-owner family only (CSA never head-splits); a pin without them, the legacy worklist and
    `step52` add none. Their plane writers are the K1 ones already exported."""
    m, _ = exporter
    _, without = worklist(m, family, True)
    assert not any("i4m" in name for _, name, *_ in without)

    calls = []

    def seals(*, kv_heads, head_dim):
        calls.append((kv_heads, head_dim))
        return {f"step5_{stem}_kv_{kv.replace(':', '_')}": (lambda stem=stem, kv=kv: (stem, kv))
                for kv in ("i4m", "i8:i4m") for stem in ("bms_seal", "bms_seal_from")}

    monkeypatch.setattr(sys.modules["b12x.integration.cuteafd.region_attention"], "step5_bms_seal_programs", seals,
                        raising=False)
    _, entries = worklist(m, family, True)
    added = {name: (fam, op, meta, build) for fam, name, op, meta, build in entries if "i4m" in name}
    if family == "step52":
        assert added == {} and calls == []
        return
    assert calls == [(4, 192)]
    expected = {}
    for kv in ("i4m", "i8:i4m"):
        tag = "_kv_" + kv.replace(":", "_")
        expected[f"csa_attention{tag}"] = (64, 4, 64, 4104, None, 192, kv)
        for stem in ("bms_seal", "bms_seal_from"):
            expected[stem + tag] = (stem, kv)
    assert {name: build() for name, (*_, build) in added.items()} == expected
    assert all(meta["kv_format"] in ("i4m", "i8:i4m") for _, _, meta, _ in added.values())
    assert {m.program_stem(fam, name, op) for name, (fam, op, _, _) in added.items()} == {
        "step5_csa_attention_kv_i4m", "step5_csa_attention_kv_i8_i4m",
        "step5_bms_seal_kv_i4m", "step5_bms_seal_from_kv_i4m",
        "step5_bms_seal_kv_i8_i4m", "step5_bms_seal_from_kv_i8_i4m"}
    # The plane writers the BMS values use are the K1 ones.
    assert {"pack_int_kv_plane_i8", "pack_int_kv_plane_i4"} <= {name for _, name, *_ in entries}
    # The legacy shipping worklist never carries them.
    _, legacy = worklist(m, family, False)
    assert not any("i4m" in name for _, name, *_ in legacy)
    # The live namespace twins the readers (the exact compile plus live_rows), never the seals.
    step5 = sys.modules["export_b12x_step5_aot"]
    twins = {name: build for name, _, _, build in step5.k3_kv_programs(64, 64, live=True) if "i4m" in name}
    assert set(twins) == {"csa_attention_kv_i4m_live", "csa_attention_kv_i8_i4m_live"}
    assert all(build.keywords["live_rows"] is True for build in twins.values())


@pytest.mark.parametrize("family", ("muse", "muse2"))
def test_muse_bms_pages_export_only_on_a_pin_with_their_kernels(exporter, monkeypatch, family):
    """A pin with the Muse BMS kernels adds, per BMS value, the full-layer writer and readers
    under the value's suffix and both seals, exactly the names the daemon binds
    (`muse_spark/programs.rs` `bms_programs`), single-split; a pin without them adds none."""
    m, _ = exporter
    heads = 64 if family == "muse2" else 128
    _, without = worklist(m, family, True)
    assert not any("i4m" in name for _, name, *_ in without)

    def seals(*, heads):
        prefix = "muse" if heads == 128 else "muse2"
        return {f"{prefix}_{stem}_kv_{kv.replace(':', '_')}": (lambda stem=stem, kv=kv: (heads, stem, kv))
                for kv in ("i4m", "i8:i4m") for stem in ("bms_seal", "bms_seal_from")}

    monkeypatch.setattr(sys.modules["b12x.integration.cuteafd.muse"], "muse_bms_seal_programs", seals, raising=False)
    _, entries = worklist(m, family, True)
    added = {name: (meta, build) for _, name, _, meta, build in entries if "i4m" in name}
    expected = {}
    for kv in ("i4m", "i8:i4m"):
        tag = "_kv_" + kv.replace(":", "_")
        expected["qk_norm_nope_full" + tag] = (heads, "full", kv)
        for route in ("prefill", "decode"):
            expected[f"attention_full_{route}{tag}"] = (heads, "full", route, 64, 2112, kv, 1, 0)
        for stem in ("bms_seal", "bms_seal_from"):
            expected[stem + tag] = (heads, stem, kv)
    assert {name: build() for name, (_, build) in added.items()} == expected
    assert all(meta["kv_cache"] in ("i4m", "i8:i4m") and "max_splits" not in meta for meta, _ in added.values())
    # The worklist names them under the family prefix the daemon binds.
    assert {m.program_stem(family, name, name) for name in added} == {f"{family}_{name}" for name in expected}
    # The legacy shipping worklist never carries them.
    _, legacy = worklist(m, family, False)
    assert not any("i4m" in name for _, name, *_ in legacy)
