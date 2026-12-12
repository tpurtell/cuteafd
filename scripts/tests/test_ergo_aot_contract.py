"""Ergo uses unweighted TP replies, two projection planes and exact rank widths."""
from pathlib import Path
from types import ModuleType
import hashlib
import json
import os
import subprocess
import sys

import pytest


AOT = Path(__file__).resolve().parents[2] / "python/tools/aot"
FORMATS = {"bf16", "fp8", "nvfp4", "i8"}
# Ergo's NVFP4 reply is the row-scaled record; the MXFP4 epilogue cannot write it. Only the
# Spark (SM121) MXFP4 worker replies in i8; RTX onboarding binds BF16.
RECORDS = {"bf16": "bf16", "fp8": "fp8", "nvfp4": "nvfp4r", "i8": "i8"}
MXFP4_FORMATS = {120: {"bf16", "fp8"}, 121: {"bf16", "fp8", "i8"}}


def test_worklist(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    from export_b12x_ergo_aot import programs

    for module, symbol in (("ergo_tp", "compile_ergo_tp_combine_aot"),
                           ("ergo_mxfp4", "compile_ergo_mxfp4_partials_aot"),
                           ("ergo_mxfp4_a8", "compile_ergo_mxfp4_a8_partials_aot")):
        mod = ModuleType(f"b12x.integration.cuteafd.{module}")
        setattr(mod, symbol, lambda _symbol=symbol, **kw: {"symbol": _symbol, **kw})
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    symbols = {"a4": "compile_ergo_mxfp4_partials_aot", "a8": "compile_ergo_mxfp4_a8_partials_aot"}
    for sm, role, widths in ((120, "bf16", {2048, 4096}), (121, "fp8", {672, 704, 1024})):
        entries = programs("ergo_mxfp4", sm, 4096)
        # ERGO_EXPERT_ACTIVATIONS: the W4A4 set and the ``a8_`` W4A8 set on every route.
        assert {name for name, _, _, _ in entries} == {
            f"{prefix}{role}_w{w}_partials_{fmt}" for prefix in ("", "a8_") for w in widths for fmt in MXFP4_FORMATS[sm]}
        for name, op, params, compile_ in entries:
            assert op == "ergo_mxfp4_partials"
            assert params["activations"] == ("a8" if name.startswith("a8_") else "a4")
            assert compile_() == {"symbol": symbols[params["activations"]], "input_format": role,
                                  "slice_width": params["slice"], "format": params["partial_format"],
                                  "max_rows": 4096}
    assert {name: compile_()["format"] for name, _, _, compile_ in programs("ergo_tp", 120, 4096)} == {
        f"combine_{fmt}": RECORDS[fmt] for fmt in FORMATS}
    with pytest.raises(ValueError):
        programs("ergo_tp", 121, 4096)


def test_attention_and_exl3_worklists(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    from export_b12x_ergo_aot import programs

    import export_b12x_ergo_aot as ergo
    # Worklist dispatch only; the real producers are checked against actual
    # CPU AOT declarations by test_wire_and_rope_exported_abi below.
    monkeypatch.setattr(ergo, "_wire_quantizer", lambda: ("wire", {"hidden": 8192}))
    widths = (512, 640, 768, 1024, 2048, 4096)
    for module, symbols in {
        "integration.cuteafd.ergo_attention": ("compile_ergo_qkv_post_aot", "compile_ergo_attention_aot",
                                               "compile_ergo_swa_commit_aot"),
        "integration.cuteafd.ergo_residual": ("compile_ergo_norm_aot", "compile_ergo_residual_gate_aot"),
        "integration.cuteafd.rope": ("compile_rope_tables_aot",),
        "integration.cuteafd.ergo_exl3_rank": ("compile_ergo_exl3_rank_aot", "compile_ergo_exl3_route_rows_aot",
                                               "compile_ergo_exl3_partial_aot",
                                               "compile_ergo_exl3_rot_partial_aot"),
        "integration.cuteafd.ergo_exl3_grouped": ("compile_ergo_exl3_grouped_aot",),
    }.items():
        mod = ModuleType("b12x." + module)
        mod.WIDTHS = widths
        mod.LOCAL_WIDTHS = (2048,4096)
        for symbol in symbols:
            setattr(mod, symbol, lambda _symbol=symbol, **kw: (_symbol, kw))
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    for sm in (120, 121):
        for cap in (2048, 4096):
            attn = {label: fn() for label, _, _, fn in programs("ergo_attention", sm, cap)}
            assert len(attn) == (35 if sm == 120 else 33)
            if sm == 120:
                assert attn["expert_input_quant"] == ("wire", {"hidden": 8192})
                assert attn["rope_s128_plain"] == ("compile_rope_tables_aot", {"rotary_span": 128, "llama3": False})
            for heads in (32, 64):
                for kv in ("bf16", "fp8", "i8"):
                    for kind in ("swa", "full"):
                        for prefix, factory in (("qkv_post", "qkv_post"), ("gqa", "attention")):
                            assert attn[f"{prefix}_h{heads}_{kind}_{kv}"] == (
                                f"compile_ergo_{factory}_aot", dict(kind=kind, heads=heads, kv_cache=kv))
                    assert attn[f"swa_commit_h{heads}_{kv}"] == (
                        "compile_ergo_swa_commit_aot", dict(heads=heads, kv_cache=kv))
            for mode in ("pre", "post"):
                assert attn[f"norm_{mode}"] == ("compile_ergo_norm_aot", dict(op=mode))
            assert attn["residual_gate"] == ("compile_ergo_residual_gate_aot", {})
            exl3 = {label: fn() for label, _, _, fn in programs("ergo_exl3", sm, cap)}
            assert len(exl3) == (18 if sm == 120 else 16)
            if sm == 120:
                for width in (2048,4096):
                    assert exl3[f"grouped_{width}"] == ("compile_ergo_exl3_grouped_aot",dict(width=width,max_rows=cap))
            for width in widths:
                assert exl3[f"rank_{width}"] == ("compile_ergo_exl3_rank_aot", dict(width=width, max_rows=cap))
            for role, ingress in (("gather", True), ("scatter", False)):
                assert exl3[role] == ("compile_ergo_exl3_route_rows_aot", dict(ingress=ingress, max_rows=cap))
            for fmt in FORMATS:
                assert exl3[f"partial_{fmt}"] == ("compile_ergo_exl3_partial_aot", dict(format=RECORDS[fmt]))
                assert exl3[f"rot_partial_{fmt}"] == (
                    "compile_ergo_exl3_rot_partial_aot",
                    dict(format=RECORDS[fmt], fc2_dtype="bf16"),
                )


def _attention_abi(p):
    op, g = p["op"], p["geometry"]
    if p["name"] == "ergo_attention_expert_input_quant":
        assert g["hidden"] == 8192 and g["row_bytes"] == 8448 and g["amax_floor"] == 1e-4
        assert not p["scratch_bytes_at_capacity"]
        return [("source_ptr", "bfloat16"), ("values_ptr", "uint32"), ("scale_rows_ptr", "uint8"),
                ("scale_mma_ptr", "uint8")], [("m","int32"), ("grid_x","int32")]
    if p["name"] == "ergo_attention_rope_s128_plain":
        assert g == {"rotary_span": 128, "llama3": False}
        return [("cos","bfloat16"),("sin","bfloat16")], [("positions","int32")] + [
            (name,"float32") for name in ("theta","factor","original_max","low_factor","high_factor")]
    scalars = ["rows"]
    if op == "ergo_norm":
        pre = p["params"]["norm"] == "pre"
        ptrs = [("x", "float32" if pre else "bfloat16"), ("weight", "float32"),
                ("out", "bfloat16" if pre else "float32")]
        assert g["epsilon"] == 1e-12
    elif op == "ergo_residual_gate":
        ptrs = [(k, "float32") for k in ("branch", "residual", "b", "r", "out")]
        assert g["width"] == 8192
    else:
        kv = g["kv_cache"]
        packed = "bfloat16" if kv == "bf16" else "uint8"
        assert g["record_bytes"] == {"bf16": 4096, "fp8": 2112, "i8": 2144}[kv] * g["heads"] // 64
        assert g["kv_heads"] * 8 == g["heads"] and g["head_dim"] == 128
        if op == "ergo_qkv_post":
            ptrs = [("qkv","bfloat16"), ("q_weight","float32"), ("k_weight","float32"), ("positions","int64"),
                    ("cos","float32"), ("sin","float32"), ("slots","int64"), ("query","bfloat16"), ("cache",packed)]
        elif op == "ergo_swa_commit":
            ptrs = [("kv_step",packed), ("ring",packed), ("ring_slots","int64"), ("seq_first","int32")]
            assert g["ring_rows"] == 576
        else:
            assert op == "ergo_gqa" and g["rows_per_cta"] == 1
            if g["kind"] == "swa":
                middle = [("kv_step",packed), ("ring",packed), ("positions","int64"),
                          ("ring_slots","int64"), ("seq_first","int32")]
                assert g["window"] == 512
            else:
                middle = [("kv",packed), ("positions","int64"), ("page_table","int32")]
                scalars.append("table_stride")
                assert g["window"] == 0 and g["page_rows"] == 64
            ptrs = [("q","bfloat16"), *middle, ("out","bfloat16")]
    return ptrs, [(s, "int32") for s in scalars]


def test_wire_and_rope_exported_abi():
    path=os.environ.get("ERGO_WIRE_ROPE_MANIFEST")
    if not path:
        pytest.skip("set ERGO_WIRE_ROPE_MANIFEST to the native SM120 CPU AOT artifact")
    manifest=json.loads(Path(path).read_text())
    assert manifest["capability"] == [12,0]
    assert {p["name"] for p in manifest["programs"]} == {
        "ergo_attention_expert_input_quant","ergo_attention_rope_s128_plain"}
    for p in manifest["programs"]:
        ptrs=[(v["name"],v["dtype"]) for v in p["pointers"]]
        scalars=[(v["name"],v["type"]) for v in p["scalars"]]
        assert (ptrs,scalars)==_attention_abi(p)


def _exl3_abi(p):
    op, g = p["op"], p["geometry"]
    if op == "ergo_exl3_rank":
        ptrs = list(zip(("x up_trellis up_suh up_svh down_trellis down_suh down_svh up_rotated down_rotated "
                         "rotation_table up_scales down_scales partial up_accum activation down_accum output").split(),
                        ("bfloat16 uint8 float16 float16 uint8 float16 float16 float16 float16 int64 "
                         "float16 float16 float32 float32 bfloat16 float32 float32").split(), strict=True))
        assert g["codebook"] == "mul1" and g["bits"] == 4 and g["multiplier"] == 0x83DCD12D
        assert g["projections"] == ["up", "down"] and g["activation"] == "relu2"
        assert g["payload_bytes"] == 8192 * g["width"] // 2
        assert set(p["scratch_bytes_at_capacity"]) == {name for name, _ in ptrs[7:-1]}
        scalars = ["rows", "cta_limit"]
    elif op == "ergo_exl3_grouped":
        ptrs = list(zip(("x ids addresses meta pair_indices pair_pos rotated partial accum activation out").split(),
                        ("bfloat16 int32 int64 int32 int32 int32 float16 float32 float32 bfloat16 bfloat16").split(),
                        strict=True))
        assert g["codebook"] == "mul1" and g["bits"] == 4 and g["multiplier"] == 0x83DCD12D
        assert g["arithmetic_route"] == "native_legacy_m16_device_grouped"
        assert g["width"] in (2048,4096) and g["projections"] == ["up","down"]
        assert g["address_table_order"] == ["up_trellis","up_suh","up_svh","down_trellis","down_suh","down_svh"]
        assert set(p["scratch_bytes_at_capacity"]) == {name for name,_ in ptrs[3:-1]}
        scalars = ["rows","cta_limit"]
    elif op == "ergo_exl3_partial":
        ptrs = [("fc2","float32"), ("svh","float16"), ("ids","int32"), ("expert_map","int32"),
                ("row_map","uint32"), ("out","bfloat16" if g["format"] == "bf16" else "uint8")]
        scalars = ["region_rows", "rows", "local_experts", "experts"]
        assert g["rotated"] is False and g["width"] == 8192 and g["topk"] == 8
    else:
        assert op in ("ergo_exl3_gather", "ergo_exl3_scatter")
        assert g["ingress"] == (op == "ergo_exl3_gather")
        dtype = "bfloat16" if g["ingress"] else "float32"
        ptrs = [("source",dtype), ("slots","int32"), ("output",dtype)]
        scalars = ["rows", "region_rows", "cta_limit"]
    return ptrs, [(s, "int32") for s in scalars]


def test_exported_abi():
    path = os.environ.get("ERGO_AOT_MANIFEST")
    if not path:
        pytest.skip("set ERGO_AOT_MANIFEST to a CPU-exported union manifest")
    manifest = json.loads(Path(path).read_text())
    counts = {"ergo_tp": 3, "ergo_mxfp4": 2 * (6 if manifest["capability"] == [12, 0] else 9),
              "ergo_attention": 33, "ergo_exl3": 11}
    if manifest["capability"] == [12, 0]:
        names={p["name"] for p in manifest["programs"]}
        producers={"ergo_attention_expert_input_quant","ergo_attention_rope_s128_plain"}
        if names & producers:
            assert producers <= names
            counts["ergo_attention"] = 35
        grouped={"ergo_exl3_grouped_2048","ergo_exl3_grouped_4096"}
        if names & grouped:
            assert grouped <= names
            counts["ergo_exl3"] = 13
    families = set(counts).intersection(manifest["families"])
    assert families
    programs = [p for p in manifest["programs"] if p["family"] in families]
    for family in families:
        assert len({p["name"] for p in programs if p["family"] == family}) == counts[family]
    for p in programs:
        ptrs = [(v["name"], v["dtype"]) for v in p["pointers"]]
        scalars = [(v["name"], v["type"]) for v in p["scalars"]]
        geometry = p["geometry"]
        if p["family"] == "ergo_attention":
            assert (ptrs, scalars) == _attention_abi(p)
        elif p["family"] == "ergo_exl3":
            assert (ptrs, scalars) == _exl3_abi(p)
        elif p["family"] == "ergo_tp":
            assert ptrs == [("rank_regions", "int64"), ("row_map", "uint32"), ("ids", "uint32"),
                            ("weights", "float32"), ("scale", "float32"), ("out", "bfloat16")]
            assert scalars == [(s, "int32") for s in ("ranks", "region_rows", "rows")]
            assert geometry["eps"] == 1e-12 and p["pointers"][4]["shape"] == "[256,8192]"
        else:
            width = geometry["slice"]
            assert ptrs == [("x", "bfloat16" if geometry["input_format"] == "bf16" else "uint8"),
                            ("ids", "int32"), ("up", "uint8"), ("up_scale", "uint8"),
                            ("down", "uint8"), ("down_scale", "uint8"), ("row_map", "uint32"),
                            ("out", "bfloat16" if geometry["partial_format"] == "bf16" else "uint8"),
                            ("scratch", "uint8")]
            assert scalars == [(s, "int32") for s in ("region_rows", "rows")]
            assert p["pointers"][5]["shape"] == f"[256,8192,{width//32}]"
            assert geometry["activation"] == "relu2"
            assert geometry["activations"] == ("a8" if p["name"].startswith("ergo_mxfp4_a8_") else "a4")
            assert p["scratch_bytes_at_capacity"]["scratch"] > 0


def test_official_core_exports(monkeypatch):
    """Read the indexed native headers, including the input-major gate and shared matrices."""
    snapshot = os.environ.get("ERGO_MXFP4_SNAPSHOT")
    package = os.environ.get("ERGO_CORE_MANIFEST")
    if not snapshot or not package:
        pytest.skip("set ERGO_MXFP4_SNAPSHOT and ERGO_CORE_MANIFEST to test real core exports")
    from functools import cache
    from safetensors import safe_open
    monkeypatch.syspath_prepend(str(AOT))
    from export_b12x_ergo_aot import core_projections

    snapshot = Path(snapshot)
    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    config = json.loads((snapshot / "config.json").read_bytes())
    config = config.get("text_config", config)

    @cache
    def matrix(name, dtype="BF16"):
        with safe_open(str(snapshot / index[name]), framework="numpy") as f:
            tensor = f.get_slice(name)
            assert tensor.get_dtype() == dtype
            return tuple(tensor.get_shape())

    assert matrix("tok_embeddings.weight", "F32") == (config["vocab_size"], config["hidden_size"])
    entries = {p["name"]: p for p in json.loads(Path(package).read_bytes())["programs"]}
    shapes = set()
    for ranks in (1, 2):
        expected = set()
        for leaf, input_major, split in (
                ("layers.0.attention.wqkv.weight", False, "out"),
                ("layers.0.attention.wo.weight", False, "in"),
                ("layers.0.feed_forward.up.weight", False, "out"),
                ("layers.0.feed_forward.down.weight", False, "in"),
                ("layers.1.feed_forward.shared_up_proj", True, "out"),
                ("layers.1.feed_forward.shared_down_proj", True, "in"),
                ("layers.1.feed_forward.gate_kernel", True, "logits"),
                ("output.weight", False, "logits")):
            first, second = matrix(leaf)
            k, n = (first, second) if input_major else (second, first)
            output = "f32" if split == "logits" or (split == "in" and ranks == 2) else "bf16"
            if split == "out":
                n //= ranks
            elif split == "in":
                k //= ranks
            expected.add((k, n, output))
        assert expected == core_projections(ranks)
        shapes |= expected
    fixture = AOT.parents[2] / "rust/crates/cuteafd-loader/src/plan/fixtures/ergo-sm120-static-projections.json"
    declarations = json.loads(fixture.read_bytes())
    assert len(declarations) == len(shapes)
    for declaration in declarations:
        assert declaration == {k: entries[declaration["name"]][k] for k in declaration}
    for k, n, output in shapes:
        suffix = "_f32" if output == "f32" else ""
        name = f"draft_bf16_k{k}_n{n}{suffix}_static"
        entry = entries[name]
        dtype = "float32" if output == "f32" else "bfloat16"
        # SparkInfer's ERGO_STATIC_TILES retile the router, wo/shared and TP1 qkv up to 64 rows.
        tiles = entry["geometry"]["tiles_by_rows"]
        assert entry["geometry"] == {"width": k, "outputs": n, "output_dtype": f"torch.{dtype}",
                                     "reduction": "ordered_k16", "tiles_by_rows": tiles}
        assert bool(tiles) == ((n, k) in {(256, 8192), (8192, 8192), (10240, 8192)})
        assert all(entry_tiles[0] <= 64 for entry_tiles in tiles)
        assert [(p["name"], p["dtype"], p["shape"]) for p in entry["pointers"]] == [
            ("x", "bfloat16", f"[rows,{k}]"), ("w", "bfloat16", f"[{n},{k}]"),
            ("out", dtype, f"[rows,{n}]")]
        assert entry["scalars"] == [{"name": "rows", "type": "int32"}]
        assert entry["scratch_bytes_at_capacity"] == {}
        assert entry["capacity_rows"] == (128 if n == config["vocab_size"] else 4096)
        assert (Path(package).parent / f"{name}.o").is_file()


def test_core_and_fp8_head_m128_worklist(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    from export_b12x_ergo_aot import append_core_projections, append_fp8_core_projections

    bf16_work = []
    append_core_projections(bf16_work, lambda k, n, output, static=False: (k, n, output, static), 4096)
    bf16_by_suffix = {suffix: (params, fn()) for _, suffix, _, params, fn in bf16_work}
    assert bf16_by_suffix["k8192_n262144_f32_static"] == ({"max_rows": 128}, (8192, 262144, "f32", True))
    for suffix, (params, _) in bf16_by_suffix.items():
        if suffix != "k8192_n262144_f32_static":
            assert params == {"max_rows": 4096}

    fp8_work = []
    append_fp8_core_projections(fp8_work, lambda n, k, rows, output, static=False: (n, k, rows, output, static))
    fp8_by_suffix = {suffix: (params, fn()) for _, suffix, _, params, fn in fp8_work}
    assert len(fp8_by_suffix) == 20
    # Existing m64 static head stays untouched; m128 static head is added alongside it.
    assert fp8_by_suffix["n262144_k8192_m64_f32_static"] == ({"max_rows": 64}, (262144, 8192, 64, "f32", True))
    assert fp8_by_suffix["n262144_k8192_m128_f32_static"] == ({"max_rows": 128}, (262144, 8192, 128, "f32", True))


def test_ergo_compact_core_registry_is_exact_and_deduplicated(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    from export_b12x_dense_trellis_k6_aot import row_policies, static_row_policies
    from export_b12x_ergo_aot import core_projections

    policies = static_row_policies(("ergo",))
    expected = {triple for ranks in (1, 2) for triple in core_projections(ranks)
                if triple[1] != 256}
    assert len(policies) == 2 * len(expected)
    for bits in (6, 8):
        selected = [p for p in policies if p["bits"] == bits]
        assert {p["codebook"] for p in selected} == {"mul1"}
        assert {(p["input_features"], p["output_features"],
                 p["output_program"].rsplit("_", 1)[-1]) for p in selected} == expected
        assert all(p["native_program"].endswith("_static") and "fused_program" not in p
                   for p in selected)
    assert row_policies(("ergo",)) == []
    assert row_policies(("muse", "ergo")) == row_policies(("muse",))
    assert static_row_policies(("muse", "ergo")) == policies


def test_ergo_static_trellis_actual_aot_declarations(monkeypatch):
    path = os.getenv("ERGO_STATIC_TRELLIS_MANIFEST")
    if not path:
        pytest.skip("requires actual CPU SM120 native static trellis export")
    monkeypatch.syspath_prepend(str(AOT))
    from export_b12x_dense_trellis_k6_aot import static_row_policies
    manifest = json.loads(Path(path).read_bytes())
    fixture = AOT.parents[2] / "rust/crates/cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json"
    declarations = json.loads(fixture.read_bytes())
    assert declarations["families"] == manifest["families"]
    assert declarations["programs"] == [
        {key: entry[key] for key in ("name", "capacity_rows", "pointers", "scalars",
                                    "scratch_bytes_at_capacity", "geometry")}
        for entry in manifest["programs"]
    ]
    entries = {p["name"]: p for p in manifest["programs"]}
    assert len(entries) == 32
    for p in static_row_policies(("ergo",)):
        k, n, bits = p["input_features"], p["output_features"], p["bits"]
        entry = entries["dense_trellis_k6_" + p["native_program"]]
        g = entry["geometry"]
        assert g["schedule"] == "static_prefill_128x64"
        assert g["exact_row_cap"] == 4096 and g["decode_route_thresholds"] == []
        assert g["input_dtype"] == "bf16" and g["codebook"] == "mul1"
        assert entry["scratch_bytes_at_capacity"] == {}
        assert [(x["name"], x["shape"]) for x in entry["pointers"]] == [
            ("rotated_inputs", "[1]"), ("payload", f"[{k*n*bits//8}]"),
            ("input_block_scales", f"[{k//128}]"), ("output", f"[rows,{n}]")]
    for name, entry in entries.items():
        obj = Path(path).parent / f"{name}.o"
        assert hashlib.sha256(obj.read_bytes()).hexdigest() == entry["object_sha256"]
        kernels = [line.split()[-1] for line in subprocess.check_output(
            ["nm", "-a", str(obj)], text=True).splitlines()
            if " kernels_kernel_cutlass_" in line]
        assert len(kernels) == 1, (name, kernels)
        if name.endswith("_static"):
            assert kernels[0].startswith("kernels_kernel_cutlass_multiply_prefill_")



def test_ergo_static_fp8_actual_aot_declarations(monkeypatch):
    path = os.getenv("ERGO_STATIC_FP8_MANIFEST")
    if not path:
        pytest.skip("requires actual CPU SM120 native static FP8 export")
    monkeypatch.syspath_prepend(str(AOT))
    from export_b12x_ergo_aot import fp8_core_projections
    entries = {p["name"]: p for p in json.loads(Path(path).read_bytes())["programs"]}
    fixture = AOT.parents[2] / "rust/crates/cuteafd-loader/src/plan/fixtures/ergo-sm120-static-fp8.json"
    declarations = json.loads(fixture.read_bytes())
    assert len(declarations) == len(entries) == 20
    assert {p["name"]: p for p in declarations} == {
        name: {key: entry[key] for key in ("name", "capacity_rows", "pointers", "scalars",
                                        "scratch_bytes_at_capacity", "geometry")}
        for name, entry in entries.items()
    }
    for k, n, output, rows in fp8_core_projections():
        suffix = "_f32" if output == "f32" else ""
        name = f"native_attention_n{n}_k{k}_m{rows}{suffix}_static"
        spec = entries[name]
        assert spec["geometry"]["reduction"] == "canonical_fp8_static_w8a16"
        assert spec["geometry"]["exact_row_cap"] == rows
        assert spec["geometry"]["decode_route_thresholds"] == []
        assert spec["scratch_bytes_at_capacity"] == {"scratch": 256}
        assert [(p["name"], p["dtype"], p["shape"]) for p in spec["pointers"]] == [
            ("x", "bfloat16", f"[rows,{k}]"), ("weight", "uint8", f"[{n},{k}]"),
            ("scales", "float32", f"[{n//128},{k//128}]"),
            ("out", "float32" if output == "f32" else "bfloat16", f"[rows,{n}]"),
            ("scratch", "uint8", "[projection_scratch]"),
        ]
        assert (Path(path).parent / f"{name}.o").is_file()

def test_grouped_exl3_actual_receipt():
    path = os.environ.get("ERGO_GROUPED_EXL3_MANIFEST")
    if not path:
        pytest.skip("set ERGO_GROUPED_EXL3_MANIFEST to actual SM120 grouped CPU export")
    raw=json.loads(Path(path).read_text())
    assert raw["arch"] == "sm120"
    fixture=Path(__file__).resolve().parents[2]/"rust/crates/cuteafd-loader/src/plan/fixtures/ergo-sm120-exl3-grouped.json"
    entries=json.loads(fixture.read_text())
    assert {p["name"] for p in entries} == set(raw["programs"])
    for p in entries:
        v=raw["programs"][p["name"]]
        assert p["geometry"] == v["geometry"]
        assert p["scratch_bytes_at_capacity"] == v["scratch"]
        assert [(x["name"],x["dtype"],x["shape"],x["role"]) for x in p["pointers"]] == [tuple(x) for x in v["abi"]["pointers"]]
        assert [(x["name"],x["type"]) for x in p["scalars"]] == [tuple(x) for x in v["abi"]["scalars"]]
        assert ([(x["name"],x["dtype"]) for x in p["pointers"]],[(x["name"],x["type"]) for x in p["scalars"]]) == _exl3_abi(p)
        directory=Path(path).parent
        for suffix,key in ((".o","object_sha256"),(".h","header_sha256")):
            assert hashlib.sha256((directory/(p["name"]+suffix)).read_bytes()).hexdigest() == v[key]
