"""CPU-only contracts for Kimi/GLM core shapes and shared ABI exports."""
import ast
import importlib.util
import json
import os
import re
import struct

import pytest
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from capability_stub import capability_stub  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py"


def load_exporter(monkeypatch):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub())
    # The exporter prepends its lib path like every standalone AOT entry point.
    monkeypatch.setattr(sys, "path", list(sys.path))
    return runpy.run_path(str(EXPORTER))


def test_local_shapes_and_sides(monkeypatch):
    shapes = load_exporter(monkeypatch)["KIMI_SHAPES"]
    assert len({name for name, *_ in shapes}) == len(shapes)
    assert {item[1:4] for item in shapes} == {
        (7168, 6144, 1), (6144, 7168, 2), (7168, 3072, 1), (3072, 7168, 2),
        (7168, 3584, 1), (3584, 7168, 1), (7168, 1536, 1), (7168, 640, 1),
        (1536, 18432, 1), (1536, 9216, 1), (7168, 12288, 1),
        (12288, 7168, 1), (7168, 163840, 1), (6144, 7168, 1),
    }
    assert all(k % 128 == n % 128 == 0 for _, k, n, *_ in shapes)
    assert not any(n == 576 or k == 1792 or n == 1792 for _, k, n, *_ in shapes)


def test_only_shared_native_compiler_and_both_codebooks(monkeypatch):
    module = load_exporter(monkeypatch)
    fake = ModuleType("b12x.integration.cuteafd.trellis_linear")
    fake.compile_trellis_linear_aot = lambda **params: params
    fake.compile_trellis_linear_fused_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    transforms = ModuleType("b12x.integration.cuteafd.trellis_transform")
    transforms.compile_trellis_input_aot = lambda **params: params
    transforms.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, transforms.__name__, transforms)
    programs = module["programs"]()
    assert len(programs) == 78 + 2 * len(module["KIMI_SHAPES"])
    assert len({name for name, *_ in programs}) == len(programs)
    grouped = [item for item in programs if item[2].get("groups")]
    assert {name for name, *_ in grouped} == {
        "trellis_kda_qkvg_tp2_mcg_g4", "trellis_kda_qkvg_tp2_mul1_g4",
        "trellis_kda_qkvg_tp2_mcg_k8_g4", "trellis_kda_qkvg_tp2_mul1_k8_g4",
        "trellis_input_k7168_bf16_g4", "trellis_output_n6144_bf16_g4"}
    for name, op, params, compile_program in grouped:
        assert params["groups"] == 4 and params["max_rows"] == 4096
        assert compile_program() == params
        if op == "trellis_linear":
            assert params["rotation_count"] == 4 and params["sharded_side"] == 1 and params["bits"] in (6, 8)
        elif op == "trellis_output":
            assert params["output_dtype"] == "bf16"
    fused = [item for item in programs if item[1] == "trellis_linear_fused"]
    assert len(fused) == 2 * len(module["KIMI_SHAPES"])
    for name, op, params, compile_program in fused:
        assert name.endswith("_k8_fused") and params["bits"] == 8 and params["max_rows"] == 129
        assert params["input_dtype"] == "bf16"
        assert compile_program() == params
        if params["sharded_side"] == 2:
            assert params["output_dtype"] == "raw_f32"
        else:
            assert params["output_dtype"] == ("f32" if params["output_features"] == 163840 else "bf16")
    programs = [item for item in programs if not item[2].get("groups") and item[1] != "trellis_linear_fused"]
    core = [item for item in programs if item[1] == "trellis_linear"]
    assert len(core) == 4 * len(module["KIMI_SHAPES"])
    for _, op, params, compile_program in core:
        assert op == "trellis_linear"
        assert params["bits"] in (6, 8)
        assert params["codebook"] in ("mcg", "mul1")
        assert params["max_rows"] == 4096
        assert params["rotation_count"] == 1
        assert compile_program() == params
    ingress = [item for item in programs if item[1] == "trellis_input"]
    egress = [item for item in programs if item[1] == "trellis_output"]
    assert len(ingress) == 6
    assert {params["features"] for _, _, params, _ in ingress} == {1536, 3072, 3584, 6144, 7168, 12288}
    assert {params["features"] for _, _, params, _ in egress} == {640, 1536, 3072, 3584, 6144, 7168, 9216, 12288, 18432, 163840}
    for name, op, params, compile_program in ingress + egress:
        assert params["max_rows"] == 4096
        assert compile_program() == params
        if op == "trellis_input":
            assert params["input_dtype"] == "bf16"
            suffix = "_rotated_bf16" if params.get("output_dtype") == "bf16" else ""
            assert name == f"trellis_input_k{params['features']}_bf16{suffix}"
        else:
            dtype = "f32" if params["features"] == 163840 else "bf16"
            assert params["output_dtype"] == dtype
            assert name == f"trellis_output_n{params['features']}_{dtype}"
    for _, op, params, compile_program in programs:
        assert compile_program() == params
    names = {name for name, *_ in programs} | {name for name, *_ in grouped} | {name for name, *_ in fused}
    for policy in module["row_policies"]():
        for field in ("native_program", "native_input", "output_program"):
            assert policy[field] in names
        if policy.get("bits") == 8:
            assert policy["fused_program"] in names
        else:
            assert "fused_program" not in policy
        if "grouped" in policy:
            assert policy["shape"] == "kda_qkvg_tp2"
            assert policy["grouped"]["native_program"] == f"trellis_kda_qkvg_tp2_{policy['codebook']}{'_k8' if policy.get('bits') == 8 else ''}_g4"
            for field in ("native_program", "native_input", "output_program"):
                assert policy["grouped"][field] in names
    assert sum("grouped" in policy for policy in module["row_policies"]()) == 4
    fixture = module["programs_for_shapes"]((("s1", 128, 256, 1), ("s2", 128, 256, 2)),
        max_rows=64, f32_outputs=(256,))
    assert {name for name, *_ in fixture} == {
        "trellis_s1_mcg", "trellis_s1_mul1", "trellis_s2_mcg", "trellis_s2_mul1",
        "trellis_input_k128_bf16", "trellis_output_n256_f32"}
    assert all(params["max_rows"] == 64 for _, _, params, _ in fixture)
    imports = [node.module for node in ast.walk(ast.parse(EXPORTER.read_text()))
               if isinstance(node, ast.ImportFrom)]
    assert "b12x.gemm.trellis_linear" not in imports
    assert "b12x.integration.cuteafd.trellis_linear" in imports


def test_k8_is_shipped_and_names_do_not_collide(monkeypatch):
    module = load_exporter(monkeypatch)
    fake = ModuleType("b12x.integration.cuteafd.trellis_linear")
    fake.compile_trellis_linear_aot = lambda **params: params
    fake.compile_trellis_linear_fused_aot = lambda **params: params
    fake.compile_trellis_linear_static_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    transforms = ModuleType("b12x.integration.cuteafd.trellis_transform")
    transforms.compile_trellis_input_aot = lambda **params: params
    transforms.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, transforms.__name__, transforms)
    with pytest.raises(ValueError, match="Ergo static compact core requires BF16 ingress"):
        module["programs"](families=tuple(module["FAMILY_SHAPES"]))
    shipping = module["programs"](families=tuple(module["FAMILY_SHAPES"]), input_dtype="bf16")
    assert {params["bits"] for _, op, params, _ in shipping if op == "trellis_linear"} == {3, 4, 5, 6, 8}
    assert {params["bits"] for _, op, params, _ in shipping if op == "trellis_linear_static"} == {6, 8}
    assert all(params["bits"] == 6 for name, op, params, _ in shipping
               if op == "trellis_linear" and name.startswith("trellis_ml4_"))
    # Every full program name (including glmf fused K8 *_live exports) must fit in
    # cuteafd_dsv4_program_info_t.name[128] (<= 127 UTF-8 bytes + NUL).
    glmf_live = module["glmf_fused_k8_live_programs"](families=tuple(module["FAMILY_SHAPES"]))
    assert glmf_live, "expected glmf fused K8 *_live programs"
    glmf_live_full = [f"dense_trellis_k6_{name}" for name, *_ in glmf_live]
    assert "dense_trellis_k6_trellis_glmf_shared_gate_up_tp2_mul1_k8_fused_live" in glmf_live_full
    all_full_names = [f"dense_trellis_k6_{name}" for name, *_ in shipping] + glmf_live_full
    assert all(len(full.encode("utf-8")) < 128 for full in all_full_names), [
        full for full in all_full_names if len(full.encode("utf-8")) >= 128
    ]
    dsv4 = runpy.run_path(str(EXPORTER.parent / "export_b12x_dsv4_aot.py"))
    assert dsv4["NATIVE_PROGRAM_NAME_MAX"] == 128
    assert dsv4["program_stem"]("dense_trellis_k6", "trellis_glmf_shared_gate_up_tp2_mul1_k8_fused_live", "trellis_linear_fused") == (
        "dense_trellis_k6_trellis_glmf_shared_gate_up_tp2_mul1_k8_fused_live"
    )
    assert dsv4["validate_program_name"]("a" * 127) == "a" * 127
    with pytest.raises(ValueError, match="128"):
        dsv4["validate_program_name"]("b" * 128)
    # Hy4 LM heads (6144x120832 and TP2 6144x60416, F32) stay on the unfused 3-program path.
    fused_by_name = {name: params for name, op, params, _ in shipping if op == "trellis_linear_fused"}
    assert "trellis_hy4_lm_head_mul1_k8_fused" not in fused_by_name
    assert "trellis_hy4_lm_head_tp2_mul1_k8_fused" not in fused_by_name
    assert "trellis_hy4_lm_head_tp2_mul1_k8_fused_f32" not in fused_by_name
    hy4_policies = module["row_policies"](("hy4",))
    hy4_head_k8 = next(p for p in hy4_policies if p["shape"] == "hy4_lm_head" and p.get("bits") == 8)
    assert "fused_program" not in hy4_head_k8 and "fused_f32_program" not in hy4_head_k8
    hy4_head_tp2_k8 = next(p for p in hy4_policies if p["shape"] == "hy4_lm_head_tp2" and p.get("bits") == 8)
    assert "fused_program" not in hy4_head_tp2_k8 and "fused_f32_program" not in hy4_head_tp2_k8
    # Inkling target side=1 body shapes ship both BF16 (drafter) and F32 (target) fused K8 programs.
    inkling_policies = module["row_policies"](("inkling2",))
    inkling_rel_k8 = next(p for p in inkling_policies if p["shape"] == "inkling_rel" and p.get("bits") == 8 and p["codebook"] == "mcg")
    assert inkling_rel_k8["fused_program"] in fused_by_name
    assert fused_by_name[inkling_rel_k8["fused_program"]]["output_dtype"] == "bf16"
    assert inkling_rel_k8["fused_f32_program"] in fused_by_name
    assert fused_by_name[inkling_rel_k8["fused_f32_program"]]["output_dtype"] == "f32"
    shapes = module["shapes_for"](("kimik3",))
    screen = module["programs_for_shapes"](shapes)
    assert len({name for name, *_ in screen}) == len(screen)
    for name, op, params, compile_program in screen:
        assert compile_program() == params
        if op == "trellis_linear" and params["bits"] == 8:
            assert "_k8" in name
    assert sum(op == "trellis_linear" and params.get("groups") == 4 and params["bits"] == 8
               for _, op, params, _ in screen) == 2


def test_comparison_group_is_opt_in():
    groups = runpy.run_path(str(ROOT / "scripts/build/compare-sm-exports.py"))["jobs"]("all")
    group = next(row for row in groups if row[0] == "kimi-k6-dense")
    assert group[1:] == ("export_b12x_dsv4_aot.py", ["--geometry", "dense_trellis_k6,kimi_split"])


def test_native_only_policy_has_no_dequant_scratch(monkeypatch):
    policies = load_exporter(monkeypatch)["row_policies"]()
    assert len(policies) == 56
    for policy in policies:
        assert not any("chunk" in key or "dequant" in key or "scratch" in key for key in policy)
        if "grouped" in policy:
            assert policy["grouped"]["max_rows"] == 4096
    head = next(p for p in policies if p["shape"] == "lm_head")
    assert head["output_program"].endswith("_f32")


def test_bf16_diagnostic_specialization_preserves_stems_and_default(monkeypatch):
    module = load_exporter(monkeypatch)
    fake = ModuleType("b12x.integration.cuteafd.trellis_linear")
    fake.compile_trellis_linear_aot = lambda **params: params
    fake.compile_trellis_linear_fused_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    transforms = ModuleType("b12x.integration.cuteafd.trellis_transform")
    transforms.compile_trellis_input_aot = lambda **params: params
    transforms.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, transforms.__name__, transforms)
    default = module["programs"]()
    bf16 = module["programs"](input_dtype="bf16")
    assert [p[0] for p in default] == [p[0] for p in bf16]
    assert all(a[:3] == b[:3] for a, b in zip(default, module["programs"](input_dtype="f16")))
    for (_, op, params, thunk), (_, _, original, _) in zip(bf16, default):
        assert thunk() == params
        if op == "trellis_linear":
            assert params["input_dtype"] == "bf16"
            assert original.get("input_dtype", "f16") == "f16"
        elif op == "trellis_input":
            assert params["output_dtype"] == "bf16"
            assert original.get("output_dtype", "f16") == "f16"
        else:
            assert params == original


def test_glm_architecture_geometries_and_unique_policy_lookup(monkeypatch):
    module = load_exporter(monkeypatch)
    shapes = module["shapes_for"](("glm",))
    assert {item[1:4] for item in shapes} == {
        (6144, 2048, 1), (6144, 640, 1), (2048, 16384, 1), (2048, 8192, 1),
        (16384, 6144, 1), (8192, 6144, 2), (6144, 12288, 1), (6144, 6144, 1),
        (12288, 6144, 1), (6144, 6144, 2), (6144, 1024, 1), (2048, 6144, 1),
        (1024, 6144, 2), (6144, 154880, 1),
    }
    policies = module["row_policies"](("kimik3", "glm"))
    keys = [(p["input_features"], p["output_features"], p["sharded_side"], p["codebook"], p.get("bits", 6))
            for p in policies]
    assert len(set(keys)) == len(keys)
    assert all(k % 128 == n % 128 == 0 for _, k, n, *_ in shapes)
    head = next(p for p in policies if p["shape"] == "glm_lm_head")
    assert head["output_program"] == "trellis_output_n154880_f32"
    assert (6144, 576, 1) not in {item[1:] for item in shapes}


def test_adding_glm_preserves_every_kimi_compile_input_and_order(monkeypatch):
    module = load_exporter(monkeypatch)
    for name, methods in (
        ("b12x.integration.cuteafd.trellis_linear", ("compile_trellis_linear_aot", "compile_trellis_linear_fused_aot")),
        ("b12x.integration.cuteafd.trellis_transform", ("compile_trellis_input_aot", "compile_trellis_output_aot")),
    ):
        fake = ModuleType(name)
        for method in methods:
            setattr(fake, method, lambda **params: params)
        monkeypatch.setitem(sys.modules, name, fake)
    kimi = module["programs"](input_dtype="bf16")
    combined = module["programs"](families=("kimik3", "glm"), input_dtype="bf16")
    assert [p[:3] for p in combined[:len(kimi)]] == [p[:3] for p in kimi]
    assert len({p[0] for p in combined}) == len(combined)
    assert all(thunk() == params for _, _, params, thunk in combined)
    names = {item[0] for item in combined}
    for policy in module["row_policies"](("kimik3", "glm")):
        assert all(policy[field] in names for field in ("native_program", "native_input", "output_program"))
    assert not any(p[2].get("groups") for p in module["programs"](families=("glm",)))


def test_glm_static_table_matches_installed_published_checkpoint_headers(monkeypatch):
    module = load_exporter(monkeypatch)
    home = Path(os.environ.get("HF_HOME", "/mnt/sparknest/hf-home"))
    # The MC checkpoint's k6-compact view carries the K6 core the retired
    # standalone Core-K6 repo published (#637).
    snapshot = (home / "hub/models--wrldsuksgo2mars--GLM-5.3-EXL3-K4-MC/snapshots"
                / "2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e")
    if not (snapshot / "model.k6.safetensors.index.json").is_file() or not any(snapshot.glob("*.safetensors")):
        pytest.skip("published GLM K4 MC checkpoint is not installed")
    config = json.loads((snapshot / "config.k6.json").read_text())
    h, heads = config["hidden_size"], config["num_attention_heads"]
    expected = {"lm_head": (config["vocab_size"], h, "whole")}
    for layer in range(config["num_hidden_layers"]):
        root = f"model.layers.{layer}"
        for leaf, n, k, split in (
            ("q_a_proj", config["q_lora_rank"], h, "whole"),
            ("kv_a_proj_with_mqa", config["kv_lora_rank"] + config["qk_rope_head_dim"], h, "whole"),
            ("q_b_proj", heads * (config["qk_nope_head_dim"] + config["qk_rope_head_dim"]), config["q_lora_rank"], "output"),
            ("o_proj", h, heads * config["v_head_dim"], "input"),
        ):
            expected[f"{root}.self_attn.{leaf}"] = (n, k, split)
        dense = layer < config["first_k_dense_replace"]
        inter = config["intermediate_size"] if dense else config["moe_intermediate_size"] * config["n_shared_experts"]
        mlp = "mlp" if dense else "mlp.shared_experts"
        for leaf, n, k, split in (("gate_proj", inter, h, "output"), ("up_proj", inter, h, "output"),
                                  ("down_proj", h, inter, "input")):
            expected[f"{root}.{mlp}.{leaf}"] = (n, k, split)
    index = json.loads((snapshot / "model.k6.safetensors.index.json").read_text())["weight_map"]
    wanted = {f"{stem}.{suffix}" for stem in expected for suffix in ("trellis", "suh", "svh", "mcg")}
    assert wanted <= index.keys()
    headers = {}
    for shard in sorted({index[name] for name in wanted}):
        path = snapshot / shard
        if not path.is_file():
            pytest.skip(f"published GLM K4 MC shard is not installed: {shard}")
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            assert 0 < size <= 64 * 1024 * 1024
            header = json.loads(stream.read(size))
        headers.update((name, header[name]) for name in wanted if index[name] == shard)
    geometries = {shape[1:] for shape in module["shapes_for"](("glm",))}
    for stem, (n, k, split) in expected.items():
        stored = ((n + 127) // 128) * 128 if stem.endswith(".kv_a_proj_with_mqa") else n
        for suffix, dtype, shape in (("trellis", "I16", [k // 16, stored // 16, 96]),
                                     ("suh", "F16", [k]), ("svh", "F16", [stored]), ("mcg", "I32", [])):
            tensor = headers[f"{stem}.{suffix}"]
            assert (tensor["dtype"], tensor["shape"]) == (dtype, shape), (stem, suffix, tensor)
        for world in ((1,) if split == "whole" else (1, 2)):
            local_k = k // world if split == "input" else k
            local_n = stored // world if split == "output" else stored
            side = 2 if split == "input" and world == 2 else 1
            assert (local_k, local_n, side) in geometries, (stem, local_k, local_n, side)
    assert len(expected) == 547


def test_muse_geometries_dtypes_and_existing_family_order(monkeypatch):
    module = load_exporter(monkeypatch)
    for name, methods in (
        ("b12x.integration.cuteafd.trellis_linear", ("compile_trellis_linear_aot", "compile_trellis_linear_fused_aot")),
        ("b12x.integration.cuteafd.trellis_transform", ("compile_trellis_input_aot", "compile_trellis_output_aot")),
    ):
        fake = ModuleType(name)
        for method in methods:
            setattr(fake, method, lambda **params: params)
        monkeypatch.setitem(sys.modules, name, fake)
    geometries = {shape[1:] for shape in module["shapes_for"](("muse",))}
    assert {shape[:3] for shape in geometries} == {(8192, 4096, 1), (8192, 8192, 1), (8192, 512, 1),
                          (8192, 1024, 1), (4096, 8192, 2), (4096, 8192, 1),
                          (8192, 2048, 1), (2048, 8192, 2), (8192, 202112, 1)}
    programs = module["programs"](families=("muse",), input_dtype="bf16")
    names = {item[0] for item in programs}
    assert {"trellis_output_n8192_bf16", "trellis_output_n8192_f32",
            "trellis_output_n202112_f32"} <= names
    policies = module["row_policies"](("muse",))
    assert len(policies) == 36
    for policy in policies:
        assert all(policy[field] in names for field in ("native_input", "native_program", "output_program"))
        expected = "f32" if policy["shape"] in ("muse_o_tp2", "muse_post_expert_tp2", "muse_lm_head") else "bf16"
        assert policy["output_program"].endswith("_" + expected)
    for family in ("kimik3", "glm", "glmf"):
        baseline = module["programs"](families=(family,), input_dtype="bf16")
        combined = module["programs"](families=(family, "muse"), input_dtype="bf16")
        assert [item[:3] for item in combined[:len(baseline)]] == [item[:3] for item in baseline]
        assert len({item[0] for item in combined}) == len(combined)


@pytest.mark.skipif(os.environ.get("CUTEAFD_MUSE_HEAD_GPU_TEST") != "1",
                    reason="opt-in SM120 Muse head byte-invariance gate")
def test_muse_f32_head_chunk_row_invariance():
    """Real Muse geometry: the complete target/drafter head, not a mock GEMM."""
    import torch
    from b12x.integration.cuteafd.muse import compile_softcap_aot
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
    from b12x.integration.cuteafd.trellis_transform import (
        compile_trellis_input_aot, compile_trellis_output_aot,
    )

    assert torch.cuda.get_device_capability() == (12, 0), "Muse coordinator head needs SM120"
    k, stored, vocab, capacity = 8192, 202112, 202048, 64
    torch.manual_seed(923)
    x = (torch.randn((128, k), device="cuda") * .03).bfloat16()
    suh = (torch.randn(k, device="cuda") * .2).half()
    svh = (torch.randn(stored, device="cuda") * .2).half()
    payload = torch.randint(0, 256, (k * stored * 6 // 8,), dtype=torch.uint8, device="cuda")
    rotated = torch.empty((capacity, k), dtype=torch.bfloat16, device="cuda")
    pointers = torch.tensor([rotated.data_ptr()], dtype=torch.int64, device="cuda")
    scales = torch.empty(k // 128, dtype=torch.float16, device="cuda")
    partial = torch.empty((capacity, k // 1024, stored), device="cuda")
    acc = torch.empty((capacity, stored), device="cuda")
    staged = torch.empty_like(acc)
    trimmed = torch.empty((capacity, vocab), device="cuda")
    result = torch.empty((128, vocab), device="cuda")
    # Production packages have wide capacity; live head scratch remains 64 rows.
    inp = compile_trellis_input_aot(features=k, input_dtype="bf16", output_dtype="bf16", max_rows=4096)
    core = compile_trellis_linear_aot(input_features=k, output_features=stored, bits=6,
        codebook="mcg", sharded_side=1, rotation_count=1, input_dtype="bf16", max_rows=4096)
    out = compile_trellis_output_aot(features=stored, output_dtype="f32", max_rows=4096)
    softcap = compile_softcap_aot(vocab=vocab)
    ctas = torch.cuda.get_device_properties(0).multi_processor_count * 4

    def project(first, live):
        inp.launch(x[first:first + live], suh, rotated, scales, scalars=(live, ctas))
        core.launch(pointers, payload, scales, partial.flatten(), acc.flatten(), scalars=(live, 0, ctas))
        out.launch(acc, svh, staged, scalars=(live, ctas))

    # Retain pre-softcap F32 bytes too: softcap BF16 rounding must not hide drift.
    expected = torch.empty((128, stored), dtype=torch.float32, device="cpu")
    for first in (0, 64):
        project(first, capacity)
        expected[first:first + capacity].copy_(staged.cpu())
        trimmed.copy_(staged[:, :vocab])
        softcap.launch(trimmed, result[first:first + capacity], scalars=(capacity,))
    assert torch.isfinite(expected).all()
    expected_softcap = result.cpu()
    for chunk in (1, 16, 64):
        for first in range(0, 128, chunk):
            project(first, chunk)
            actual = staged[:chunk].cpu()
            assert torch.equal(actual.view(torch.int32), expected[first:first + chunk].view(torch.int32)), (
                f"Muse F32 head depends on chunk rows={chunk}, first={first}")
            trimmed[:chunk].copy_(staged[:chunk, :vocab])
            softcap.launch(trimmed, result[first:first + chunk], scalars=(chunk,))
        assert torch.equal(result.cpu().view(torch.int32), expected_softcap.view(torch.int32)), (
            f"Muse trimmed/softcapped head depends on chunk rows={chunk}")
        print(f"Muse head byte-invariant: chunk={chunk}, rows=128, second_chunk=64", flush=True)


@pytest.mark.parametrize("family", ["glm", "step5"])
def test_k8_target_shapes_and_shared_mtp_widths(monkeypatch, family):
    module = load_exporter(monkeypatch)
    shapes = module["shapes_for"]((family,))
    key = lambda item: (*item[1:4], module["_bits"](item))
    targets = [item for item in module["FAMILY_SHAPES"][family] if module["_bits"](item) == 6]
    assert {key(item) for item in shapes if module["_bits"](item) == 8} == {
        (*item[1:4], 8) for item in targets}
    assert all(module["_bits"](item) == 4 for item in shapes if "mtp" in item[0])
    assert all(module["_bits"](item) == 6 for item in module["shapes_for"](("ml4",)))
    policies = module["row_policies"]((family,))
    keys = [(p["input_features"], p["output_features"], p["sharded_side"],
             p["codebook"], p.get("bits", 6)) for p in policies]
    assert len(keys) == len(set(keys))


def test_glmf_fitq_plain8_takes_the_fused_k8_and_live_programs_on_a_tree_that_fuses_it(monkeypatch):
    families = _glmf_build(monkeypatch)
    unfused = _fitq_exporter(monkeypatch, True)
    base_programs = unfused["programs"](families=families, input_dtype="bf16")
    base_policies = unfused["row_policies"](families)
    base_live = unfused["glmf_fused_k8_live_programs"](families=families)
    module = _fitq_exporter(monkeypatch, True, fused=True)
    programs = module["programs"](families=families, input_dtype="bf16")
    policies = module["row_policies"](families)
    live = module["glmf_fused_k8_live_programs"](families=families)
    # Only FITQ plain8 gains fused programs: every other export, policy and live program is unchanged.
    plain8 = lambda name: "_fitq_plain8_" in name
    assert [p[:3] for p in programs if not plain8(p[0]) or not p[0].endswith("_k8_fused")] == [p[:3] for p in base_programs]
    assert [p[:3] for p in live if not plain8(p[0])] == [p[:3] for p in base_live]
    assert [p for p in policies if p["codebook"] != "fitq_plain8"] == [p for p in base_policies if p["codebook"] != "fitq_plain8"]
    k8 = [p for p in policies if p["codebook"] == "fitq_plain8"]
    assert k8 and all(p["bits"] == 8 for p in k8)
    by_name = {p[0]: p for p in programs}
    live_names = {p[0] for p in live}
    for policy in k8:
        mcg = next(p for p in policies if p["codebook"] == "mcg" and p["shape"] == policy["shape"] and p.get("bits") == 8)
        assert ("fused_program" in policy) == ("fused_program" in mcg)
        if "fused_program" not in policy:
            continue
        name = policy["fused_program"]
        assert name == f"trellis_{policy['shape']}_fitq_plain8_k8_fused" and name + "_live" in live_names
        (mcg_params, params) = (by_name[mcg["fused_program"]][2], by_name[name][2])
        assert params == dict(mcg_params, codebook="fitq_plain8")
        assert "fused_f32_program" not in policy
    assert not [p for p in programs if p[1] == "trellis_linear_fused" and p[2]["codebook"] in ("fitq_t4", "fitq_q4k6")]
    assert all(p["native_program"].endswith("_k8") for p in policies if p.get("bits") == 8)


def _glmf_build(monkeypatch):
    """Every dense family but Ergo (static) and the other FITQ core families (GLM-5.4, Qwen4 MoE, NemoChonk, Glimmer, Hy4-flash, Ling-3.3, V4.1)."""
    return tuple(f for f in load_exporter(monkeypatch)["FAMILY_SHAPES"]
                 if f not in ("ergo", "glm54", "qwen4moe", "nemochonk", "glimmer", "hy4f", "ling33", "v41_fitq"))


def _fitq_exporter(monkeypatch, supported, fused=False, a8=False, q4k6=True):
    caps = capability_stub(supports_dense_fitq=supported, supports_dense_fitq_q4k6=q4k6, supports_fused_fitq=fused,
                           supports_fitq_a8=a8)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)
    monkeypatch.setattr(sys, "path", list(sys.path))
    module = runpy.run_path(str(EXPORTER))
    module["row_policies"].__globals__["_sparkinfer_capabilities_module"] = lambda caps=caps: caps
    fake = ModuleType("b12x.integration.cuteafd.trellis_linear")
    fake.compile_trellis_linear_aot = lambda **params: params
    fake.compile_trellis_linear_fused_aot = lambda **params: params
    fake.compile_trellis_linear_h128_a8_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    transforms = ModuleType("b12x.integration.cuteafd.trellis_transform")
    transforms.compile_trellis_input_aot = lambda **params: params
    transforms.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, transforms.__name__, transforms)
    return module


def test_hy4f_fitq_adds_programs_for_the_encodable_matrices_only(monkeypatch):
    whole = {"q_a", "q_b_dsa", "q_b_swa", "kv_b_dsa", "kv_b_swa", "gate_dsa", "gate_swa", "o_dsa", "o_swa",
             "dense_gate_up", "dense_down", "shared_gate_up", "shared_down"}
    split = {f"{name}_tp2" for name in whole - {"q_a"}}
    build = lambda fitq: _fitq_exporter(monkeypatch, fitq, fused=True, a8=True)
    before, module = build(False), build(True)
    # Sizes shared with another family are owned by the first, so the test takes them from the shape table.
    sizes = {name: tuple(rest) for name, *rest in module["HY4F_SHAPES"]}
    expected = {sizes[f"hy4f_{name}"] for name in whole | split if f"hy4f_{name}" in sizes}
    draft = {(3072, 9216, 1), (3072, 4608, 1), (9216, 3072, 1), (4608, 3072, 2),
             (6144, 3072, 1), (3072, 128, 1)}
    for families in (("hy4f",), ("hy4", "hy4f"), ("hy4f", "hy4", "ernie55f")):
        base_programs = [p[:3] for p in before["programs"](families=families, input_dtype="bf16")]
        programs = [p[:3] for p in module["programs"](families=families, input_dtype="bf16")]
        policies = module["row_policies"](families)
        # MUL1 exports and rows do not move.
        assert [p for p in programs if "_fitq_" not in p[0] and not p[0].endswith("_fitq2")
                and p[0] != "trellis_output_n128_bf16"] == base_programs
        assert [p for p in policies if not p["codebook"].startswith("fitq")] == before["row_policies"](families)
        names = {p[0] for p in programs}
        fitq = [p for p in policies if p["codebook"].startswith("fitq")]
        for bits, code in ((6, "fitq_q4k6"), (8, "fitq_plain8")):
            rows = [p for p in fitq if p["codebook"] == code]
            assert all(p.get("bits", 6) == bits for p in rows)
            keys = [(p["input_features"], p["output_features"], p["sharded_side"]) for p in rows]
            assert len(keys) == len(set(keys)) and set(keys) == (expected | draft if bits == 6 else expected), (families, code)
        for policy in fitq:
            assert policy["native_program"] in names and policy["native_input"].endswith("_fitq2")
            # kv_b is decoded once at load, so only the matrices a prefill runs have INT8 programs.
            assert ("a8_program" in policy) == ("kv_b" not in policy["shape"]), policy["shape"]
            assert policy.get("a8_program", policy["native_program"]) in names


def test_hy4f_union_preserves_nemochonk_mtp_int8_prefill(monkeypatch):
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True)
    for families in (("hy4f", "nemochonk"), ("nemochonk", "hy4f")):
        names = {p[0] for p in module["programs"](families=families, input_dtype="bf16")}
        rows = {(row["input_features"], row["output_features"]): row for row in module["row_policies"](families)
                if row["codebook"] == "fitq_q4k6" and row["sharded_side"] == 1}
        for key in ((6144, 3072), (3072, 128), (3072, 4608), (3072, 9216)):
            assert rows[key]["a8_program"] in names


def _live(monkeypatch, work, families):
    monkeypatch.syspath_prepend(str(EXPORTER.parent))
    for family in families:
        registry = __import__(f"live_programs.{family}", fromlist=["append_live_work"])
        monkeypatch.setattr(registry, "_bootstrap_pinned_sparkinfer", lambda: None, raising=False)
        registry.append_live_work(work, SimpleNamespace(geometries=("dense_trellis_k6",), dense_families=families,
                                                      props=SimpleNamespace(major=12, minor=0)))
    return [entry[:4] for entry in work]


def test_extra_fitq_codes_only_append_the_programs_a_build_asks_for(monkeypatch):
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True)
    # The fake compilers take what the real ones do.
    books = {20050: "fitq_fq0p5", 20075: "fitq_fq0p75", 20100: "fitq_fq1", 20125: "fitq_fq1p25",
             20150: "fitq_fq1p5", 20175: "fitq_fq1p75",
             2020: "fitq_fq2", 10325: "fitq_q3k2p5", 2030: "fitq_fq3", 10235: "fitq_q2k3p5",
             4: "fitq_t4", 10345: "fitq_q3k4p5", 1035: "fitq_q3k5", 10355: "fitq_q3k5p5"}
    codes = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
             "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235,
             "fq4": 4, "fq4p5": 10345, "fq5": 1035, "fq5p5": 10355}
    for families, asked, cores, a8 in ((("hy4f",), ("fq5p5",), 22, 19), (("glmf",), ("fq5p5", "fq4"), 19, 18),
                                       (("glm54",), ("fq1p5", "fq0p5"), 15, 14),
                                       (("qwen4moe",), tuple(codes), 8, 7),
                                       (("glm", "glm54"), ("fq1p5",), 15, 14),
                                       (("hy4", "glm", "glmf", "hy4f", "glm54"), tuple(codes), 55, 50)):
        def build(extra=()):
            work = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
            manifest = {"row_policies": module["row_policies"](families)}
            if extra:
                module["add_fitq_extra_codes"](work, manifest, families, extra)
            return work, manifest["row_policies"]

        (plain, plain_rows), (work, rows) = build(), build(asked)
        assert [e[:4] for e in work[:len(plain)]] == [e[:4] for e in plain] and rows[:len(plain_rows)] == plain_rows
        added = {name: (op, params, thunk) for _, name, op, params, thunk in work[len(plain):]}
        assert len(added) == len(work) - len(plain) == len(asked) * (cores + a8)
        assert not added.keys() & {name for _, name, *_ in plain}
        names = {name for _, name, *_ in work}
        extra = rows[len(plain_rows):]
        assert len(extra) == len(asked) * cores and {row["bits"] for row in extra} == {codes[code] for code in asked}
        key = lambda row: (row["input_features"], row["output_features"], row["sharded_side"])
        fq6 = {key(row): row for row in plain_rows if row["codebook"] == "fitq_q4k6"}
        for row in extra:
            assert row["codebook"] == books[row["bits"]]
            # Rotations are the matrix's own whatever its code, so the fq6 core's serve it.
            base = fq6[key(row)]
            assert (row["native_input"], row["output_program"]) == (base["native_input"], base["output_program"])
            assert ("a8_program" in row) == ("a8_program" in base) and not row.keys() & {"fused_program", "grouped"}
            for policy, op, rotation in (("native_program", "trellis_linear", {"rotation_count": 1}),
                                         ("a8_program", "trellis_linear_fitq_h128_a8", {})):
                if policy in row:
                    want = dict(input_features=row["input_features"], output_features=row["output_features"],
                                bits=row["bits"], codebook=row["codebook"], sharded_side=row["sharded_side"],
                                max_rows=4096, input_dtype="bf16", **rotation)
                    assert added[row[policy]][:2] == (op, want) and added[row[policy]][2]() == want
            assert {row["native_input"], row["output_program"]} <= names
        # Every matrix a decode graph runs has a live twin for a bucketed graph, as its fq6 core has.
        live = tuple(family for family in families if family in ("glmf", "hy4f"))
        before, after = _live(monkeypatch, plain, live), _live(monkeypatch, work, live)
        names = {entry[1] for entry in after}
        for row in extra:
            assert (row["native_program"] + "_live" in names) == (fq6[key(row)]["native_program"] + "_live" in names)
            assert (row["native_program"] + "_live" in names or "kv_b" in row["shape"]
                    or "lm_head" in row["shape"] or row["shape"].startswith(("glm54_", "qwen4moe_")))
        assert [e for e in after if e[3].get("bits") not in books or e[3].get("codebook") == "mul1"] == before


def test_dense_fitq_union_covers_every_fq6_projection_once(monkeypatch):
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True)
    # A Hy4-flash draft geometry also occurs in NemoChonk's attention.
    families = ("hy4f", "nemochonk", "glimmer")
    work = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
    header = {"row_policies": module["row_policies"](families)}
    key = lambda row: (row["input_features"], row["output_features"], row["sharded_side"])
    expected = {key(row) for family in families for row in module["row_policies"]((family,))
                if row["codebook"] == "fitq_q4k6" and not row["shape"].startswith("hy4f_draft_")}
    module["add_fitq_extra_codes"](work, header, families, module["FITQ_EXTRA_CODES"])
    names = {entry[1] for entry in _live(monkeypatch, work, ("glimmer",))}
    assert len(names) == len(work)
    for book, bits in module["FITQ_EXTRA_CODES"].values():
        rows = [row for row in header["row_policies"] if row["codebook"] == book]
        assert len(rows) == len(expected) and {key(row) for row in rows} == expected
        for row in rows:
            assert row["bits"] == bits
            assert {row["native_input"], row["native_program"], row["output_program"]} <= names
            if row["shape"].startswith("glimmer_"):
                assert row["native_program"] + "_live" in names


def test_extra_fitq_codes_refuse_unknown_names_and_families(monkeypatch):
    module = _fitq_exporter(monkeypatch, True, a8=True)
    for families, codes, message in (
        (("hy4f",), ("fq5p5", "fq6"),
         "no extra dense FITQ code fq6; takes fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq1p75, fq2, fq2p5, fq3, fq3p5, fq4, fq4p5, fq5, fq5p5"),
        (("muse",), ("fq5",), "need one of the dense families"),
        (("v41_fitq",), ("fq3", "fq1"), "extra dense FITQ codes fq1 have no program in the dense families v41_fitq"),
    ):
        work, manifest = [], {"row_policies": []}
        with pytest.raises(ValueError, match=message):
            module["add_fitq_extra_codes"](work, manifest, families, codes)
        assert not work and not manifest["row_policies"]


@pytest.mark.parametrize("families", [("qwen4moe", "glmf"), ("glmf", "qwen4moe"), ("v41_fitq", "qwen4moe", "glmf")])
def test_extra_fitq_union_respects_family_code_ownership(monkeypatch, families):
    module = _fitq_exporter(monkeypatch, True, a8=True)
    work, manifest = [], {"row_policies": []}
    module["add_fitq_extra_codes"](work, manifest, families, ("fq1", "fq4p5"))
    rows = manifest["row_policies"]
    assert {row["codebook"] for row in rows if row["shape"] == "qwen4moe_lm_head"} == {"fitq_fq1", "fitq_q3k4p5"}
    assert {row["codebook"] for row in rows if row["shape"] == "glmf_lm_head"} == {"fitq_fq1", "fitq_q3k4p5"}
    assert not any(row["shape"].startswith("v41_fitq_") for row in rows)
    assert len({(r["input_features"], r["output_features"], r["sharded_side"], r["codebook"]) for r in rows}) == len(rows)


def test_extra_fitq_codes_are_checked_whatever_the_geometry(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("export_b12x_dsv4_aot_dense_codes_under_test",
                                                  EXPORTER.with_name("export_b12x_dsv4_aot.py"))
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    props = SimpleNamespace(major=12, minor=0)
    for geometry, families, codes, message in (("glmf", "glmf", "fq0p25", "no extra dense FITQ code fq0p25"),
                                               ("glmf", "muse", "fq5", "need one of the dense families"),
                                               ("glmf", "glmf", "fq5", "needs the geometry dense_trellis_k6"),
                                               ("glm54", "glm54", "fq1p5", "needs the geometry dense_trellis_k6")):
        args = exporter.parse_args(["--output-dir", str(tmp_path), "--geometry", geometry,
                                    "--dense-trellis-families", families, "--fitq-dense-codes", codes])
        with pytest.raises(SystemExit, match=f"--fitq-dense-codes.*{message}"):
            exporter.build_worklist(args, props)


def test_glmf_fitq_core_programs_follow_the_pinned_tree(monkeypatch):
    families = _glmf_build(monkeypatch)
    without = _fitq_exporter(monkeypatch, False)
    base_programs = without["programs"](families=families, input_dtype="bf16")
    base_policies = without["row_policies"](families)
    module = _fitq_exporter(monkeypatch, True)
    programs = module["programs"](families=families, input_dtype="bf16")
    policies = module["row_policies"](families)
    # FITQ only adds programs and rows: every MCG/MUL1 export and policy is unchanged.
    assert [p[:3] for p in programs if "_fitq_" not in p[0] and not p[0].endswith("_fitq2")] == [p[:3] for p in base_programs]
    assert [p for p in policies if not p["codebook"].startswith("fitq")] == base_policies
    fitq = [p for p in policies if p["codebook"].startswith("fitq")]
    glmf = [item for item in module["shapes_for"](("glmf",))]
    assert len(fitq) == len(glmf) and {p["shape"] for p in fitq} == {item[0] for item in glmf}
    by_name = {p[0]: p for p in programs}
    for policy in fitq:
        bits = policy.get("bits", 6)
        assert policy["shape"].startswith("glmf_")
        assert policy["codebook"] == {6: "fitq_q4k6", 8: "fitq_plain8"}[bits]
        assert policy["native_input"] == f"trellis_input_k{policy['input_features']}_bf16_fitq2"
        in_op, in_params, in_compile = by_name[policy["native_input"]][1:]
        assert in_op == "trellis_input" and in_params["fitq2_order"] is True
        assert in_compile() == in_params
        # No fused K8 (or live twin) program decodes FITQ.
        assert "fused_program" not in policy and "fused_f32_program" not in policy
        name = policy["native_program"]
        assert name == f"trellis_{policy['shape']}_{policy['codebook']}{'_k8' if bits == 8 else ''}"
        (params,) = [p[2] for p in programs if p[0] == name]
        assert params == dict(input_features=policy["input_features"], output_features=policy["output_features"],
                              bits=bits, codebook=policy["codebook"], sharded_side=policy["sharded_side"],
                              rotation_count=1, max_rows=4096, input_dtype="bf16")
    for policy in policies:
        if not policy["codebook"].startswith("fitq"):
            assert policy["native_input"] == f"trellis_input_k{policy['input_features']}_bf16"
            assert "fitq2_order" not in by_name[policy["native_input"]][2]
    assert not [p for p in programs if p[1] == "trellis_linear_fused" and "fitq" in p[2]["codebook"]]
    live = module["glmf_fused_k8_live_programs"](families=families)
    assert [p[:3] for p in live] == [p[:3] for p in without["glmf_fused_k8_live_programs"](families=families)]
    # Unique runtime lookup per (K, N, side, codebook, bits).
    keys = [(p["input_features"], p["output_features"], p["sharded_side"], p["codebook"], p.get("bits", 6))
            for p in policies]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("families", [("qwen4moe",), ("glmf",), ("glm", "glmf", "hy4", "qwen4moe")])
def test_q4k6_is_the_only_six_bit_fitq_code(monkeypatch, families):
    before = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=False)
    base_programs = [p[:3] for p in before["programs"](families=families, input_dtype="bf16")]
    base_policies = before["row_policies"](families)
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)
    programs = [p[:3] for p in module["programs"](families=families, input_dtype="bf16")]
    policies = module["row_policies"](families)
    assert [p for p in programs if "fitq_q4k6" not in p[0]] == base_programs
    assert [p for p in policies if p["codebook"] != "fitq_q4k6"] == base_policies
    assert any(p["codebook"] == "fitq_q4k6" for p in policies)
    assert all(p["codebook"] != "fitq_t6" for p in policies)
    # Without the older FITQ cores the tree has no FITQ core at all.
    assert not [p for p in _fitq_exporter(monkeypatch, False, q4k6=True)["row_policies"](families)
                if p["codebook"].startswith("fitq")]


def test_fitq2_native_input_separates_order_and_fails_closed_without_sparkinfer_support(monkeypatch):
    """FITQ 2.0 dense cores bind `trellis_input_k{k}_bf16_fitq2` (`fitq2_order=True`) while
    `mcg`/`mul1` sharing the same `k` keep natural `trellis_input_k{k}_bf16` (no `fitq2_order`).
    Exporting FITQ shapes fails closed if SparkInfer's `compile_trellis_input_aot` lacks `fitq2_order`."""
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)
    for families in (("glmf",), ("qwen4moe",), ("nemochonk",), ("hy4", "qwen4moe"),
                     ("glm", "glmf", "hy4", "qwen4moe", "nemochonk")):
        programs = module["programs"](families=families, input_dtype="bf16")
        policies = module["row_policies"](families)
        by_name = {p[0]: p for p in programs}
        assert len(by_name) == len(programs)
        fitq_ks, natural_ks = set(), set()
        for policy in policies:
            k = policy["input_features"]
            if policy["codebook"].startswith("fitq_"):
                fitq_ks.add(k)
                expected = f"trellis_input_k{k}_bf16_fitq2"
                assert policy["native_input"] == expected, (families, policy)
                op, params, compile_fn = by_name[expected][1:]
                assert op == "trellis_input" and params["fitq2_order"] is True
                assert params["features"] == k and params["output_dtype"] == "bf16"
                assert compile_fn() == params
            else:
                natural_ks.add(k)
                expected = f"trellis_input_k{k}_bf16"
                assert policy["native_input"] == expected, (families, policy)
                op, params, compile_fn = by_name[expected][1:]
                assert op == "trellis_input" and "fitq2_order" not in params
                assert params["features"] == k and params["output_dtype"] == "bf16"
                assert compile_fn() == params
        assert fitq_ks and (fitq_ks & natural_ks) == fitq_ks

    # Fail-closed when SparkInfer's compile_trellis_input_aot does not accept `fitq2_order`.
    def legacy_compile_trellis_input_aot(*, features, input_dtype="bf16", max_rows=4096,
                                         output_dtype="f16", groups=1, live_rows=False):
        return dict(features=features, input_dtype=input_dtype, max_rows=max_rows,
                    output_dtype=output_dtype, groups=groups, live_rows=live_rows)

    sys.modules["b12x.integration.cuteafd.trellis_transform"].compile_trellis_input_aot = legacy_compile_trellis_input_aot
    for family in ("glmf", "qwen4moe", "nemochonk", "glimmer"):
        with pytest.raises(ValueError, match="fitq2_order"):
            module["programs"](families=(family,), input_dtype="bf16")
    # Non-FITQ families do not need `fitq2_order` and continue to export cleanly.
    assert module["programs"](families=("kimik3", "glm", "hy4", "v41"), input_dtype="bf16")


def test_pinned_sparkinfer_trellis_input_emits_k_order_fitq2():
    """Pinned SparkInfer's `compile_trellis_input_aot` exposes `fitq2_order=False` and stamps
    `geometry['k_order'] = 'fitq2'` iff `fitq2_order` is enabled."""
    src = Path(os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR", ROOT / "third_party/sparkinfer"))
    tt = src / "b12x/integration/cuteafd/trellis_transform.py"
    if not tt.is_file():
        pytest.skip("pinned SparkInfer submodule not checked out")
    text = tt.read_text(encoding="utf-8")
    tree = ast.parse(text)
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "compile_trellis_input_aot"
    )
    kw_names = [a.arg for a in fn.args.kwonlyargs]
    assert "fitq2_order" in kw_names
    idx = kw_names.index("fitq2_order")
    assert ast.literal_eval(fn.args.kw_defaults[idx]) is False
    assert 'g["k_order"] = "fitq2"' in text


def test_fitq_weight_readers_use_fixed_abi_including_live(monkeypatch):
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)
    families = ("glmf", "qwen4moe")
    programs = module["programs"](families=families, input_dtype="bf16")
    programs += module["glmf_fused_k8_live_programs"](families=families)
    work = [("dense_trellis_k6", *item) for item in programs]
    manifest = {}
    module["bind_fitq_abi"](work, manifest)
    assert manifest == {"fitq_abi": 1}
    specialized = set()
    for _, stem, op, params, compile_program in work:
        if "fitq_" not in stem or op.startswith("trellis_input"):
            assert "fitq_abi" not in params
            continue
        assert "fitq_srow_bytes" not in params
        assert {**compile_program(), "fitq_abi": 1} == params
        specialized.add((op, stem.endswith("_live")))
    assert {("trellis_linear", False), ("trellis_linear_fused", True),
            ("trellis_linear_fitq_h128_a8", False)} <= specialized

    def legacy_compiler(*, fitq_srow_bytes=2):
        raise AssertionError("must reject before compilation")

    with pytest.raises(ValueError, match="legacy SparkInfer"):
        module["bind_fitq_abi"]([
            ("dense_trellis_k6", "old", "trellis_linear", {"codebook": "fitq_t4"}, legacy_compiler),
        ], {})

def test_glmf_fitq_a8_prefill_programs_follow_the_pinned_tree(monkeypatch):
    families = _glmf_build(monkeypatch)
    exact = _fitq_exporter(monkeypatch, True, fused=True)
    base_programs = exact["programs"](families=families, input_dtype="bf16")
    base_policies = exact["row_policies"](families)
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True)
    programs = module["programs"](families=families, input_dtype="bf16")
    policies = module["row_policies"](families)
    # A8 only adds programs and one FITQ policy key: every existing export and every non-FITQ
    # policy is unchanged, and the fused K8 live twins do not move.
    assert [p[:3] for p in programs if not p[0].endswith("_a8")] == [p[:3] for p in base_programs]
    assert [{k: v for k, v in p.items() if k != "a8_program"} for p in policies] == base_policies
    assert not [p for p in policies if not p["codebook"].startswith("fitq") and "a8_program" in p]
    assert [p[:3] for p in module["glmf_fused_k8_live_programs"](families=families)] == \
        [p[:3] for p in exact["glmf_fused_k8_live_programs"](families=families)]
    by_name = {p[0]: p for p in programs}
    fitq = [p for p in policies if p["codebook"].startswith("fitq")]
    assert fitq and {p["shape"] for p in fitq if "a8_program" not in p} == {"glmf_lm_head"}
    for policy in fitq:
        if policy["shape"] == "glmf_lm_head":
            continue
        stem = policy["native_program"]
        assert policy["a8_program"] == stem + "_a8"
        params = dict(input_features=policy["input_features"], output_features=policy["output_features"],
                      bits=policy.get("bits", 6), codebook=policy["codebook"],
                      sharded_side=policy["sharded_side"], max_rows=4096, input_dtype="bf16")
        assert by_name[stem + "_a8"][1:3] == ("trellis_linear_fitq_h128_a8", params)
    names = [p[0] for p in programs if p[0].endswith("_a8")]
    assert len(names) == len(set(names)) == 2 * 18


def test_dense_export_takes_the_int8_decode_flag(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    for folder in ("aot", "lib"):
        monkeypatch.syspath_prepend(str(tools / folder))
    spec = importlib.util.spec_from_file_location("int8_decode_export_b12x_dsv4_aot", tools / "aot/export_b12x_dsv4_aot.py")
    dense = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, dense)
    spec.loader.exec_module(dense)
    assert dense.parse_args(["--output-dir", "/unused", "--fitq-a8-decode"]).fitq_a8_decode


def test_int8_decode_needs_every_stacked_program(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    monkeypatch.delitem(sys.modules, "_pinned_sparkinfer", raising=False)
    spec = importlib.util.spec_from_file_location("stack_capabilities", ROOT / "python/tools/lib/_sparkinfer_capabilities.py")
    caps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caps)
    root = tmp_path / "b12x" / "integration" / "cuteafd"
    root.mkdir(parents=True)
    programs = [("trellis_linear.py", "trellis_linear_a8_decode_prequant"), ("trellis_linear.py", "trellis_linear_a8_decode_stacked"),
                ("trellis_transform.py", "trellis_output_stacked"), ("qwen4moe_split.py", "qwen4moe_shared_act_joined")]

    def write(items):
        for file in {file for file, _ in programs}:
            (root / file).write_text("".join(f"def compile_{name}_aot():\n    pass\n" for f, name in items if f == file))

    write(programs)
    assert caps.supports_fitq_a8_decode(tmp_path)
    for missing in programs:
        write([item for item in programs if item != missing])
        assert not caps.supports_fitq_a8_decode(tmp_path), missing
    write(programs)
    (root / "qwen4moe_split.py").unlink()
    assert not caps.supports_fitq_a8_decode(tmp_path)


def test_fitq_int8_decode_live_capability_probe(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    monkeypatch.delitem(sys.modules, "_pinned_sparkinfer", raising=False)
    spec = importlib.util.spec_from_file_location("stack_live_caps", ROOT / "python/tools/lib/_sparkinfer_capabilities.py")
    caps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caps)
    root = tmp_path / "b12x" / "integration" / "cuteafd"
    root.mkdir(parents=True)
    fns = [
        ("trellis_linear.py", "compile_trellis_input_a8_decode_aot"),
        ("trellis_linear.py", "compile_trellis_linear_a8_decode_prequant_aot"),
        ("trellis_linear.py", "compile_trellis_linear_a8_decode_stacked_aot"),
        ("trellis_transform.py", "compile_trellis_output_stacked_aot"),
        ("qwen4moe_split.py", "compile_qwen4moe_shared_act_joined_aot"),
    ]

    def write(live_enabled):
        for filename in {f for f, _ in fns}:
            lines = []
            for f, fn in fns:
                if f != filename:
                    continue
                sig = "(*, live_rows: bool = False)" if (f, fn) in live_enabled else "()"
                lines.append(f"def {fn}{sig}:\n    pass\n")
            (root / filename).write_text("".join(lines), encoding="utf-8")

    write(set(fns))
    assert caps.supports_fitq_a8_decode_live(tmp_path)
    caps.require_fitq_a8_decode_live(tmp_path, revision="test")
    for missing in fns:
        write(set(fns) - {missing})
        assert not caps.supports_fitq_a8_decode_live(tmp_path), missing
        with pytest.raises(ValueError, match="dense FITQ INT8 decode live_rows"):
            caps.require_fitq_a8_decode_live(tmp_path, revision="test")
    write(set(fns))
    (root / "trellis_transform.py").unlink()
    assert not caps.supports_fitq_a8_decode_live(tmp_path)
    # Smoke-check the real checkout when present without tying the test to a specific pin.
    sparkinfer = ROOT / "third_party" / "sparkinfer"
    if (sparkinfer / "b12x" / "integration" / "cuteafd" / "trellis_linear.py").is_file():
        assert isinstance(caps.supports_fitq_a8_decode_live(sparkinfer), bool)


def test_fitq_int8_decode_live_exports_cover_qwen4moe_and_glimmer_and_keep_exact_indices(monkeypatch):
    module = _fitq_exporter(monkeypatch, True, a8=True)
    caps = module["row_policies"].__globals__["_sparkinfer_capabilities_module"]()
    caps.require_fitq_a8_decode = lambda: None
    api = sys.modules["b12x.integration.cuteafd.trellis_linear"]
    same = lambda **params: params
    api.compile_trellis_linear_a8_decode_prequant_aot = api.compile_trellis_input_a8_decode_aot = same
    api.compile_trellis_linear_a8_decode_stacked_aot = same
    split = SimpleNamespace(compile_qwen4moe_shared_act_joined_aot=same)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_split", split)
    transform = sys.modules["b12x.integration.cuteafd.trellis_transform"]
    monkeypatch.setattr(transform, "compile_trellis_output_stacked_aot", same, raising=False)

    # 1. Pre-#1147 SparkInfer pin (supports_fitq_a8_decode_live=False): zero *_live twins appended.
    caps.supports_fitq_a8_decode_live = lambda source=None: False
    families = ("qwen4moe",)
    work_old = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
    manifest_old = {"row_policies": module["row_policies"](families)}
    module["add_fitq_a8_decode"](work_old, manifest_old, families, live_families=("qwen4moe",))
    assert not any(stem.endswith("_live") for _, stem, *_ in work_old)

    # 2. #1147 SparkInfer pin (supports_fitq_a8_decode_live=True): exact prefix unchanged,
    #    all 29 Qwen4 MoE dense INT8 decode *_live twins appended (6 inputs + 14 cores + 2 own
    #    stacked inputs + 4 stacked cores + 2 stacked outputs + 1 joined shared_act).
    caps.supports_fitq_a8_decode_live = lambda source=None: True
    work = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
    manifest = {"row_policies": module["row_policies"](families)}
    module["add_fitq_a8_decode"](work, manifest, families, live_families=("qwen4moe",))
    assert [(f, s, o, p) for f, s, o, p, _ in work[:len(work_old)]] == [
        (f, s, o, p) for f, s, o, p, _ in work_old
    ], "exact entries and indices must stay byte-identical"
    added_live = work[len(work_old):]
    assert len(added_live) == 29
    assert len({s for _, s, *_ in added_live}) == 29
    assert all(s.endswith("_live") and p.get("live_rows") is True for _, s, _, p, _ in added_live)
    exact_by_stem = {s: (o, p) for _, s, o, p, _ in work_old}
    for _, stem, op, params, compile_fn in added_live:
        base_stem = stem.removesuffix("_live")
        assert base_stem in exact_by_stem, stem
        base_op, base_params = exact_by_stem[base_stem]
        assert op == base_op and params == {**base_params, "live_rows": True}
        assert compile_fn() == params
    assert any(s == "qwen4moe_shared_act_joined_live" for _, s, *_ in added_live)
    assert any(s == "trellis_output_qwen4moe_qkv_index_live" for _, s, *_ in added_live)
    assert any(s == "trellis_output_qwen4moe_shared_gate_up_live" for _, s, *_ in added_live)
    module["bind_fitq_abi"](work, manifest)
    live_linears = [
        (s, p) for _, s, o, p, _ in work[len(work_old):] if o.startswith("trellis_linear")
    ]
    assert len(live_linears) == 18  # 14 prequant + 4 stacked
    assert all(p.get("fitq_abi") == 1 for _, p in live_linears)

    # 3. Combined qwen4moe + glimmer build with live_families=("glimmer",):
    #    Glimmer's 10 unstacked input *_live twins inherit exact combined owners (K=2048 -> N=8192,
    #    K=4096 -> N=6656, K=6656 -> N=19968) and counter_owner parity matches exact entries.
    comb_families = ("qwen4moe", "glimmer")
    comb_work = [("dense_trellis_k6", *item) for item in module["programs"](families=comb_families, input_dtype="bf16")]
    comb_manifest = {"row_policies": module["row_policies"](comb_families)}
    module["add_fitq_a8_decode"](
        comb_work, comb_manifest, comb_families,
        a8_families=("qwen4moe", "glimmer"), live_families=("glimmer",),
    )
    comb_live = {s: (o, p) for _, s, o, p, _ in comb_work if s.endswith("_live")}
    comb_exact = {s: (o, p) for _, s, o, p, _ in comb_work if not s.endswith("_live")}
    # Glimmer adds 4 stack inputs, 4 stacked cores and 2 codebook-independent outputs.
    assert len(comb_live) == 40
    assert not any("qwen4moe" in stem for stem in comb_live)
    for stack in comb_manifest["a8_decode_stacks"]:
        if stack["output_program"].startswith("trellis_output_glimmer_"):
            for key in ("input_program", "core_program", "output_program"):
                assert stack[key] + "_live" in comb_live
    assert comb_live["trellis_input_k2048_fitq_q4k6_a8_decode_live"][1]["output_features"] == 8192
    assert comb_live["trellis_input_k4096_fitq_q4k6_a8_decode_live"][1]["output_features"] == 6656
    assert comb_live["trellis_glimmer_o_tp2_fitq_q4k6_a8_decode_live"][1]["counter_owner"] is False
    for stem, (op, params) in comb_live.items():
        base_op, base_params = comb_exact[stem.removesuffix("_live")]
        assert op == base_op and params == {**base_params, "live_rows": True}


def test_a_build_of_all_families_has_the_int8_decode_programs_of_each(monkeypatch):
    """Families share geometries under the name and codebooks of the first one: none may lose programs to another."""
    module = _fitq_exporter(monkeypatch, True, a8=True)
    caps = module["row_policies"].__globals__["_sparkinfer_capabilities_module"]()
    caps.require_fitq_a8_decode = lambda: None
    api = sys.modules["b12x.integration.cuteafd.trellis_linear"]
    same = lambda **params: params
    api.compile_trellis_linear_a8_decode_prequant_aot = api.compile_trellis_input_a8_decode_aot = same
    api.compile_trellis_linear_a8_decode_stacked_aot = same
    split = SimpleNamespace(compile_qwen4moe_shared_act_joined_aot=same)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_split", split)
    transform = sys.modules["b12x.integration.cuteafd.trellis_transform"]
    monkeypatch.setattr(transform, "compile_trellis_output_stacked_aot", same, raising=False)

    def decode(families):
        manifest = {"row_policies": module["row_policies"](families)}
        module["add_fitq_a8_decode"]([], manifest, families)
        matrices = {(p["input_features"], p["output_features"], p["sharded_side"], p.get("bits", 6), p["codebook"])
                    for p in manifest["row_policies"] if "a8_decode_program" in p}
        # GLM Flash and Ling share the KDA pair. The runtime looks up stacks by geometry and code.
        stacks = {(s["input_features"], tuple(s["output_widths"]), s["bits"], s["codebook"])
                  for s in manifest["a8_decode_stacks"]}
        assert len(stacks) == len(manifest["a8_decode_stacks"])
        return matrices, stacks

    # The order of `CUTEAFD_DENSE_TRELLIS_FAMILIES`, and the reverse.
    order = ("glm54", "glmf", "hy4f", "ling33", "qwen4moe", "nemochonk", "glimmer", "v41_fitq")
    assert set(order) == set(module["FITQ_A8_DECODE_FAMILIES"])
    alone = {family: decode((family,)) for family in order}
    for families in (order, order[::-1]):
        matrices, stacks = decode(families)
        for family, (own, own_stacks) in alone.items():
            assert own and own <= matrices, (family, sorted(own - matrices))
            assert own_stacks <= stacks, (family, sorted(own_stacks - stacks))
        assert matrices == set().union(*(own for own, _ in alone.values()))
        assert stacks == set().union(*(own for _, own in alone.values()))


def test_a_later_family_changes_no_int8_decode_program_of_the_earlier_ones(monkeypatch):
    """The widest matrix with an input owns its arrival counters, so a new family with a wider one could move another
    family's program to other routes, in every build that has both (#1258)."""
    module = _fitq_exporter(monkeypatch, True, a8=True)
    caps = module["row_policies"].__globals__["_sparkinfer_capabilities_module"]()
    caps.require_fitq_a8_decode = lambda: None
    api = sys.modules["b12x.integration.cuteafd.trellis_linear"]
    same = lambda **params: params
    api.compile_trellis_linear_a8_decode_prequant_aot = api.compile_trellis_input_a8_decode_aot = same
    api.compile_trellis_linear_a8_decode_stacked_aot = same
    split = SimpleNamespace(compile_qwen4moe_shared_act_joined_aot=same)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_split", split)
    transform = sys.modules["b12x.integration.cuteafd.trellis_transform"]
    monkeypatch.setattr(transform, "compile_trellis_output_stacked_aot", same, raising=False)

    def decode(families):
        module["add_fitq_a8_decode"](work := [], {"row_policies": module["row_policies"](families)}, families)
        return {stem: params for _, stem, _, params, _ in work}

    order = module["A8_DECODE_COUNTER_ORDER"]
    assert order[0] == ("qwen4moe", "glimmer", "nemochonk", "glmf", "hy4f"), "a new family has a group of its own at the end"
    assert sorted(sum(order, ())) == sorted(module["FITQ_A8_DECODE_FAMILIES"])
    for n in range(1, len(order)):
        earlier, later = sum(order[:n], ()), sum(order[n:], ())
        for families in (earlier, *((family,) for family in earlier)):
            without, both = decode(families), decode((*families, *later))
            assert without and without.items() <= both.items(), families
            # In front of them in the build, a later family may give a shared matrix its name, and nothing else.
            programs = lambda work: {json.dumps(params, sort_keys=True) for params in work.values()}
            assert programs(without) <= programs(decode((*later, *families))), families
            # Every input step has one owner, of the size that the step was compiled for.
            steps = [p for p in both.values() if "codebook" in p and not {"bits", "output_widths"} & p.keys()]
            owners = [p for p in both.values() if p.get("counter_owner")]
            for step in steps:
                widths = {p.get("output_features") or sum(p["output_widths"]) for p in owners
                          if (p["input_features"], p["codebook"]) == (step["input_features"], step["codebook"])}
                assert step["output_features"] in widths, step
    # Alone, GLM-5.4 has the counters of its own widest matrices.
    alone = decode(("glm54",))
    assert alone["trellis_input_k8192_fitq_q4k6_a8_decode"]["output_features"] == 6144
    assert alone["trellis_glm54_o_tp2_fitq_q4k6_a8_decode"]["counter_owner"]


def test_fitq_int8_decode_adds_input_steps_cores_and_stacks_for_selected_and_default_families(monkeypatch):
    module = _fitq_exporter(monkeypatch, True, a8=True)
    caps = module["row_policies"].__globals__["_sparkinfer_capabilities_module"]()
    caps.require_fitq_a8_decode = lambda: None
    api = sys.modules["b12x.integration.cuteafd.trellis_linear"]
    same = lambda **params: params
    api.compile_trellis_linear_a8_decode_prequant_aot = api.compile_trellis_input_a8_decode_aot = same
    api.compile_trellis_linear_a8_decode_stacked_aot = same
    split = SimpleNamespace(compile_qwen4moe_shared_act_joined_aot=same)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_split", split)
    transform = sys.modules["b12x.integration.cuteafd.trellis_transform"]
    monkeypatch.setattr(transform, "compile_trellis_output_stacked_aot", same, raising=False)
    families = ("glmf", "qwen4moe")
    work = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
    manifest = {"row_policies": module["row_policies"](families)}
    exact_work, exact_policies = list(work), json.loads(json.dumps(manifest["row_policies"]))
    # Explicit narrowing to a8_families=("qwen4moe",) exports Qwen4 MoE alone in a combined build.
    module["add_fitq_a8_decode"](work, manifest, families, a8_families=("qwen4moe",))
    added = work[len(exact_work):]
    assert work[:len(exact_work)] == exact_work
    stacks = manifest["a8_decode_stacks"]
    stacked = {item[1]: item for item in added if item[2] in ("trellis_linear_fitq_a8_decode_stacked", "trellis_output_stacked",
                                                              "qwen4moe_shared_act_joined")}
    own_steps = {s["input_program"] for s in stacks if s["input_owner"] == sum(s["output_widths"])}
    # Gate and up share the input step of K2048; the attention's four matrices have counters, so a step of their own.
    assert sorted((s["stack"], s["codebook"], s["bits"], s["input_owner"], s["output_widths"]) for s in stacks) == [
        ("qkv_index", "fitq_plain8", 8, 9856, [8192, 512, 512, 640]), ("qkv_index", "fitq_q4k6", 6, 9856, [8192, 512, 512, 640]),
        ("shared_gate_up", "fitq_plain8", 8, 8192, [512, 512]), ("shared_gate_up", "fitq_q4k6", 6, 8192, [512, 512])]
    assert set(stacked) == {s[key] for s in stacks for key in ("core_program", "output_program")} | {"qwen4moe_shared_act_joined"}
    assert {s["input_program"] for s in stacks} <= {item[1] for item in added}
    for s in stacks:
        params = dict(input_features=2048, output_widths=tuple(s["output_widths"]), codebook=s["codebook"], max_rows=64,
                      counter_owner=s["stack"] == "qkv_index")
        assert stacked[s["core_program"]][3] == params == stacked[s["core_program"]][4]()
        assert stacked[s["output_program"]][3] == dict(widths=tuple(s["output_widths"]), max_rows=64)
    without = {"row_policies": module["row_policies"](("glmf",))}
    module["add_fitq_a8_decode"]([], without, ("glmf",), a8_families=("qwen4moe",))
    assert without["a8_decode_stacks"] == [], "excluded families stack nothing"
    added = [item for item in added if item[1] not in stacked and item[1] not in own_steps]
    assert [{k: v for k, v in p.items() if not k.startswith("a8_decode_")} for p in manifest["row_policies"]] == exact_policies
    named = {p["a8_decode_program"]: p for p in manifest["row_policies"] if "a8_decode_program" in p}
    inputs = {item[1]: item for item in added if item[2] == "trellis_input_fitq_a8_decode"}
    cores = [item for item in added if item[2] == "trellis_linear_fitq_a8_decode_prequant"]
    assert len(added) == len(inputs) + len(cores) == len({item[1] for item in added})
    assert set(named) == {item[1] for item in cores} and len(cores) == len(named)
    key, shapes_for = module["_key"], module["shapes_for"]
    qwen = {key(item) for item in shapes_for(("qwen4moe",)) if not item[0].endswith("_lm_head")}
    expected = {(item[0], module["_bits"](item)) for item in shapes_for(families) if key(item) in qwen}
    assert {(p["shape"], p.get("bits", 6)) for p in named.values()} == expected, "Qwen4 MoE's projections but the head"
    without = dict(row_policies=module["row_policies"](("glmf",)))
    glmf = [("dense_trellis_k6", *item) for item in module["programs"](families=("glmf",), input_dtype="bf16")]
    before = list(glmf)
    module["add_fitq_a8_decode"](glmf, without, ("glmf",), a8_families=("qwen4moe",))
    assert glmf == before and not any("a8_decode_program" in p for p in without["row_policies"]), "excluded family untouched"
    # Default (a8_families=None) exports every FITQ 2.0 family in FITQ_A8_DECODE_FAMILIES (#1221), including glmf.
    glmf_default_manifest = dict(row_policies=module["row_policies"](("glmf",)))
    glmf_default_work = [("dense_trellis_k6", *item) for item in module["programs"](families=("glmf",), input_dtype="bf16")]
    glmf_before = len(glmf_default_work)
    module["add_fitq_a8_decode"](glmf_default_work, glmf_default_manifest, ("glmf",))
    assert len(glmf_default_work) > glmf_before
    assert len(glmf_default_manifest["a8_decode_stacks"]) == 12
    readers = {stem: [p for p in named.values() if p["a8_decode_input"] == stem] for stem in inputs}
    assert sum(map(len, readers.values())) == len(named), "every core names an exported input step"
    for stem, (_, _, _, params, compile_program) in inputs.items():
        assert compile_program() == params and readers[stem]
        assert {(p["input_features"], p["codebook"]) for p in readers[stem]} == {(params["input_features"], params["codebook"])}
        assert params["output_features"] == max(p["output_features"] for p in readers[stem]) and params["max_rows"] == 64
    for _, stem, op, params, compile_program in cores:
        policy = named[stem]
        assert policy["codebook"].startswith("fitq") and stem == policy["native_program"] + "_a8_decode"
        assert compile_program() == params
        assert params == dict(input_features=policy["input_features"], output_features=policy["output_features"],
                              bits=policy.get("bits", 6), codebook=policy["codebook"], sharded_side=policy["sharded_side"],
                              max_rows=64, input_dtype="bf16",
                              counter_owner=inputs[policy["a8_decode_input"]][3]["output_features"] == policy["output_features"])
    module["bind_fitq_abi"](work, manifest)
    bound = {item[1]: item[3].get("fitq_abi") for item in work[len(exact_work):]}
    assert {stem for stem, abi in bound.items() if abi == 1} == {item[1] for item in cores} | {s["core_program"] for s in stacks}, \
        "cores read the checkpoint's row scales"

    # Default (a8_families=None) on glimmer adds Muse-Glimmer's 20 #1111 prequant cores + 10 input steps plus planar stacks
    # (K in {2048, 4096, 6656, 9984, 19968}; K=6656 owner N=19968).
    glimmer_work = [("dense_trellis_k6", *item) for item in module["programs"](families=("glimmer",), input_dtype="bf16")]
    glimmer_manifest = {"row_policies": module["row_policies"](("glimmer",))}
    glimmer_exact = list(glimmer_work)
    module["add_fitq_a8_decode"](glimmer_work, glimmer_manifest, ("glimmer",))
    g_added = glimmer_work[len(glimmer_exact):]
    g_inputs = {item[1]: item for item in g_added if item[2] == "trellis_input_fitq_a8_decode"}
    g_cores = [item for item in g_added if item[2] == "trellis_linear_fitq_a8_decode_prequant"]
    g_stacks = glimmer_manifest["a8_decode_stacks"]
    assert len(g_inputs) == 14 and len(g_cores) == 20
    assert len(g_stacks) == 4
    assert {(s["stack"], s["codebook"]) for s in g_stacks} == {
        (name, book) for name in ("qkv_gate", "qkv_gate_tp2") for book in ("fitq_q4k6", "fitq_plain8")
    }
    for stack in g_stacks:
        assert stack["planar"] is True
        assert g_inputs[stack["input_program"]][3]["output_features"] == sum(stack["output_widths"])
    assert g_inputs["trellis_input_k6656_fitq_q4k6_a8_decode"][3]["output_features"] == 19968
    module["bind_fitq_abi"](glimmer_work, glimmer_manifest)
    g_bound = {item[1]: item[3].get("fitq_abi") for item in glimmer_work[len(glimmer_exact):]}
    assert {stem for stem, abi in g_bound.items() if abi == 1} == (
        {item[1] for item in g_cores} | {s["core_program"] for s in g_stacks}
    )


QWEN4MOE_GEOMETRIES = {(2048, 8192, 1), (2048, 4096, 1), (4096, 2048, 1), (2048, 512, 1), (2048, 640, 1),
                       (512, 2048, 1), (2048, 248320, 1)}


def test_qwen4moe_core_shapes_and_f32_head(monkeypatch):
    module = load_exporter(monkeypatch)
    shapes = module["QWEN4MOE_SHAPES"]
    # The seven whole (side-1) geometries of the #607 keep-list, K6 plus K8 siblings.
    assert {item[1:4] for item in shapes} == QWEN4MOE_GEOMETRIES
    assert all(k % 128 == n % 128 == 0 for _, k, n, _ in shapes)
    assert {module["_key"](item) for item in module["shapes_for"](("qwen4moe",))} == \
        {(*geometry, *(() if bits == 6 else (8,))) for geometry in QWEN4MOE_GEOMETRIES for bits in (6, 8)}
    # The vocabulary head emits FP32 logits; every other projection BF16.
    assert [item[0] for item in shapes if module["output_dtype"](*item[1:4]) == "f32"] == ["qwen4moe_lm_head"]


@pytest.mark.parametrize("fused,a8", [(False, False), (True, True)])
def test_qwen4moe_fitq_cores_cover_every_geometry_in_any_build(monkeypatch, fused, a8):
    """FITQ t6/plain8 cores (and A8 prefill except the head) exist for every Qwen4 MoE
    geometry, also where another family's name owns the geometry in a combined build
    (glm_q_b_tp2 = qkv, glmf_shared_* = gdn_z/o), and adding qwen4moe changes no other export."""
    glmf_build = _glmf_build(monkeypatch)
    without = _fitq_exporter(monkeypatch, False)
    module = _fitq_exporter(monkeypatch, True, fused=fused, a8=a8)
    base = module["programs"](families=glmf_build, input_dtype="bf16")
    base_policies = module["row_policies"](glmf_build)
    for families in (("qwen4moe",), glmf_build + ("qwen4moe",)):
        programs = module["programs"](families=families, input_dtype="bf16")
        policies = module["row_policies"](families)
        names = {p[0] for p in programs}
        if families != ("qwen4moe",):
            # Every existing export and policy is kept in order; the additions are Qwen4 MoE
            # shapes or FITQ cores on a geometry Qwen4 MoE shares with another family.
            base_names = {p[0] for p in base}
            assert [p[:3] for p in programs if p[0] in base_names] == [p[:3] for p in base]
            assert [p for p in policies if p in base_policies] == base_policies
            assert all(p["shape"].startswith("qwen4moe_") or p["codebook"].startswith("fitq")
                       and (p["input_features"], p["output_features"], p["sharded_side"]) in QWEN4MOE_GEOMETRIES
                       for p in policies if p not in base_policies)
        feedback = [p for p in policies if p["shape"] == "qwen4moe_mtp_fc"]
        assert [(p.get("bits", 6), p["codebook"]) for p in feedback] == [(6, "fitq_q4k6"), (8, "fitq_plain8")]
        for fc in feedback:
            assert (fc["input_features"], fc["output_features"], fc["sharded_side"]) == (2048, 2048, 1)
            assert fc["native_program"] in names
            assert ("a8_program" in fc) == a8
            assert not a8 or fc["a8_program"] in names
            assert ("fused_program" in fc) == (fused and fc["codebook"] == "fitq_plain8")
            assert "fused_program" not in fc or fc["fused_program"] in names
        for geometry in QWEN4MOE_GEOMETRIES:
            for bits, code in ((6, "fitq_q4k6"), (8, "fitq_plain8")):
                rows = [p for p in policies if (p["input_features"], p["output_features"], p["sharded_side"]) == geometry
                        and p.get("bits", 6) == bits]
                assert {p["codebook"] for p in rows} == {"mcg", "mul1", code}, (families, geometry, bits)
                (fitq,) = [p for p in rows if p["codebook"] == code]
                assert fitq["native_program"] in names
                assert ("a8_program" in fitq) == (a8 and geometry[1] != 248320), fitq
                assert "a8_program" not in fitq or fitq["a8_program"] in names
                assert ("fused_program" in fitq) == (fused and bits == 8), fitq
        keys = [(p["input_features"], p["output_features"], p["sharded_side"], p["codebook"], p.get("bits", 6))
                for p in policies]
        assert len(keys) == len(set(keys))
        # Without a FITQ-capable pinned tree, Qwen4 MoE cores export MCG and MUL1 only.
        assert not [p for p in without["row_policies"](families) if p["codebook"].startswith("fitq")
                    and (p["input_features"], p["output_features"], p["sharded_side"]) in QWEN4MOE_GEOMETRIES
                    and families == ("qwen4moe",)]


@pytest.mark.parametrize("probe,families,kwargs", [
    ("supports_dense_fitq", ("qwen4moe",), {}),
    ("supports_dense_fitq_q4k6", ("qwen4moe",), {}),
    ("supports_fused_fitq", ("qwen4moe",), {}),
    ("supports_fitq_a8", ("qwen4moe",), {}),
    ("supports_v41_mul1_decode", ("v41",), {"arch": 120}),
])
def test_a_missing_capability_probe_is_an_error_and_drops_no_program(monkeypatch, probe, families, kwargs):
    """A probe that was renamed or moved must not read as "the pinned tree lacks this": the export would succeed
    without the programs behind it."""
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)
    module["programs"](families=families, input_dtype="bf16", **kwargs)
    monkeypatch.delattr(sys.modules["_sparkinfer_capabilities"], probe)
    with pytest.raises(AttributeError, match=f"_sparkinfer_capabilities .* has no capability probe {probe};"):
        module["programs"](families=families, input_dtype="bf16", **kwargs)


def test_missing_fitq_a8_decode_live_probe_raises_attribute_error(monkeypatch):
    """Deleting `supports_fitq_a8_decode_live` fails closed rather than silently dropping `*_live` twins."""
    module = _fitq_exporter(monkeypatch, True, a8=True)
    caps = module["row_policies"].__globals__["_sparkinfer_capabilities_module"]()
    caps.require_fitq_a8_decode = lambda: None
    api = sys.modules["b12x.integration.cuteafd.trellis_linear"]
    same = lambda **params: params
    api.compile_trellis_linear_a8_decode_prequant_aot = api.compile_trellis_input_a8_decode_aot = same
    api.compile_trellis_linear_a8_decode_stacked_aot = same
    monkeypatch.setitem(
        sys.modules,
        "b12x.integration.cuteafd.qwen4moe_split",
        SimpleNamespace(compile_qwen4moe_shared_act_joined_aot=same),
    )
    monkeypatch.setattr(
        sys.modules["b12x.integration.cuteafd.trellis_transform"],
        "compile_trellis_output_stacked_aot",
        same,
        raising=False,
    )
    monkeypatch.delattr(caps, "supports_fitq_a8_decode_live")
    work = [("dense_trellis_k6", *item) for item in module["programs"](families=("glimmer",), input_dtype="bf16")]
    manifest = {"row_policies": module["row_policies"](("glimmer",))}
    with pytest.raises(
        AttributeError,
        match="_sparkinfer_capabilities .* has no capability probe supports_fitq_a8_decode_live;",
    ):
        module["add_fitq_a8_decode"](
            work, manifest, ("glimmer",), a8_families=("glimmer",), live_families=("glimmer",)
        )


def test_the_exporter_asks_only_for_probes_that_exist():
    """Every probe name the exporter passes to `_probed` is a function of `_sparkinfer_capabilities.py`."""
    import ast
    asked = {node.args[0].value for node in ast.walk(ast.parse(EXPORTER.read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_probed"}
    probes = ast.parse((ROOT / "python/tools/lib/_sparkinfer_capabilities.py").read_text(encoding="utf-8"))
    assert asked == {"supports_dense_fitq", "supports_dense_fitq_q4k6", "supports_fused_fitq", "supports_fitq_a8",
                     "supports_fitq_a8_decode_live", "supports_v41_core", "supports_v41_mul1_decode",
                     "supports_mul1_prefill"}
    assert asked <= {node.name for node in probes.body if isinstance(node, ast.FunctionDef)}


def test_the_shape_hook_takes_codebooks_from_one_build(monkeypatch):
    """A caller of the explicit-shape hook names its build and gets every program of it (review #3272)."""
    module = _fitq_exporter(monkeypatch, True, fused=True, a8=True)
    shapes, shared = module["shapes_for"](("glmf",)), module["shared_codebooks"](("glmf",))
    programs = module["programs_for_shapes"](shapes, input_dtype="bf16", families=("glmf",))
    assert [p[:3] for p in programs] == [p[:3] for p in module["programs"](families=("glmf",), input_dtype="bf16")]
    assert not any("rotation" in p[2] or "prerotated" in p[2] for p in programs)
    with pytest.raises(TypeError, match="shared"):
        module["programs_for_shapes"](shapes, input_dtype="bf16", shared=shared)
    assert module["fitq_a8_programs"](shapes, shared)


@pytest.mark.parametrize("fitq", [False, True])
def test_shared_geometries_export_every_selected_familys_codebooks(monkeypatch, fitq):
    """Review #2008: `shapes_for` keeps the first family's name per geometry, so the owner
    must export the union of every selected family's codebooks (a hy4 + qwen4moe build
    keeps `hy4_q_b_dsa_tp2`, MUL1 only on its own, for the Qwen4 MoE qkv that needs MCG),
    in every pairwise order, with a program behind every policy."""
    module = _fitq_exporter(monkeypatch, fitq, fused=fitq, a8=fitq)
    families = [f for f in module["FAMILY_SHAPES"] if f != "ergo"]
    assert ("qwen4moe_qkv", 2048, 8192, 1) in module["QWEN4MOE_SHAPES"]
    assert ("hy4_q_b_dsa_tp2", 2048, 8192, 1) in module["FAMILY_SHAPES"]["hy4"]
    for first in families:
        for second in families:
            if first == second:
                continue
            build = (first, second)
            policies = module["row_policies"](build)
            names = {p[0] for p in module["programs"](families=build, input_dtype="bf16")}
            exported = {}
            for p in policies:
                key = (p["input_features"], p["output_features"], p["sharded_side"], p.get("bits", 6))
                exported.setdefault(key, set()).add(p["codebook"])
                assert p["native_program"] in names, (build, p["native_program"])
                for field in ("fused_program", "a8_program"):
                    assert field not in p or p[field] in names, (build, p[field])
            for family in build:
                for item in module["shapes_for"]((family,)):
                    bits = module["_bits"](item)
                    own = set(module["_codebooks"](item[0], bits))
                    assert own <= exported.get((*item[1:4], bits), set()), (build, item, own)
    rows = module["row_policies"](("hy4", "qwen4moe"))
    qkv = {p["codebook"] for p in rows if (p["input_features"], p["output_features"]) == (2048, 8192)
           and p.get("bits", 6) == 6}
    assert qkv == ({"mul1", "mcg", "fitq_q4k6"} if fitq else {"mul1", "mcg"})


def test_v41_dense_trellis_shapes_mul1_only_and_zero_existing_drift(monkeypatch):
    """#887 Mia DS4.1 dense EXL3: 28 exact MUL1-only shapes across K6/K5 backbone and
    TP1-only K4/K3 MTP (keeping only the 3 shipped TP2 splits: head, shared_gate_up K5,
    shared_down K5), F32 LM head (129280 / TP2 64640), BF16 shared_down TP2 (1152x5120 s2),
    zero K8 clones, and zero drift on all existing dense trellis families."""
    module = load_exporter(monkeypatch)
    fake = ModuleType("b12x.integration.cuteafd.trellis_linear")
    fake.compile_trellis_linear_aot = lambda **params: params
    fake.compile_trellis_linear_fused_aot = lambda **params: params
    fake.compile_trellis_linear_static_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    transforms = ModuleType("b12x.integration.cuteafd.trellis_transform")
    transforms.compile_trellis_input_aot = lambda **params: params
    transforms.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, transforms.__name__, transforms)

    v41_shapes = module["V41_SHAPES"]
    assert len(v41_shapes) == 28
    assert module["shapes_for"](("v41",)) == v41_shapes
    by_bits = {}
    for item in v41_shapes:
        by_bits.setdefault(module["_bits"](item), []).append(item)
    assert {b: len(items) for b, items in by_bits.items()} == {6: 3, 5: 9, 4: 8, 3: 8}
    # Only the 3 shipped TP2 dense splits exist (no unused attention TP2 or MTP TP2).
    assert sorted(item[0] for item in v41_shapes if item[0].endswith("_tp2")) == [
        "v41_head_tp2", "v41_shared_down_tp2", "v41_shared_gate_up_tp2",
    ]

    policies = module["row_policies"](("v41",))
    assert len(policies) == 28
    assert all(p["codebook"] == "mul1" for p in policies)
    assert {p.get("bits", 6) for p in policies} == {3, 4, 5, 6}
    # LM head (TP1 129280, TP2 64640) outputs F32; shared_down TP2 (1152x5120 s2) outputs BF16.
    by_shape = {(p["shape"], p.get("bits", 6)): p for p in policies}
    assert by_shape[("v41_head", 6)]["output_program"] == "trellis_output_n129280_f32"
    assert by_shape[("v41_head_tp2", 6)]["output_program"] == "trellis_output_n64640_f32"
    assert by_shape[("v41_indexer_q_b", 6)]["native_program"] == "trellis_v41_indexer_q_b_mul1"
    assert by_shape[("v41_q_a", 5)]["native_program"] == "trellis_v41_q_a_mul1_k5"
    assert by_shape[("v41_shared_gate_up_tp2", 5)]["sharded_side"] == 1
    assert by_shape[("v41_shared_down_tp2", 5)]["sharded_side"] == 2
    assert by_shape[("v41_shared_down_tp2", 5)]["output_program"] == "trellis_output_n5120_bf16"
    assert by_shape[("v41_mtp_main_proj", 4)]["native_program"] == "trellis_v41_mtp_main_proj_mul1_k4"
    assert by_shape[("v41_mtp_main_proj", 3)]["native_program"] == "trellis_v41_mtp_main_proj_mul1_k3"

    # Program names are unique and fit in cuteafd_dsv4_program_info_t.name[128].
    progs = module["programs"](families=("v41",), input_dtype="bf16")
    prog_names = [name for name, *_ in progs]
    assert len(set(prog_names)) == len(prog_names)
    assert all(len(f"dense_trellis_k6_{name}".encode("utf-8")) < 128 for name in prog_names)
    # Ling-3.3 and V4.1 share one geometry. Whichever family comes first
    # names the added codebook and the other family's policies stay intact.
    existing = tuple(f for f in module["FAMILY_SHAPES"] if f not in ("v41", "ling33", "v41_fitq"))
    before_policies = module["row_policies"](existing)
    after_policies = module["row_policies"]((*existing, "v41"))
    assert after_policies[:len(before_policies)] == before_policies
    assert after_policies[len(before_policies):] == policies
    for first, second, owner in (("ling33", "v41", "ling33_shared_down"), ("v41", "ling33", "v41_indexer_q_b")):
        union = module["row_policies"]((first, second))
        overlap = [row for row in union if (row["input_features"], row["output_features"],
                   row["sharded_side"], row.get("bits", 6)) == (1280, 4096, 1, 6)]
        assert [row["shape"] for row in overlap if row["codebook"] == "mul1"] == [owner]
        assert len(union) == len(policies) + len(module["row_policies"](("ling33",)))


def test_v41s_own_programs_are_stated_and_compiled_on_sm120_only(monkeypatch):
    """The flat list names each program once, with the compile call behind it; an older pin, another GPU or a build without
    V4.1 states none. The programs all families share do not change."""
    module = load_exporter(monkeypatch)
    names, build = module["v41_program_names"], module["v41_programs"]
    assert names(("v41",), 120) == [] and build(("v41",), 120) == []
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub(supports_v41_core=True))
    for name in {module_name for module_name, _, _ in module["V41_PROGRAMS"].values()}:
        fake = ModuleType(f"b12x.gemm.trellis_linear.{name}")
        for function in {function for other, function, _ in module["V41_PROGRAMS"].values() if other == name}:
            setattr(fake, function, lambda _name=function, **params: (_name, params))
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
    assert names(("kimik3", "v41"), 121) == names(("kimik3", "glm"), 120) == []
    programs = build(("kimik3", "v41"), 120)
    assert [name for name, *_ in programs] == names(("v41",), 120) == list(module["V41_PROGRAMS"])
    # The same list as in `the_checkpoints_need_exactly_the_exported_programs`, the loader's test.
    assert sorted(names(("v41",), 120)) == """
        v41_h128_ingress_bf16 v41_mul1_unpack_k3_s1 v41_mul1_unpack_k4_s1 v41_mul1_unpack_k5_s1 v41_mul1_unpack_k5_s2 v41_mul1_unpack_k6_s1
        v41_prefill_a16_k3_s1_bf16 v41_prefill_a16_k4_s1_bf16 v41_prefill_a16_k5_s1_bf16 v41_prefill_a16_k5_s2_bf16 v41_prefill_a16_k5_wo_a
        v41_prefill_a16_k6_s1_bf16 v41_prefill_unpacked_bf16 v41_staged_ingress v41_wo_a_decode_k3_s8 v41_wo_a_decode_k4_s8 v41_wo_a_decode_k5_s8
        v41_wo_a_ingress_bf16 v41_wo_a_staged_ingress
        """.split()
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub(supports_v41_mul1_decode=True))
    assert build(("v41",), 120) == [] and sorted(names(("v41",), 120)) == """
        v41_mul1_decode_k3_s1_i1280_o32768_bf16 v41_mul1_decode_k3_s1_i15360_o5120_bf16 v41_mul1_decode_k3_s1_i2304_o5120_bf16
        v41_mul1_decode_k3_s1_i5120_o1280_bf16 v41_mul1_decode_k3_s1_i5120_o2304_bf16 v41_mul1_decode_k3_s1_i5120_o512_bf16
        v41_mul1_decode_k3_s1_i8192_o5120_bf16 v41_mul1_decode_k4_s1_i1280_o32768_bf16 v41_mul1_decode_k4_s1_i15360_o5120_bf16
        v41_mul1_decode_k4_s1_i2304_o5120_bf16 v41_mul1_decode_k4_s1_i5120_o1280_bf16 v41_mul1_decode_k4_s1_i5120_o2304_bf16
        v41_mul1_decode_k4_s1_i5120_o512_bf16 v41_mul1_decode_k4_s1_i8192_o5120_bf16 v41_mul1_decode_k5_s1_i1280_o32768_bf16
        v41_mul1_decode_k5_s1_i2304_o5120_bf16 v41_mul1_decode_k5_s1_i5120_o1152_bf16 v41_mul1_decode_k5_s1_i5120_o1280_bf16
        v41_mul1_decode_k5_s1_i5120_o2304_bf16 v41_mul1_decode_k5_s1_i5120_o512_bf16 v41_mul1_decode_k5_s1_i8192_o5120_bf16
        v41_mul1_decode_k5_s2_i1152_o5120_bf16 v41_mul1_decode_k6_s1_i1280_o4096_bf16 v41_mul1_decode_k6_s1_i5120_o129280_f32
        v41_mul1_decode_k6_s1_i5120_o64640_f32
        """.split()
    made = {name: (op, params, make()) for name, op, params, make in programs}
    for name, (op, params, (function, called)) in made.items():
        assert op == "v41_core" and {**called, **({"max_rows": 128} if "_decode_" in name else {})} == params, name
        assert params.get("bits") == (int(found[1]) if (found := re.search(r"_k(\d)_", name)) else None), name
        assert params.get("side", 1) == (2 if "_s2" in name else 1), name
        assert params.get("wo_a_mode", False) == name.endswith("_wo_a"), name
        assert not params.get("out_f32"), f"{name}: the vocabulary only decodes"
    assert len({(function, tuple(sorted(called.items()))) for _, _, (function, called) in made.values()}) == 19
    # Every width of the checkpoints' matrices that prefill has its GEMM and its unpacking.
    widths = {(module["_bits"](item), item[3]) for item in module["V41_SHAPES"]}
    for kind, tail in (("v41_prefill_a16", "_bf16"), ("v41_mul1_unpack", "")):
        assert {f"{kind}_k{bits}_s{side}{tail}" for bits, side in widths} <= set(made)
    shared = {name for name, *_ in _v41_shared(module, monkeypatch)}
    assert not shared & set(made) and not any(name.startswith("v41_") for name in shared)


def _abi_names(source, function, arguments):
    """Operand and scalar names `function` of SparkInfer's `source` hands to `compile_program`, read without importing it."""
    tree = next(node for node in ast.parse(source.read_text(encoding="utf-8")).body
                if isinstance(node, ast.FunctionDef) and node.name == function)
    defaults = dict(zip([a.arg for a in tree.args.args][::-1], [ast.literal_eval(d) for d in tree.args.defaults][::-1]))
    assigned = {node.targets[0].id: node.value for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    values = {**defaults, **arguments}

    def returned(statements):
        """The `compile_program` call these arguments reach: through `if` branches on arguments, to the first return."""
        for node in statements:
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name):
                if (call := returned(node.body if values.get(node.test.id) else node.orelse)) is not None:
                    return call
            elif isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
                return node.value
        return None

    call = returned(tree.body)

    def name(node):
        if isinstance(node, ast.Name):
            return name(assigned[node.id])
        if isinstance(node, ast.IfExp):
            return name(node.body if values[node.test.id] else node.orelse)
        return node.args[0].value

    tables = {keyword.arg: keyword.value.elts for keyword in call.keywords if keyword.arg in ("operands", "scalars")}
    return {"pointers": [name(node) for node in tables["operands"]], "scalars": [name(node) for node in tables["scalars"]]}


def test_mul1_prefill_rejects_unsupported_widths(monkeypatch):
    program = load_exporter(monkeypatch)["_mul1_prefill_program"]
    for bits in (0, 1, 2, 7, 9, 16, "６"):
        assert program(f"v41_mul1_unpack_k{bits}_s1") is None
        assert program(f"v41_prefill_a16_k{bits}_s1_bf16") is None
        assert program(f"v41_prefill_a8_k{bits}_s2_raw_f32") is None


def test_v41s_abi_tables_are_what_the_engines_tests_run_on(monkeypatch):
    """The engine's tests build their package from `v41_core_abi.json`. Were it written from the engine's own names, they
    could not see an operand the kernels call something else. CUTEAFD_SPARKINFER_SOURCE_DIR picks another tree than the pin."""
    table = json.loads((ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/dense_trellis/v41_core_abi.json")
                       .read_text(encoding="utf-8"))
    kernels = (Path(os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR", ROOT / "third_party/sparkinfer"))
               / "b12x/gemm/trellis_linear")
    exporter = load_exporter(monkeypatch)
    names = [*exporter["V41_PROGRAMS"], *exporter["v41_a8_program_names"](), *exporter["mul1_prefill_abi_names"]()]
    assert sorted(table) == sorted(set(names))
    if not (kernels / "_v41_routes.py").is_file():
        pytest.skip("the pinned SparkInfer has no V4.1 core programs yet")
    for name in names:
        module, function, arguments = exporter["_mul1_prefill_program"](name)
        assert _abi_names(kernels / f"{module}.py", function, arguments) == table[name], name


def test_mul1_prefill_programs_cover_every_plain_matrix_of_the_wired_families(monkeypatch):
    """GLM 5.3 Flash and Qwen4 MoE state the generic MUL1 prefill programs their plain matrices run (both precisions; the
    LM heads take the fused decode programs), on SM120 only; V4.1's own list keeps its order in front."""
    module = load_exporter(monkeypatch)
    names, build = module["v41_program_names"], module["v41_programs"]
    # A pin with V4.1's own programs alone has no generic A8 or raw F32 forms: those matrices keep their 16-bit chain.
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub(supports_v41_core=True))
    assert names(("glmf", "qwen4moe"), 120) == [] and names(("v41", "glmf"), 120) == list(module["V41_PROGRAMS"])
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities",
                        capability_stub(supports_v41_core=True, supports_mul1_prefill=True))
    assert names(("glmf",), 121) == names(("kimik3", "step5"), 120) == []
    qwen = names(("qwen4moe",), 120)
    assert qwen == module["mul1_prefill_program_names"](("qwen4moe",))
    assert set(qwen) == {"v41_h128_ingress_bf16", "v41_staged_ingress", "v41_h128_quant_a8", "v41_prefill_unpacked_bf16",
                         *(f"v41_{kind}_k{bits}_s1{tail}" for bits in (6, 8) for kind, tail in
                           (("mul1_unpack", ""), ("prefill_a16", "_bf16"), ("prefill_a8", "_bf16")))}
    glmf = set(names(("glmf",), 120))
    assert {"v41_prefill_a16_k6_s2_raw_f32", "v41_prefill_a8_k8_s2_raw_f32", "v41_prefill_unpacked_raw_f32",
            "v41_mul1_unpack_k8_s2"} <= glmf and not any("_f32" in name and "raw" not in name for name in glmf)
    both = names(("v41", "glmf", "qwen4moe"), 120)
    assert both[:len(module["V41_PROGRAMS"])] == list(module["V41_PROGRAMS"]) and len(both) == len(set(both))
    v41_a8 = {"v41_wo_a_quant_a8", "v41_prefill_a8_k5_wo_a", "v41_h128_quant_a8",
              *(f"v41_prefill_a8_k{bits}_s{side}_bf16" for bits, side in ((3, 1), (4, 1), (5, 1), (5, 2), (6, 1)))}
    assert set(names(("v41",), 120)) == set(module["V41_PROGRAMS"]) | v41_a8
    assert set(both) == set(module["V41_PROGRAMS"]) | glmf | set(qwen) | v41_a8
    assert all(module["_mul1_prefill_program"](name) is not None for name in both)


def test_mul1_prefill_isolated_target_and_drafter_exports(monkeypatch):
    """Only TP2 kits need raw pre-reduction output programs."""
    module = load_exporter(monkeypatch)
    names = module["v41_program_names"]
    families = ("hy4", "hy4f", "ernie55f", "ergo")
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub(supports_v41_core=True))
    assert not names(families, 120)
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities",
                        capability_stub(supports_v41_core=True, supports_mul1_prefill=True))
    expected = {"v41_h128_ingress_bf16", "v41_staged_ingress", "v41_h128_quant_a8"}
    for side, output in ((1, "bf16"), (2, "raw_f32")):
        expected.add(f"v41_prefill_unpacked_{output}")
        for bits in (6, 8):
            expected.add(f"v41_mul1_unpack_k{bits}_s{side}")
            for precision in ("a16", "a8"):
                expected.add(f"v41_prefill_{precision}_k{bits}_s{side}_{output}")
    for family in families:
        assert not names((family,), 121)
        isolated = names((family,), 120)
        required = expected
        if family in ("ernie55f", "ergo"):
            required = {name for name in expected if "raw_f32" not in name and not name.endswith("_s2")}
        assert len(isolated) == len(required) and set(isolated) == required, family
    # Shared geometry must not duplicate program records or change the release order.
    release = ("v41", "glmf", "qwen4moe")
    assert names((*release, *families), 120) == names(release, 120)


def test_v41_fused_decode_source_abi_matches_engine_contract():
    """Pin SparkInfer's `v41_mul1_decode.py` fused-decode export metadata (ordered operands,
    scalars, `abi_version`, `codebook`, `counters_zero_on_create`, `exact_row_cap`, scratch
    keys) directly against the Rust engine contract in `v41_core_matrix.rs` and `v41_routes.rs`."""
    sparkinfer = Path(os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR", ROOT / "third_party/sparkinfer"))
    fused_src = sparkinfer / "b12x/integration/cuteafd/v41_mul1_decode.py"
    if not fused_src.is_file():
        pytest.skip("the pinned SparkInfer has no V4.1 fused-decode exporter yet")

    tree = ast.parse(fused_src.read_text(encoding="utf-8"))
    module_consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                module_consts[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "compile_v41_mul1_fused_aot"
    )
    assigned = {
        node.targets[0].id: node.value
        for node in fn.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    call = next(
        node for node in ast.walk(fn)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "compile_program"
    )
    kw = {k.arg: k.value for k in call.keywords}

    def eval_const(node):
        if isinstance(node, ast.Name) and node.id in module_consts:
            return module_consts[node.id]
        return ast.literal_eval(node)

    # Extract ordered Operand names passed to compile_program(operands=...).
    ops_node = kw["operands"]
    if isinstance(ops_node, ast.Name):
        if ops_node.id in assigned:
            ops_node = assigned[ops_node.id]
        else:
            # `v41_mul1_decode.py` branches on `odt == "raw_f32"` (omitting `svh`);
            # V4.1 uses the standard `bf16`/`f32` `else` branch.
            branch_ops = [
                stmt.value
                for node in fn.body
                if isinstance(node, ast.If)
                for stmt in node.orelse
                if isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == ops_node.id
            ]
            assert len(branch_ops) == 1
            ops_node = branch_ops[0]
    if isinstance(ops_node, ast.Call) and getattr(ops_node.func, "id", "") == "with_live_rows":
        ops_node = ops_node.args[0]
    assert isinstance(ops_node, (ast.Tuple, ast.List))
    src_pointers = [
        elt.args[0].value
        for elt in ops_node.elts
        if isinstance(elt, ast.Call) and getattr(elt.func, "id", "") == "Operand"
    ]
    assert len(src_pointers) == len(ops_node.elts)

    # Extract ordered Scalar names passed to compile_program(scalars=...).
    scalars_node = kw["scalars"]
    if isinstance(scalars_node, ast.Call) and getattr(scalars_node.func, "id", "") == "tuple" and isinstance(scalars_node.args[0], ast.GeneratorExp):
        gen = scalars_node.args[0]
        assert isinstance(gen.elt, ast.Call) and getattr(gen.elt.func, "id", "") == "Scalar"
        src_scalars = list(eval_const(gen.generators[0].iter))
    else:
        assert isinstance(scalars_node, (ast.Tuple, ast.List))
        src_scalars = [elt.args[0].value for elt in scalars_node.elts]

    # Extract geometry fields from compile_program(geometry={**g, ...}) for exact-row (live_rows=False) exports.
    geom_dict = {}
    assert isinstance(kw["geometry"], ast.Dict)
    for key_node, val_node in zip(kw["geometry"].keys, kw["geometry"].values):
        if key_node is None:
            if isinstance(val_node, ast.Name):
                g_call = assigned[val_node.id]
                assert isinstance(g_call, ast.Call) and getattr(g_call.func, "id", "") == "dict"
                for gk in g_call.keywords:
                    geom_dict[gk.arg] = gk.value
            elif isinstance(val_node, ast.IfExp) and isinstance(val_node.test, ast.Name) and val_node.test.id == "live_rows":
                assert isinstance(val_node.orelse, ast.Dict) and not val_node.orelse.keys
            else:
                raise AssertionError(f"unexpected geometry unpack node: {ast.dump(val_node)}")
        else:
            geom_dict[ast.literal_eval(key_node)] = val_node

    src_abi_version = eval_const(kw["version"])
    assert eval_const(geom_dict["abi_version"]) == src_abi_version
    src_codebook = eval_const(geom_dict["codebook"])
    assert eval_const(geom_dict["v41_mul1_fused"]) is True
    assert eval_const(geom_dict["counters_zero_on_create"]) is True
    assert {"x_rot_dtype", "exact_row_cap", "splits", "k_granularity", "pre_rot_thresh", "par_red_thresh", "mma_mode"} <= geom_dict.keys()
    assert isinstance(kw["scratch"], ast.Dict)
    src_scratch_keys = {ast.literal_eval(k) for k in kw["scratch"].keys if k is not None}
    assert src_scratch_keys == {"x_rot", "partial", "counters"}

    # Compare directly against the Rust engine constants and contract assertions.
    core_matrix_rs = (
        ROOT / "rust/crates/cuteafd-family-deepseek-v41/src/families/deepseek_v41/v41_core_matrix.rs"
    ).read_text(encoding="utf-8")
    routes_rs = (
        ROOT / "rust/crates/cuteafd-loader-deepseek/src/serving_capacity/v41_routes.rs"
    ).read_text(encoding="utf-8")

    rust_ptrs_match = re.search(r"pub const FUSED_DECODE_POINTERS:\s*\[&str;\s*\d+\]\s*=\s*\[([^\]]+)\]", core_matrix_rs)
    rust_scalars_match = re.search(r"pub const FUSED_DECODE_SCALARS:\s*\[&str;\s*\d+\]\s*=\s*\[([^\]]+)\]", core_matrix_rs)
    rust_abi_match = re.search(r'g\["abi_version"\]\.as_u64\(\)\s*==\s*Some\((\d+)\)', core_matrix_rs)
    rust_codebook_match = re.search(r'g\["codebook"\]\.as_str\(\)\s*==\s*Some\("([^"]+)"\)', core_matrix_rs)
    rust_max_rows_match = re.search(r"pub const FUSED_DECODE_ROWS:\s*usize\s*=\s*(\d+);", routes_rs)
    assert rust_ptrs_match and rust_scalars_match and rust_abi_match and rust_codebook_match and rust_max_rows_match

    rust_pointers = re.findall(r'"([^"]+)"', rust_ptrs_match.group(1))
    rust_scalars = re.findall(r'"([^"]+)"', rust_scalars_match.group(1))
    assert src_pointers == rust_pointers
    assert src_scalars == rust_scalars
    assert src_abi_version == int(rust_abi_match.group(1))
    assert src_codebook == rust_codebook_match.group(1)
    assert int(rust_max_rows_match.group(1)) <= module_consts["V41_MUL1_DECODE_MAX_ROWS"]


def _v41_shared(module, monkeypatch):
    fakes = {"trellis_linear": ("compile_trellis_linear_aot", "compile_trellis_linear_fused_aot"),
             "trellis_transform": ("compile_trellis_input_aot", "compile_trellis_output_aot")}
    for name, functions in fakes.items():
        fake = ModuleType(f"b12x.integration.cuteafd.{name}")
        for function in functions:
            setattr(fake, function, lambda **params: params)
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
    return module["programs"](families=("v41",), input_dtype="bf16")


def test_v41_dense_trellis_matches_real_mia_checkpoints_bijectively(monkeypatch):
    """Verify exact 28 == 28 bijection between V41_SHAPES and the union of both real Mia HF
    snapshots (skip explicitly when local snapshots are not mounted)."""
    hub = Path("/mnt/sparknest/hf-home/hub")
    repo_dirs = (
        "models--Mia-AiLab--DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw",
        "models--Mia-AiLab--DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000",
    )
    snap_configs = []
    for repo_dir in repo_dirs:
        snaps = sorted((hub / repo_dir / "snapshots").glob("*")) if (hub / repo_dir / "snapshots").is_dir() else []
        if not snaps or not (snaps[0] / "quantization_config.json").is_file():
            pytest.skip(f"Mia HF snapshot not mounted locally: {repo_dir}")
        snap_configs.append((repo_dir, snaps[0] / "quantization_config.json"))

    module = load_exporter(monkeypatch)
    v41_keys = {(p["input_features"], p["output_features"], p["sharded_side"], p.get("bits", 6), p["codebook"])
                for p in module["row_policies"](("v41",))}
    union_seen = set()
    for repo_dir, cfg_path in snap_configs:
        storage = json.loads(cfg_path.read_text())["tensor_storage"]
        seen_dense = set()
        for name, entry in storage.items():
            if ".experts." in name or not isinstance(entry, dict) or entry.get("quant_format") != "exl3":
                continue
            stored = entry["stored_tensors"]
            k = stored[f"{name}.suh"]["shape"][0]
            n = stored[f"{name}.svh"]["shape"][0]
            bits = int(entry["bits_per_weight"])
            assert stored[f"{name}.trellis"]["shape"] == [k // 16, n // 16, 16 * bits], (repo_dir, name)
            codebook = "mul1" if f"{name}.mul1" in stored else "mcg"
            seen_dense.add((k, n, 1, bits, codebook))
            # Only backbone head + backbone shared_experts ship TP2 dense splits (MTP is TP1 on GPU0).
            if name == "head" or (
                name.startswith("layers.") and name.endswith((".shared_experts.w1", ".shared_experts.w3"))
            ):
                seen_dense.add((k, n // 2, 1, bits, codebook))
            elif name.startswith("layers.") and name.endswith(".shared_experts.w2"):
                seen_dense.add((k // 2, n, 2, bits, codebook))
        assert seen_dense, repo_dir
        union_seen |= seen_dense
    assert union_seen == v41_keys and len(v41_keys) == 28


def test_full_cmake_release_union_matches_policy_and_egress_classification(monkeypatch):
    """Every non-live program exported by the full CMake release dense_trellis_k6
    union (including Ergo static_row_policies) must be covered by row_policies,
    static_row_policies, or shared_trellis_egress_role (v9.0.0-rc1 regression)."""

    cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text()
    cmake_families = tuple(re.findall(r"list\(APPEND\s+CUTEAFD_DENSE_TRELLIS_FAMILIES\s+(\w+)\)", cmake))
    module = load_exporter(monkeypatch)
    assert set(cmake_families) == set(module["FAMILY_SHAPES"]), (
        f"CMake CUTEAFD_DENSE_TRELLIS_FAMILIES {cmake_families} differs from exporter FAMILY_SHAPES"
    )
    assert "ergo" in cmake_families

    fake = ModuleType("b12x.integration.cuteafd.trellis_linear")
    fake.compile_trellis_linear_aot = lambda **params: params
    fake.compile_trellis_linear_fused_aot = lambda **params: params
    fake.compile_trellis_linear_static_aot = lambda **params: params
    fake.compile_trellis_linear_h128_a8_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    transforms = ModuleType("b12x.integration.cuteafd.trellis_transform")
    transforms.compile_trellis_input_aot = lambda **params: params
    transforms.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, transforms.__name__, transforms)

    exported = module["programs"](families=cmake_families, input_dtype="bf16")
    exported_names = {name for name, *_ in exported}

    def policy_names(policies, *, allow_extra):
        names = set()
        for policy in policies:
            for key in ("native_input", "native_program", "output_program"):
                names.add(policy[key])
            if allow_extra:
                for key in ("fused_program", "fused_f32_program", "a8_program"):
                    if key in policy:
                        names.add(policy[key])
                if "grouped" in policy:
                    for key in ("native_input", "native_program", "output_program"):
                        val = policy["grouped"][key]
                        names.add(val.removeprefix("dense_trellis_k6_"))
            else:
                for forbidden in ("fused_program", "fused_f32_program", "a8_program", "grouped"):
                    assert forbidden not in policy, f"static_row_policies must not declare {forbidden}: {policy}"
        return names

    rp = policy_names(module["row_policies"](cmake_families), allow_extra=True)
    srp = policy_names(module["static_row_policies"](cmake_families), allow_extra=False)
    shared_egress = {
        name for name, op, params, _ in exported
        if op == "trellis_output"
        and not params.get("groups")
        and params["features"] > 0
        and params["features"] % 128 == 0
        and params["output_dtype"] in ("bf16", "f32")
        and name == f"trellis_output_n{params['features']}_{params['output_dtype']}"
    }

    # Exact v9.0.0-rc1 bug pin: omitting static_row_policies leaves Ergo's 20 static linears + k32768 ingress unclassified.
    missing_without_static = exported_names - (rp | shared_egress)
    assert len(missing_without_static) == 21
    assert "trellis_input_k32768_bf16" in missing_without_static
    assert sum(name.startswith("trellis_ergo_") and name.endswith("_static") for name in missing_without_static) == 20

    # With row_policies + static_row_policies + shared_trellis_egress_role, every exported program is classified.
    assert exported_names - (rp | srp | shared_egress) == set()
    assert (rp | srp) <= exported_names


def test_v41_mul1_decode_sm120_exports_exact_shapes_and_leaves_sm121_and_other_families_untouched(monkeypatch):
    """SM120 adaptive fused V4.1 MUL1 decode programs export exactly 25 exact-row entries
    (no unused `_live` twins) only on SM120 with a capable SparkInfer tree; SM121 and
    non-V4.1 builds stay byte-identical."""
    caps_on = capability_stub(supports_v41_mul1_decode=True)
    caps_off = capability_stub(supports_v41_mul1_decode=False)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setattr(sys, "path", list(sys.path))

    fake_lin = ModuleType("b12x.integration.cuteafd.trellis_linear")
    fake_lin.compile_trellis_linear_aot = lambda **params: params
    fake_lin.compile_trellis_linear_fused_aot = lambda **params: params
    fake_lin.compile_trellis_linear_static_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake_lin.__name__, fake_lin)
    fake_xf = ModuleType("b12x.integration.cuteafd.trellis_transform")
    fake_xf.compile_trellis_input_aot = lambda **params: params
    fake_xf.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake_xf.__name__, fake_xf)
    fake_fused = ModuleType("b12x.integration.cuteafd.v41_mul1_decode")
    fake_fused.compile_v41_mul1_fused_aot = lambda **params: ("v41_mul1_fused", params)
    monkeypatch.setitem(sys.modules, fake_fused.__name__, fake_fused)

    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps_off)
    mod_off = runpy.run_path(str(EXPORTER))
    mod_off["row_policies"].__globals__["_sparkinfer_capabilities_module"] = lambda: caps_off
    base_v41 = mod_off["programs"](families=("v41",), input_dtype="bf16", arch=120)
    assert mod_off["v41_program_names"](("v41",), arch=120) == []

    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps_on)
    mod_on = runpy.run_path(str(EXPORTER))
    mod_on["row_policies"].__globals__["_sparkinfer_capabilities_module"] = lambda: caps_on

    # SM121, arch=None, and non-V4.1 families emit zero fused-decode programs and keep base list identical.
    assert mod_on["v41_mul1_decode_programs"](("v41",), arch=121) == []
    assert mod_on["v41_mul1_decode_programs"](("v41",), arch=None) == []
    assert mod_on["v41_mul1_decode_programs"](("kimik3", "glm", "ergo"), arch=120) == []
    assert [p[:3] for p in mod_on["programs"](families=("v41",), input_dtype="bf16", arch=121)] == [p[:3] for p in base_v41]
    assert [p[:3] for p in mod_on["programs"](families=("kimik3",), input_dtype="bf16", arch=120)] == [
        p[:3] for p in mod_off["programs"](families=("kimik3",), input_dtype="bf16", arch=120)
    ]

    # SM120 with v41 appends only the 25 exact fused-decode programs (no unused `_live` twins).
    sm120 = mod_on["programs"](families=("v41",), input_dtype="bf16", arch=120)
    assert [p[:3] for p in sm120[:len(base_v41)]] == [p[:3] for p in base_v41]
    added = sm120[len(base_v41):]
    names = mod_on["v41_program_names"](("v41",), arch=120)
    assert len(added) == 25 and len(names) == 25 and [p[0] for p in added] == names
    assert not any(p[0].endswith("_live") or "live_rows" in p[2] for p in added)
    assert {p[2]["bits"] for p in added} == {3, 4, 5, 6}
    assert {p[2]["sharded_side"] for p in added} == {1, 2}
    assert {p[2]["output_dtype"] for p in added} == {"bf16", "f32"}
    assert all(p[1] == "v41_mul1_decode" and p[2]["max_rows"] == 128 for p in added)
    assert all(p[3]() == ("v41_mul1_fused", p[2]) for p in added)
    assert all("_trellis_" not in p[0] for p in added)
    assert all(len(f"dense_trellis_k6_{p[0]}".encode("utf-8")) < 128 for p in added)
    # Stage 1 (#912): exporter cap, Rust FUSED_DECODE_ROWS, and SparkInfer cap all agree at 128,
    # while all 28 exact V4.1 dense exports stay intact through bounded-piece hardware verification.
    routes_rs = (ROOT / "rust/crates/cuteafd-loader-deepseek/src/serving_capacity/v41_routes.rs").read_text(encoding="utf-8")
    rust_cap = int(re.search(r"pub const FUSED_DECODE_ROWS:\s*usize\s*=\s*(\d+);", routes_rs).group(1))
    assert mod_on["V41_MUL1_DECODE_MAX_ROWS"] == rust_cap == 128
    assert len(mod_on["row_policies"](("v41",))) == 28
    # wo_a_slice shapes use their own grouped wo_a decode program, never plain dense fused decode.
    assert not any((p[2]["input_features"], p[2]["output_features"]) == (4096, 1024) for p in added)
    # Key representative shapes present: F32 heads, side=2 shared_down_tp2, K3/K4 MTP.
    exact_names = {p[0] for p in added}
    assert {
        "v41_mul1_decode_k6_s1_i5120_o129280_f32",
        "v41_mul1_decode_k6_s1_i5120_o64640_f32",
        "v41_mul1_decode_k5_s2_i1152_o5120_bf16",
        "v41_mul1_decode_k4_s1_i15360_o5120_bf16",
        "v41_mul1_decode_k3_s1_i15360_o5120_bf16",
    } <= exact_names


def test_stage2_mul1_lm_heads_sm120_exact_inventory_and_zero_collateral_churn(monkeypatch):
    """#912 Stage 2 exports strictly the 12 SM120 LM-head fused MUL1 decode programs
    (glmf, qwen4moe, hy4f TP1/TP2, hy4 TP1/TP2; K6 & K8; side=1; f32; mma_mode=bf16_f32),
    leaving SM121, untouched families, and all existing MCG/FITQ/grouped/A8/V4.1 programs untouched."""
    caps_on = capability_stub(
        supports_v41_mul1_decode=True,
        supports_dense_fitq=True,
        supports_dense_fitq_q4k6=True,
        supports_fused_fitq=True,
        supports_fitq_a8=True,
        supports_v41_core=True,
    )
    caps_off = capability_stub(
        supports_v41_mul1_decode=False,
        supports_dense_fitq=True,
        supports_dense_fitq_q4k6=True,
        supports_fused_fitq=True,
        supports_fitq_a8=True,
        supports_v41_core=True,
    )
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setattr(sys, "path", list(sys.path))

    fake_lin = ModuleType("b12x.integration.cuteafd.trellis_linear")
    for fn in (
        "compile_trellis_linear_aot",
        "compile_trellis_linear_fused_aot",
        "compile_trellis_linear_static_aot",
        "compile_trellis_linear_h128_a8_aot",
    ):
        setattr(fake_lin, fn, lambda **params: params)
    monkeypatch.setitem(sys.modules, fake_lin.__name__, fake_lin)
    fake_xf = ModuleType("b12x.integration.cuteafd.trellis_transform")
    fake_xf.compile_trellis_input_aot = lambda **params: params
    fake_xf.compile_trellis_output_aot = lambda **params: params
    monkeypatch.setitem(sys.modules, fake_xf.__name__, fake_xf)
    fake_fused = ModuleType("b12x.integration.cuteafd.v41_mul1_decode")
    fake_fused.compile_v41_mul1_fused_aot = lambda **params: ("mul1_fused", params)
    monkeypatch.setitem(sys.modules, fake_fused.__name__, fake_fused)

    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps_off)
    mod_off = runpy.run_path(str(EXPORTER))
    mod_off["row_policies"].__globals__["_sparkinfer_capabilities_module"] = lambda: caps_off

    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps_on)
    mod_on = runpy.run_path(str(EXPORTER))
    mod_on["row_policies"].__globals__["_sparkinfer_capabilities_module"] = lambda: caps_on

    all_families = tuple(mod_on["FAMILY_SHAPES"])
    untouched_families = tuple(f for f in all_families if f not in ("glmf", "qwen4moe", "hy4f", "hy4"))

    # SM121, arch=None, capability off, and untouched families emit 0 mul1_programs.
    assert mod_off["mul1_program_names"](all_families, arch=120) == []
    assert mod_on["mul1_program_names"](all_families, arch=121) == []
    assert mod_on["mul1_program_names"](all_families, arch=None) == []
    assert mod_on["mul1_program_names"](untouched_families, arch=120) == []
    assert mod_on["mul1_decode_programs"](all_families, arch=121) == []

    # Exact 12 SM120 LM-head stems across glmf, qwen4moe, hy4f (TP1+TP2), hy4 (TP1+TP2).
    expected_stems = [
        "mul1_decode_k6_s1_i4096_o154880_f32",
        "mul1_decode_k8_s1_i4096_o154880_f32",
        "mul1_decode_k6_s1_i2048_o248320_f32",
        "mul1_decode_k8_s1_i2048_o248320_f32",
        "mul1_decode_k6_s1_i3072_o120832_f32",
        "mul1_decode_k8_s1_i3072_o120832_f32",
        "mul1_decode_k6_s1_i3072_o60416_f32",
        "mul1_decode_k8_s1_i3072_o60416_f32",
        "mul1_decode_k6_s1_i6144_o120832_f32",
        "mul1_decode_k8_s1_i6144_o120832_f32",
        "mul1_decode_k6_s1_i6144_o60416_f32",
        "mul1_decode_k8_s1_i6144_o60416_f32",
    ]
    got_stems = mod_on["mul1_program_names"](("glmf", "qwen4moe", "hy4f", "hy4"), arch=120)
    assert got_stems == expected_stems
    assert mod_on["mul1_program_names"](all_families, arch=120) == sorted(expected_stems, key=lambda s: expected_stems.index(s)) or set(mod_on["mul1_program_names"](all_families, arch=120)) == set(expected_stems)
    assert len(mod_on["mul1_program_names"](all_families, arch=120)) == 12

    # Full union build preserves every pre-existing MCG/FITQ/grouped/A8/V4.1 program at identical indices & params.
    base_all = mod_off["programs"](families=all_families, input_dtype="bf16", arch=120)
    sm120_all = mod_on["programs"](families=all_families, input_dtype="bf16", arch=120)
    assert [p[:3] for p in sm120_all[:len(base_all)]] == [p[:3] for p in base_all]
    assert mod_on["row_policies"](all_families) == mod_off["row_policies"](all_families)
    assert mod_on["static_row_policies"](all_families) == mod_off["static_row_policies"](all_families)

    # After base_all come the 25 V4.1 fused decode programs, then strictly the 12 LM-head mul1 programs.
    tail = sm120_all[len(base_all):]
    v41_tail = [p for p in tail if p[0].startswith("v41_")]
    mul1_tail = [p for p in tail if p[0].startswith("mul1_")]
    assert len(v41_tail) == 25
    assert len(mul1_tail) == 12
    assert len(tail) == 37
    assert [p[0] for p in mul1_tail] == mod_on["mul1_program_names"](all_families, arch=120)
    for stem, op, params, make in mul1_tail:
        assert op == "mul1_decode"
        assert params["sharded_side"] == 1
        assert params["output_dtype"] == "f32"
        assert params["bits"] in (6, 8)
        assert params["max_rows"] == 128
        assert params["mma_mode"] == "bf16_f32"
        assert "live_rows" not in params and not stem.endswith("_live")
        assert make() == ("mul1_fused", params)
        assert len(f"dense_trellis_k6_{stem}".encode("utf-8")) < 128

    # Cross-check SparkInfer's pure-Python scratch formula against Rust `mul1_dense.rs` for all 12 heads
    # (extracted via AST so this runs in CPU-only environments without `cutlass`).
    mul1_rs = (ROOT / "rust/crates/cuteafd-ffi/src/shared/mul1_dense.rs").read_text(encoding="utf-8")
    rust_abi = int(re.search(r"pub const FUSED_DECODE_ABI_VERSION:\s*u64\s*=\s*(\d+);", mul1_rs).group(1))
    rust_cap = int(re.search(r"pub const FUSED_DECODE_ROWS:\s*usize\s*=\s*(\d+);", mul1_rs).group(1))
    assert rust_abi == 16 and rust_cap == 128 == mod_on["MUL1_DECODE_MAX_ROWS"]
    sparkinfer = Path(os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR", ROOT / "third_party/sparkinfer"))
    fused_src = sparkinfer / "b12x/integration/cuteafd/v41_mul1_decode.py"
    kernel_src = sparkinfer / "b12x/gemm/trellis_linear/_v41_mul1_fused.py"
    if fused_src.is_file() and kernel_src.is_file():
        fused_tree = ast.parse(fused_src.read_text(encoding="utf-8"))
        consts = {}
        for node in fused_tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    consts[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
        assert consts["ABI_VERSION"] == rust_abi
        assert consts["V41_MUL1_DECODE_MAX_ROWS"] == rust_cap
        kernel_tree = ast.parse(kernel_src.read_text(encoding="utf-8"))
        helpers_ns = {}
        want_fns = {
            "default_v41_splits",
            "default_pre_rot_thresh",
            "default_par_red_thresh",
            "v41_fused_partial_floats",
            "v41_fused_counter_ints",
            "v41_fused_xrot_elems",
        }
        want_consts = {"_COUNTER_STRIDE_INTS"}
        extracted = ast.Module(
            body=[
                n for n in kernel_tree.body
                if (isinstance(n, ast.FunctionDef) and n.name in want_fns)
                or (isinstance(n, ast.Assign) and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id in want_consts)
            ],
            type_ignores=[],
        )
        exec(compile(extracted, str(kernel_src), "exec"), helpers_ns)
        for _, _, params, _ in mul1_tail:
            k, n, b = params["input_features"], params["output_features"], params["bits"]
            splits = helpers_ns["default_v41_splits"](k, n, b, 1)
            prt = helpers_ns["default_pre_rot_thresh"](n)
            rth = helpers_ns["default_par_red_thresh"](n, splits)
            assert (splits, prt, rth) == (1, 2, 64)
            assert helpers_ns["v41_fused_xrot_elems"](128, k, prt) * 2 == 128 * k * 2
            assert helpers_ns["v41_fused_partial_floats"](128, n, splits, 8, 8) * 4 == 4
            assert helpers_ns["v41_fused_counter_ints"](n, splits, 8, 8, 1) * 4 == 4


def test_nemochonk_dense_trellis_fitq_and_zero_collateral_drift(monkeypatch, tmp_path):
    """#993 NemoChonk MC dense trellis K6/K8 shapes cover Nano + Flash TP1/TP2 with F32 vocab
    heads (262144), FITQ t6/plain8/q4k6, A8 prefill (excluding heads), and zero drift on existing families."""
    plain = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)

    shapes = plain["NEMOCHONK_SHAPES"]
    assert len(shapes) == 49
    assert len(plain["shapes_for"](("nemochonk",))) == 98
    for mtp_shape in (
        ("nemochonk_flash_mtp_index_k", 5632, 128, 1),
        ("nemochonk_flash_mtp_index_q", 5632, 1024, 1),
        ("nemochonk_flash_mtp_routed_down", 5632, 1536, 1),
        ("nemochonk_flash_mtp_routed_up", 1536, 5632, 1),
        ("nemochonk_nano_mtp_index_k", 3072, 128, 1),
        ("nemochonk_nano_mtp_index_q", 3072, 512, 1),
        ("nemochonk_nano_mtp_routed_up", 768, 3072, 1),
    ):
        assert mtp_shape in shapes
    assert sorted(item[0] for item in shapes if plain["output_dtype"](*item[1:4]) == "f32") == [
        "nemochonk_flash_lm_head",
        "nemochonk_flash_lm_head_tp2",
        "nemochonk_nano_lm_head",
        "nemochonk_nano_lm_head_tp2",
    ]

    # Standalone NemoChonk build: every FITQ policy backs onto exported programs and heads skip A8.
    progs = plain["programs"](families=("nemochonk",), input_dtype="bf16")
    names = {p[0] for p in progs}
    assert len(names) == len(progs)
    fitq_rows = [p for p in plain["row_policies"](("nemochonk",)) if p["codebook"].startswith("fitq")]
    assert fitq_rows
    for p in fitq_rows:
        assert "rotation" not in p
        for key in ("native_input", "native_program", "output_program", "fused_program", "a8_program"):
            if key in p:
                assert p[key] in names, (p["shape"], key, p[key])
        if p["output_features"] in (262144, 131072):
            assert "a8_program" not in p and "a8_decode_program" not in p

    # Adding nemochonk to existing dynamic families preserves every existing program/policy in order,
    # and combining with Ergo keeps every existing program definition and policy intact.
    sys.modules["b12x.integration.cuteafd.trellis_linear"].compile_trellis_linear_static_aot = lambda **params: params
    dynamic_existing = tuple(f for f in plain["FAMILY_SHAPES"] if f not in ("ergo", "nemochonk"))
    base_dyn = plain["programs"](families=dynamic_existing, input_dtype="bf16")
    base_dyn_policies = plain["row_policies"](dynamic_existing)
    combo_dyn = plain["programs"](families=(*dynamic_existing, "nemochonk"), input_dtype="bf16")
    combo_dyn_policies = plain["row_policies"]((*dynamic_existing, "nemochonk"))
    base_dyn_names = {p[0] for p in base_dyn}
    assert [p[:3] for p in combo_dyn if p[0] in base_dyn_names] == [p[:3] for p in base_dyn]
    # Shared draft rows retain the same A8 prefill programs in either build.
    shared = {row["shape"] for row in combo_dyn_policies if row["shape"].startswith("hy4f_draft_")
              and row["codebook"] == "fitq_q4k6" and "a8_program" in row}
    assert {"hy4f_draft_gate_up", "hy4f_draft_gate_up_tp2", "hy4f_draft_logit_down"} <= shared
    for policy in combo_dyn_policies:
        if policy["shape"].startswith("hy4f_draft_") and policy["codebook"] == "fitq_q4k6" and "a8_program" in policy:
            assert policy["a8_program"] == policy["native_program"] + "_a8"
    assert [p for p in combo_dyn_policies if p in base_dyn_policies] == base_dyn_policies

    all_existing = tuple(f for f in plain["FAMILY_SHAPES"] if f != "nemochonk")
    base_all = plain["programs"](families=all_existing, input_dtype="bf16")
    combo_all = plain["programs"](families=(*all_existing, "nemochonk"), input_dtype="bf16")
    base_all_by_name = {p[0]: p[:3] for p in base_all}
    assert {p[0]: p[:3] for p in combo_all if p[0] in base_all_by_name} == base_all_by_name

    # Review #3397: NemoChonk native FP8 compact core emits both m64 and m128 head (F32) and
    # body (BF16) stages plus m4096 prefill under the shipped DSV4 decode_rows=64 recipe.
    sys.modules["_pinned_sparkinfer"].REVISION = "0" * 40
    fake_torch = ModuleType("torch")
    fake_torch.bfloat16, fake_torch.float32, fake_torch.uint32, fake_torch.uint8 = "bf16", "f32", "u32", "u8"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_b12x = ModuleType("b12x")
    fake_b12x.__path__ = []
    fake_int = ModuleType("b12x.integration")
    fake_int.__path__ = []
    fake_cute = ModuleType("b12x.integration.cuteafd")
    fake_cute.__path__ = []
    for sym in ("FLASH", "GLM53", "GLM53_FLASH", "MIMO_V2_FLASH", "MIMO_V26_FLASH", "MIMO_V26_PRO",
                "PRO", "QWEN35_9B", "QWEN38_27B", "QWEN38_FLASH_NEXT"):
        setattr(fake_cute, sym, SimpleNamespace(name=sym.lower()))
    for name, mod in (
        ("b12x", fake_b12x),
        ("b12x.integration", fake_int),
        ("b12x.integration.cuteafd", fake_cute),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "export_b12x_dense_trellis_k6_aot", raising=False)
    dsv4 = runpy.run_path(str(EXPORTER.parent / "export_b12x_dsv4_aot.py"))
    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    args = dsv4["parse_args"]([
        "--output-dir", str(tmp_path / "nemochonk-fp8-check"),
        "--geometry", "dense_trellis_k6",
        "--dense-trellis-families", "nemochonk",
        "--decode-rows", "64",
        "--prefill-rows", "4096",
    ])
    _, work64 = dsv4["build_worklist"](args, props)
    fp8_items64 = {suffix: (op, params) for fam, suffix, op, params, _ in work64 if fam == "native_attention"}
    for n, k in dsv4["NEMOCHONK_FP8_HEAD_SHAPES"]:
        assert fp8_items64[f"n{n}_k{k}_m64_f32"] == ("attention_projection", {"max_rows": 64})
        assert fp8_items64[f"n{n}_k{k}_m128_f32"] == ("attention_projection", {"max_rows": 128, "decode_rows": 128})
    for n, k in dsv4["NEMOCHONK_FP8_CORE_SHAPES"]:
        assert fp8_items64[f"n{n}_k{k}_m64"] == ("attention_projection", {"max_rows": 64})
        assert fp8_items64[f"n{n}_k{k}_m128"] == ("attention_projection", {"max_rows": 128, "decode_rows": 128})
        assert fp8_items64[f"n{n}_k{k}_m4096"] == ("attention_projection", {"max_rows": 4096})


def test_muse_glimmer_fitq2_dense_k6_shapes_and_zero_collateral_drift(monkeypatch):
    """#1074 Muse-Glimmer-1.5-30B FITQ 2.0 dense shapes: 10 exact H128-aligned TP1/TP2
    geometries, F32 egress on TP2 side=2 reductions, FITQ q4k6 and plain8 with A8 prefill,
    fitq_abi=1 binding, clean empty export when dense FITQ is unsupported, and zero drift on
    every existing family."""
    plain = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)

    shapes = plain["GLIMMER_SHAPES"]
    assert len(shapes) == 10
    assert plain["shapes_for"](("glimmer",)) == shapes + tuple((*shape, 8) for shape in shapes)
    assert all(k % 128 == 0 and n % 128 == 0 for _, k, n, *_ in shapes)
    assert sorted(item[0] for item in shapes if plain["output_dtype"](*item[1:4]) == "f32") == [
        "glimmer_mlp_down_tp2",
        "glimmer_o_tp2",
    ]
    assert sorted(item[0] for item in shapes if plain["output_dtype"](*item[1:4]) == "bf16") == [
        "glimmer_kv",
        "glimmer_kv_tp2",
        "glimmer_mlp_down",
        "glimmer_mlp_gu",
        "glimmer_mlp_gu_tp2",
        "glimmer_o",
        "glimmer_q",
        "glimmer_q_tp2",
    ]

    policies = plain["row_policies"](("glimmer",))
    assert len(policies) == 20
    progs = plain["programs"](families=("glimmer",), input_dtype="bf16")
    by_name = {p[0]: p for p in progs}
    names = set(by_name)
    assert len(names) == len(progs)
    for policy in policies:
        if policy["codebook"] == "fitq_plain8":
            assert policy["bits"] == 8
            assert policy["native_program"] == f"trellis_{policy['shape']}_fitq_plain8_k8"
            assert policy["a8_program"] == policy["native_program"] + "_a8"
        else:
            assert policy["codebook"] == "fitq_q4k6"
            assert "bits" not in policy  # K6 omits default bits key
        assert "fused_program" not in policy
        assert policy["native_program"] in names
        expected_input = f"trellis_input_k{policy['input_features']}_bf16_fitq2"
        assert policy["native_input"] == expected_input
        assert policy["native_input"] in names
        in_op, in_params, in_compile = by_name[expected_input][1:]
        assert in_op == "trellis_input" and in_params["fitq2_order"] is True
        assert in_params["features"] == policy["input_features"] and in_params["output_dtype"] == "bf16"
        assert in_compile() == in_params
        assert policy["output_program"] in names
        assert policy["a8_program"] in names
        assert len(f"dense_trellis_k6_{policy['native_program']}".encode("utf-8")) < 128
        assert len(f"dense_trellis_k6_{policy['a8_program']}".encode("utf-8")) < 128

    # bind_fitq_abi(...) binds FP32 row scales to all 40 FITQ linears (20 A16 + 20 A8) and leaves transforms alone.
    work = [("dense_trellis_k6", *item) for item in progs]
    fam_manifest = {}
    plain["bind_fitq_abi"](work, fam_manifest)
    assert fam_manifest == {"fitq_abi": 1}
    fitq_entries = [entry for entry in work if entry[2].startswith("trellis_linear")]
    transform_entries = [entry for entry in work if not entry[2].startswith("trellis_linear")]
    assert len(fitq_entries) == 40
    assert all(entry[3]["fitq_abi"] == 1 for entry in fitq_entries)
    assert all("fitq_abi" not in entry[3] for entry in transform_entries)

    # Older pin without dense FITQ emits zero policies and zero orphaned transforms for glimmer.
    no_fitq = _fitq_exporter(monkeypatch, False)
    assert no_fitq["row_policies"](("glimmer",)) == []
    assert no_fitq["programs"](families=("glimmer",), input_dtype="bf16") == []

    # Combining glimmer with all existing families causes zero collateral drift on existing programs/policies.
    sys.modules["b12x.integration.cuteafd.trellis_linear"].compile_trellis_linear_static_aot = lambda **params: params
    existing = tuple(f for f in plain["FAMILY_SHAPES"] if f != "glimmer")
    base_progs = plain["programs"](families=existing, input_dtype="bf16")
    base_policies = plain["row_policies"](existing)
    combo_progs = plain["programs"](families=(*existing, "glimmer"), input_dtype="bf16")
    combo_policies = plain["row_policies"]((*existing, "glimmer"))
    base_by_name = {p[0]: p[:3] for p in base_progs}
    assert {p[0]: p[:3] for p in combo_progs if p[0] in base_by_name} == base_by_name
    assert [p for p in combo_policies if not p["shape"].startswith("glimmer_")] == base_policies


def test_muse_glimmer_rust_a8_rows_and_shapes_match_exporter(monkeypatch):
    """Guard against drift between `export_b12x_dense_trellis_k6_aot.py` and Rust admission/tests
    (`FITQ_A8_COMPILED_ROWS` and `GLIMMER_EXPORT_SHAPES`)."""
    import re

    plain = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)

    admission_rs = (
        ROOT / "rust/crates/cuteafd-loader-muse-glimmer/src/plan/admission.rs"
    ).read_text(encoding="utf-8")
    m = re.search(r"pub const FITQ_A8_COMPILED_ROWS:\s*usize\s*=\s*(\d+);", admission_rs)
    assert m is not None, "FITQ_A8_COMPILED_ROWS missing from Muse-Glimmer admission.rs"
    assert int(m.group(1)) == plain["FITQ_A8_MAX_ROWS"]

    testing_rs = (
        ROOT / "rust/crates/cuteafd-loader-muse-glimmer/src/families/muse_glimmer/testing.rs"
    ).read_text(encoding="utf-8")
    block = re.search(
        r"pub const GLIMMER_EXPORT_SHAPES:\s*&\[\(&str,\s*usize,\s*usize,\s*usize,\s*&str\)\]\s*=\s*&\[(.*?)\];",
        testing_rs,
        re.DOTALL,
    )
    assert block is not None, "GLIMMER_EXPORT_SHAPES missing from Muse-Glimmer testing.rs"
    rust_shapes = [
        (name, int(k), int(n), int(side), out_dtype)
        for name, k, n, side, out_dtype in re.findall(
            r'\("([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*"([^"]+)"\)',
            block.group(1),
        )
    ]
    exporter_shapes = [
        (name, k, n, side, plain["output_dtype"](k, n, side))
        for name, k, n, side in plain["GLIMMER_SHAPES"]
    ]
    assert rust_shapes == exporter_shapes


def test_bind_fitq_abi_geometry_applies_before_export_to_c_plan_capture():
    """#1041 regression: export_b12x_dsv4_aot must bind fitq_abi onto program.geometry
    before export_to_c so compare-sm-exports.py records the same geometry as dsv4_programs.json."""
    from collections.abc import Mapping
    import dataclasses

    path = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
    source = path.read_text(encoding="utf-8")
    assert "_bind_fitq_abi_geometry(program, family, params)" in source
    assert source.count("_bind_fitq_abi_geometry(program, family, params)\n") >= 2

    @dataclasses.dataclass(frozen=True)
    class FakeProgram:
        geometry: dict

    ns = {"dataclasses": dataclasses, "Mapping": Mapping}
    block_start = source.index("def _bind_fitq_abi_geometry(")
    block_end = source.index("\ndef compile_program_task(", block_start)
    exec(source[block_start:block_end], ns)
    bind = ns["_bind_fitq_abi_geometry"]

    p = FakeProgram(geometry={"codebook": "fitq_q4k6", "bits": 6})
    bound = bind(p, "dense_trellis_k6", {"fitq_abi": 1})
    assert bound.geometry == {"codebook": "fitq_q4k6", "bits": 6, "fitq_abi": 1}
    assert "fitq_abi" not in p.geometry  # original frozen dataclass untouched

    unchanged = bind(p, "dense_trellis_k6", {})
    assert unchanged is p
    other_family = bind(p, "qwen4", {"fitq_abi": 1})
    assert other_family is p


def _stack_exporter(monkeypatch):
    plain = _fitq_exporter(monkeypatch, True, fused=True, a8=True, q4k6=True)
    tl = sys.modules["b12x.integration.cuteafd.trellis_linear"]
    tt = sys.modules["b12x.integration.cuteafd.trellis_transform"]
    tl.compile_trellis_input_a8_decode_aot = lambda **params: ("input_a8_decode", params)
    tl.compile_trellis_linear_a8_decode_prequant_aot = lambda **params: ("prequant_a8_decode", params)
    tl.compile_trellis_linear_a8_decode_stacked_aot = lambda **params: ("stacked_a8_decode", params)
    tt.compile_trellis_output_stacked_aot = lambda **params: ("output_stacked", params)

    caps = sys.modules["_sparkinfer_capabilities"]
    caps.require_fitq_a8_decode = lambda source=None: None
    caps.supports_fitq_a8_decode_live = lambda source=None: True
    return plain


def test_fitq_a8_decode_stack_geometries_match_native_compiler(monkeypatch):
    # Both compile_trellis_linear_a8_decode_stacked_aot and
    # compile_trellis_output_stacked_aot accept only two or four whole matrices.
    module = _stack_exporter(monkeypatch)
    for family, stacks in module["A8_DECODE_STACKS"].items():
        for stem, k, widths, _ in stacks:
            assert len(widths) in (2, 4), (family, stem, widths)
            assert all(n > 0 and n % 128 == 0 for n in (k, *widths)), (family, stem, k, widths)


@pytest.mark.parametrize("families", [("glmf",), ("hy4f", "glmf", "qwen4moe", "nemochonk")])
def test_glmf_fitq_a8_decode_stacked_exact_and_union_builds(monkeypatch, families):
    module = _stack_exporter(monkeypatch)
    assert module["FITQ_A8_DECODE_DEFAULT_FAMILIES"] == module["FITQ_A8_DECODE_FAMILIES"]
    assert "glmf" in module["FITQ_A8_DECODE_DEFAULT_FAMILIES"]
    assert "glmf" not in module["FITQ_A8_DECODE_LIVE_CONSUMERS"]
    work = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
    before = len(work)
    manifest = {"row_policies": module["row_policies"](families)}
    module["add_fitq_a8_decode"](work, manifest, families, a8_families=("glmf",))
    module["bind_fitq_abi"](work, manifest)
    names = [f"{family}_{name}" for family, name, *_ in work]
    assert len(names) == len(set(names))
    assert all(len(name.encode()) < 128 for name in names)
    added = {name: params for _, name, _, params, _ in work[before:]}
    assert not any(name.endswith("_live") or "qwen4moe_shared_act_joined" in name for name in added)
    stacks = manifest["a8_decode_stacks"]
    assert len(stacks) == 12
    assert {(s["input_features"], tuple(s["output_widths"]), s["codebook"], s["bits"]) for s in stacks} == {
        (4096, (width // ranks,) * 2, book, bits)
        for ranks in (1, 2) for width in (8192, 12288, 2048)
        for book, bits in (("fitq_q4k6", 6), ("fitq_plain8", 8))
    }
    for s in stacks:
        widths = tuple(s["output_widths"])
        counters = widths[0] in (12288, 6144)
        assert added[s["core_program"]]["counter_owner"] == counters
        assert added[s["input_program"]]["output_features"] == s["input_owner"] == (sum(widths) if counters else 12288)
        assert added[s["output_program"]] == dict(widths=widths, max_rows=64)
    # Shared shapes may be owned by another family in the union.
    rows = {(p["input_features"], p["output_features"], p["sharded_side"], p["codebook"]): p
            for p in manifest["row_policies"] if "a8_decode_program" in p}
    assert len(rows) == 2 * (len(module["GLMF_SHAPES"]) - 1)
    for s in stacks:
        n = s["output_widths"][0]
        if n in (8192, 4096):
            assert s["stack"] == ("kda_qk_stack" if n == 8192 else "kda_qk_stack_tp2")
            v = rows[4096, n, 1, s["codebook"]]
            assert v["a8_decode_input"] == s["input_program"]
            assert not added[v["a8_decode_program"]]["counter_owner"]
    for book in ("fitq_q4k6", "fitq_plain8"):
        q, kv = (rows[4096, n, 1, book] for n in (1536, 512))
        assert q["a8_decode_input"] == kv["a8_decode_input"]
        assert all(not added[p["a8_decode_program"]]["counter_owner"] for p in (q, kv))
        assert (4096, 154880, 1, book) not in rows
    assert all(added[s["core_program"]]["fitq_abi"] == 1 for s in stacks)


@pytest.mark.parametrize("families", [("glm54",), ("glm", "glm54"), ("kimik3", "glm", "glm54", "glmf")])
def test_glm54_has_int8_programs_for_every_matrix_and_leaves_glm_alone(monkeypatch, families):
    module = _stack_exporter(monkeypatch)
    build = lambda names: ([("dense_trellis_k6", *item) for item in module["programs"](families=names, input_dtype="bf16")],
                           {"row_policies": module["row_policies"](names)})
    # GLM 5.3's kv_a_padded is the one matrix GLM-5.4 doesn't take: its own has 576 outputs and stays BF16.
    # GLM-5.4 also adds its looped-layer full-indexer linears (`wq_b` 2048->4096 and `wk` 6144->128).
    shapes = {tuple(shape) for name, *shape in module["GLM54_SHAPES"]}
    head = {(6144, 154880, 1)}
    work, manifest = build(families)
    before = len(work)
    module["add_fitq_a8_decode"](work, manifest, families, a8_families=("glm54",), live_families=("glm54",))
    names = [name for _, name, *_ in work]
    assert len(names) == len(set(names))
    if families == ("glm54",):
        assert not any("mcg" in name or "mul1" in name for name in names)
    for book, bits in (("fitq_q4k6", 6), ("fitq_plain8", 8)):
        rows = {(p["input_features"], p["output_features"], p["sharded_side"]): p for p in manifest["row_policies"]
                if p["codebook"] == book and p.get("bits", 6) == bits}
        assert (6144, 640, 1) not in rows and shapes <= set(rows)
        for shape in shapes - head:
            for key in ("native_program", "native_input", "output_program", "a8_program", "a8_decode_input", "a8_decode_program"):
                assert rows[shape][key] in names, (shape, key)
            assert {f"{rows[shape][key]}_live" for key in ("a8_decode_input", "a8_decode_program")} <= set(names)
        assert "a8_program" not in rows[(6144, 154880, 1)] and "a8_decode_program" not in rows[(6144, 154880, 1)]
    params = {name: values for _, name, _, values, _ in work[before:]}
    stacks = manifest["a8_decode_stacks"]
    assert {(tuple(s["output_widths"]), s["codebook"]) for s in stacks} == {
        ((n, n), book) for n in (12288, 6144, 2048, 1024) for book in ("fitq_q4k6", "fitq_plain8")} and len(stacks) == 8
    for s in stacks:
        n = s["output_widths"][0]
        # The dense pair has an input step of its own width; the shared pair takes the step of the widest matrix.
        assert s["input_features"] == 6144 and s["input_owner"] == (2 * n if n >= 6144 else 12288)
        assert params[s["core_program"]]["counter_owner"] == (n >= 6144)
        assert params[s["input_program"]]["output_features"] == s["input_owner"]
        assert {f"{s[key]}_live" for key in ("input_program", "core_program", "output_program")} <= set(names)
    # A GLM 5.3 build has none of it.
    plain = [entry[:4] for entry in build(("glm",))[0]]
    assert not any("fitq" in entry[1] for entry in plain)
    if families == ("glm", "glm54"):
        # GLM-5.4's indexer linears (N=128 and N=4096) add only those two shared BF16 output transforms.
        glm54_only_outputs = {"trellis_output_n128_bf16", "trellis_output_n4096_bf16"}
        assert [entry[:4] for entry in work
                if "fitq" not in entry[1] and "glm54" not in entry[1] and entry[1] not in glm54_only_outputs] == plain


@pytest.mark.skipif(not (shutil.which("cmake") and shutil.which("ninja")), reason="requires CMake and Ninja")
def test_the_glm54_switch_adds_its_core_programs_with_or_without_glm(tmp_path):
    """The INT8 decode default names glm54, and only the switch builds it."""
    block, = re.findall(r"^set\(CUTEAFD_FITQ_A8_DECODE .*?^endforeach\(\)\n",
                        (ROOT / "native/CMakeLists.txt").read_text(), flags=re.S | re.M)
    def arguments(name, *switches):
        source = tmp_path / name
        source.mkdir()
        lines = "\n".join(f"set({switch} ON)" for switch in ("CUTEAFD_ENABLE_CUDA", *switches))
        (source / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(glm54_switch NONE)
{block}
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT / 'native'}")
set(CUTEAFD_CUDA_ARCHITECTURES "120")
{lines}
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(Python3_EXECUTABLE python3)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{ROOT / 'native/cmake/shared/dsv4_programs.cmake'}")
""")
        done = subprocess.run(["cmake", "-S", str(source), "-B", str(source / "build"), "-G", "Ninja"],
                              capture_output=True, text=True, timeout=60)
        if done.returncode:
            return done.stderr
        argv = (source / "build/dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
        value = lambda key: argv[argv.index(key) + 1].split(",") if key in argv else []
        return value("--dense-trellis-families"), value("--fitq-a8-decode-families")

    assert arguments("glm", "CUTEAFD_ENABLE_GLM_AOT") == (["glm"], [])
    assert arguments("glm54", "CUTEAFD_ENABLE_GLM_AOT", "CUTEAFD_ENABLE_GLM54_AOT") == (["glm", "glm54"], ["glm54"])
    assert arguments("alone", "CUTEAFD_ENABLE_GLM54_AOT") == (["glm54"], ["glm54"])


def test_an_edited_glm54_generator_is_exported_again(tmp_path):
    """The build's arguments stay the same, so only a dependency on the file can tell."""
    shutil.copytree(ROOT / "python/tools", tmp_path / "python/tools", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "native").mkdir()
    shutil.copytree(ROOT / "native/cmake", tmp_path / "native/cmake")
    exporter = tmp_path / "exporter"
    exporter.write_text("""#!/bin/sh
echo run >> "$RUNS"
while [ "$1" != --output-dir ]; do shift; done
mkdir -p "$2" && touch "$2/dsv4_programs.h" "$2/dsv4_programs.json" "$2/x.o"
""")
    exporter.chmod(0o755)

    def exports(switch):
        source, runs = tmp_path / switch, tmp_path / f"{switch}.runs"
        source.mkdir()
        (source / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(glm54_generator NONE)
set(CMAKE_AR true)
set(CMAKE_CURRENT_SOURCE_DIR "{tmp_path / 'native'}")
set(CUTEAFD_CUDA_ARCHITECTURES "120")
set({switch} ON)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(Python3_EXECUTABLE "{exporter}")
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{tmp_path / 'native/cmake/shared/dsv4_programs.cmake'}")
""")
        env = {**os.environ, "RUNS": str(runs)}
        subprocess.run(["cmake", "-S", source, "-B", source / "build", "-G", "Ninja"], check=True, timeout=60, env=env)

        def build():
            subprocess.run(["cmake", "--build", source / "build", "--target", "cuteafd_dsv4_programs_export"],
                           check=True, timeout=60, env=env)
            return len(runs.read_text().splitlines())

        counts = [build()]
        archive = source / "build/dsv4_programs/libcuteafd_dsv4_programs.a"
        archive.touch()  # the stand-in for ar writes none
        counts.append(build())
        later = archive.stat().st_mtime + 5
        os.utime(tmp_path / "python/tools/aot/glm54_programs.py", (later, later))
        return counts + [build()]

    assert exports("CUTEAFD_ENABLE_GLM54_AOT") == [1, 1, 2]
    assert exports("CUTEAFD_ENABLE_GLM_AOT") == [1, 1, 1]


@pytest.mark.parametrize("families", [("hy4f",), ("hy4", "hy4f", "glmf", "qwen4moe", "nemochonk")])
def test_hy4f_fitq_a8_decode_programs(monkeypatch, families):
    """INT8 decode of Hy4-flash: every matrix that also prefills in INT8, one input step per input width, and the
    pairs of gate and up. Other families keep their programs."""
    module = _stack_exporter(monkeypatch)
    assert "hy4f" in module["FITQ_A8_DECODE_DEFAULT_FAMILIES"] and "hy4f" not in module["FITQ_A8_DECODE_LIVE_CONSUMERS"]
    work = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
    before = len(work)
    manifest = {"row_policies": module["row_policies"](families)}
    module["add_fitq_a8_decode"](work, manifest, families, a8_families=("hy4f",))
    module["bind_fitq_abi"](work, manifest)
    names = [name for _, name, *_ in work]
    assert len(names) == len(set(names)) and all(len(f"dense_trellis_k6_{name}".encode()) < 128 for name in names)
    added = {name: params for _, name, _, params, _ in work[before:]}
    assert not any("kv_b" in name or "lm_head" in name or name.endswith("_live") for name in added)
    shapes = {name: (k, n, side) for name, k, n, side in module["HY4F_SHAPES"]
              if name in module["HY4F_FITQ_STEMS"] and "kv_b" not in name}
    policies = {(p["input_features"], p["output_features"], p["sharded_side"], p["codebook"]): p
                for p in manifest["row_policies"] if "a8_decode_program" in p}
    books = {"fitq_q4k6": 6, "fitq_plain8": 8}
    draft = {(k, n, side, "fitq_q4k6") for name, k, n, side in (*module["HY4F_SHAPES"], *module["HY4F_DFLY_FQ6"])
             if name.startswith("hy4f_draft_")}
    assert len(shapes) == 19 and len(draft) == 6
    assert set(policies) == draft | {(*shape, book) for shape in shapes.values() for book in books}
    widest = {}
    for k, n, _, book in policies:
        widest[k, book] = max(widest.get((k, book), 0), n)
    for (k, n, side, book), policy in policies.items():
        step, core = added[policy["a8_decode_input"]], added[policy["a8_decode_program"]]
        assert step == dict(input_features=k, output_features=widest[k, book], codebook=book, max_rows=64)
        assert core == dict(input_features=k, output_features=n, bits=books[book], codebook=book, sharded_side=side,
                            max_rows=64, input_dtype="bf16", counter_owner=n == widest[k, book], fitq_abi=1)
        assert policy["a8_program"] in names
    stacks = {(s["output_widths"][0], s["codebook"]): s for s in manifest["a8_decode_stacks"]}
    assert set(stacks) == {(n, book) for n in (13824, 6912, 1536, 768) for book in books}
    for (n, book), stack in stacks.items():
        # The wide pair counts arrivals behind an input step of its own; the narrow one shares that of its input width.
        counters, core = n in (13824, 6912), added[stack["core_program"]]
        assert (stack["input_features"], stack["output_widths"], stack["bits"]) == (3072, [n, n], books[book])
        assert stack["input_owner"] == added[stack["input_program"]]["output_features"] == (2 * n if counters else 16384)
        assert (stack["input_program"] == f"trellis_input_k3072_{book}_a8_decode") == (not counters)
        assert core["counter_owner"] == counters and tuple(core["output_widths"]) == (n, n)
        assert added[stack["output_program"]] == dict(widths=(n, n), max_rows=64)
    assert len(added) == len(widest) + len(policies) + 2 * (4 + 2) + 4


@pytest.mark.parametrize("family, families, singles, pairs", [
    ("glmf", ("glmf",), 18, 6), ("glmf", ("hy4f", "glmf", "qwen4moe", "nemochonk"), 18, 6),
    ("hy4f", ("hy4f",), 19, 4), ("hy4f", ("hy4f", "glmf", "qwen4moe", "nemochonk"), 19, 4)])
def test_extra_fitq_codes_decode_in_int8_as_fq6_does(monkeypatch, family, families, singles, pairs):
    """The programs of each code a build adds mirror those of fq6, one by one. The others stay as they are."""
    module = _stack_exporter(monkeypatch)
    books = {"fitq_fq2": 2020, "fitq_q3k2p5": 10325, "fitq_fq3": 2030, "fitq_q2k3p5": 10235,
             "fitq_t4": 4, "fitq_q3k4p5": 10345, "fitq_q3k5": 1035, "fitq_q3k5p5": 10355}

    def build(codes, a8_families=(family,), live=()):
        work = [("dense_trellis_k6", *item) for item in module["programs"](families=families, input_dtype="bf16")]
        manifest = {"row_policies": module["row_policies"](families)}
        if codes:
            module["add_fitq_extra_codes"](work, manifest, families, codes)
        before = len(work)
        module["add_fitq_a8_decode"](work, manifest, families, a8_families=a8_families, live_families=live)
        assert len({entry[1] for entry in work}) == len(work)
        return {name: (op, params) for _, name, op, params, _ in work[before:]}, manifest

    def of(items, book):
        """What names or uses `book`, with the name and width of fq6 in its place."""
        text = json.dumps(items, sort_keys=True)
        return json.loads(text.replace(book, "fitq_q4k6").replace(f'"bits": {books[book]}', '"bits": 6'))

    for live in ((), (family,)):
        plain, before = build((), live=live)
        programs, manifest = build(("fq5p5", "fq5", "fq4p5", "fq4", "fq3p5", "fq3", "fq2p5", "fq2"), live=live)
        assert {name: programs[name] for name in plain} == plain
        added = {name: entry for name, entry in programs.items() if name not in plain}
        # The drafter only supports fq6. The body code ladder has no
        # draft cores or their dedicated K9216, K4608 and K6144 ingress.
        draft_only = ("trellis_input_k9216_", "trellis_input_k4608_", "trellis_input_k6144_")
        fq6 = {name: entry for name, entry in plain.items() if "fitq_q4k6" in name
               and not (family == "hy4f" and ("hy4f_draft_" in name or name.startswith(draft_only)))}
        assert len(added) == len(books) * len(fq6) and len(fq6) == (1 + bool(live)) * 34
        named = lambda manifest, book: {(p["input_features"], p["output_features"], p["sharded_side"]): [
            p["a8_decode_input"], p["a8_decode_program"]] for p in manifest["row_policies"]
            if p["codebook"] == book and "a8_decode_program" in p and not p["shape"].startswith("hy4f_draft_")}
        stacks = lambda manifest, book: [s for s in manifest["a8_decode_stacks"] if s["codebook"] == book]
        assert len(manifest["a8_decode_stacks"]) == (2 + len(books)) * pairs and len(named(before, "fitq_q4k6")) == singles
        for book in books:
            assert of({name: entry for name, entry in added.items() if re.search(rf"{book}(?!p)", name)}, book) == json.loads(json.dumps(fq6))
            strings = lambda rows: {str(key): value for key, value in rows.items()}
            assert of(strings(named(manifest, book)), book) == strings(named(before, "fitq_q4k6"))
            assert of(stacks(manifest, book), book) == stacks(before, "fitq_q4k6")
    if "nemochonk" in families:
        programs, manifest = build(("fq5",), ("nemochonk",))
        assert any("fitq_q3k5" in name for name in programs)
        assert all("a8_decode_program" in row for row in manifest["row_policies"]
                   if row["codebook"] == "fitq_q3k5" and row["shape"].startswith("nemochonk_")
                   and "lm_head" not in row["shape"])


def test_nemochonk_fitq_a8_decode_stacked_exact_and_union_builds(monkeypatch):
    """#1148 NemoChonk dense FITQ INT8 decode (Part 1): exact-row single & 4-matrix GDP stacks
    across fq6 and plain8 (zero unconnected *_live twins), DSA non-counter-owner Reuse eligibility,
    union-build hy4f collision safety, <128B names, and zero collateral drift on default exports."""
    plain = _stack_exporter(monkeypatch)
    assert "nemochonk" in plain["FITQ_A8_DECODE_FAMILIES"]
    assert "nemochonk" not in plain["FITQ_A8_DECODE_LIVE_CONSUMERS"]
    assert plain["FITQ_A8_DECODE_DEFAULT_FAMILIES"] == plain["FITQ_A8_DECODE_FAMILIES"]

    # 1. Explicit narrowing to qwen4moe leaves a nemochonk-only export untouched,
    #    while default (a8_families=None) exports NemoChonk's 140 exact-row INT8 programs (#1221, #1629, #1698).
    base_progs = plain["programs"](families=("nemochonk",), input_dtype="bf16")
    work_narrow = [("dense_trellis_k6", *item) for item in base_progs]
    manifest_narrow = {"row_policies": plain["row_policies"](("nemochonk",))}
    before = list(work_narrow)
    plain["add_fitq_a8_decode"](work_narrow, manifest_narrow, ("nemochonk",), a8_families=("qwen4moe",))
    assert work_narrow == before
    assert manifest_narrow["a8_decode_stacks"] == []
    assert not any("a8_decode_program" in p for p in manifest_narrow["row_policies"])

    work_default = [("dense_trellis_k6", *item) for item in base_progs]
    manifest_default = {"row_policies": plain["row_policies"](("nemochonk",))}
    plain["add_fitq_a8_decode"](work_default, manifest_default, ("nemochonk",))
    assert len(work_default) - len(base_progs) == 140
    assert len(manifest_default["a8_decode_stacks"]) == 8

    # 2. Standalone NemoChonk via export_b12x_dsv4_aot's FITQ_A8_DECODE_LIVE_CONSUMERS filter
    #    exports ONLY the 140 active exact-row INT8 programs (zero unused *_live twins).
    live_for_dsv4 = tuple(f for f in ("nemochonk",) if f in plain["FITQ_A8_DECODE_LIVE_CONSUMERS"])
    assert live_for_dsv4 == ()
    work_exact = [("dense_trellis_k6", *item) for item in base_progs]
    manifest_exact = {"row_policies": plain["row_policies"](("nemochonk",))}
    plain["add_fitq_a8_decode"](
        work_exact, manifest_exact, ("nemochonk",), a8_families=("nemochonk",), live_families=live_for_dsv4,
    )
    added_exact = work_exact[len(base_progs):]
    # 15 distinct K * 2 books = 30 single inputs; 45 body shapes * 2 books = 90 single cores;
    # 4 GDP stacks * (2 inputs + 2 cores + 1 output) = 20 stack programs => 140 exact total.
    assert len(added_exact) == 140
    assert not any(suf.endswith("_live") for _, suf, *_ in added_exact)
    assert not any("qwen4moe_shared_act_joined" in suf for _, suf, *_ in added_exact)
    full_names = [f"{fam}_{suf}" for fam, suf, *_ in work_exact]
    assert len(full_names) == len(set(full_names))
    assert all(len(name.encode("utf-8")) < 128 for name in full_names), [
        n for n in full_names if len(n.encode("utf-8")) >= 128
    ]

    # Verify all 4 GDP stacks across both fitq_q4k6 and fitq_plain8 (8 stack records).
    stacks = manifest_exact["a8_decode_stacks"]
    assert len(stacks) == 8
    assert {(s["stack"], s["input_features"], tuple(s["output_widths"]), s["bits"], s["codebook"], s["input_owner"])
            for s in stacks} == {
        ("flash_gdp_qkvg", 5632, (5120, 15360, 7680, 2560), 6, "fitq_q4k6", 30720),
        ("flash_gdp_qkvg", 5632, (5120, 15360, 7680, 2560), 8, "fitq_plain8", 30720),
        ("flash_gdp_qkvg_tp2", 5632, (2560, 7680, 3840, 1280), 6, "fitq_q4k6", 15360),
        ("flash_gdp_qkvg_tp2", 5632, (2560, 7680, 3840, 1280), 8, "fitq_plain8", 15360),
        ("nano_gdp_qkvg", 3072, (3072, 9216, 4608, 1536), 6, "fitq_q4k6", 18432),
        ("nano_gdp_qkvg", 3072, (3072, 9216, 4608, 1536), 8, "fitq_plain8", 18432),
        ("nano_gdp_qkvg_tp2", 3072, (1536, 4608, 2304, 768), 6, "fitq_q4k6", 9216),
        ("nano_gdp_qkvg_tp2", 3072, (1536, 4608, 2304, 768), 8, "fitq_plain8", 9216),
    }

    # Verify K=5632 and K=3072 owners are dense_up (22528 / 12288) so DSA wq/wk/wv are non-counter-owners.
    cores_exact = {suf: params for _, suf, op, params, _ in added_exact
                   if op == "trellis_linear_fitq_a8_decode_prequant"}
    for book_sfx in ("fitq_q4k6", "fitq_plain8_k8"):
        assert cores_exact[f"trellis_nemochonk_flash_dense_up_{book_sfx}_a8_decode"]["counter_owner"] is True
        assert cores_exact[f"trellis_nemochonk_flash_dsa_q_{book_sfx}_a8_decode"]["counter_owner"] is False
        assert cores_exact[f"trellis_nemochonk_flash_dsa_kv_{book_sfx}_a8_decode"]["counter_owner"] is False
        assert cores_exact[f"trellis_nemochonk_nano_dense_up_{book_sfx}_a8_decode"]["counter_owner"] is True
        assert cores_exact[f"trellis_nemochonk_nano_dsa_q_{book_sfx}_a8_decode"]["counter_owner"] is False
        assert cores_exact[f"trellis_nemochonk_nano_dsa_kv_{book_sfx}_a8_decode"]["counter_owner"] is False
    # LM heads stay 16-bit only.
    for row in manifest_exact["row_policies"]:
        if row["shape"].endswith(plain["LM_HEADS"]):
            assert "a8_decode_program" not in row and "a8_decode_input" not in row

    # 3. Union build (`hy4f` + `nemochonk`) preserves hy4f-owned shared geometries AND emits all 8 NemoChonk stacks.
    union_progs = plain["programs"](families=("hy4f", "nemochonk"), input_dtype="bf16")
    work_union = [("dense_trellis_k6", *item) for item in union_progs]
    manifest_union = {"row_policies": plain["row_policies"](("hy4f", "nemochonk"))}
    plain["add_fitq_a8_decode"](
        work_union, manifest_union, ("hy4f", "nemochonk"),
        a8_families=("nemochonk",), live_families=live_for_dsv4,
    )
    assert len(manifest_union["a8_decode_stacks"]) == 8
    union_names = {suf for _, suf, *_ in work_union}
    assert "trellis_hy4f_gate_dsa_tp2_fitq_q4k6_a8_decode" in union_names
    assert not any(suf.endswith("_a8_decode_live") for suf in union_names)
    # bind_fitq_abi tags every FITQ linear (including stacked a8_decode) with fitq_abi=1.
    plain["bind_fitq_abi"](work_union, manifest_union)
    assert manifest_union["fitq_abi"] == 1
    for _, suf, op, params, _ in work_union:
        if op.startswith("trellis_linear") and params.get("codebook", "").startswith("fitq_"):
            assert params.get("fitq_abi") == 1, suf

