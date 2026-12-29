"""CPU-only classification and offline export coverage for the SM gate."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("compare_sm_exports", ROOT / "scripts/build/compare-sm-exports.py")
compare_sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_sm)


@pytest.mark.parametrize("scope", ["all", "suspects"])
def test_minimax_adapter_groups_cover_whole_and_half_head_programs(scope):
    jobs = {name: (script, args) for name, script, args in compare_sm.jobs(scope)}
    for label, selectors in {
        "attention": "attention_decode,attention_extend,attention_decode_h32,attention_extend_h32",
        "kv-pack": "kv_pack,kv_pack_h2",
        "index-producer": "index_producer",
        "indexer": "index_decode,index_prefill",
    }.items():
        assert jobs[f"minimax-{label}"] == ("export_b12x_dsv4_aot.py", [
            "--geometry", "minimax", "--decode-rows", "64", "--prefill-rows", "4096",
            "--only", selectors])


def cuda_elf(payload=b"kernel"):
    # Minimal CUDA ELF64 with one file-backed section, matching CuTe's images.
    data = bytearray(128 + len(payload))
    data[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", data, 18, 190)
    struct.pack_into("<QQ", data, 32, 0, 64)
    struct.pack_into("<HHHH", data, 54, 56, 0, 64, 1)
    struct.pack_into("<I", data, 68, 1)
    struct.pack_into("<QQ", data, 88, 128, len(payload))
    data[128:] = payload
    return bytes(data)


def exports(tmp_path, host=(b"host", b"host"), kernels=(b"kernel", b"kernel"), scratch=(64, 64)):
    directories = [tmp_path / "188", tmp_path / "170"]
    for i, directory in enumerate(directories):
        directory.mkdir()
        (directory / "test.o").write_bytes(host[i] + cuda_elf(kernels[i]))
        (directory / "test.h").write_text("unchanged ABI\n")
        (directory / "comparison-context.json").write_text(json.dumps({
            "sms": (188, 170)[i], "capability": [12, 0], "cuda_initialized": False,
            "sparkinfer_revision": "pin", "source_tree_sha256": "tree", "exporter": "export.py", "args": [],
            "toolchain": {"torch": "test", "triton": "test", "nvidia-cutlass-dsl": "test"},
            "environment": {"CUTEAFD_EXPORT_NARROW_AOT": "1", "CUTEAFD_EXPORT_HC_LAGGED": "1"},
            "exporter_sha256": "exporter", "comparison_script_sha256": "script",
            "export_sources_sha256": {"export.py": "source"},
            "max_shared_memory_per_block": 101376, "max_shared_memory_per_multiprocessor": 102400,
        }))
        (directory / "table.json").write_text(json.dumps({
            "physical_sms": (188, 170)[i], "device": "offline", "artifacts": {"hash": "varies"},
            "programs": [{"name": "test", "scratch_bytes_at_capacity": scratch[i], "object_sha256": "varies"}],
        }))
    return directories


@pytest.mark.parametrize("value", ["188", "188,188", "0,170", "-1,170", "188,170,84", "x,170"])
def test_invalid_sms(value):
    with pytest.raises(Exception, match="SM counts|two distinct"):
        compare_sm.parse_sms(value)


def test_two_target_counts():
    assert compare_sm.parse_sms("188,170") == (188, 170)


@pytest.mark.parametrize("role,capability", [("coordinator", (12, 0)), ("spark", (12, 1))])
def test_segment_groups_follow_comparison_role(role, capability):
    _, exporter, extra = next(job for job in compare_sm.jobs("all") if job[0] == "native-experts")
    args = compare_sm.comparison_job_args(exporter, extra, role)
    assert exporter == "export_b12x_dsv4_aot.py"
    assert args == ["--geometry", "native_experts"]
    assert compare_sm.worker_capability({"exporter": exporter, "args": args, "role": role}) == capability


@pytest.mark.parametrize("exporter,args", [
    ("export_b12x_slices_aot.py", ["--role", "spark_w384"]),
    ("package_exl3_aot.py", ["--role", "spark"]),
    ("package_exl3_aot.py", ["--compact-companions"]),
    ("package_fp8_moe_aot.py", ["--role", "spark"]),
])
def test_existing_spark_workers_keep_sm121(exporter, args):
    assert compare_sm.worker_capability({"exporter": exporter, "args": args}) == (12, 1)


@pytest.mark.parametrize("geometry", ["flash", "pro", "glm", "glmf", "ml4", "kimik31"])
def test_context_decode_groups_cover_shipping_capacity_selectors(geometry):
    jobs = {name: args for name, _, args in compare_sm.jobs("all")}
    args = jobs[f"dsa-decode-{geometry}-m64"]
    assert args[args.index("--only") + 1] == "index_topk_decode_m64,scored_index_topk_decode_m64"
    assert args[args.index("--max-context") + 1] == "1048576"
    assert args[args.index("--context-split") + 1] == "on"
    if geometry == "glmf":
        assert jobs["dsa-decode-glmf-m128"][-1] == "index_topk_decode_m128"


def test_comparison_role_does_not_retarget_reply_or_backbone():
    for geometry in ("expert_reply", "flash", "inkling2"):
        payload = {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", geometry], "role": "spark"}
        assert compare_sm.worker_capability(payload) == (12, 0)


@pytest.mark.parametrize("scope", ["all", "suspects"])
@pytest.mark.parametrize("geometry,names", [
    ("flash", "index_topk_prefill_m4096"),
    ("pro", "index_topk_prefill_m4096"),
    ("glm", "index_topk_prefill_m4096"),
    ("glmf", "index_topk_prefill_m4096"),
    ("ml4", "index_topk_prefill_m4096"),
    ("kimik31", "index_topk_prefill_m4096,scored_index_topk_prefill_m4096"),
    ("minimax", "index_prefill"),
])
def test_dsa_prefill_groups_isolate_shared_contiguous_scorer(scope, geometry, names):
    selected = [job for job in compare_sm.jobs(scope) if job[0] == f"dsa-prefill-{geometry}"]
    assert selected == [(f"dsa-prefill-{geometry}", "export_b12x_dsv4_aot.py",
                         ["--geometry", geometry, "--prefill-rows", "4096", "--only", names])]


def test_draft_bf16_group_matches_exported_shapes():
    exporter = compare_sm.load_file("test_draft_bf16_exporter", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    assert exporter.flash_native_bf16_shapes() == {(1536,16384),(1536,8192),
                                          (16384,4096),(8192,4096),(4096,4096),
                                          (4096,1536),(4096,512),(4096,12288),(4096,6144),
                                          (12288,4096),(6144,4096),(4096,2048),(4096,1024),
                                          (2048,4096),(1024,4096)}
    assert exporter.flash_native_bf16_shapes() <= exporter.draft_bf16_shapes().keys()
    expected = ",".join(f"k{k}_n{n}" for k, n in sorted(exporter.draft_bf16_shapes()))
    for scope in ("all", "suspects"):
        job, = (job for job in compare_sm.jobs(scope) if job[0] == "draft-bf16")
        assert job[1:] == ("export_b12x_dsv4_aot.py", ["--geometry", "qwen38", "--only", expected])


def test_native_attention_groups_cover_checkpoint_shapes_and_f32_partials():
    exporter = compare_sm.load_file("test_native_attention_exporter", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    shapes = exporter.native_attention_shapes()
    assert shapes == {
        "glm": {(16384,2048),(8192,2048),(6144,16384),(6144,8192)},
        "kimik3": {(18432,1536),(9216,1536),(7168,12288),(7168,6144)},
        "step5": {(4096,12288),(4096,6144)},
        "muse": {(8192,8192),(8192,4096)},
        "ml4": {(8192,6144),(4096,6144),(6144,8192),(6144,4096),
                (24576,6144),(12288,6144),(6144,6144),(3072,6144),
                (6144,24576),(6144,12288),(6144,3072)},
    }
    assert exporter.native_attention_f32_shapes() == {(7168,6144),(4096,6144),(8192,4096),(6144,8192),(6144,4096),
                                                        (6144,12288),(6144,3072)}
    assert exporter.native_attention_bf16_f32_shapes() == {(7168,6144),(4096,6144),(8192,4096),(6144,8192),(8192,2048)}
    programs = exporter.native_attention_programs()
    muse_core = {(4096,8192),(1024,8192),(512,8192),(2048,8192),(8192,2048)}
    expected = {f"n{n}_k{k}_m{rows}{suffix}"
                for n,k in set().union(*shapes.values(), *exporter.mc_fp8_core_shapes().values()) | muse_core for rows in (64,4096)
                for suffix in (("", "_f32") if (n,k) in exporter.native_attention_f32_shapes() | exporter.mc_fp8_f32_shapes() | {(8192,2048)} else ("",))}
    assert exporter.native_fp8_head_shapes() == {(202112,8192),(154880,6144),(128896,4096),(163840,7168)}
    for n,k in exporter.native_fp8_head_shapes():
        expected.add(f"n{n}_k{k}_m64_f32")
        assert f"n{n}_k{k}_m4096_f32" not in expected, "head is microbatched at64rows"
    assert exporter.mc_fp8_core_shapes()["glm"] >= {(640,6144),(1024,6144),(6144,1024),(6144,2048)}
    assert exporter.mc_fp8_core_shapes()["step5"] >= {(384,4096),(768,4096),(4096,8192),(4096,13824)}
    assert exporter.mc_fp8_f32_shapes() == {(6144,1024),(6144,2048),(6144,6144),(7168,3072),(7168,16896)}
    assert len(programs) == len(expected) and {p[0] for p in programs} == expected
    jobs = {job[0]: job[1:] for job in compare_sm.jobs("all")}
    assert jobs["native-attention-fp8"] == ("export_b12x_dsv4_aot.py",
        ["--geometry", "native_attention", "--only", ",".join(p[0] for p in programs)])
    stems = {f"k{k}_n{n}" for family, family_shapes in shapes.items() if family != "ml4"
             for n,k in family_shapes}
    stems |= {"k6144_n512", "k6144_n576", "k8192_n512", "k8192_n1024", "k8192_n4096", "k8192_n2048",
              "k1024_n6144", "k6144_n6144", "k6144_n12288"}
    assert exporter.native_attention_bf16_shapes() == {
        (int(stem.split("_")[0][1:]), int(stem.split("_")[1][1:])) for stem in stems}
    assert all("native-core" in exporter.draft_bf16_shapes()[shape]
               for shape in ((8192,8192), (8192,1024), (8192,4096), (8192,512), (4096,8192)))
    assert all("native-core" in exporter.draft_bf16_shapes()[(6144,n)] for n in (512,576))
    stems |= {f"k{k}_n{n}_f32" for n,k in exporter.native_attention_bf16_f32_shapes()}
    args = jobs["native-attention-bf16"][1]
    assert args[:2] == ["--geometry", "muse"] and set(args[3].split(",")) == stems
    source = (ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text()
    assert "rows, Int32(64), Int64(scratch.toint()), stream" in source
    assert "canonical_fp8_gemv64_w8a16" in source
    oracle_source = (ROOT / "native/tests/draft_bf16_projection_selftest.py").read_text()
    tree = ast.parse(oracle_source)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "shapes"
             or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "F32_SHAPES"
                                                    for target in node.targets)]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "projection_oracle_inventory", "exec"), namespace)
    native_bf16 = {(k,n) for family, family_shapes in shapes.items() if family != "ml4"
                   for n,k in family_shapes}
    native_bf16.update((6144, n) for n in (512, 576))
    native_bf16.update(((1024,6144),(6144,6144),(6144,12288)))
    native_bf16.update((8192, n) for n in (512, 1024, 2048, 4096))
    assert native_bf16 <= namespace["shapes"]().keys()
    assert namespace["F32_SHAPES"] == {(k,n) for n,k in exporter.native_attention_bf16_f32_shapes()}


@pytest.mark.parametrize("hidden,heads", [(6144, 128), (4096, 64)])
def test_mimo_tp2_draft_exports_cover_local_projection_shapes(hidden, heads):
    exporter = compare_sm.load_file("test_mimo_tp2_draft_exporter", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    shapes = exporter.draft_bf16_shapes()
    family = f"dflash-mimo-{'pro' if hidden == 6144 else 'flash'}-tp2"
    expected = {(hidden * 5, hidden), (hidden, (heads // 2 + 8) * 128),
                (hidden, 1024), (heads // 2 * 128, hidden),
                (hidden, 16384), (8192, hidden)}
    assert {shape for shape, families in shapes.items() if family in families} == expected


def test_kimi_context_group_covers_both_tiles_formats_and_shared_primitives():
    job, = (job for job in compare_sm.jobs("all") if job[0] == "context-split-kimik3")
    stems = [f"mla_partial{cache}_h{begin}_t{tile}_m64"
             for cache in ("", "_fp8") for begin in (0, 48) for tile in (8, 16)]
    stems += ["paged_staging_gather", "paged_staging_gather_fp8", "lse_combine2"]
    assert len(stems) == len(set(stems)) == 11
    assert job == ("context-split-kimik3", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--context-split", "on", "--only", ",".join(stems)])


def test_spark_routed_groups_cover_all_shipped_weight_geometries_with_valid_inputs():
    groups = {name: args for name, _, args in compare_sm.jobs("all")}
    for geometry in compare_sm.ROUTED_GEOMETRIES:
        if geometry.startswith("glmfdense"):
            assert not any(name.startswith(f"routed-{geometry}-spark-") for name in groups)
            continue
        bf16_only = geometry.endswith(("_bf16", "_nvfp4", "_nvfp4a4"))
        for input_format in ("bf16", "wire"):
            name = f"routed-{geometry}-spark-{input_format}"
            assert (name in groups) == (input_format == "bf16" or not bf16_only)
            if name in groups:
                args = groups[name]
                assert args[args.index("--role") + 1] == "spark"
                assert args[args.index("--input") + 1] == input_format


def test_pro_native_tp3_has_equal_k32_geometry_without_v41_identity():
    path = ROOT / "python/tools/aot/export_b12x_slices_aot.py"
    tree = ast.parse(path.read_text())
    packages = compare_sm.load_file("compare_native_packages", ROOT / "python/tools/lib/spark_packages.py")
    policy = compare_sm.load_file("compare_native_policy", ROOT / "python/tools/lib/mxfp4_layouts.py")
    artifact, = packages.native_spark_artifacts("dsv4p")[3]
    assert (artifact.role, artifact.logical, artifact.stored) == (6, 1024, 1024)
    assert artifact.stored == policy.stored_width(7168, artifact.logical)
    tp8, = packages.native_spark_artifacts("v41")[8]
    assert tp8.stored == policy.stored_width(5120, tp8.logical) == 288
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "export")
    for node in ast.walk(function):
        test = ast.unparse(node.test).replace("'", '"') if isinstance(node, (ast.If, ast.IfExp)) else ''
        if isinstance(node, ast.If) and any(isinstance(child, ast.Raise) for child in node.body):
            assert not ('family != "v41"' in test and 'spark_tp3' in test)
        if isinstance(node, ast.IfExp) and isinstance(node.body, ast.Call) and isinstance(node.body.func, ast.Name) and node.body.func.id == "launch_geometry":
            assert 'family == "v41"' in test


@pytest.mark.parametrize("role,cmake", [
    ("rtx_backbone", "v41_local_experts.cmake"),
    ("rtx_tp2", "v41_tp2_experts.cmake"),
])
def test_v41_slice_gate_matches_ordered_serving_recipe(role, cmake):
    job = next(job for job in compare_sm.jobs("all") if job[0] == f"v41-slices-{role}")
    assert job[2] == ["--role", role, "--rows", compare_sm.V41_CAPACITIES,
                      "--width", "192", "--standard-names"]
    recipe = (ROOT / "native/cmake/families/deepseek_v41" / cmake).read_text()
    assert f"--role {role}" in recipe
    assert "--rows ${CUTEAFD_V41_TARGET_ROWS_ARG} --width 192 --standard-names" in recipe
    assert "--atomic-min-capacity" not in recipe


@pytest.mark.parametrize("family", ("v41", "dsv4f", "dsv4p"))
def test_native_artifact_gate_uses_the_serving_tile_and_output_recipe(family):
    packages = compare_sm.load_file("compare_artifact_recipes", ROOT / "python/tools/lib/spark_packages.py")
    artifacts = {artifact.name: artifact for values in packages.native_spark_artifacts(family).values()
                 for artifact in values}
    jobs = {name: args for name, _, args in compare_sm.jobs("all")}
    for role, artifact in artifacts.items():
        args = jobs[f"{family}-{role}"]
        width = 192 if family == "v41" and (
            not role.startswith("spark_w") or artifact.logical % 192 == 0) else 128
        rows = ("1,16,64,128,256,1024,4096" if role in ("spark", "spark_tp6", "spark_tp8")
                else compare_sm.V41_CAPACITIES) if family == "v41" else compare_sm.CAPACITIES
        assert args[args.index("--rows") + 1] == rows
        assert args[args.index("--width") + 1] == ",".join(
            f"{capacity}:{width}" for capacity in rows.split(","))
        assert ("--atomic-min-capacity" in args) == (
            family == "dsv4p" and not role.startswith("spark_w"))


def test_native_compare_jobs_resolve_the_exporters_shared_tile_and_split():
    family, hidden = "v41", 5120
    packages = compare_sm.load_file("compare_recipe_packages", ROOT / "python/tools/lib/spark_packages.py")
    policy = compare_sm.load_file("compare_recipe_policy", ROOT / "python/tools/lib/mxfp4_layouts.py")
    path = ROOT / "python/tools/aot/export_b12x_slices_aot.py"
    tree = ast.parse(path.read_text())
    export = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "export")
    width_assignment, = [node for node in ast.walk(export) if isinstance(node, ast.Assign)
                         and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                         and node.value.func.id == "native_slice_width"]
    pipeline, = [node for node in ast.walk(export) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "V41SlicePipeline"]
    split = next(keyword.value for keyword in pipeline.keywords if keyword.arg == "fc1_k_splits")
    jobs = {name: args for name, _, args in compare_sm.jobs("all")}
    artifacts = {artifact.name: artifact for values in packages.native_spark_artifacts(family).values()
                 for artifact in values}
    for role, artifact in artifacts.items():
        if role not in ("spark", "spark_tp6", "spark_tp8"):
            continue
        args = jobs[f"{family}-{role}"]
        fallback = dict(tuple(map(int, pair.split(":")))
                        for pair in args[args.index("--width") + 1].split(","))
        for capacity, width in fallback.items():
            namespace = dict(hidden=hidden, intermediate=artifact.logical, capacity=capacity,
                             selected_width=width, role=role, props=SimpleNamespace(major=12, minor=1),
                             native_slice_width=policy.native_slice_width,
                             native_fc1_k_splits=policy.native_fc1_k_splits)
            exec(compile(ast.fix_missing_locations(ast.Module(body=[width_assignment], type_ignores=[])),
                         str(path), "exec"), namespace)
            selected_split = eval(compile(ast.Expression(split), str(path), "eval"), namespace)
            assert namespace["selected_width"] == policy.native_slice_width(
                hidden, artifact.logical, 121, capacity, width)
            assert selected_split == policy.native_fc1_k_splits(hidden, artifact.logical, 121, capacity)
            if capacity <= 256:
                assert (namespace["selected_width"], selected_split) == (128, 2 if role == "spark_tp6" else 1)


@pytest.mark.parametrize("group,names", [
    ("residual", ["attn_res_c1_keep_append", "attn_res_c2_add_append",
                  "attn_res_c4_add", "attn_res_c5_add",
                  "attn_res_c9_add", "attn_res_c9_replace", "attn_res_c9_keep"]),
    ("latent", ["rmsnorm_h3584", "rmsnorm_h7168", "latent_down", "latent_up"]),
    ("situ", [f"situ_i{width}" for width in (3072, 6144, 16896, 33792)]),
    ("ffn", [f"ffn_{op}_i{width}" for width in (3072, 6144, 16896, 33792)
             for op in ("gate_up", "down")] +
            [f"ffn_gate_up_i{width}_comp" for width in (3072, 6144, 16896, 33792)]),
])
def test_kimi_w8_cross_sm_groups(group, names):
    job = next(job for job in compare_sm.jobs("suspects") if job[0] == f"kimi-{group}")
    assert job == (f"kimi-{group}", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", ",".join(names)])


@pytest.mark.parametrize("scope", ["suspects", "all"])
def test_kimi_k31_sparse_mla_has_an_exact_scoped_export_gate(scope):
    job, = (job for job in compare_sm.jobs(scope) if job[0] == "kimi-k31-sparse-mla")
    _, exporter, args = job
    assert exporter == "export_b12x_dsv4_aot.py"
    assert args[:3] == ["--geometry", "kimik31", "--only"]
    selected = args[3].split(",")
    expected = {
        f"sparse_mla{heads}{cache}_m{rows}"
        for rows in (64, 4096) for heads in ("", "_h96") for cache in ("", "_fp8")
    } | {
        f"sparse_mla_partial{cache}_h{begin}_m{rows}"
        for rows in (64, 4096) for cache in ("", "_fp8") for begin in (0, 48)
    }
    assert len(selected) == len(set(selected)) == 16
    assert set(selected) == expected


@pytest.mark.parametrize("scope", ["suspects", "all"])
def test_minimax_dense_has_an_exact_scoped_export_gate(scope):
    job, = (job for job in compare_sm.jobs(scope) if job[0] == "minimax-dense")
    _, exporter, args = job
    assert exporter == "export_b12x_dsv4_aot.py"
    assert args[:3] == ["--geometry", "minimax", "--only"]
    selected = args[3].split(",")
    shapes = {(6144, 8192), (6144, 512), (6144, 128), (8192, 6144),
              (6144, 12288), (12288, 6144), (6144, 3072), (3072, 6144),
              (6144, 4096), (6144, 256), (6144, 6144), (6144, 1536),
              (4096, 6144), (1536, 6144)}
    expected = {f"mxfp8_k{k}_n{n}_s1_a8" for k, n in shapes}
    expected |= {f"quant_k{k}_bf16_a8" for k in (1536, 3072, 4096, 6144, 8192, 12288)}
    assert len(selected) == len(set(selected)) == 20
    assert set(selected) == expected


def test_ml4_context_fc_has_a_scoped_cross_sm_gate():
    for scope in ("suspects", "all"):
        job = next(job for job in compare_sm.jobs(scope) if job[0] == "ml4-draft-context-fc")
        assert job == ("ml4-draft-context-fc", "export_b12x_dsv4_aot.py",
                       ["--geometry", "ml4", "--only", "draft_context_fc"])


def test_ml4_index_has_a_scoped_listed_cross_sm_gate():
    for scope in ("suspects", "all"):
        job = next(job for job in compare_sm.jobs(scope) if job[0] == "ml4-index")
        assert job == ("ml4-index", "export_b12x_dsv4_aot.py",
                       ["--geometry", "ml4", "--only",
                        "index_post_m64,index_post_nope_m64,index_post_m4096,index_post_nope_m4096"])
    result = subprocess.run([sys.executable, str(ROOT / "scripts/build/compare-sm-exports.py"), "--list"],
                            check=True, capture_output=True, text=True)
    assert result.stdout.splitlines().count("ml4-index") == 1


def test_mla_draft_cross_sm_group_and_checkpoint_neutral_registry(monkeypatch):
    names = ["mla_draft_producer_m64", "mla_draft_producer_fp8_m64", "mla_draft_output_m64",
             "mla_draft_attention_full_m64", "mla_draft_attention_w4096_m64",
             "mla_draft_attention_full_fp8_m64", "mla_draft_attention_w4096_fp8_m64",
             "mla_draft_partial_full_m64", "mla_draft_partial_w4096_m64",
             "mla_draft_partial_full_fp8_m64", "mla_draft_partial_w4096_fp8_m64",
             "mla_draft_lse_combine2"]
    job = next(job for job in compare_sm.jobs("suspects") if job[0] == "mla-draft-h64")
    assert job == ("mla-draft-h64", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", ",".join(names)])
    source = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
    tree = ast.parse(source.read_text())
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "mla_draft_programs"]
    calls = []

    def compile_fake(g, **kwargs):
        calls.append((g, kwargs))
        return kwargs

    combine_calls = []
    module = SimpleNamespace(context_split=SimpleNamespace(
        compile_lse_combine2_aot=lambda **kwargs: combine_calls.append(kwargs)), kimi_mla=SimpleNamespace(
        MlaDraftGeometry=lambda **kwargs: kwargs,
        **{f"compile_mla_draft_{op}_aot": compile_fake for op in ("producer", "output", "attention", "partial")}))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", module)
    ns = {}
    exec(compile(tree, str(source), "exec"), ns)
    programs = ns["mla_draft_programs"](64, 262144)
    assert {row[0] for row in programs} == set(names)
    for row in programs:
        row[-1]()
    assert combine_calls == [{"heads": 64, "has_sink": False}]
    assert calls == [({"window_size": None, "kv_cache": "bf16"}, {"max_rows": 64})] + [
        (dict(window_size=window, kv_cache=cache), dict(max_rows=64, **extra))
        for cache in ("bf16", "fp8")
        for window, extra in ((None, {}), (None, {"max_context": 262144}),
                              (None, {"max_context": 262144}), (4096, {"max_context": 262144}),
                              (4096, {"max_context": 262144}))]


@pytest.mark.parametrize("geometry", ["glm_stage", "glm2_stage", "glmf_stage", "glmf2_stage"])
def test_glm_stage_cross_sm_groups(geometry):
    name = geometry.replace("_", "-")
    job = next(job for job in compare_sm.jobs("all") if job[0] == name)
    assert job == (name, "export_b12x_dsv4_aot.py", ["--geometry", geometry])


def test_kimik3_package_and_route_registry_are_both_sm_gated(monkeypatch):
    jobs = compare_sm.jobs("all")
    for name, exporter, extra in [
        ("exl3-kimik3", "package_exl3_aot.py", []),
        ("exl3-kimik3-k23", "package_exl3_aot.py", ["--bits", "2,3"]),
        ("exl3-routes-kimik3", "export_b12x_exl3_routes_aot.py", []),
    ]:
        # Kimi K3 merges up to three 2752-row wave units, so its gate covers
        # the 5504/8256 extents the other EXL3 geometries never pack.
        assert [job for job in jobs if job[0] == name] == [
            (name, exporter, ["--geometry", "kimik3", "--capacities",
                              compare_sm.EXL3_CAPACITIES_KIMIK3, *extra])]
    # Negative control: the old list silently omitted the route registry.
    monkeypatch.setattr(compare_sm, "EXL3_GEOMETRIES",
                        tuple(g for g in compare_sm.EXL3_GEOMETRIES if g != "kimik3"))
    assert not any(job[0] == "exl3-routes-kimik3" for job in compare_sm.jobs("all"))


def test_mimop_k32_tp6_uses_production_exact_slice_export():
    job = next(job for job in compare_sm.jobs("all") if job[0] == "routed-mimop-tp6")
    assert job == ("routed-mimop-tp6", "package_fp8_moe_aot.py",
                   ["--geometry", "mimop", "--capacities", compare_sm.FP8_MOE_CAPACITIES,
                    "--layouts", "tp6", "--exact-slices"])


@pytest.mark.parametrize("geometry,bits", [
    ("qwen4", "45"), ("glm", "45"), ("glmf", "34"),
])
def test_compact_gate_matches_packager_spark_companions(tmp_path, monkeypatch, geometry, bits):
    name = f"exl3-compact-{geometry}-k{bits}"
    _, exporter, args = next(job for job in compare_sm.jobs("all") if job[0] == name)
    assert exporter == "package_exl3_aot.py"
    package = compare_sm.load_file("test_compact_package", ROOT / "python/tools/aot/package_exl3_aot.py")
    profiles = package.compact_profiles(geometry, package.build_profiles("spark", geometry))
    capacities = package.package_capacities(geometry, compare_sm.EXL3_CAPACITIES)
    recorded = []
    monkeypatch.setitem(sys.modules, "package_exl3_aot", package)
    monkeypatch.setitem(sys.modules, "export_b12x_exl3_aot", SimpleNamespace(
        export=lambda *values, **options: recorded.append((values, options))))
    compare_sm._export_exl3(args, tmp_path)
    assert [(values[0], values[1], values[2], values[3], values[5], values[6], values[7])
            for values, _ in recorded] == [
        (tmp_path / profile / f"m{rows}", width, experts, rows, "auto", topk, dtype)
        for profile, width, experts, topk, dtype, _ in profiles for rows in capacities]
    for values, options in recorded:
        assert values[4] == tuple(map(int, bits))
        assert options["compile_only"] and options["compact_weights"]
        assert not options.get("wire_input")
        width, rows = values[1], values[3]
        # The gate must export exactly the cell the packager claims: FC2 N128
        # cooperative, or FC2 N256 with dynamic claims on a measured compact
        # warp-specialized cell (GLM K4/K5 width 384 at 256/1024/2752/4096).
        ws = package.compact_ws_export(geometry, "spark", width, rows, tuple(map(int, bits)))
        assert bool(options.get("warp_specialized")) == ws
        assert bool(options.get("ws_dynamic_tiles")) == ws
        assert options["tile"] == (
            package.ws_tile(geometry, "spark", width, rows, compact=True) if ws
            else (64, 128, 64, 128))
        assert options.get("route_block", 8) == (
            package.compact_ws_route_block(geometry, "spark", width, rows) if ws
            else package.route_block(geometry, rows, 'coordinator'))
        assert options.get("swiglu_limit", 10.0) == package.swiglu_limit(geometry)
    widths = {profile[1] for profile in profiles}
    assert widths == ({256, 384} if geometry == "qwen4" else
                      {640} if geometry == "v41" else {384, 512, 768})


def test_identical_object_ignores_context_metadata(tmp_path):
    report = compare_sm.compare(*exports(tmp_path))
    assert report["programs"][0]["classification"] == "identical"
    assert report["manifest_changed_fields"] == []


def test_host_only_difference_is_not_device_code(tmp_path):
    report = compare_sm.compare(*exports(tmp_path, host=(b"grid=188", b"grid=170")))
    record = report["programs"][0]
    assert record["classification"] == "host-only"
    assert record["cubins_identical"]
    assert not record["object_identical"]


def test_cubin_difference_classified_separately(tmp_path):
    report = compare_sm.compare(*exports(tmp_path, kernels=(b"kernel188", b"kernel170"), scratch=(64, 128)))
    record = report["programs"][0]
    assert record["classification"] == "cubin-bytes"
    assert not record["cubins_identical"]
    assert "test.scratch_bytes_at_capacity" in record["metadata_changed_fields"]


def test_metadata_lookup_does_not_alias_prefix_siblings(tmp_path):
    left, right = exports(tmp_path)
    for i, directory in enumerate((left, right)):
        for stem in ("mla_kv_i8", "mla_kv_i8_i8", "table_extra", "plain", "plain_quant"):
            (directory / f"{stem}.o").write_bytes(b"host" + cuda_elf(b"kernel"))
            (directory / f"{stem}.h").write_text("unchanged ABI\n")
        (directory / "table.json").write_text(json.dumps({
            "physical_sms": (188, 170)[i],
            "device": "offline",
            "programs": [
                {"name": "test", "scratch_bytes_at_capacity": 64},
                {"name": "mla_kv_i8", "scratch_bytes_at_capacity": (64, 128)[i]},
                {"name": "plain", "scratch_bytes_at_capacity": (64, 256)[i]},
            ],
        }))
    report = compare_sm.compare(left, right)
    by_program = {row["program"]: row["metadata_changed_fields"] for row in report["programs"]}
    assert by_program["mla_kv_i8"] == ["mla_kv_i8.scratch_bytes_at_capacity"]
    assert by_program["mla_kv_i8_i8"] == []
    assert by_program["table_extra"] == []
    assert by_program["plain"] == ["plain.scratch_bytes_at_capacity"]
    assert by_program["plain_quant"] == []


def test_metadata_lookup_preserves_v41_fp8_variant_objects(tmp_path):
    left, right = exports(tmp_path)
    for i, directory in enumerate((left, right)):
        for suffix in ("_quant", "_quant_rope", "_gemm"):
            stem = f"v41_o_a_fp8_m64{suffix}"
            (directory / f"{stem}.o").write_bytes(b"host" + cuda_elf(b"kernel"))
            (directory / f"{stem}.h").write_text("unchanged ABI\n")
        (directory / "v41_fp8.json").write_text(json.dumps({
            "schema": 2,
            "variants": [{
                "label": "v41_o_a_fp8_m64",
                "scratch_bytes": (1024, 2048)[i],
                "quant_abi": {"symbol": "cuteafd_quant"},
                "quant_rope_abi": {"symbol": "cuteafd_quant_rope"},
                "gemm_abi": {"symbol": "cuteafd_gemm"},
            }],
        }))
    report = compare_sm.compare(left, right)
    by_program = {row["program"]: row["metadata_changed_fields"] for row in report["programs"]}
    for suffix in ("_quant", "_quant_rope", "_gemm"):
        assert by_program[f"v41_o_a_fp8_m64{suffix}"] == ["v41_o_a_fp8_m64.scratch_bytes"]


def test_missing_objects_fail_closed(tmp_path):
    left, right = exports(tmp_path)
    (right / "test.o").unlink()
    with pytest.raises(ValueError, match="object set mismatch"):
        compare_sm.compare(left, right)


@pytest.mark.parametrize("source_comparison", [False, True])
def test_inventory_changes_only_allowed_for_source_comparison(tmp_path, source_comparison):
    left, right = exports(tmp_path)
    if source_comparison:
        path = right / "comparison-context.json"
        context = json.loads(path.read_text())
        context["sms"] = 188
        path.write_text(json.dumps(context))
    (left / "removed.cubin").write_bytes(cuda_elf(b"old-route"))
    (right / "added.o").write_bytes(cuda_elf(b"new-route"))
    (right / "added.h").write_text("new ABI\n")
    if not source_comparison:
        with pytest.raises(ValueError, match="object set mismatch"):
            compare_sm.compare(left, right)
        return
    report = compare_sm.compare(left, right, source_comparison=True)
    assert report["added_programs"] == ["added.o"]
    assert report["removed_programs"] == ["removed.cubin"]
    assert [row["program"] for row in report["programs"]] == ["test"]
    assert report["programs"][0]["object_identical"]
    assert report["headers_changed"] == ["added.h"]


@pytest.mark.parametrize("side", ["added", "removed"])
@pytest.mark.parametrize("invalid", ["cuda", "header"])
def test_source_inventory_changes_require_cuda_and_object_headers(tmp_path, side, invalid):
    left, right = exports(tmp_path)
    path = right / "comparison-context.json"
    context = json.loads(path.read_text())
    context["sms"] = 188
    path.write_text(json.dumps(context))
    directory = right if side == "added" else left
    (directory / "route.o").write_bytes(b"not CUDA" if invalid == "cuda" else cuda_elf())
    if invalid == "cuda":
        (directory / "route.h").write_text("ABI\n")
    with pytest.raises(ValueError, match="no CUDA ELF" if invalid == "cuda" else "missing exported ABI"):
        compare_sm.compare(left, right, source_comparison=True)


def test_source_comparison_still_rejects_empty_inventory(tmp_path):
    left, right = exports(tmp_path)
    (right / "test.o").unlink()
    with pytest.raises(ValueError, match="object set mismatch"):
        compare_sm.compare(left, right, source_comparison=True)


def test_placement_worker_skips_only_aggregate_dispatch_header(tmp_path, monkeypatch):
    """Exercise both worker entry points with one paired program and a CPU-only compiler stub."""
    import importlib.metadata
    from contextlib import nullcontext

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", sys.argv.copy())
    monkeypatch.setattr(os, "environ", {**os.environ, "CUTEAFD_EXPORT_CACHE": "off", "CUTEAFD_SOURCE_ROOT": str(ROOT)})
    publisher = compare_sm.load_file("placement_dispatch", ROOT / "scripts/build/export-placement-inputs.py")
    exporter = compare_sm.load_file("dsv4_dispatch", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "test")
    monkeypatch.setitem(sys.modules, "_export_jobs", SimpleNamespace(export_slot=nullcontext, export_jobs=lambda: 1))
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", SimpleNamespace(describe_target=lambda *a, **kw: None))
    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        is_initialized=lambda: False, get_device_properties=lambda device: props)))

    class Program:
        abi = {"pointers": [], "scalars": [("rows", "int32")]}

        def __init__(self, sm_count):
            self.geometry = {"sm_count": sm_count}

        def scratch_bytes(self, rows):
            return {"workspace": rows * self.geometry["sm_count"]}

        def export_to_c(self, directory, label, symbol):
            (Path(directory) / f"{label}.o").write_bytes(cuda_elf(label.encode()))
            (Path(directory) / f"{label}.h").write_text(symbol)

    validated = []

    def validate(program, header, symbol):
        assert header.read_text() == symbol
        validated.append(header.stem)
        return {"symbol": symbol, "argument_count": 2}

    def run_exporter(path, *, run_name, init_globals):
        assert Path(path) == Path(exporter.__file__)
        vars(exporter).update(init_globals)
        exporter.main()

    monkeypatch.setattr(publisher.compare.runpy, "run_path", run_exporter)
    integration = SimpleNamespace(exportable_compilation=nullcontext, validate_exported_header=validate)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", integration)
    exporter.build_worklist = lambda args, props: ({"schema": 1, "programs": []}, [
        ("dsv4f", "decode", "sparse_mla", {"route": "decode"}, integration.AotProgram)])
    for mode in ("standalone", "placement"):
        # Each worker wraps its own export_to_c to record comparison plans.
        integration.AotProgram = type("AotProgram", (Program,), {})
        output = tmp_path / mode
        output.mkdir()
        payload = dict(output=str(output), sms=188, exporter="export_b12x_dsv4_aot.py", args=["--geometry", "flash"])
        if mode == "placement":
            sys.argv = publisher.worker_command(payload, tmp_path)[1:]
            publisher.main()
        else:
            publisher.compare.worker(payload)
    standalone, placement = tmp_path / "standalone", tmp_path / "placement"
    labels = ["dsv4f_decode_sm170", "dsv4f_decode_sm188"]
    assert validated == labels * 2
    header = (standalone / "dsv4_programs.h").read_text()
    assert '#define CUTEAFD_DSV4_PROGRAMS {"dsv4f_decode",' in header
    assert all(f'#include "{label}.h"' in header for label in labels)
    assert not (placement / "dsv4_programs.h").exists()
    for filename in ("dsv4_programs.json", "comparison-plans.json",
                     *(label + ext for label in labels for ext in (".o", ".h"))):
        assert (standalone / filename).read_bytes() == (placement / filename).read_bytes()


def removal_exports(tmp_path):
    left, right = exports(tmp_path)
    path = right / "comparison-context.json"
    context = json.loads(path.read_text())
    context["sms"] = 188
    path.write_text(json.dumps(context))
    (left / "removed.o").write_bytes(cuda_elf(b"old-route"))
    (left / "removed.h").write_text("old ABI\n")
    for directory in (left, right):
        path = directory / "table.json"
        table = json.loads(path.read_text())
        if directory == left:
            table["programs"].insert(0, {"name": "removed", "scratch_bytes_at_capacity": 0})
        path.write_text(json.dumps(table))
        names = [row["name"] for row in table["programs"]]
        (directory / "dsv4_programs.h").write_text("\n".join([
            "#pragma once", *(f'#include "{name}.h"' for name in names),
            "#define CUTEAFD_DSV4_CC_MINOR 0",
            "#define CUTEAFD_DSV4_PROGRAMS " + ", ".join(
                f'{{"{name}", init_{name}, load_{name}, call_{name}, 5, "iii", 0}}' for name in names), ""]))
    return left, right


@pytest.mark.parametrize("mutation", ["table_abi", "table_order", "macro", "include", "missing_record"])
def test_expected_removals_aggregate_survivor_changes_fail(tmp_path, mutation):
    left, right = removal_exports(tmp_path)
    path = right / "dsv4_programs.h"
    text = path.read_text()
    if mutation == "table_abi":
        text = text.replace('5, "iii", 0', '6, "iii", 0')
    elif mutation == "table_order":
        text = text.replace("init_test, load_test", "load_test, init_test")
    elif mutation == "macro":
        text = text.replace("CC_MINOR 0", "CC_MINOR 1")
    elif mutation == "include":
        text = text.replace('#include "test.h"', '#include "other.h"')
    else:
        baseline = left / "dsv4_programs.h"
        baseline.write_text(baseline.read_text().replace('"removed",', '"not_removed",'))
    path.write_text(text)
    with pytest.raises(ValueError, match="changed survivors|aggregate header"):
        compare_sm.compare(left, right, source_comparison=True, expected_removals={"removed"})


def test_expected_removals_exact_set_preserves_survivors(tmp_path):
    report = compare_sm.compare(*removal_exports(tmp_path), source_comparison=True,
                                expected_removals={"removed"})
    compare_sm.validate_expected_removals([report], {"removed"})
    assert report["removed_programs"] == ["removed.o"]
    assert report["programs"][0]["object_identical"]


@pytest.mark.parametrize("expected", [set(), {"removed", "missing"}])
def test_expected_removals_extra_or_missing_fails(tmp_path, expected):
    report = compare_sm.compare(*removal_exports(tmp_path), source_comparison=True,
                                expected_removals=expected)
    with pytest.raises(ValueError, match="expected removals mismatch"):
        compare_sm.validate_expected_removals([report], expected)


@pytest.mark.parametrize("mutation", ["object", "header", "metadata", "table", "orphan_header"])
def test_expected_removals_changed_survivor_fails(tmp_path, mutation):
    left, right = removal_exports(tmp_path)
    if mutation == "object":
        (right / "test.o").write_bytes(cuda_elf(b"changed-route"))
    elif mutation == "header":
        (right / "test.h").write_text("changed ABI\n")
    elif mutation == "orphan_header":
        (right / "orphan.h").write_text("unrelated ABI\n")
    else:
        path = right / "table.json"
        table = json.loads(path.read_text())
        if mutation == "metadata":
            table["programs"][0]["scratch_bytes_at_capacity"] += 1
        else:
            table["schema"] = 99
        path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="changed survivors"):
        compare_sm.compare(left, right, source_comparison=True, expected_removals={"removed"})


def test_expected_removals_added_program_fails(tmp_path):
    left, right = removal_exports(tmp_path)
    (right / "added.cubin").write_bytes(cuda_elf())
    report = compare_sm.compare(left, right, source_comparison=True, expected_removals={"removed"})
    with pytest.raises(ValueError, match="added=.*added.cubin"):
        compare_sm.validate_expected_removals([report], {"removed"})


def test_expected_removals_partial_artifact_deletion_fails(tmp_path):
    left, right = removal_exports(tmp_path)
    for directory in (left, right):
        (directory / "removed.cubin").write_bytes(cuda_elf(b"old-route"))
    with pytest.raises(ValueError, match="partially removed"):
        compare_sm.compare(left, right, source_comparison=True, expected_removals={"removed"})


@pytest.mark.parametrize("contents", ["", "same\nsame\n", "bad.o\n", "../bad\n", "/bad\n", " bad\n"])
def test_expected_removals_file_rejects_invalid_names(tmp_path, contents):
    path = tmp_path / "removals.txt"
    path.write_text(contents)
    with pytest.raises(ValueError, match="expected removal"):
        compare_sm.read_expected_removals(path)


def test_expected_removals_main_gates_exact_aggregate_and_baseline(tmp_path, monkeypatch):
    left, right = removal_exports(tmp_path)
    group = tmp_path / "group"
    group.mkdir()
    left.rename(group / "baseline")
    right.rename(group / "candidate")
    baseline = tmp_path / "source"
    (baseline / "third_party").mkdir(parents=True)
    (baseline / "third_party/sparkinfer.lock.json").write_text("{}")
    expected = tmp_path / "removals.txt"
    expected.write_text("removed\n")
    monkeypatch.setattr(compare_sm, "jobs", lambda _: [("group", "export.py", [])])
    real_load = compare_sm.load_file
    monkeypatch.setattr(compare_sm, "load_file", lambda name, path:
        SimpleNamespace(check_path=lambda _: None) if name == "cuteafd_build_filesystem" else real_load(name, path))
    argv = ["compare-sm-exports.py", "--compare-only", "--require-identical", "--output-dir", str(tmp_path),
            "--expected-removals", str(expected), "--baseline-source", str(baseline)]
    monkeypatch.setattr(compare_sm.sys, "argv", argv)
    assert compare_sm.main() == 0
    expected.write_text("removed\nmissing\n")
    assert compare_sm.main() == 1
    monkeypatch.setattr(compare_sm.sys, "argv", argv[:-2])
    with pytest.raises(SystemExit) as error:
        compare_sm.main()
    assert error.value.code == 2


def test_exl3_source_comparison_pairs_each_worker_with_its_package(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline"
    (baseline / "third_party").mkdir(parents=True)
    (baseline / "third_party/sparkinfer.lock.json").write_text("{}")
    calls = []

    def capture(argv, *, env, **kwargs):
        payload = json.loads(argv[-1])
        calls.append((Path(argv[1]), Path(env["CUTEAFD_SOURCE_ROOT"]), payload.get("baseline_source", False)))

    monkeypatch.setattr(compare_sm.subprocess, "run", capture)
    monkeypatch.setattr(compare_sm, "jobs", lambda _: [("group", "package_exl3_aot.py", [])])
    monkeypatch.setattr(compare_sm, "compare", lambda *args, **kwargs: dict(programs=[], added_programs=[], removed_programs=[]))
    monkeypatch.setattr(compare_sm, "load_file", lambda *_: SimpleNamespace(check_path=lambda _: None))
    monkeypatch.setattr(sys, "argv", ["compare-sm-exports.py", "--output-dir", str(tmp_path / "out"),
                                      "--baseline-source", str(baseline)])
    assert compare_sm.main() == 0
    assert calls == [(root / "scripts/build/compare-sm-exports.py", root, root == baseline)
                     for root in (baseline, ROOT)]


def test_main_reports_additions_without_changing_source_gate(tmp_path, monkeypatch, capsys):
    group = tmp_path / "group"
    group.mkdir()
    left, right = exports(group)
    baseline = tmp_path / "source"
    (baseline / "third_party").mkdir(parents=True)
    (baseline / "third_party/sparkinfer.lock.json").write_text("{}")
    left.rename(group / "baseline")
    right = right.rename(group / "candidate")
    context_path = right / "comparison-context.json"
    context = json.loads(context_path.read_text())
    context["sms"] = 188
    context_path.write_text(json.dumps(context))
    (right / "added.o").write_bytes(b"host" + cuda_elf())
    (right / "added.h").write_text("additive ABI\n")
    monkeypatch.setattr(compare_sm, "jobs", lambda _: [("group", "export.py", [])])
    real_load = compare_sm.load_file
    monkeypatch.setattr(compare_sm, "load_file", lambda name, path:
        SimpleNamespace(check_path=lambda _: None) if name == "cuteafd_build_filesystem" else real_load(name, path))
    argv = ["compare-sm-exports.py", "--compare-only", "--require-identical", "--output-dir", str(tmp_path),
            "--baseline-source", str(baseline)]
    monkeypatch.setattr(compare_sm.sys, "argv", argv)
    assert compare_sm.main() == 0
    assert "1 added/removed." in capsys.readouterr().out
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert not report["failures"]
    assert report["groups"][0]["added_programs"] == ["added.o"]
    assert report["groups"][0]["removed_programs"] == []


def test_missing_cubins_fail_closed(tmp_path):
    left, right = exports(tmp_path)
    (left / "test.o").write_bytes(b"no CUDA image")
    with pytest.raises(ValueError, match="no CUDA ELF"):
        compare_sm.compare(left, right)


def test_changed_export_arguments_fail_closed(tmp_path):
    left, right = exports(tmp_path)
    path = right / "comparison-context.json"
    context = json.loads(path.read_text())
    context["args"] = ["different-capacity"]
    path.write_text(json.dumps(context))
    with pytest.raises(ValueError, match="beyond SM count: args"):
        compare_sm.compare(left, right)


@pytest.mark.parametrize("field", ["toolchain", "export_sources_sha256", "max_shared_memory_per_block"])
def test_missing_provenance_on_both_targets_fails_closed(tmp_path, field):
    left, right = exports(tmp_path)
    for directory in (left, right):
        path = directory / "comparison-context.json"
        context = json.loads(path.read_text())
        del context[field]
        path.write_text(json.dumps(context))
    with pytest.raises(ValueError, match=f"missing provenance: {field}"):
        compare_sm.compare(left, right)


def test_same_sm_count_does_not_prove_a_cross_device_comparison(tmp_path):
    left, right = exports(tmp_path)
    path = right / "comparison-context.json"
    context = json.loads(path.read_text())
    context["sms"] = 188
    path.write_text(json.dumps(context))
    with pytest.raises(ValueError, match="two distinct SM counts"):
        compare_sm.compare(left, right)


def test_initialized_cuda_context_fails_closed(tmp_path):
    left, right = exports(tmp_path)
    path = right / "comparison-context.json"
    context = json.loads(path.read_text())
    context["cuda_initialized"] = True
    path.write_text(json.dumps(context))
    with pytest.raises(ValueError, match="CPU-only"):
        compare_sm.compare(left, right)


def test_nested_objects_and_standalone_cubins(tmp_path):
    left, right = exports(tmp_path)
    for directory in (left, right):
        nested = directory / "tp1/m16/routes"
        nested.mkdir(parents=True)
        (nested / "sort.cubin").write_bytes(cuda_elf())
        (nested / "routes.json").write_text(json.dumps({
            "objects": [{"stage": "sort", "grid_x": "(live + 255) / 256"}]}))
        for name in ("test.o", "test.h", "table.json"):
            (directory / name).rename(nested.parent / name)
    report = compare_sm.compare(left, right)
    records = {row["program"]: row for row in report["programs"]}
    assert set(records) == {"tp1/m16/test", "tp1/m16/routes/sort"}
    assert records["tp1/m16/routes/sort"]["artifact_kind"] == "cubin"
    assert records["tp1/m16/test"]["classification"] == "identical"


def test_missing_abi_header_fails_closed(tmp_path):
    left, right = exports(tmp_path)
    (right / "test.h").unlink()
    with pytest.raises(ValueError, match="missing exported ABI header"):
        compare_sm.compare(left, right)


def test_tp_partial_groups_are_generic_and_combine_ranks_are_runtime():
    jobs = {name: (exporter, args) for name, exporter, args in compare_sm.jobs("all")}
    assert jobs["expert-partial"] == ("export_b12x_expert_partial_aot.py", [])
    assert jobs["muse-tp-combine"] == ("export_b12x_muse_aot.py", ["--group", "tp-combine"])


def test_muse_tp_combine_exports_only_once(monkeypatch):
    module_path = ROOT / "python/tools/aot/export_b12x_muse_aot.py"
    spec = importlib.util.spec_from_file_location("muse_unique_combine_exports", module_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "builders", lambda heads, group, max_rows=4096:
                        {group: lambda: None})
    whole = [name for name, *_ in module.programs(128)]
    tp2 = [name for name, *_ in module.programs(64)]
    assert whole.count("tp-combine") == 1
    assert "tp-combine" not in tp2


@pytest.mark.parametrize("heads", [32, 64])
def test_step5_projection_operands_keep_checkpoint_materialization_boundaries(monkeypatch, heads):
    import types
    module_path = ROOT / "python/tools/aot/export_b12x_step5_aot.py"
    spec = importlib.util.spec_from_file_location("step5_projection_exports", module_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16", float32="f32"))
    pointwise = SimpleNamespace(compile_bf16_projection_aot=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", SimpleNamespace(pointwise=pointwise))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = {name: build() for name, build in module.builders(heads, "projections").items()}
    assert len(calls) == 13
    for name, (width, outputs, dtype) in {
        "attn_q": (4096, heads * 192, "bf16"),
        "attn_kv": (4096, heads // 16 * 192, "bf16"),
        "attn_gate": (4096, heads, "bf16"),
        "attn_out": (heads * 192, 4096, "bf16"),
        "attn_out_partial": (heads * 192, 4096, "f32"),
        "index_q": (4096, heads // 16 * 4 * 256, "bf16"),
        "index_kz": (4096, 256, "bf16"),
        "router": (4096, 352, "f32"),
        "dense_gate_up": (4096, 27648, "bf16"),
        "dense_down": (13824, 4096, "bf16"),
        "shared_gate_up": (4096, 3072, "bf16"),
        "shared_down": (1536, 4096, "bf16"),
        "mtp_eh": (8192, 4096, "bf16"),
    }.items():
        assert calls[name] == dict(width=width, outputs=outputs, output_dtype=dtype)


def test_catalog_includes_all_geometries_and_fused_suspects():
    jobs = compare_sm.jobs("all")
    names = [name for name, _, _ in jobs]
    assert len(names) == len(set(names))
    assert set(compare_sm.GEOMETRIES) <= set(names)
    assert {f"routed-{name}" for name in compare_sm.ROUTED_GEOMETRIES} <= set(names)
    for geometry in compare_sm.ROUTED_GEOMETRIES:
        if geometry.startswith("glmfdense"):
            assert f"routed-{geometry}-tp2" not in names
            continue
        args = next(args for name, _, args in jobs if name == f"routed-{geometry}-tp2")
        assert args[args.index("--layouts") + 1] == "tp2"
        assert "--exact-slices" in args
    assert {f"exl3-{name}" for name in compare_sm.EXL3_GEOMETRIES} <= set(names)
    assert {f"exl3-routes-{name}" for name in compare_sm.EXL3_GEOMETRIES} <= set(names)
    assert {"audio", "vision-attention"} <= set(names)
    assert {f"exl3-{name}-k23" for name in compare_sm.EXL3_GEOMETRIES} <= set(names)
    assert {"exl3-glm-k45", "exl3-qwen4-k45", "exl3-ml4-k45"} <= set(names)
    ml4_args = next(args for name, _, args in jobs if name == "exl3-ml4-k45")
    assert ml4_args[ml4_args.index("--bits") + 1] == "4,5"
    assert not {"exl3-qwen4-k345", "exl3-qwen4-k2345"} & set(names)
    assert {f"context-split-{name}" for name in ("flash", "pro", "glm", "glmf", "kimik3")} <= set(names)
    assert {"v41-fp8", "v41-experts", "v41-index", "v41-router", "v41-attention"} <= set(names)
    assert {"suspect-flash-m1", "suspect-flash-m16", "suspect-glm-mla", "suspect-glmf-mla"} <= set(names)
    assert all("--only" in args for _, _, args in compare_sm.jobs("suspects"))
    expert_args = next(args for name, _, args in jobs if name == "v41-experts")
    assert expert_args[expert_args.index("--input-format") + 1] == "bf16"
    for family in ("dsv4f", "dsv4p"):
        for suffix, role in (("", "rtx_backbone"), ("-rtx_tp2", "rtx_tp2")):
            args = next(args for name, _, args in jobs if name == f"{family}-slices{suffix}")
            assert args[args.index("--geometry") + 1] == family
            assert args[args.index("--role") + 1] == role
            assert ("--atomic-min-capacity" in args) == (family == "dsv4p")
            if family == "dsv4p":
                assert args[args.index("--atomic-min-capacity") + 1] == "256"


@pytest.mark.parametrize("geometry", ["glmf", "glmf2", "kimik3"])
@pytest.mark.parametrize("label,stem", [("decode", "kda_m64"), ("prefill", "kda_m4096"), ("commit", "kda_commit")])
def test_kda_groups_export_only_the_shared_kda_programs(geometry, label, stem):
    job = next(job for job in compare_sm.jobs("suspects") if job[0] == f"kda-{geometry}-{label}")
    assert job == (f"kda-{geometry}-{label}", "export_b12x_dsv4_aot.py",
                   ["--geometry", geometry, "--only", stem])


def test_hybrid_group_covers_compact_and_grouped_live_rows():
    _, exporter, args = next(job for job in compare_sm.jobs("all")
                             if job[0] == "v41-slices-rtx_tp2-hybrid")
    assert exporter == "export_b12x_slices_aot.py"
    assert args[args.index("--role") + 1] == "rtx_tp2"
    assert args[args.index("--compact-max-capacity") + 1] == "80"
    assert args[args.index("--compact-live-rows") + 1] == "8"
    assert args[args.index("--rows") + 1] == "1,2,16,80"


@pytest.mark.container_torch
def test_hybrid_objects_are_identical_at_188_and_170_sms(tmp_path, monkeypatch):
    # The normal host script gate has no DSL compiler. In the coordinator
    # compiler image this executes the real offline exporter, without a GPU.
    pytest.importorskip("cutlass")
    monkeypatch.setattr(compare_sm, "ROOT", ROOT)
    monkeypatch.setenv("CUTEAFD_SOURCE_ROOT", str(ROOT))
    for sms in (188, 170):
        output = tmp_path / str(sms)
        output.mkdir()
        payload = dict(output=str(output), sms=sms,
                       exporter="export_b12x_slices_aot.py",
                       args=["--role", "rtx_tp2", "--rows", "1,16", "--width", "192",
                             "--compact-max-capacity", "16", "--compact-live-rows", "8",
                             "--standard-names"])
        subprocess.run([sys.executable, str(ROOT / "scripts/build/compare-sm-exports.py"),
                        "--_worker", json.dumps(payload)], check=True, timeout=300)
    report = compare_sm.compare(tmp_path / "188", tmp_path / "170")
    assert report["programs"]
    assert all(program["object_identical"] and program["header_identical"]
               and program["cubins_identical"] for program in report["programs"])
    assert not report["manifest_changed_fields"]


def test_offline_exporters_do_not_initialize_or_allocate_cuda():
    for name in ("v41_fp8", "v41_nvfp4", "v41_experts", "slices"):
        source = (ROOT / f"python/tools/aot/export_b12x_{name}_aot.py").read_text()
        assert "torch.cuda.init()" not in source
        assert 'torch.empty(1, dtype=torch.uint8, device="cuda")' not in source


@pytest.mark.parametrize("bits", [(3, 4), (3, 4, 5), (2, 3, 4, 5)])
@pytest.mark.parametrize("rotation", ["warp_specialized", "fused_input_rotation", "token_major_rotation"])
def test_multitier_exports_do_not_use_two_tier_only_schedules(tmp_path, monkeypatch, bits, rotation):
    recorded = []
    package = SimpleNamespace(
        GEOMETRIES={"qwen4": (4096,)},
        profiles_for_role=lambda *_: [("tp1", 512, 128, 8, "bf16", [])],
        route_block=lambda *_: 8, swiglu_limit=lambda *_: 10.0,
        wire_input=lambda *_: False, ws_input_stages=lambda *_: None,
        ws_dynamic_tiles=lambda *_: False, ws_tile=lambda *_: None,
        decode_tile=lambda *_: None, activation=lambda *_: "silu",
        default_decode_schedule=lambda *_: None,
        decode_schedule_variants=lambda *_: [],
    )
    for name in ("warp_specialized", "fused_input_rotation", "token_major_rotation"):
        setattr(package, name, lambda *_, name=name: name == rotation)
    monkeypatch.setitem(sys.modules, "package_exl3_aot", package)
    monkeypatch.setitem(sys.modules, "export_b12x_exl3_aot", SimpleNamespace(
        export=lambda *args, **kwargs: recorded.append((args, kwargs))))
    compare_sm._export_exl3(["--geometry", "qwen4", "--capacities", "1024", "--role", "spark",
                            "--bits", ",".join(map(str, bits))], tmp_path)
    assert len(recorded) == 1
    assert recorded[0][0][4] == bits
    assert recorded[0][1].get(rotation, False) == (len(bits) == 2)


def test_cpu_lut_override_covers_all_bindings_and_restores_on_error():
    first = SimpleNamespace(_trellis256_execution_lut=lambda device, codebook: ("first", device, codebook))
    fourth = SimpleNamespace(_trellis256_execution_lut=lambda device, codebook: ("fourth", device, codebook))
    originals = [module._trellis256_execution_lut for module in (first, fourth)]
    with pytest.raises(RuntimeError, match="compile failed"):
        with compare_sm.cpu_trellis_luts((first, fourth), "cpu"):
            assert first._trellis256_execution_lut("cuda", "codebook") == ("first", "cpu", "codebook")
            assert fourth._trellis256_execution_lut("cuda", "codebook") == ("fourth", "cpu", "codebook")
            raise RuntimeError("compile failed")
    assert [module._trellis256_execution_lut for module in (first, fourth)] == originals


def test_spark_exl3_groups_include_all_sum_epilogue_exl3_families():
    jobs = compare_sm.jobs('all')
    ordinary = [(name, exporter, args) for name, exporter, args in jobs
                if exporter == 'package_exl3_aot.py' and not name.startswith('exl3-compact-')
                and not name.endswith('-spark')]
    for name, exporter, args in ordinary:
        expected = (name + '-spark', exporter, [*args, '--role', 'spark', '--source-package-layouts'])
        assert (expected in jobs) == (args[args.index('--geometry') + 1] != 'muse')


@pytest.mark.parametrize('supports_segments', [False, True])
@pytest.mark.parametrize('compact', [False, True])
def test_exl3_spark_segments_match_packager_and_keep_baseline_api(tmp_path, monkeypatch, supports_segments, compact):
    spec = importlib.util.spec_from_file_location('package_exl3_aot', ROOT / 'python/tools/aot/package_exl3_aot.py')
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    monkeypatch.setitem(sys.modules, 'package_exl3_aot', package)
    calls = []
    if supports_segments:
        def export(*args, row_addresses=False, **kwargs):
            calls.append((args, dict(kwargs, row_addresses=row_addresses)))
    else:
        def export(*args, **kwargs):
            assert 'row_addresses' not in kwargs
            calls.append((args, kwargs))
    monkeypatch.setitem(sys.modules, 'export_b12x_exl3_aot', SimpleNamespace(export=export))
    monkeypatch.setattr(compare_sm, 'recorded_construction', lambda function, *args, **kwargs: function(*args, **kwargs))
    compare_sm._export_exl3(['--geometry', 'glm', '--capacities', '80,2752', '--bits', '4,5',
                            '--role', 'spark', '--compact-companions' if compact else '--source-package-layouts'], tmp_path)
    profiles = package.build_profiles('spark', 'glm')
    if compact:
        profiles = package.compact_profiles('glm', profiles)
    segments = [(args, options) for args, options in calls if args[0].name.endswith('-segments')]
    expected = {'tp6-compact-width384'} if compact else {profile for profile, *_ in profiles}
    assert {args[0].parent.name for args, _ in segments} == (expected if supports_segments else set())
    assert len(calls) == len(profiles) * 2 + (len(expected) if supports_segments else 0)
    for args, options in segments:
        assert args[3] == 8192 and args[7] == 'bf16'
        recipe = package.segment_export_options('glm', 'spark', args[1], compact=compact,
                                                world=6 if compact else None)
        assert options == dict(recipe, compile_only=True, row_addresses=True)
    assert all('row_addresses' not in options or options['row_addresses'] is False
               for args, options in calls if not args[0].name.endswith('-segments'))


def test_exl3_routes_gate_covers_all_coordinator_route_blocks(tmp_path, monkeypatch):
    package = compare_sm.load_file("test_routes_package", ROOT / "python/tools/aot/package_exl3_aot.py")
    monkeypatch.setitem(sys.modules, "package_exl3_aot", package)
    for geometry, expected in (
        ("glm", [("m80", 80, 256, 8, 8), ("m256", 256, 256, 8, 64), ("m1024", 1024, 256, 8, 64)]),
        ("glmf", [("m80", 80, 288, 8, 8), ("m256", 256, 288, 8, 64),
                  ("m1024", 1024, 288, 8, 64)]),
        ("dsv4p", [("m80", 80, 384, 6, 8), ("m256-b8", 256, 384, 6, 8),
                   ("m256-b64", 256, 384, 6, 64), ("m1024", 1024, 384, 6, 64)]),
        ("kimik3", [("m80", 80, 896, 16, 8), ("m256", 256, 896, 16, 64), ("m1024", 1024, 896, 16, 64)]),
    ):
        recorded = []
        monkeypatch.setitem(sys.modules, "export_b12x_exl3_routes_aot", SimpleNamespace(
            export=lambda out, rows, experts, topk, block, rec=recorded:
                rec.append((out.name, rows, experts, topk, block))))
        compare_sm.export_exl3_routes(["--geometry", geometry, "--capacities", "80,256,1024"],
                                      tmp_path / geometry)
        assert recorded == expected


# Measured quant of each family's coordinator warp-specialized exports: another
# tier pair of the same geometry is a different kernel cost and stays
# cooperative until it is measured (`WS_TIER_PAIRS`).
COORDINATOR_TIERS = {"glm": (4, 5), "glmf": (3, 4), "qwen4": (4, 5),
                     "dsv4p": (2, 3), "kimik3": (2, 3)}
CELL_OPTIONS = {"route_block", "wire", "stages", "dynamic", "tile"}


def coordinator_package():
    return compare_sm.load_file("test_coordinator_package",
                                ROOT / "python/tools/aot/package_exl3_aot.py")


def test_coordinator_ws_cells_are_exportable():
    package = coordinator_package()
    assert package.COORDINATOR_WS_CELLS
    for (geometry, width, capacity), cell in package.COORDINATOR_WS_CELLS.items():
        assert set(cell) <= CELL_OPTIONS and "route_block" in cell
        assert package.warp_specialized(geometry, "coordinator", width, capacity)
        # A cell no shipped coordinator profile or capacity can name never runs.
        assert width in {profile[1] for profile in package.profiles_for_role("coordinator", geometry)}
        assert capacity in package.package_capacities(geometry, str(capacity))


def test_coordinator_ws_options_follow_the_measured_cell():
    package = coordinator_package()
    for (geometry, width, capacity), cell in package.COORDINATOR_WS_CELLS.items():
        role = "coordinator"
        assert package.warp_specialized(geometry, role, width, capacity)
        assert package.ws_route_block(geometry, role, width, capacity) == cell["route_block"]
        assert package.wire_input(geometry, role, width, capacity) == bool(cell.get("wire"))
        assert package.ws_input_stages(geometry, role, width, capacity) == cell.get("stages")
        assert package.ws_dynamic_tiles(geometry, role, width, capacity) == bool(cell.get("dynamic"))
        assert package.ws_tile(geometry, role, width, capacity) == cell.get("tile")


def test_coordinator_ws_policy_preserves_decode_and_kimi_recipes():
    package = coordinator_package()
    capacities = (1, 80, 256, 1024, 2752, 4096)
    for geometry in COORDINATOR_TIERS:
        for _, width, *_ in package.profiles_for_role("coordinator", geometry):
            for capacity in capacities:
                expected = ((geometry, width, capacity) in package.COORDINATOR_WS_CELLS
                            if geometry == "kimik3" else capacity > 80 and
                            (geometry, width, capacity) not in package.COOPERATIVE_PREFILL_CELLS)
                assert package.warp_specialized(geometry, "coordinator", width, capacity) == expected


def residency_gate(name="validate_table_residency"):
    # Load the pure gate without importing the CUDA compiler on the host.
    path = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
    node = next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("minimum", [188, 170, 11, 0])
def test_diagnostic_minimum_sms_contract_exported(minimum):
    assert residency_gate("program_minimum_sms")("diagnostic", {"route": "paged_fused", "minimum_sms": minimum}) == minimum


@pytest.mark.parametrize("geometry", [{"route": "paged_fused"}, {"minimum_sms": -1}, {"minimum_sms": True}])
def test_invalid_diagnostic_minimum_sms_contract_rejected(geometry):
    with pytest.raises(ValueError, match="minimum_sms"):
        residency_gate("program_minimum_sms")("diagnostic", geometry)


@pytest.mark.parametrize("rows", [1, 16, 64, 128, 4096])
def test_fused_cannot_enter_default_table_at_any_capacity(rows):
    with pytest.raises(ValueError, match="residency gate.*fallback"):
        residency_gate()(f"glmf_index_topk_decode_m{rows}", {"route": "paged_fused", "max_rows": rows})


@pytest.mark.parametrize("route", ["paged_tiled", "packed_contiguous", "decode"])
def test_grid_agnostic_default_table_routes_allowed(route):
    residency_gate()("program", {"route": route})


def test_fused_diagnostics_are_not_serving_tables():
    residency_gate()("suspect", {"route": "paged_fused"}, diagnostic=True)


def test_comparison_rejects_existing_ungated_default_table(tmp_path):
    left, right = exports(tmp_path)
    for directory in (left, right):
        context = json.loads((directory / "comparison-context.json").read_text())
        context["exporter"] = "export_b12x_dsv4_aot.py"
        (directory / "comparison-context.json").write_text(json.dumps(context))
        (directory / "comparison-plans.json").write_text(json.dumps({
            "test": {"geometry": {"route": "paged_fused", "max_rows": 128}}}))
    with pytest.raises(ValueError, match="default serving table.*residency"):
        compare_sm.compare(left, right)
    for directory in (left, right):
        context = json.loads((directory / "comparison-context.json").read_text())
        context["args"] = ["--only", "test"]
        (directory / "comparison-context.json").write_text(json.dumps(context))
    assert compare_sm.compare(left, right)["programs"][0]["object_identical"]


def test_table_export_calls_gate_before_writing_object():
    source = (ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text()
    assert source.index("validate_table_residency(stem,") < source.index("program.export_to_c(")


def test_failed_group_does_not_discard_other_completed_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_sm, "jobs", lambda _: [("bad", "export.py", []), ("good", "export.py", [])])
    monkeypatch.setattr(compare_sm, "load_file", lambda *_: type("Filesystem", (), {"check_path": lambda _: None}))
    monkeypatch.setattr(compare_sm.sys, "argv", ["compare-sm-exports.py", "--compare-only",
                        "--workers", "2", "--output-dir", str(tmp_path)])
    (tmp_path / "good").mkdir()

    def compare(left, right):
        if left.parent.name == "bad":
            raise ValueError("missing pair")
        return {"programs": [], "added_programs": [], "removed_programs": []}

    monkeypatch.setattr(compare_sm, "compare", compare)
    assert compare_sm.main() == 1
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert [group["group"] for group in report["groups"]] == ["good"]
    assert report["failures"] == [{"group": "bad", "error": "missing pair"}]


@pytest.mark.parametrize("heads", [32, 64])
def test_step5_norms_take_runtime_epsilon_and_keep_final_bf16_boundary(monkeypatch, heads):
    import types
    spec = importlib.util.spec_from_file_location("step5_norm_exports",
        ROOT / "python/tools/aot/export_b12x_step5_aot.py")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16", float32="f32"))
    pointwise = SimpleNamespace(compile_affine_norm_aot=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", SimpleNamespace(pointwise=pointwise))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.dsv4_ffn", SimpleNamespace(
        compile_dsv4_expert_input_quant_aot=lambda geometry: geometry))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = {name: build() for name, build in module.builders(heads, "pointwise").items()
             if "norm" in name}
    assert set(calls) == {"hidden_norm", "final_norm", "index_q_norm", "index_k_norm",
        "swa_q_norm_rope", "swa_k_norm_rope", "csa_q_norm_rope", "csa_k_norm_rope"}
    assert all("eps" in call and call["eps"] is None for call in calls.values())
    assert calls["hidden_norm"].get("input_dtype", "f32") == "f32"
    assert calls["final_norm"] == dict(width=4096, zero_centered=True, eps=None, input_dtype="bf16")
    for name in ("index_q_norm", "index_k_norm"):
        assert calls[name]["input_dtype"] == calls[name]["parameter_dtype"] == "bf16"
    assert calls["index_k_norm"]["subtract_mean"] and calls["index_k_norm"]["bias"]
    assert calls["index_q_norm"]["zero_centered"]
    for kind, rotary in (("swa", 192), ("csa", 64)):
        for name, count in (("q", heads), ("k", heads // 16)):
            assert calls[f"{kind}_{name}_norm_rope"] == dict(width=192, heads=count,
                rotary=rotary, zero_centered=True, eps=None, input_dtype="bf16")


@pytest.mark.parametrize("heads", [32, 64])
def test_step5_rope_builders_cover_all_policy_modes_without_recipe_specialization(monkeypatch, heads):
    import types
    spec = importlib.util.spec_from_file_location("step5_rope_exports",
        ROOT / "python/tools/aot/export_b12x_step5_aot.py")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16", float32="f32"))
    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", SimpleNamespace(pointwise=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.dsv4_ffn", SimpleNamespace(
        compile_dsv4_expert_input_quant_aot=lambda geometry: geometry))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.rope", SimpleNamespace(
        compile_rope_tables_aot=lambda **kwargs: kwargs))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builders = module.builders(heads, "pointwise")
    calls = {name: build() for name, build in builders.items() if name.startswith("rope_s")}
    assert calls == {f"rope_s{span}_{'llama3' if scaling else 'plain'}":
                     dict(rotary_span=span, llama3=scaling)
                     for span in (32, 64, 192) for scaling in (False, True)}
def test_source_comparison_requires_same_sm_and_allows_only_source_changes(tmp_path):
    left, right = exports(tmp_path)
    with pytest.raises(ValueError, match="same SM count"):
        compare_sm.compare(left, right, source_comparison=True)
    context_file = right / "comparison-context.json"
    context = json.loads(context_file.read_text())
    context.update(sms=188, sparkinfer_revision="candidate", source_tree_sha256="new-tree",
                   exporter_sha256="new-exporter", export_sources_sha256={"export.py": "new"})
    context_file.write_text(json.dumps(context))
    assert compare_sm.compare(left, right, source_comparison=True)["programs"][0]["object_identical"]
    context["toolchain"] = {"torch": "other"}
    context_file.write_text(json.dumps(context))
    with pytest.raises(ValueError, match="toolchain"):
        compare_sm.compare(left, right, source_comparison=True)


def test_indirect_fp8_and_mxfp4_streams_are_in_the_sm_gate():
    cases = {name: (exporter, args) for name, exporter, args in compare_sm.jobs("all")}
    for geometry in ("mimo", "mimof"):
        exporter, args = cases[f"routed-{geometry}-row-addresses"]
        assert exporter == "package_fp8_moe_aot.py"
        assert "--row-addresses" in args
        assert args[args.index("--capacities") + 1] == "2752"
    ordinary = cases["routed-mimo"][1]
    assert "--row-addresses" not in ordinary


def test_source_routed_layouts_use_checkout_policy_not_candidate_worlds(tmp_path, monkeypatch):
    source = tmp_path / 'package.py'
    source.write_text('''
def build(args):
    capacities = []
    layouts = args.layouts.split(',')
    if args.exact_slices:
        layouts += [name + '-w128' for name in list(layouts)]
    wire = False
    raise AssertionError('must not enter compilation')
''')
    monkeypatch.setattr(compare_sm, 'ROOT', tmp_path)
    scope = SimpleNamespace(PREVIOUS_RELEASE_FLOOR={'GENERIC_SPARK_COUNTS': {'mimo=2', 'mimo=4'}})
    monkeypatch.setattr(compare_sm, 'load_file', lambda *args: scope)
    package = SimpleNamespace(__file__=str(source))
    assert compare_sm.routed_package_layouts(package, 'mimo', None, 'spark') == [
        'tp2', 'tp4', 'tp2-w128', 'tp4-w128']


def test_source_routed_layouts_stop_at_tuple_wire_assignment(tmp_path, monkeypatch):
    source = tmp_path / 'package.py'
    source.write_text('''
def build(args):
    capacities = []
    layouts = args.layouts.split(',')
    kind = input_kind(args.role, args.input)
    wire, nvfp4_input = kind == 'wire', kind == 'nvfp4'
    raise AssertionError('must not enter compilation')
''')
    monkeypatch.setattr(compare_sm, 'ROOT', tmp_path)
    scope = SimpleNamespace(PREVIOUS_RELEASE_FLOOR={'GENERIC_SPARK_COUNTS': {'mimo=2'}})
    monkeypatch.setattr(compare_sm, 'load_file', lambda *args: scope)
    package = SimpleNamespace(__file__=str(source))
    assert compare_sm.routed_package_layouts(package, 'mimo', None, 'spark') == ['tp2']


def test_spark_routed_groups_follow_shared_width_aliases_and_input_formats():
    cases = {name: args for name, _, args in compare_sm.jobs("all")}
    for geometry in ("mimo", "mimof", "mimop", "glm", "glmf", "qwen4", "step5", "step5_bf16"):
        args = cases[f"routed-{geometry}-spark-bf16"]
        assert args[args.index("--role") + 1] == "spark"
        assert args[args.index("--input") + 1] == "bf16"
        assert "--exact-slices" in args
    qwen = cases["routed-qwen4-spark-bf16"]
    assert "tp5" in qwen[qwen.index("--layouts") + 1].split(",")
    for geometry in ("mimo", "mimof", "mimop", "glm", "glmf", "qwen4", "step5"):
        args = cases[f"routed-{geometry}-spark-wire"]
        assert args[args.index("--input") + 1] == "wire"
    for geometry in ("dsv4p", "kimik3"):
        assert "--compact-companions" in cases[f"exl3-compact-{geometry}-k23"]


@pytest.mark.parametrize("indirect", [False, True])
def test_routed_export_only_requires_segment_api_for_row_addresses(tmp_path, monkeypatch, indirect):
    from contextlib import nullcontext

    geometry = SimpleNamespace(weights="fp8", hidden=4096, slice=2048, experts=256, top_k=8, intermediate=2048,
        activation="silu_bf16_product", projection="bf16", swiglu_limit=0.0)
    calls = []
    program = SimpleNamespace(export_to_c=lambda *args: None)

    # This signature matches a baseline fork without the segmented API.
    def ordinary_compile(g, *, route, max_rows, wire, prefill):
        calls.append((g, route, max_rows, wire, prefill))
        return program

    def segment_compile(g, *, route, max_rows, wire, prefill, row_addresses):
        assert row_addresses is True
        return ordinary_compile(g, route=route, max_rows=max_rows, wire=wire, prefill=prefill)

    module = SimpleNamespace(
        GEOMETRIES={"mimo": geometry},
        compile_fp8_moe_aot=segment_compile if indirect else ordinary_compile,
        fp8_moe_scratch_bytes=lambda *args: 64,
        prefill_forms=lambda *args: [],
    )
    if indirect:
        module.fp8_moe_segment_scratch_bytes = lambda *args: 128
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", SimpleNamespace(
        exportable_compilation=nullcontext,
        validate_exported_header=lambda *args: {"argument_count": 13},
    ))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.fp8_moe", module)
    monkeypatch.setitem(sys.modules, "package_fp8_moe_aot", SimpleNamespace(
        __file__=str(tmp_path / "baseline-package.py"),
        layout_geometry=lambda base, layout: (1, base), POINTERS=11, SEGMENT_MAX_ROWS=16384,
        ABI_VERSION=6, activation_params=lambda *args: (1.0, 0.0),
        input_kind=lambda role, weights, requested: requested or ("wire" if role == "spark" else "bf16"),
    ))
    (tmp_path / "baseline-package.py").write_text("# baseline without core variants\n")
    args = ["--geometry", "mimo", "--capacities", "2752"]
    compare_sm.export_routed(args + (["--row-addresses"] if indirect else []), tmp_path)
    assert calls == [(geometry, "stream" if indirect else "auto", 16384 if indirect else 2752,
                      indirect, "auto")]
    records = json.loads((tmp_path / "routed.json").read_text())["programs"]
    assert len(records) == 1
    assert json.loads((tmp_path / "routed.json").read_text())["layouts"]["tp1"] == {
        "tp": 1, "hidden": 4096, "slice": 2048, "experts": 256, "top_k": 8,
        "intermediate": 2048, "weights": "fp8", "input": "wire" if indirect else "bf16",
        "abi_version": 6, "activation": "silu_bf16_product", "projection": "bf16",
        "swiglu_limit": 0.0, "swiglu_alpha": 1.0, "swiglu_beta": 0.0}
    assert records[0]["scratch_bytes"] == (128 if indirect else 64)


@pytest.mark.parametrize("weights,input_format,expected_segments", [
    ("fp8", "wire", 3), ("mxfp4", "wire", 3), ("fp8", "bf16", 0), ("nvfp4", "bf16", 0)])
def test_spark_baseline_package_without_segmented_forms_keeps_its_own_segment_set(
        tmp_path, monkeypatch, weights, input_format, expected_segments):
    """A --baseline-source package and fork that predate per-format segment
    programs (no `segmented_forms`, no `nvfp4_a4_fused`) still compare: the
    baseline exports its own FP8/MXFP4 wire segments at its own bound."""
    from contextlib import nullcontext

    geometry = SimpleNamespace(weights=weights, hidden=4096, slice=2048, experts=256, top_k=8, intermediate=2048,
        activation="silu_bf16_product", projection="bf16", swiglu_limit=0.0)
    calls = []

    def compile_program(g, *, route, max_rows, wire, prefill, row_addresses=False):
        calls.append((max_rows, prefill, row_addresses))
        return SimpleNamespace(export_to_c=lambda *args: None)

    module = SimpleNamespace(GEOMETRIES={"mimo": geometry}, compile_fp8_moe_aot=compile_program,
        fp8_moe_scratch_bytes=lambda *args: 64, fp8_moe_segment_scratch_bytes=lambda *args: 128,
        prefill_forms=lambda *args: [])
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", SimpleNamespace(
        exportable_compilation=nullcontext, validate_exported_header=lambda *args: {"argument_count": 13}))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.fp8_moe", module)
    monkeypatch.setitem(sys.modules, "package_fp8_moe_aot", SimpleNamespace(
        __file__=str(tmp_path / "baseline-package.py"), FORMS=("auto", "w8a16", "w8a8"),
        layout_geometry=lambda base, layout: (1, base), POINTERS=11, SEGMENT_MAX_ROWS=16384,
        ABI_VERSION=6, activation_params=lambda *args: (1.0, 0.0),
        input_kind=lambda role, weights, requested: requested or ("wire" if role == "spark" else "bf16")))
    (tmp_path / "baseline-package.py").write_text("# baseline without per-format segment programs\n")
    compare_sm.export_routed(["--geometry", "mimo", "--role", "spark", "--input", input_format,
                              "--capacities", "2752"], tmp_path)
    segments = [call for call in calls if call[2]]
    assert len(segments) == expected_segments
    assert all(max_rows == 16384 for max_rows, _, _ in segments), "baseline segments keep the baseline bound"


def _mxfp8_geometry(**changes):
    values = dict(weights="mxfp8", kind="mxfp8", hidden=4608, slice=384, experts=384, top_k=8, intermediate=2304,
                  activation="situ", activations="a8", projection="bf16", swiglu_limit=0.0)
    values.update(changes)
    return SimpleNamespace(**values)


def test_mxfp8_wire_streams_get_one_segment_program_without_reply_producer():
    package = compare_sm.load_file("mxfp8_segment_policy", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    g = _mxfp8_geometry()
    # One W8A8 program answers every form (the bridge falls back to "auto").
    assert package.segmented_forms(g, True, True) == ("auto",)
    assert package.segmented_forms(g, True, False) == ("auto",)
    assert package.segmented_forms(g, False, True) == ()
    assert package.segmented_forms(SimpleNamespace(weights="fp8"), True, True) == package.FORMS
    assert not package.segment_replies("mxfp8")
    assert all(package.segment_replies(w) for w in ("fp8", "mxfp4", "nvfp4", "bf16"))


@pytest.mark.parametrize("build_kind", ["development", "release"])
def test_spark_mxfp8_export_compares_one_segment_program_at_the_stream_scratch(tmp_path, monkeypatch, build_kind):
    """The compared MXFP8 Spark set: singleton programs (and release reply producers), one
    m-max segments program, no segmented reply producer, scratch from the stream regions."""
    from contextlib import nullcontext

    monkeypatch.setenv("CUTEAFD_BUILD_KIND", build_kind)
    geometry = _mxfp8_geometry()
    calls, scratch_calls = [], []

    def compile_program(g, *, route, max_rows, wire, prefill, row_addresses=False, core_only=False):
        calls.append((route, max_rows, prefill, row_addresses, core_only))
        return SimpleNamespace(export_to_c=lambda *args: None)

    def stream_scratch(g, route, rows, wire, prefill="auto", *args, max_rows=None, **kwargs):
        scratch_calls.append((route, rows, wire, prefill, max_rows))
        return 4096 if max_rows else 64

    def refused(*args, **kwargs):
        raise ValueError("invalid segmented stream extent")

    module = SimpleNamespace(GEOMETRIES={"inkling2_mxfp8": geometry}, compile_fp8_moe_aot=compile_program,
        fp8_moe_scratch_bytes=stream_scratch, fp8_moe_segment_scratch_bytes=refused,
        prefill_forms=lambda *args: [], nvfp4_a4_fused=lambda: True)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", SimpleNamespace(
        exportable_compilation=nullcontext, validate_exported_header=lambda *args: {"argument_count": 13}))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.fp8_moe", module)
    package = compare_sm.load_file("package_fp8_moe_aot", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    monkeypatch.setattr(package, "layout_geometry", lambda base, layout: (6, base))
    monkeypatch.setitem(sys.modules, "package_fp8_moe_aot", package)
    compare_sm.export_routed(["--geometry", "inkling2_mxfp8", "--role", "spark", "--capacities", "4096"], tmp_path)
    segments = [call for call in calls if call[3]]
    assert segments == [("stream", package.SEGMENT_MAX_ROWS, "auto", True, False)]
    singles = [call for call in calls if not call[3]]
    assert [core for *_, core in singles] == ([False, True] if build_kind == "release" else [False])
    records = json.loads((tmp_path / "routed.json").read_text())["programs"]
    segment_record = next(r for r in records if r["name"].endswith("_segments"))
    assert segment_record["scratch_bytes"] == 4096
    assert ("stream", package.SEGMENT_MAX_ROWS, True, "auto", package.SEGMENT_MAX_ROWS) in scratch_calls


def _compiled_bridge(tmp_path, package, programs, info):
    """The generated bridge, built against stub CUDA and program headers (no device work)."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("needs a C++ compiler")
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#include <cstdint>\ntypedef int cudaError_t; typedef void* cudaLibrary_t;\n"
        "enum { cudaSuccess = 0, cudaErrorInvalidValue = 1 };\n"
        "inline cudaError_t cudaLibraryUnload(cudaLibrary_t) { return 0; }\n"
        "inline cudaError_t cudaGetDevice(int* d) { *d = 0; return 0; }\n")
    for p in programs:
        (tmp_path / f"{p['stem']}.h").write_text(
            "#pragma once\n#include <cstdint>\n"
            f"inline void _mlir_cuteafd_{p['stem']}_cuda_init(void**) {{}}\n"
            f"inline void _mlir_cuteafd_{p['stem']}_cuda_load_to_device(void**) {{}}\n"
            f"inline void {p['entry']}(void**, int32_t) {{}}\n")
    (tmp_path / "bridge.cc").write_text(package.bridge_source(programs, info))
    library = tmp_path / "libbridge.so"
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-I", str(tmp_path), "-o", str(library),
                    str(tmp_path / "bridge.cc")], check=True)
    import ctypes
    return ctypes.CDLL(str(library))


def test_bridge_ordinary_scratch_excludes_a_segment_program_at_the_same_capacity(tmp_path):
    """A --capacities list holding the segment bound: the ordinary scratch query and the
    manifest's capacity_scratch agree, both leaving the row-addressed program out."""
    import ctypes

    package = compare_sm.load_file("bridge_scratch_policy", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    bound = package.SEGMENT_MAX_ROWS
    route = [{"end_rows": bound, "route_id": 3}]
    grouping = {"contract": "exact_grouping", "segments": [{"end_rows": bound, "group_rows": 128}]}
    programs = [dict(stem=f"p{i}", entry=f"entry{i}", capacity=bound, form="auto", scratch=scratch,
                     segmented=segmented, minimum_rows=1 if segmented else 0, act_row_bytes=400,
                     arithmetic_routes=route, weight_read_grouping=grouping)
                for i, (scratch, segmented) in enumerate(((1 << 20, False), (1 << 30, True)))]
    info = [6 << 8 | 1, 4608, 384, 384, 8, 2304, 6, 7, 0, 1, bound] + [0] * 7 + [0x3F800000, 0]
    bridge = _compiled_bridge(tmp_path, package, programs, info)
    value = ctypes.c_uint64()
    assert bridge.cuteafd_fp8moe_scratch_bytes(ctypes.c_uint32(bound), ctypes.byref(value)) == 0
    assert value.value == 1 << 20
    assert package.capacity_scratch(programs) == [{"capacity": bound, "scratch_bytes": 1 << 20}]
    # The segment query still sizes the merged program, with the MXFP8 route-weight plane.
    assert bridge.cuteafd_fp8moe_segment_scratch_bytes(ctypes.c_uint32(5504), ctypes.byref(value)) == 0
    assert value.value == 443_610_112


def test_bridge_returns_the_recipe_of_each_decode_capacity_only(tmp_path):
    import ctypes

    package = compare_sm.load_file("bridge_decode_recipe", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    recipe = {"gate_up": {"k": 4608}, "down": {"function": 'a "quoted" name'}, "combine": {"slots": 8}}
    programs = [dict(stem=f"p{c}", entry=f"entry{c}", capacity=c, form="auto", scratch=64, segmented=False,
                     arithmetic_routes=[{"end_rows": c, "route_id": 3}], act_row_bytes=400,
                     weight_read_grouping={"contract": "exact_grouping", "segments": [{"end_rows": c, "group_rows": 128}]},
                     **({"decode_recipe": recipe} if c <= 128 else {})) for c in (1, 128, 256)]
    info = [6 << 8 | 1, 4608, 384, 384, 8, 2304, 6, 7, 0, 3, 1, 128, 256] + [0] * 5 + [0x3F800000, 0]
    bridge = _compiled_bridge(tmp_path, package, programs, info)
    value = ctypes.c_char_p()
    for capacity in (1, 128):
        assert bridge.cuteafd_fp8moe_decode_recipe(ctypes.c_uint32(capacity), ctypes.byref(value)) == 0
        assert json.loads(value.value) == recipe
    for capacity in (0, 16, 256):
        assert bridge.cuteafd_fp8moe_decode_recipe(ctypes.c_uint32(capacity), ctypes.byref(value)) != 0


def _fp8_package_dir(tmp_path, package, info):
    root = tmp_path / "pkg"
    (root / "tp6").mkdir(parents=True)
    library = root / "tp6" / package.LIBRARY
    library.write_bytes(b"library")
    manifest = {"schema": package.SCHEMA, "role": "spark", "layouts": {"tp6": info},
                "files": {f"tp6/{package.LIBRARY}": {"bytes": library.stat().st_size,
                                                     "sha256": package.digest(library)}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_verify_holds_mxfp8_segments_to_one_stream_program_without_reply_producer(tmp_path):
    package = compare_sm.load_file("mxfp8_segment_verify", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    info = {"tp": 6, "hidden": 4608, "slice": 384, "experts": 384, "top_k": 8, "intermediate": 2304,
            "swiglu_limit": 0.0, "input": "wire", "weights": "mxfp8", "activation": "situ", "projection": "bf16",
            "abi_version": package.ABI_VERSION, "swiglu_alpha": 1.0, "swiglu_beta": 0.0,
            "capacities": [{"capacity": 4096, "scratch_bytes": 1}], "reply_producers": [],
            "segments": [{"capacity": package.SEGMENT_MAX_ROWS, "form": "auto", "minimum_rows": 1,
                          "act_row_bytes": 400}]}
    package.verify(_fp8_package_dir(tmp_path / "ok", package, info))
    for case, (change, message) in enumerate((
            ({"segments": [dict(info["segments"][0], act_row_bytes=768)]}, "one W8A8 stream program"),
            ({"segments": [dict(info["segments"][0], form=form) for form in package.FORMS]}, "one W8A8 stream program"),
            ({"segments": [dict(info["segments"][0], capacity=4096)]}, "invalid row-addressed segment"),
            ({"reply_producers": ["fp8moe_inkling2_mxfp8_w384_m8192_segments_core"]}, "no compressed-reply producer"))):
        with pytest.raises(ValueError, match=message):
            package.verify(_fp8_package_dir(tmp_path / f"case{case}", package, {**info, **change}))


@pytest.mark.parametrize("role", ["spark", "coordinator"])
@pytest.mark.parametrize("weights", ["nvfp4", "fp8", "mxfp4", "bf16"])
@pytest.mark.parametrize("build_kind", ["development", "release"])
def test_routed_core_policy_is_the_packages_source_policy(tmp_path, monkeypatch, role, weights, build_kind):
    monkeypatch.setenv("CUTEAFD_BUILD_KIND", build_kind)
    package = compare_sm.load_file("core_policy_package", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    expected = (False, True) if build_kind == "release" and role == "spark" and weights != "nvfp4" else (False,)
    assert package.core_variants(role, weights, build_kind) == expected
    assert compare_sm.routed_core_variants(package, role, weights) == expected
    assert package.package_core_variants(SimpleNamespace(role=role), SimpleNamespace(weights=weights),
                                         ["tp1"], role == "spark") == expected
    # A source comparison must follow a changed policy, not a cached candidate list.
    path = tmp_path / "package.py"
    path.write_text("def core_variants(role):\n    return (True,) if role == 'spark' else (False, True)\n")
    assert compare_sm.routed_core_variants(SimpleNamespace(__file__=str(path)), role, weights) == (
        (True,) if role == "spark" else (False, True))


def test_default_source_root_resolves_worktree_alias_and_preserves_override(tmp_path, monkeypatch):
    wt_git = tmp_path / "home/user/Developer/cuteafd/.git/worktrees/feature"
    sub_git = wt_git / "modules/third_party/sparkinfer"
    sub_git.mkdir(parents=True)
    real_wt = tmp_path / "home/user/Developer/cute-worktrees/feature"
    alias = tmp_path / "workspace/cuteafd"
    for checkout in (real_wt, alias):
        (checkout / "scripts/build").mkdir(parents=True)
        (checkout / "scripts/lib").mkdir(parents=True)
        shutil.copy2(ROOT / "scripts/lib/cuteafd_paths.py", checkout / "scripts/lib/cuteafd_paths.py")
        (checkout / "python/tools/lib").mkdir(parents=True)
        (checkout / "third_party/sparkinfer").mkdir(parents=True)
        (checkout / ".git").write_text(f"gitdir: {wt_git}\n")
        (checkout / "third_party/sparkinfer/.git").write_text(
            "gitdir: ../../../../cuteafd/.git/worktrees/feature/modules/third_party/sparkinfer\n"
        )
        (checkout / "scripts/build/compare-sm-exports.py").write_text(
            (ROOT / "scripts/build/compare-sm-exports.py").read_text()
        )
    shutil.copy2(ROOT / "python/tools/lib/spark_packages.py", real_wt / "python/tools/lib/spark_packages.py")
    (real_wt / "python/tools/lib/v41_capacities.py").write_text(
        "TARGET_CAPACITIES = (1, 16)\nDRAFT_CAPACITIES = (1, 16)\nPROJECTION_CAPACITIES = (1, 16)\n"
    )
    (wt_git / "gitdir").write_text(f"{real_wt / '.git'}\n")

    assert not compare_sm.cuteafd_paths.gitdir_from_file(alias / "third_party/sparkinfer/.git").exists()
    assert compare_sm.cuteafd_paths.gitdir_from_file(real_wt / "third_party/sparkinfer/.git") == sub_git.resolve()
    assert compare_sm.resolve_source_root(alias, env={}) == real_wt.resolve()

    monkeypatch.delenv("CUTEAFD_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("CUTEAFD_SPARKINFER_SOURCE_DIR", raising=False)
    alias_spec = importlib.util.spec_from_file_location(
        "compare_sm_exports_alias", alias / "scripts/build/compare-sm-exports.py"
    )
    alias_module = importlib.util.module_from_spec(alias_spec)
    alias_spec.loader.exec_module(alias_module)
    assert alias_module.ROOT == real_wt.resolve()

    override = tmp_path / "explicit-override"
    override.mkdir()
    assert compare_sm.resolve_source_root(alias, env={"CUTEAFD_SOURCE_ROOT": str(override)}) == real_wt.resolve()
    assert compare_sm.resolve_source_root(env={"CUTEAFD_SOURCE_ROOT": str(override)}) == override.resolve()


@pytest.fixture
def placement_worktree(tmp_path, monkeypatch):
    def git(path, *args):
        return subprocess.check_output(
            ["git", "-C", str(path), "-c", "user.name=Placement Test",
             "-c", "user.email=placement-test@example.invalid",
             "-c", "protocol.file.allow=always", *args],
            text=True, stderr=subprocess.STDOUT,
        ).strip()

    verifier = compare_sm.load_file("fixture_verifier", ROOT / "scripts/build/verify-sparkinfer-source.py")
    repository = "https://example.invalid/sparkinfer"

    def make_fork(path, content):
        path.mkdir(parents=True)
        git(path, "init")
        (path / "LICENSE").write_text(content)
        (path / "pyproject.toml").write_text('[project]\nname = "b12x"\n')
        (path / "b12x").mkdir()
        (path / "b12x/__init__.py").write_text("")
        git(path, "add", ".")
        git(path, "commit", "-m", content)
        git(path, "remote", "add", "origin", repository)
        return dict(schema=1, repository=repository, revision=git(path, "rev-parse", "HEAD"),
                    source_tree_sha256=verifier.source_tree_sha256(path))

    # Real linked-worktree and submodule Git metadata, not fabricated gitfiles.
    fork = tmp_path / "fork"
    lock = make_fork(fork, "pinned source")
    repo = tmp_path / "home/user/Developer/cuteafd"
    repo.mkdir(parents=True)
    git(repo, "init")
    git(repo, "submodule", "add", str(fork), "third_party/sparkinfer")
    (repo / "third_party/sparkinfer.lock.json").write_text(json.dumps(lock))
    for name in ("scripts/build/export-placement-inputs.py", "scripts/build/compare-sm-exports.py",
                 "scripts/build/kernel-records.py", "scripts/lib/cuteafd_paths.py",
                 "scripts/build/verify-sparkinfer-source.py", "scripts/build/placement-jobs.json",
                 "scripts/build/assert-build-filesystem.py", "python/tools/lib/v41_capacities.py",
                 "python/tools/lib/spark_packages.py", "rust/crates/cuteafd-core/src/dspark_verify.rs"):
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    # A minimal complete fingerprint inventory, so the alias can differ from
    # the actual worktree and reveal an incorrect fingerprint root.
    (repo / "identity.txt").write_text("real identity")
    (repo / "scripts/build/placement-sources.json").write_text(json.dumps({
        "compiled": {kind: ["identity.txt"] for kind in ("all", "v4")},
        "selection": {kind: {"files": [], "live_configs": False} for kind in ("all", "v4")},
    }))
    git(repo, "add", ".")
    git(repo, "commit", "-m", "engine")
    real = tmp_path / "home/user/Developer/worktrees/task"
    git(repo, "worktree", "add", "--detach", str(real), "HEAD")
    git(real, "submodule", "update", "--init")
    source = real / "third_party/sparkinfer"
    git(source, "remote", "set-url", "origin", repository)
    assert verifier.verify(source, real / "third_party/sparkinfer.lock.json") == lock

    alias = tmp_path / "workspace/cuteafd"
    # Copy checkout files rather than symlinking: Path.resolve must see the
    # alias, just as it would for a bind mount. Git metadata stays at real paths.
    shutil.copytree(real, alias)
    assert (source / ".git").is_file()
    with pytest.raises(subprocess.CalledProcessError):
        git(alias / "third_party/sparkinfer", "rev-parse", "HEAD")
    (alias / "identity.txt").write_text("alias identity")

    foreign = tmp_path / "foreign/third_party/sparkinfer"
    candidate = make_fork(foreign, "candidate source")
    candidate_lock = foreign.parent / "sparkinfer.lock.json"
    candidate_lock.write_text(json.dumps(candidate))
    monkeypatch.delenv("CUTEAFD_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("CUTEAFD_SPARKINFER_SOURCE_DIR", raising=False)
    monkeypatch.delenv("CUTEAFD_SPARKINFER_LOCK_FILE", raising=False)
    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", "off")
    return SimpleNamespace(repo=repo, real=real, alias=alias, lock=lock, source=source,
                           foreign=foreign, candidate=candidate, candidate_lock=candidate_lock)


def placement_probe(publisher, checkout, source, lock, monkeypatch):
    """Exercise the real worker command and child env; replace only compilation."""
    run = subprocess.run
    calls = []

    def cpu_worker(command, *, env=None, **kwargs):
        if "--worker-request" not in command:
            return run(command, env=env, **kwargs)
        assert command[1] == str(checkout / "scripts/build/export-placement-inputs.py")
        request = Path(command[-1])
        assert request.stem == compare_sm.sha(request.read_bytes())
        payload = json.loads(request.read_bytes())
        # Real child process resolves the actual submodule/candidate gitfile,
        # rather than a mock that would accept a nonexistent alias path.
        probe = """
import json, os, pathlib, subprocess, sys
source = pathlib.Path(os.environ["CUTEAFD_SPARKINFER_SOURCE_DIR"])
lock = pathlib.Path(os.environ["CUTEAFD_SPARKINFER_LOCK_FILE"])
assert str(source) == sys.argv[1]
assert str(lock) == sys.argv[2]
revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
assert revision == json.loads(lock.read_text())["revision"]
assert os.environ["CUTEAFD_SOURCE_ROOT"] == sys.argv[3]
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
"""
        run([sys.executable, "-c", probe, str(source), str(lock), str(checkout)], env=env, **kwargs)
        calls.append(payload)
        output = request.parent
        provenance = json.loads(lock.read_text())
        context = dict(sparkinfer_revision=provenance["revision"],
                       source_tree_sha256=provenance["source_tree_sha256"],
                       cuda_initialized=False, capability=[12, 0], exporter=payload["exporter"],
                       args=payload["args"], seconds=0, source_reads_sha256={})
        (output / "comparison-context.json").write_text(json.dumps(context))
        if not payload.get("program_records"):
            return
        programs = [{"name": name, "capacity_rows": 1, "family": "test"} for name in ("a", "b")]
        if payload.get("catalog_only"):
            catalog = {"manifest": {"capability": [12, 0]},
                       "programs": [{"name": p["name"], "labels": [p["name"]]} for p in programs]}
            (output / "program-catalog.json").write_text(json.dumps(catalog))
            return
        labels = payload.get("selected_objects", ["a", "b"])
        programs = [p for p in programs if p["name"] in labels]
        (output / "dsv4_programs.json").write_text(json.dumps({"capability": [12, 0], "programs": programs}))
        (output / "program-records.json").write_text(json.dumps({
            name + ".o": {"object_sha256": name} for name in labels}))
        (output / "comparison-plans.json").write_text(json.dumps({name: {} for name in labels}))
        for name in labels:
            (output / (name + ".o")).write_bytes(name.encode())
            (output / (name + ".h")).write_text(name)
    monkeypatch.setattr(publisher.subprocess, "run", cpu_worker)
    monkeypatch.setattr(publisher.WorkerRuns, "run", lambda self, command, *, env, log, timeout:
                        cpu_worker(command, env=env, stdout=log, check=True, timeout=timeout))
    return calls


@pytest.mark.parametrize("source_env", ["unset", "wrapper", "foreign"])
def test_placement_worker_setup_resolves_real_worktree_submodule(tmp_path, monkeypatch, placement_worktree, source_env):
    from concurrent.futures import ThreadPoolExecutor

    tree = placement_worktree
    lock_path = tree.real / "third_party/sparkinfer.lock.json"
    if source_env != "unset":
        monkeypatch.setenv("CUTEAFD_SPARKINFER_SOURCE_DIR", str(tree.source if source_env == "wrapper" else tree.foreign))
        monkeypatch.setenv("CUTEAFD_SPARKINFER_LOCK_FILE", str(lock_path if source_env == "wrapper" else tree.candidate_lock))
    publisher = compare_sm.load_file("placement_alias", tree.alias / "scripts/build/export-placement-inputs.py")
    assert publisher.ROOT == publisher.compare.ROOT == tree.real
    monkeypatch.setattr(publisher, "PROGRAM_BATCH_MAX_GROUPS", 1)
    calls = placement_probe(publisher, tree.real, tree.source, lock_path, monkeypatch)
    # Catalog is inline before packages are submitted; W1 runs all batches inline
    # without a pool, while W2 runs primary and SM170 batches in the admitted executor.
    import threading
    worker_threads = []
    probe_run = publisher.WorkerRuns.run
    def track_run(self, command, **kwargs):
        if "--worker-request" in command:
            worker_threads.append(threading.current_thread().name)
        return probe_run(self, command, **kwargs)
    monkeypatch.setattr(publisher.WorkerRuns, "run", track_run)
    main_thread = threading.current_thread().name
    serial_job = ("programs", "export_b12x_dsv4_aot.py", [])
    serial = publisher.compile_job(serial_job, tmp_path / "serial", None, tree.lock, 10)
    assert serial["sparkinfer_revision"] == tree.lock["revision"]
    assert serial["execution_stats"]["sm170_programs"] == 2
    assert serial["execution_stats"]["sm170_batches"] == 2
    assert [p["sms"] for p in calls] == [188, 170, 170]
    assert worker_threads == [main_thread] * 3

    batched_job = ("programs", "export_b12x_dsv4_aot.py", ["--geometry", "test"])
    w1_start = len(calls)
    w1_batched = publisher.compile_job(batched_job, tmp_path / "w1", None, tree.lock, 10)
    assert w1_batched["execution_stats"]["shards"] == 2
    assert w1_batched["execution_stats"]["sm170_programs"] == 2
    assert w1_batched["execution_stats"]["sm170_batches"] == 2
    assert calls[w1_start]["catalog_only"]
    assert [tuple(p["selected_objects"]) for p in calls[w1_start + 1:w1_start + 3]] == [("a",), ("b",)]
    assert [tuple(p["selected_objects"]) for p in calls[w1_start + 3:w1_start + 5]] == [("a",), ("b",)]
    assert all(p["sms"] == 170 for p in calls[w1_start + 3:w1_start + 5])
    assert worker_threads[w1_start:] == [main_thread] * 5

    w2_start = len(calls)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="admitted-placement") as pool:
        sharded = publisher.compile_job(batched_job, tmp_path / "sharded", None, tree.lock, 10,
                                        program_pool=pool, workers=2)
    assert sharded["execution_stats"]["shards"] == 2
    assert sharded["execution_stats"]["sm170_programs"] == 2
    assert sharded["execution_stats"]["sm170_batches"] == 2
    assert calls[w2_start]["catalog_only"]
    assert {tuple(p["selected_objects"]) for p in calls[w2_start + 1:w2_start + 3]} == {("a",), ("b",)}
    assert {tuple(p["selected_objects"]) for p in calls[w2_start + 3:w2_start + 5]} == {("a",), ("b",)}
    assert all(p["sms"] == 170 for p in calls[w2_start + 3:w2_start + 5])
    assert worker_threads[w2_start] == main_thread
    assert len(worker_threads[w2_start + 1:]) == 4
    assert all(thread.startswith("admitted-placement") for thread in worker_threads[w2_start + 1:])
    for path in (tmp_path / "serial", tmp_path / "w1", tmp_path / "sharded"):
        assert sorted(p.name for p in (path / ".sm170/programs").iterdir()) == ["0", "1"]
        records = json.loads((path / "programs/program-records.json").read_text())
        assert set(records) == {"a.o", "b.o"}
        assert all(record["sm170_object_sha256"] == record["object_sha256"] for record in records.values())


def test_batched_primary_and_sm170_parity_changed_only_union_and_stage0_replay(tmp_path, monkeypatch, placement_worktree):
    from concurrent.futures import ThreadPoolExecutor

    tree = placement_worktree
    publisher = compare_sm.load_file("placement_batched_parity", tree.real / "scripts/build/export-placement-inputs.py")
    monkeypatch.setattr(publisher, "PROGRAM_BATCH_MAX_GROUPS", 2)
    manifest = {"schema": 1, "capability": [12, 0], "programs": []}
    catalog_groups = [
        {"name": "a", "labels": ["a_sm170", "a_sm188"]},
        {"name": "b", "labels": ["b"]},
        {"name": "c", "labels": ["c"]},
        {"name": "d", "labels": ["d"]},
        {"name": "e", "labels": ["e"]},
    ]
    all_labels = [label for g in catalog_groups for label in g["labels"]]
    source_file = tree.real / "identity.txt"
    source_digest = compare_sm.sha(source_file.read_bytes())

    def fake_stage0_inputs(root, payload, capability):
        return {"exporter": payload["exporter"], "args": payload["args"], "sms": payload["sms"],
                "capability": list(capability)}

    monkeypatch.setattr(publisher.kernel_records, "stage0_inputs", fake_stage0_inputs)

    version_map = {label: "v1-" + label for label in all_labels}
    sm170_fault = {"mode": None}
    recorded_calls = []

    def fake_run_worker(payload, staging, timeout, env, log, runs):
        output = Path(payload["output"])
        recorded_calls.append((payload["sms"], payload.get("catalog_only", False),
                               output.relative_to(staging).as_posix(),
                               list(payload["selected_objects"]) if "selected_objects" in payload else None,
                               list(payload["args"])))
        stage0 = fake_stage0_inputs(publisher.ROOT, payload, (12, 0))
        context = dict(sparkinfer_revision=tree.lock["revision"],
                       source_tree_sha256=tree.lock["source_tree_sha256"],
                       cuda_initialized=False, capability=[12, 0], exporter=payload["exporter"],
                       args=payload["args"], seconds=1, stage0_inputs=stage0,
                       source_reads_sha256={"identity.txt": source_digest})
        (output / "comparison-context.json").write_text(json.dumps(context, indent=2) + "\n")
        if payload.get("catalog_only"):
            (output / "program-catalog.json").write_text(json.dumps({
                "manifest": manifest, "programs": catalog_groups}, indent=2) + "\n")
            return
        labels = list(payload.get("selected_objects", all_labels))
        if payload["sms"] == 170:
            if sm170_fault["mode"] == "error" and "c" in labels:
                raise RuntimeError("simulated SM170 batch failure")
            sm_records = {lbl + ".o": {"object_sha256": version_map[lbl]} for lbl in labels}
            if sm170_fault["mode"] == "extra" and "c" in labels:
                sm_records["stray.o"] = {"object_sha256": "stray"}
            elif sm170_fault["mode"] == "missing" and "c" in labels:
                sm_records.pop("c.o")
            (output / "program-records.json").write_text(json.dumps(sm_records, indent=2, sort_keys=True) + "\n")
            # Emit partial secondary manifest to verify primary never merges or re-splits card plans.
            (output / "dsv4_programs.json").write_text(json.dumps({"partial_secondary": labels}) + "\n")
            return
        selected_groups = [g for g in catalog_groups if set(g["labels"]) <= set(labels)]
        programs = []
        for g in selected_groups:
            if len(g["labels"]) > 1:
                programs.append({
                    "name": g["name"], "capacity_rows": 1, "family": "test",
                    "card_plans": [{"label": lbl, "object_sha256": version_map[lbl]} for lbl in g["labels"]],
                })
            else:
                lbl = g["labels"][0]
                programs.append({"name": g["name"], "capacity_rows": 1, "family": "test",
                                 "object_sha256": version_map[lbl]})
        (output / "dsv4_programs.json").write_text(json.dumps({**manifest, "programs": programs}, indent=2) + "\n")
        (output / "program-records.json").write_text(json.dumps({
            lbl + ".o": {"object_sha256": version_map[lbl], "ir_sha256": "ir-" + version_map[lbl]}
            for lbl in labels}, indent=2, sort_keys=True) + "\n")
        (output / "comparison-plans.json").write_text(json.dumps({lbl: {"geometry": {}} for lbl in labels}, indent=2) + "\n")
        for lbl in labels:
            (output / (lbl + ".o")).write_bytes(version_map[lbl].encode())
            (output / (lbl + ".h")).write_text("hdr-" + lbl)

    monkeypatch.setattr(publisher, "run_worker", fake_run_worker)

    # 1. Byte-identical parity across monolithic serial, W1 batched inline, and W2 batched executor.
    serial_job = ("programs", "export_b12x_dsv4_aot.py", ["--max-context", "1048576"])
    batched_job = ("programs", "export_b12x_dsv4_aot.py", ["--geometry", "test", "--max-context", "1048576"])
    publisher.compile_job(serial_job, tmp_path / "serial", None, tree.lock, 10)
    w1 = publisher.compile_job(batched_job, tmp_path / "w1", None, tree.lock, 10)
    with ThreadPoolExecutor(max_workers=2) as pool:
        w2 = publisher.compile_job(batched_job, tmp_path / "w2", None, tree.lock, 10,
                                   program_pool=pool, workers=2)
    assert w1["execution_stats"]["shards"] == w2["execution_stats"]["shards"] == 3
    assert w1["execution_stats"]["sm170_batches"] == w2["execution_stats"]["sm170_batches"] == 3
    assert not list(tmp_path.rglob("dsv4_programs.h"))
    for filename in ("dsv4_programs.json", "comparison-plans.json", "program-records.json",
                     *(lbl + ext for lbl in all_labels for ext in (".o", ".h"))):
        expected_bytes = (tmp_path / "serial/programs" / filename).read_bytes()
        assert (tmp_path / "w1/programs" / filename).read_bytes() == expected_bytes
        assert (tmp_path / "w2/programs" / filename).read_bytes() == expected_bytes
    # Full original args and stage0_inputs preserved in merged comparison-context.json.
    w1_ctx = json.loads((tmp_path / "w1/programs/comparison-context.json").read_text())
    w2_ctx = json.loads((tmp_path / "w2/programs/comparison-context.json").read_text())
    assert w1_ctx["args"] == w2_ctx["args"] == batched_job[2]
    assert w1_ctx["stage0_inputs"] == w2_ctx["stage0_inputs"] == fake_stage0_inputs(
        publisher.ROOT, {"exporter": batched_job[1], "args": batched_job[2], "sms": 188}, (12, 0))

    # 2. Build a previous publication from w1 for incremental changed-only SM170 and stage0 replay.
    previous = tmp_path / "previous"
    publisher.copy_replay_metadata(tmp_path / "w1", previous, [batched_job])
    prev_records = publisher.publication_records(tmp_path / "w1", [batched_job])
    # Mark distinct prior sm170 hashes on unchanged objects to prove prior pairs are preserved verbatim.
    for unchanged in ("a_sm188.o", "b.o", "d.o"):
        prev_records["programs/" + unchanged]["sm170_object_sha256"] = "prior-sm170-" + unchanged
    files = {str(p.relative_to(previous)): compare_sm.sha(p.read_bytes())
             for p in sorted(previous.rglob("*.json"))}
    (previous / "INPUTS.json").write_text(json.dumps({
        "files": files, "program_records": prev_records}, indent=2) + "\n")

    # 3. Stage-0 replay with unchanged inputs skips compilation completely (0 worker calls).
    recorded_calls.clear()
    replayed = publisher.compile_job(batched_job, tmp_path / "replay", previous, tree.lock, 10, replay=True)
    assert replayed["execution_stats"]["stage0_skipped"] is True
    assert recorded_calls == []

    # 4. Incremental changed-only SM170 batching: change ONLY a_sm170, c, e (keep a_sm188, b, d unchanged).
    for changed in ("a_sm170", "c", "e"):
        version_map[changed] = "v2-" + changed
    recorded_calls.clear()
    with ThreadPoolExecutor(max_workers=2) as pool:
        inc = publisher.compile_job(batched_job, tmp_path / "incremental", previous, tree.lock, 10,
                                    program_pool=pool, workers=2, replay=False)
    assert inc["execution_stats"]["sm170_programs"] == 3
    assert inc["execution_stats"]["sm170_batches"] == 2
    sm170_calls = [(rel, sel) for sms, cat, rel, sel, _ in recorded_calls if sms == 170]
    assert sorted(sm170_calls) == [
        (".sm170/programs/0", ["a_sm170", "e"]),
        (".sm170/programs/1", ["c"]),
    ]
    inc_records = json.loads((tmp_path / "incremental/programs/program-records.json").read_text())
    for unchanged in ("a_sm188.o", "b.o", "d.o"):
        assert inc_records[unchanged]["sm170_object_sha256"] == "prior-sm170-" + unchanged
    for changed in ("a_sm170", "c", "e"):
        assert inc_records[changed + ".o"]["sm170_object_sha256"] == "v2-" + changed
    # Primary card plans remain intact (a still carries both a_sm170 and a_sm188).
    inc_manifest = json.loads((tmp_path / "incremental/programs/dsv4_programs.json").read_text())
    assert [p["label"] for p in inc_manifest["programs"][0]["card_plans"]] == ["a_sm170", "a_sm188"]

    # 5. Failed or mismatched SM170 batch leaves original primary records untouched on disk.
    for mode, exc_type, pattern in (
        ("error", RuntimeError, "simulated SM170 batch failure"),
        ("extra", ValueError, "differ from requested labels"),
        ("missing", ValueError, "differ from requested labels"),
    ):
        sm170_fault["mode"] = mode
        stage_fail = tmp_path / f"fail-{mode}"
        with pytest.raises(exc_type, match=pattern):
            publisher.compile_job(batched_job, stage_fail, previous, tree.lock, 10, replay=False)
        untouched = json.loads((stage_fail / "programs/program-records.json").read_text())
        assert all("sm170_object_sha256" not in rec for rec in untouched.values())
        assert set(untouched) == {lbl + ".o" for lbl in all_labels}
    sm170_fault["mode"] = None


def test_placement_fingerprints_honor_explicit_alias_and_restore_environment(monkeypatch, placement_worktree):
    tree = placement_worktree
    publications = compare_sm.load_file("alias_fingerprint", ROOT / "scripts/lib/placement_publications.py")
    monkeypatch.setenv("CUTEAFD_SPARKINFER_SOURCE_DIR", str(tree.foreign))
    for kind, value in publications.checkout_fingerprints(tree.alias).items():
        assert value["sparkinfer_revision"] == tree.lock["revision"]
        assert value["engine_sources_sha256"]["identity.txt"] == compare_sm.sha(b"alias identity")
        assert value["engine_sources_sha256"]["identity.txt"] != compare_sm.sha(b"real identity")
    assert "CUTEAFD_SOURCE_ROOT" not in os.environ
    assert os.environ["CUTEAFD_SPARKINFER_SOURCE_DIR"] == str(tree.foreign)
    monkeypatch.setenv("CUTEAFD_SOURCE_ROOT", str(tree.alias))
    explicit = compare_sm.load_file("explicit_alias", tree.alias / "scripts/build/export-placement-inputs.py")
    assert explicit.ROOT == explicit.compare.ROOT == tree.alias


@pytest.mark.parametrize("archive", [False, True])
def test_placement_primary_checkout_ignores_foreign_fork_for_engine_root(tmp_path, monkeypatch, placement_worktree,
                                                                       archive):
    tree = placement_worktree
    checkout = tree.repo
    if archive:
        checkout = tmp_path / "archive"
        shutil.copytree(tree.repo, checkout, ignore=shutil.ignore_patterns(".git"))
    monkeypatch.setenv("CUTEAFD_SPARKINFER_SOURCE_DIR", str(tree.foreign))
    publisher = compare_sm.load_file("primary_publisher", checkout / "scripts/build/export-placement-inputs.py")
    assert publisher.ROOT == publisher.compare.ROOT == checkout
    assert "CUTEAFD_SOURCE_ROOT" not in os.environ


def test_placement_ernie_target_from_alias_uses_verified_separate_candidate(tmp_path, monkeypatch, placement_worktree):
    tree = placement_worktree
    monkeypatch.setenv("CUTEAFD_SPARKINFER_SOURCE_DIR", str(tree.foreign))
    monkeypatch.setenv("CUTEAFD_SPARKINFER_LOCK_FILE", str(tree.candidate_lock))
    publisher = compare_sm.load_file("target_publisher", tree.alias / "scripts/build/export-placement-inputs.py")
    assert publisher.ROOT == publisher.compare.ROOT == tree.real
    assert publisher.target_candidate_source() == (tree.foreign, tree.candidate_lock, tree.candidate)
    calls = placement_probe(publisher, tree.real, tree.foreign, tree.candidate_lock, monkeypatch)
    # Avoid live hardware/host admission checks; candidate verification and
    # worker/env paths remain the real code, with no compile or publication.
    monkeypatch.setattr(publisher, "admit_placement_workers", lambda requested: 1)
    load_file = publisher.compare.load_file
    monkeypatch.setattr(publisher.compare, "load_file", lambda name, path:
                        SimpleNamespace(check_path=lambda path: None) if name == "placement_filesystem"
                        else load_file(name, path))
    staging = tmp_path / "candidate-stage"
    monkeypatch.setattr(sys, "argv", ["export-placement-inputs.py", "--ernie55f-target", "--staging", str(staging)])
    publisher.main()
    assert len(calls) == 2 and all(not call.get("program_records") for call in calls)
    assert not (staging / "INPUTS.json").exists()
    receipt = json.loads((staging / "CANDIDATE_INPUTS.json").read_text())
    assert receipt["sparkinfer_revision"] == tree.candidate["revision"]
    assert receipt["source_tree_sha256"] == tree.candidate["source_tree_sha256"]

def test_combined_exl3_reply_exports_cover_supported_geometries_without_sm_sizing():
    path = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "exl3_reply_programs")
    shapes = next(ast.literal_eval(node.value) for node in function.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "shapes" for t in node.targets))
    assert set(shapes) == {(2560, 10), (3584, 16), (4096, 6), (4096, 8), (4608, 8),
                           (5120, 6), (6144, 4), (6144, 8), (7168, 6)}
    assert len(shapes) == len(set(shapes))
    source = ast.get_source_segment(path.read_text(), function)
    assert "sm_count" not in source and "multi_processor_count" not in source
    assert 'Scalar(n) for n in ("weight_num_experts", "route_num_experts", "active_m")' in source
    worker = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/exl3/worker.rs").read_text()
    assert "if compressed {\n                    let sources = execution.launch_layer_core(" in worker
    assert 'self.reply_fused.as_ref().context("combined reply reached a partial-only worker")?.launch(' in worker
    assert "request.output_dtype(), sources, inputs[1], inputs[2], output, count, self.stream.raw" in worker
    assert "reply_codec" not in worker


def test_combined_exl3_reply_export_operand_and_scalar_abi(monkeypatch):
    exporter = compare_sm.load_file("test_reply_exporter", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    def record(*args, **kwargs):
        return SimpleNamespace(args=args, **kwargs)
    def operand(name, dtype, shape, role="in", align=16):
        return SimpleNamespace(name=name, dtype=dtype, shape=shape, role=role, align=align)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd._common",
                        SimpleNamespace(Operand=operand, Scalar=lambda name: name,
                                        compile_program=lambda kernel, **kw: record(kernel, **kw)))
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.w4a16.kernel",
                        SimpleNamespace(W4A16TopKSumKernel=lambda **kw: record(**kw)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        float16="fp16", uint8="u8", float32="fp32", int32="i32"))
    jobs = exporter.exl3_reply_programs(8256)
    assert len(jobs) == 18
    for suffix, op, params, thunk in jobs:
        program = thunk()
        kernel, = program.args
        width, topk, format = program.key
        row_bytes = width * 33 // 32 if format == 1 else width * 9 // 16
        assert program.name == "expert_reply_" + suffix
        assert op == "expert_reply_exl3" and params == {"max_rows": 8256}
        assert [p.name for p in program.operands] == ["fc2_ptr", "output_ptr",
            "topk_weights_ptr", "route_expert_ids_ptr", "expert_map_ptr", "svh_ptr"]
        assert [p.dtype for p in program.operands] == ["fp16", "u8", "fp32", "i32", "i32", "fp16"]
        assert program.operands[1].role == "out"
        assert program.operands[1].shape == f"[rows,{row_bytes}]"
        assert program.scalars == ("weight_num_experts", "route_num_experts", "active_m")
        assert kernel.full_rotation and kernel.use_expert_map
        assert kernel.full_rotation_output_dtype == "bf16"
        assert kernel.element_dtype == "fp16" and kernel.reply_format == format


def test_combined_reply_reduce_export_has_runtime_geometry_and_no_scratch():
    source = (ROOT / "third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/expert_reply.py").read_text()
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "compile_expert_reply_reduce_aot")
    record = lambda *args, **kwargs: SimpleNamespace(args=args, **kwargs)
    namespace = dict(compile_program=record, ExpertReplyReduce=lambda: "kernel",
                     Operand=record, Scalar=lambda name: name,
                     torch=SimpleNamespace(uint8="u8", bfloat16="bf16", uint32="u32"))
    exec(compile(ast.Module(body=[function], type_ignores=[]), "reply_reduce_abi", "exec"), namespace)
    program = namespace[function.name]()
    assert program.name == "expert_reply_reduce" and program.key == ()
    assert [operand.args[0] for operand in program.operands] == [
        *(f"p{rank}" for rank in range(8)), "shared", "out", "mode"]
    assert program.scalars == ("rows", "width", "ranks", "has_shared", "format")
    assert program.geometry == dict(max_ranks=8, fp8_block=32, nvfp4_block=16,
                                    rank_rounding="bf16", accumulation="ordered_fp32")
    assert "scratch" not in vars(program)
    exporter = (ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text()
    assert 'work.append((name, "reduce", "expert_reply", {"max_rows": args.prefill_rows},' in exporter
    assert "compile_expert_reply_reduce_aot))" in exporter


def test_v41_allocation_metadata_is_bound_to_publication_records(tmp_path):
    publisher = compare_sm.load_file("test_v41_placement_records", ROOT / "scripts/build/export-placement-inputs.py")
    for name, (source, _) in publisher.V41_MANIFESTS.items():
        directory = tmp_path / name
        directory.mkdir()
        records = {"z.o": {"object_sha256": "z"}, "a.o": {"object_sha256": "a"}}
        (directory / "program-records.json").write_text(json.dumps(records))
        manifest = {"variants": [{"capacity": 4096, "scratch_bytes": 123}],
                    "artifacts": {"a.o": "a"}, "physical_sms": 188, "sparkinfer_revision": "old"}
        (directory / source).write_text(json.dumps(manifest))
        jobs = [(name, "export.py", [])]
        published = publisher.publication_records(tmp_path, jobs)
        assert published[name + "/a.o"]["planner_metadata"] == {"variants": manifest["variants"]}
        assert "planner_metadata" not in published[name + "/z.o"]
        manifest["variants"][0]["scratch_bytes"] = 456
        (directory / source).write_text(json.dumps(manifest))
        changed = publisher.publication_records(tmp_path, jobs)
        report = publisher.kernel_records.change_report(published, changed)
        assert [entry["program"] for entry in report["changed"]] == [name + "/a.o"]


def test_installed_placement_export_jobs_cover_live_native_families_and_packages():
    publisher = compare_sm.load_file("test_placement_jobs", ROOT / "scripts/build/export-placement-inputs.py")
    jobs = publisher.export_jobs()
    names = {name for name, _, _ in jobs}
    assert {'exl3/exl3-glm-k45', 'exl3/exl3-glmf-k34', 'exl3/exl3-kimik3-k23',
            'exl3/exl3-step5-k46', 'exl3/exl3-muse-k45', 'exl3/exl3-ml4-k45',
            'exl3/exl3-qwen4-k45', 'exl3/exl3-hy4f-k45-mul1', 'exl3/exl3-hy4-k45-mul1',
            'exl3/exl3-ernie55f-k45-mul1', 'exl3/exl3-v41-k2p53-mul1', 'exl3/exl3-v41_dspark-k34-mul1',
            'fp8/fp8-mimop', 'fp8/fp8-mimof', 'fp8/fp8-ling33', 'fp8/fp8-ling33_post10'} <= names
    for pkg, expected_bits in (
        ('exl3/exl3-hy4f-k45-mul1', '4,5'),
        ('exl3/exl3-hy4-k45-mul1', '4,5'),
        ('exl3/exl3-ernie55f-k45-mul1', '4,5'),
        ('exl3/exl3-v41-k2p53-mul1', '25,3'),
        ('exl3/exl3-v41_dspark-k34-mul1', '3,4'),
    ):
        job = next(extra for name, _, extra in jobs if name == pkg)
        assert job[job.index('--bits') + 1] == expected_bits
        assert job[job.index('--codebook') + 1] == 'mul1'
    assert set(publisher.V41_MANIFESTS) <= names
    for name, exporter, extra in jobs:
        if name.startswith(('fp8/', 'bf16/')):
            expected = ('1,16,64,128,256,1024,2752,4096' if name.startswith('fp8/fp8-ling33')
                        else publisher.fp8_capacities())
            assert extra[extra.index('--capacities') + 1] == expected
        elif name.startswith('exl3/'):
            expected = (compare_sm.EXL3_CAPACITIES_KIMIK3 if name == 'exl3/exl3-kimik3-k23'
                        else compare_sm.EXL3_CAPACITIES)
            assert extra[extra.index('--capacities') + 1] == expected
        if name.startswith('v41-'):
            assert extra[extra.index('--rows') + 1] == (
                compare_sm.V41_PROJECTION_CAPACITIES if name == 'v41-fp8' else
                compare_sm.V41_DRAFT_CAPACITIES if name in ('v41-experts', 'v41-dspark_tp2') else
                compare_sm.V41_CAPACITIES)
    # ModelOpt NVFP4 is deprecated; Inkling 2 / Mini native dynamic-amax NVFP4 are separate packages.
    assert sorted(name for name in names if 'nvfp4' in name) == ['fp8/fp8-inkling2-nvfp4a4', 'fp8/fp8-inkling2_mini-nvfp4a4']
    # Step-5 FP8 is retired for v5 (TJ 2026-10-31), so its packages are not exported.
    assert not any(name.startswith('fp8/fp8-step5') for name in names)
    args = jobs[0][2]
    geometry = set(args[args.index('--geometry') + 1].split(','))
    assert {'flash', 'pro', 'glm', 'glmf', 'muse', 'ml4', 'hy4f', 'hy4f2', 'hy4', 'hy42', 'qwen35', 'qwen38',
            'step5', 'kimik3', 'dense_trellis_k6', 'ernie55f', 'lfm3'} <= geometry
    dense_fams = args[args.index('--dense-trellis-families') + 1].split(',')
    assert set(('hy4f', 'hy4', 'ernie55f', 'v41', 'nemochonk')) <= set(dense_fams)
    assert len(names) == len(jobs)


@pytest.mark.parametrize('stem,package', [
    ('glm53-exl3-k4-mc', 'exl3/exl3-glm-k45'),
    ('step5-exl3-k4-mc', 'exl3/exl3-step5-k46'),
    ('ernie55-flash-exl3-k4-mc', 'exl3/exl3-ernie55f-k45-mul1'),
])
def test_mc_examples_keep_native_expert_placement_exports_live(monkeypatch, stem, package):
    publisher = compare_sm.load_file('test_mc_placement_jobs', ROOT / 'scripts/build/export-placement-inputs.py')
    live = publisher.live_configs()
    configs = [f'examples/configs/{stem}-{size}.config' for size in ('min', 'max')]
    assert set(configs) <= set(live)
    retired = {entry['config'] for entry in json.loads((ROOT / 'benchmarks/current-matrix.json').read_text())['retired']}
    assert not retired.intersection(configs)
    monkeypatch.setattr(publisher, 'live_configs', lambda: configs)
    jobs = {name: (exporter, extra) for name, exporter, extra in publisher.export_jobs()}
    exporter, extra = jobs[package]
    assert exporter == 'package_exl3_aot.py'
    assert extra[extra.index('--bits') + 1] == ('4,6' if stem.startswith('step5') else '4,5')
    assert extra[extra.index('--role') + 1] == 'coordinator'


def test_native_placement_jobs_follow_fp8_recipe_not_exl3_policy(monkeypatch):
    publisher = compare_sm.load_file('test_native_capacity_recipe', ROOT / 'scripts/build/export-placement-inputs.py')
    capacities = publisher.fp8_capacities()
    assert 1 <= len(capacities.split(',')) <= 8
    assert capacities != compare_sm.EXL3_CAPACITIES
    exl3_before = {name: extra[extra.index('--capacities') + 1]
                   for name, _, extra in publisher.export_jobs() if name.startswith('exl3/')}
    changed = '1,16,80,4096'
    monkeypatch.setattr(publisher, 'fp8_capacities', lambda root: changed)
    jobs = publisher.export_jobs()
    native = [extra for name, _, extra in jobs if name.startswith(('fp8/', 'bf16/'))]
    assert native
    for extra in native:
        geometry = extra[extra.index('--geometry') + 1]
        expected = compare_sm.LING33_FP8_CAPACITIES if geometry in ('ling33', 'ling33_post10') else changed
        assert extra[extra.index('--capacities') + 1] == expected
    assert {name: extra[extra.index('--capacities') + 1]
            for name, _, extra in jobs if name.startswith('exl3/')} == exl3_before


@pytest.mark.parametrize('recipe', [
    '',
    'set(CUTEAFD_FP8_MOE_CAPACITIES "1,16")\n' * 2,
    'set(CUTEAFD_FP8_MOE_CAPACITIES "1,2,3,4,5,6,7,8,9")',
    'set(CUTEAFD_FP8_MOE_CAPACITIES "0,16")',
    'set(CUTEAFD_FP8_MOE_CAPACITIES "16,1")',
    'set(CUTEAFD_FP8_MOE_CAPACITIES "1,1")',
    'set(CUTEAFD_FP8_MOE_CAPACITIES "1,2147483648")',
])
def test_native_placement_rejects_invalid_capacity_recipe(tmp_path, recipe):
    publisher = compare_sm.load_file('test_invalid_capacity_recipe', ROOT / 'scripts/build/export-placement-inputs.py')
    path = tmp_path / publisher.FP8_CAPACITY_RECIPE
    path.parent.mkdir(parents=True)
    path.write_text(recipe)
    with pytest.raises(ValueError):
        publisher.fp8_capacities(tmp_path)
    path.write_text('set(CUTEAFD_FP8_MOE_CAPACITIES "1,16,80,128,256,1024,4096") # native recipe\n')
    assert publisher.fp8_capacities(tmp_path) == '1,16,80,128,256,1024,4096'


def test_placement_fingerprint_tiers_compiled_vs_selection(tmp_path, monkeypatch):
    """#2835 (wip_aot_scopes.py) and #2880 (example configs) change only the selection tier;
    an exporter or capacity recipe changes the compiled tier."""
    publisher = compare_sm.load_file('test_live_placement_hashes', ROOT / 'scripts/build/export-placement-inputs.py')
    sources = {'schema': 1, 'compiled': {'all': ['python/tools/aot/export.py', 'native/cmake/shared/fp8_moe.cmake'],
                                         'v4': ['python/tools/aot/export.py']},
               'selection': {'all': {'files': ['scripts/lib/wip_aot_scopes.py',
                                               'rust/crates/cuteafd-loader/src/serving_capacity/spark_memory.json'],
                                     'live_configs': True}, 'v4': {'files': [], 'live_configs': False}}}
    for relative in ('python/tools/aot/export.py', 'native/cmake/shared/fp8_moe.cmake', 'scripts/lib/wip_aot_scopes.py',
                     'rust/crates/cuteafd-loader/src/serving_capacity/spark_memory.json', 'scripts/build/placement-jobs.json',
                     'examples/configs/live.config', 'examples/configs/retired.config'):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('original')
    (tmp_path / 'scripts/build/placement-sources.json').write_text(json.dumps(sources))
    matrix = tmp_path / 'benchmarks/current-matrix.json'
    matrix.parent.mkdir()
    retired = [{'config': 'examples/configs/retired.config'}]
    matrix.write_text(json.dumps({'retired': retired, 'cells': [{'report': 'old'}]}))
    before = {kind: publisher.source_hashes(kind, tmp_path) for kind in ('all', 'v4')}
    assert 'examples/configs/retired.config' not in before['all']['selection_sources_sha256']

    def tiers(kind='all'):
        after = publisher.source_hashes(kind, tmp_path)
        return tuple(after[tier] != before[kind][tier] for tier in ('engine_sources_sha256', 'selection_sources_sha256'))

    for relative, expected in (('python/tools/aot/export.py', (True, False)),
                               ('native/cmake/shared/fp8_moe.cmake', (True, False)),
                               ('scripts/build/placement-jobs.json', (True, False)),
                               ('scripts/lib/wip_aot_scopes.py', (False, True)),
                               ('examples/configs/live.config', (False, True)),
                               ('rust/crates/cuteafd-loader/src/serving_capacity/spark_memory.json', (False, True)),
                               ('examples/configs/retired.config', (False, False))):
        (tmp_path / relative).write_text('changed')
        assert tiers() == expected, relative
        assert tiers('v4') == ((True, False) if relative in ('python/tools/aot/export.py',
                                                              'scripts/build/placement-jobs.json') else (False, False))
        (tmp_path / relative).write_text('original')
    matrix.write_text(json.dumps({'retired': retired, 'cells': [{'report': 'new'}]}))
    assert tiers() == (False, False)
    matrix.write_text(json.dumps({'retired': [], 'cells': []}))
    assert publisher.source_hashes('all', tmp_path)['selection_sources_sha256']['installed_live_configs'] != \
        before['all']['selection_sources_sha256']['installed_live_configs']


def test_placement_selection_ignores_card_publication_but_tracks_retirement(tmp_path):
    publisher = compare_sm.load_file('test_live_placement_selection', ROOT / 'scripts/build/export-placement-inputs.py')
    (tmp_path / 'examples/configs').mkdir(parents=True)
    (tmp_path / 'benchmarks').mkdir()
    (tmp_path / 'examples/configs/live.config').write_text('MODEL_ID=test/live\nMODEL_REVISION=pinned\n')
    matrix = tmp_path / 'benchmarks/current-matrix.json'
    matrix.write_text(json.dumps({'retired': [], 'cells': [{'report': 'old'}]}))
    before = publisher.live_configs(tmp_path)
    matrix.write_text(json.dumps({'retired': [], 'cells': [{'report': 'new', 'status': 'current'}]}))
    assert publisher.live_configs(tmp_path) == before
    matrix.write_text(json.dumps({'retired': [{'config': 'examples/configs/live.config'}], 'cells': []}))
    assert publisher.live_configs(tmp_path) == []


def test_placement_publication_requires_staging_and_never_promotes(tmp_path, monkeypatch):
    publisher = compare_sm.load_file('test_placement_no_promotion', ROOT / 'scripts/build/export-placement-inputs.py')
    assert not hasattr(publisher, 'rsync_publication')  # land-pr copies and promotes, after the merge
    monkeypatch.setattr(publisher.sys, 'argv', ['export-placement-inputs.py', '--output', str(tmp_path / 'p')])
    with pytest.raises(SystemExit) as refused:
        publisher.main()
    assert refused.value.code == 2


def test_inkling2_groups_select_its_attention_programs_and_coordinator_mxfp8_package():
    jobs = {name: (script, args) for name, script, args in compare_sm.jobs("all")}
    assert jobs["inkling2-dense-trellis"] == ("export_b12x_dsv4_aot.py", [
        "--geometry", "dense_trellis_k6", "--dense-trellis-families", "inkling2"])
    assert jobs["inkling2-attention"] == ("export_b12x_dsv4_aot.py", [
        "--geometry", "inkling2", "--decode-rows", "64", "--prefill-rows", "4096"])
    for geometry in ("inkling2_mxfp8", "inkling2_nvfp4"):
        assert jobs[f"routed-{geometry}"] == ("package_fp8_moe_aot.py", [
            "--geometry", geometry, "--capacities", compare_sm.FP8_MOE_CAPACITIES, "--layouts", "tp1,tp2"])
    # No Spark-role MXFP8 package is registered until the engine's MXFP8 expert format lands.
    assert not any(name.startswith("routed-inkling2") and "spark" in name for name in jobs)


def test_minimax_native_divisor_export_groups_include_rtx_tp2_and_bf16_sparks():
    groups = {name: args for name, _, args in compare_sm.jobs("all")}
    for name in ("routed-minimax_nvfp4a4", "routed-minimax_nvfp4a4-tp2",
                 "routed-minimax_nvfp4a4-spark-bf16"):
        assert groups[name][groups[name].index("--geometry") + 1] == "minimax_nvfp4a4"
    assert "routed-minimax_nvfp4a4-spark-wire" not in groups


def test_native_fp8_prefill_stems_are_additive_and_exclude_decode_and_heads():
    exporter = compare_sm.load_file("test_native_prefill_exporter", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    expected_shapes = {
        "glm": {(16384,2048),(8192,2048),(6144,16384),(6144,8192)},
        "kimik3": {(18432,1536),(9216,1536),(7168,12288),(7168,6144)},
        "step5": {(4096,12288),(4096,6144)},
        "muse": {(8192,8192),(4096,8192),(1024,8192),(512,8192),(8192,4096)},
    }
    assert exporter.native_attention_prefill_shapes() == expected_shapes
    entries = exporter.native_attention_prefill_programs()
    expected = {f"n{n}_k{k}_m4096_a8" + ("_f32" if (n,k) in exporter.native_attention_f32_shapes() else "")
                for n,k in set().union(*expected_shapes.values())}
    assert len(entries) == len(expected) and {entry[0] for entry in entries} == expected
    assert not expected & {entry[0] for entry in exporter.native_attention_programs()}
    assert all(entry[2] == {"max_rows":4096} for entry in entries)
    jobs = {job[0]:job[1:] for job in compare_sm.jobs("all")}
    assert jobs["native-attention-prefill-fp8"] == ("export_b12x_dsv4_aot.py",
        ["--geometry","native_attention","--only",",".join(entry[0] for entry in entries)])


def test_native_fp8_auto_preference_uses_capability_shape_and_output_only():
    exporter = compare_sm.load_file("test_native_prefill_preference", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    for n,k in set().union(*exporter.native_attention_prefill_shapes().values()):
        output = "f32" if (n,k) in exporter.native_attention_f32_shapes() else "bf16"
        expected = {"12.0":True,"12.1":(n,k,output)!=(512,8192,"bf16")}
        assert exporter.native_attention_prefill_preference(n,k,output)==expected
        other = "bf16" if output=="f32" else "f32"
        assert exporter.native_attention_prefill_preference(n,k,other)=={"12.0":False,"12.1":False}
    assert exporter.native_attention_prefill_preference(128,128,"bf16")=={"12.0":False,"12.1":False}


def test_v4_placement_inputs_export_native_expert_segments():
    """A V4 case manifest must carry the segment programs Spark worlds charge."""
    jobs = compare_sm.v4_export_jobs()
    contexts = [job for job in jobs if job[0] != "exl3"]
    assert [job[0] for job in contexts] == ["131072", "1048576"]
    for _, exporter, args in contexts:
        assert exporter == "export_b12x_dsv4_aot.py"
        geometry = args[args.index("--geometry") + 1].split(",")
        assert {"flash", "pro", "flash2", "pro2", "native_experts"} <= set(geometry)
        families = args[args.index("--native-expert-families") + 1].split(",")
        assert families == ["dsv4f", "dsv4p"]
    exl3 = [job for job in jobs if job[0] == "exl3"]
    assert len(exl3) == 1 and exl3[0][1] == "package_exl3_aot.py"


def _recorded_exl3(monkeypatch, package, extra, output, compute):
    """`(target below output, construction)` of every export the placement worker runs for `extra`."""
    recorded = []
    monkeypatch.setitem(sys.modules, "package_exl3_aot", package)
    export, export_slots = lambda *args, **kwargs: None, lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "export_b12x_exl3_aot", SimpleNamespace(export=export, export_slots=export_slots))

    def record(fn, target, width, experts, rows, *form, **options):
        if fn is export_slots:  # a FITQ 2.0 or native slot package: its class stands for the codes
            assert not form
            topk, dtype, routing = options.pop("topk"), options.pop("output_dtype"), "auto"
            slot_class = options["slot_class"]
            bits = (package.EXL3_SLOT_MENUS[slot_class]
                    if hasattr(package, "EXL3_SLOT_MENUS") and slot_class in package.EXL3_SLOT_MENUS
                    else package.FITQ_SLOT_CLASSES[slot_class])  # as `export_slots`
        else:
            bits, routing, topk, dtype = form
        recorded.append((str(target.relative_to(output)), json.dumps(
            [width, experts, rows, topk, dtype, list(bits), {k: v for k, v in options.items() if k != "compile_only"}
             | ({"routing": routing} if routing != "auto" else {})], sort_keys=True)))

    monkeypatch.setattr(compare_sm, "recorded_construction", record)
    compare_sm._export_exl3(extra, output, compute)
    return recorded


@pytest.mark.parametrize("compute,codebook", [((12, 0), "mcg"), ((12, 1), "mul1"), ((12, 1), "mcg")])
def test_ml4_compact_schedule_uses_comparison_target(monkeypatch, tmp_path, compute, codebook):
    package = compare_sm.load_file("test_ml4_package", ROOT / "python/tools/aot/package_exl3_aot.py")
    monkeypatch.setattr(package, "_sparkinfer_capabilities_module",
                        lambda: SimpleNamespace(supports_ml4_compact_sm121=lambda: True))
    extra = ["--geometry", "ml4", "--capacities", "1,80", "--bits", "4,5",
             "--compact-companions", "--codebook", codebook]
    exports = _recorded_exl3(monkeypatch, package, extra, tmp_path, compute)
    tp5 = [json.loads(record)[-1] for name, record in exports if name.startswith("tp5-compact-width1280/m")]
    assert len(tp5) == 2
    expected = package.PURE_EVICT_FIRST if compute == (12, 1) and codebook == "mcg" else None
    assert all(options.get("decode_schedule") == expected for options in tp5)


def _shipped_exl3(monkeypatch, package, extra, output):
    """The construction of every variant package_exl3_aot.py compiles for `extra`."""
    class Captured(Exception):
        pass

    shipped = []

    def capture(payloads, jobs):
        shipped.extend(payloads)
        raise Captured

    monkeypatch.setattr(package, "compile_variants", capture)
    value = lambda flag: extra[extra.index(flag) + 1]
    bits = [int(bit) for bit in value("--bits").split(",")]
    with pytest.raises(Captured):
        package.build(SimpleNamespace(
            geometry=value("--geometry"), role=value("--role"), codebook=value("--codebook"), bits=bits,
            capacities=value("--capacities"),
            fitq_a8_decode="--fitq-a8-decode" in extra,
            qualify_mul1_a8="--qualify-mul1-a8" in extra,
            output=output / "package", build_dir=output / "build"))
    return [json.dumps([width, experts, rows, topk, dtype, bits, options], sort_keys=True)
            for _, _, _, width, experts, rows, topk, dtype, options in shipped]


def _fitq_package():
    return compare_sm.load_file("test_fitq_q_package", ROOT / "python/tools/aot/package_exl3_aot.py")


def _placement_extra(job):
    extra, = [extra for name, _, extra in json.loads(
        (ROOT / "scripts/build/placement-jobs.json").read_text())["all"] if name == job]
    return extra


@pytest.mark.parametrize("geometry, slot_class", [("qwen4moe", "M"), ("qwen4moe", "X"), ("glmf", "X")])
def test_fitq_slot_placement_exports_match_the_package_build(monkeypatch, tmp_path, geometry, slot_class):
    # The placement worker compiles what package_exl3_aot.py ships, each program once and at its own
    # target, on 1 and 2 RTX (#830, #875).
    package = _fitq_package()
    tag = package.FITQ_SLOT_TAGS[package.FITQ_SLOT_CLASSES[slot_class]]
    extra = _placement_extra(f"exl3/exl3-{geometry}-k{tag}-fitq")
    recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 0))
    capacities = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)
    programs = {f"m{rows}{suffix}" for rows in capacities for suffix in ("", "-a8") if not suffix or rows > 128}
    programs |= {f"m{rows}-a8-decode" for rows in package.FITQ_A8_DECODE_CAPACITIES}
    programs |= {f"m{rows}-c6" for rows in (1, 16, 80) if slot_class == "M"}
    assert sorted(target for target, _ in recorded) == sorted(
        f"{profile}/{name}" for profile in ("rtx-tp1", "rtx-tp2") for name in programs)
    full = package.GEOMETRIES[geometry][1]
    for target, construction in recorded:
        width, *_, options = json.loads(construction)
        assert width == {"rtx-tp1": full, "rtx-tp2": full // 2}[target.split("/")[0]]
        assert options["slot_class"] == slot_class
    shipped = _shipped_exl3(monkeypatch, package, extra, tmp_path)
    assert sorted(construction for _, construction in recorded) == sorted(shipped)


@pytest.mark.parametrize("slot_class", ["M", "X"])
def test_glm54_slot_placement_exports_match_the_package_build(monkeypatch, tmp_path, slot_class):
    """GLM-5.4's 3-bit (class M) and 4-bit (class X) experts: every INT8 program the package ships, and no other."""
    package = _fitq_package()
    tag = package.FITQ_SLOT_TAGS[package.FITQ_SLOT_CLASSES[slot_class]]
    extra = _placement_extra(f"exl3/exl3-glm-k{tag}-fitq")
    recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 0))
    targets = [f"{profile}/{name}" for profile in ("rtx-tp1", "rtx-tp2")
               for name in (*(f"m{rows}-a8" for rows in (256, 1024, 2048, 2752, 4096)),
                            *(f"m{rows}-a8-decode" for rows in package.FITQ_A8_DECODE_CAPACITIES))]
    assert sorted(target for target, _ in recorded) == sorted(targets)
    for target, construction in recorded:
        width, *_, bits, options = json.loads(construction)
        assert width == {"rtx-tp1": 2048, "rtx-tp2": 1024}[target.split("/")[0]]
        assert bits == list(package.FITQ_SLOT_CLASSES[slot_class]) and options["slot_class"] == slot_class
    shipped = _shipped_exl3(monkeypatch, package, extra, tmp_path)
    assert sorted(construction for _, construction in recorded) == sorted(shipped)


HY4F_SLOT_X = "exl3/exl3-hy4f-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq"


@pytest.mark.parametrize("role, arch", [("coordinator", (12, 0)), ("spark", (12, 1))])
def test_hy4_flash_slot_placement_exports_match_the_package_build(monkeypatch, tmp_path, role, arch):
    """#1187, #1193, #1246: 16-bit and INT8 decode, and 16-bit and INT8 prefill, at every rank width, as the package
    of either role ships them."""
    extra, package = list(_placement_extra(HY4F_SLOT_X)), _fitq_package()
    assert "--fitq-a8-decode" in extra
    extra[extra.index("--role") + 1] = role
    recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path, arch)
    programs = {f"m{rows}{suffix}" for rows in (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)
                for suffix in ("", "-a8") if not suffix or rows > 128}
    programs |= {f"m{rows}-a8-decode" for rows in (1, 16, 64)}
    profiles = {}
    for target, construction in recorded:
        width, _, rows, *_, options = json.loads(construction)
        profile, name = target.split("/")
        profiles.setdefault((profile, width), []).append(name)
        assert options["slot_class"] == "X" and options["path"] == (
            "a8_decode" if name.endswith("-a8-decode") else "a16_decode" if rows <= 128 else "a8_prefill" if name.endswith("-a8") else "a16_prefill")
    assert all(len(names) == len(programs) and set(names) == programs for names in profiles.values())
    if role == "coordinator":
        assert set(profiles) == {("rtx-tp1", 1536), ("rtx-tp2", 768)}
    else:
        assert {1536, 768, 384} <= {width for _, width in profiles}
    assert sorted(spec for _, spec in recorded) == sorted(_shipped_exl3(monkeypatch, package, extra, tmp_path))


def test_a_slot_package_without_int8_decode_in_its_role_refuses_the_flag(monkeypatch, tmp_path):
    package = _fitq_package()
    extra = list(_placement_extra(HY4F_SLOT_X))
    extra[extra.index("--role") + 1] = "spark"
    monkeypatch.setattr(package, "FITQ_SLOT_A8_DECODE_GEOMETRIES", {"coordinator": ("hy4f",), "spark": ()})
    with pytest.raises(ValueError, match="--fitq-a8-decode requires .* in the spark role"):
        _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 1))


@pytest.mark.parametrize("source_layouts", [False, True])
def test_fitq_spark_compare_exports_match_profiles_for_role_all_geometries(monkeypatch, tmp_path, source_layouts):
    """#1505: compare-sm-exports must NOT apply even_world to FITQ Spark profiles; every FITQ geometry
    must export the exact 1..=8 EPxTP profile list of package_exl3_aot.profiles_for_role('spark', ..., codebook='fitq')
    and match package_exl3_aot.build() (including glmf tp3/5/6/7 and ling33 tp4 EP2xTP2)."""
    package = _fitq_package()
    bits_csv = ",".join(str(b) for b in package.FITQ_SLOT_CLASSES["X"])
    for geometry in sorted(package.FITQ_GEOMETRIES):
        extra = [
            "--geometry", geometry,
            "--capacities", "1,256",
            "--bits", bits_csv,
            "--codebook", "fitq",
            "--role", "spark",
            "--fitq-a8-decode",
            *(["--source-package-layouts"] if source_layouts else []),
        ]
        out = tmp_path / f"{geometry}-{int(source_layouts)}"
        recorded = _recorded_exl3(monkeypatch, package, extra, out, (12, 1))
        seen_profiles = []
        for target, construction in recorded:
            profile = target.split("/")[0]
            width, experts, _rows, topk, dtype, *_ = json.loads(construction)
            entry = (profile, width, experts, topk, dtype)
            if not seen_profiles or seen_profiles[-1] != entry:
                seen_profiles.append(entry)
        expected = [
            (profile, width, experts, topk, dtype)
            for profile, width, experts, topk, dtype, _ in package.profiles_for_role("spark", geometry, codebook="fitq")
        ]
        assert seen_profiles == expected, (geometry, source_layouts)
        worlds = [int(p.split("-")[0][2:]) for p, *_ in seen_profiles]
        if geometry == "v41":
            assert sorted(set(worlds)) == list(range(1, 9)), geometry
        else:
            assert worlds == list(range(1, 9)), geometry
        by_world = {int(p.split("-")[0][2:]): (w, e) for p, w, e, _, _ in seen_profiles}
        if geometry == "glmf":
            # Uneven EP worlds (tp3/5/6/7) with ceil(288/ep) compiled experts must be exported.
            assert by_world[3] == (2048, 96)
            assert by_world[5] == (2048, 58)
            assert by_world[6] == (1024, 96)
            assert by_world[7] == (2048, 42)
        elif geometry in package.LING33_EXPERTS:
            # Ling-3.3 tp4 (EP2xTP2) and all other uneven EP worlds must be exported.
            assert by_world[4] == (640, 256)
            assert by_world[3] == (1280, 171)
            assert by_world[6] == (640, 171)
            assert by_world[7] == (1280, 74)
            assert by_world[8] == (640, 128)
        shipped = _shipped_exl3(monkeypatch, package, extra, out)
        if geometry == "v41":
            # V4.1 contiguous uneven TP shares rank widths (512/384/256) across worlds;
            # package.build deduplicates identical compile payloads while compare-sm-exports
            # records per-profile targets.
            assert sorted({spec for _, spec in recorded}) == sorted(shipped), (geometry, source_layouts)
        else:
            assert sorted(spec for _, spec in recorded) == sorted(shipped), (geometry, source_layouts)


@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
def test_native_slot_spark_compare_exports_keep_even_world_filter(monkeypatch, tmp_path, codebook):
    """Native standalone slot codebooks (MCG/MUL1) keep the even_world Spark filter (matching package_exl3_aot.py:2257),
    and legacy baselines without codebook-aware profiles_for_role keep their historical even_world filter for FITQ."""
    package = _fitq_package()
    bits_csv = ",".join(str(b) for b in package.EXL3_SLOT_MENUS[codebook])
    extra = [
        "--geometry", "glmf",
        "--capacities", "1,256",
        "--bits", bits_csv,
        "--codebook", codebook,
        "--role", "spark",
    ]
    recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path / codebook, (12, 1))
    profiles = sorted({target.split("/")[0] for target, _ in recorded})
    assert profiles == ["tp1-width2048", "tp2-width1024", "tp4-width512", "tp8-width256"]

    # With --source-package-layouts, matches package.build() exactly.
    extra_src = [*extra, "--source-package-layouts"]
    recorded_src = _recorded_exl3(monkeypatch, package, extra_src, tmp_path / f"{codebook}-src", (12, 1))
    shipped_src = _shipped_exl3(monkeypatch, package, extra_src, tmp_path / f"{codebook}-src")
    assert sorted(spec for _, spec in recorded_src) == sorted(shipped_src)

    # Legacy pre-#1505 baseline (profiles_for_role has no codebook parameter) retains even_world for FITQ.
    legacy = SimpleNamespace(
        **{name: getattr(package, name) for name in dir(package) if not name.startswith("__")},
    )
    legacy.profiles_for_role = lambda role, geometry: package.shard_profiles(geometry, role)
    fitq_bits = ",".join(str(b) for b in package.FITQ_SLOT_CLASSES["X"])
    legacy_recorded = _recorded_exl3(
        monkeypatch, legacy,
        ["--geometry", "glmf", "--capacities", "1", "--bits", fitq_bits, "--codebook", "fitq", "--role", "spark"],
        tmp_path / f"legacy-{codebook}", (12, 1),
    )
    assert sorted({target.split("/")[0] for target, _ in legacy_recorded}) == [
        "tp1-width2048", "tp2-width1024", "tp4-width512", "tp8-width256",
    ]


def test_export_exl3_requires_the_fitq_pin_and_a_known_codebook(tmp_path):
    supported, _ = compare_sm.sparkinfer_supports_routed_fitq(ROOT)
    assert supported is True
    compare_sm.require_routed_fitq_pin(ROOT)
    with pytest.raises(ValueError, match="unsupported EXL3 codebook"):
        compare_sm._export_exl3(
            ["--geometry", "glmf", "--bits", "4,6", "--capacities", "16", "--codebook", "bogus"],
            tmp_path,
            (12, 0),
        )


@pytest.mark.parametrize("profile", ["glmf-k34", "qwen4moe-k45"])
def test_mul1_placement_exports_match_the_package_build(monkeypatch, tmp_path, profile):
    extra, package = _placement_extra(f"exl3/exl3-{profile}-mul1"), _fitq_package()
    recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 0))
    assert sorted(call for _, call in recorded) == sorted(_shipped_exl3(monkeypatch, package, extra, tmp_path))
    assert {name for name, _ in recorded if name.endswith("-a8")} == {
        f"rtx-tp{tp}/m{rows}-a8" for tp in (1, 2) for rows in (256, 1024, 2048, 2752, 4096)}


def test_private_mul1_a8_exports_match_the_packager(monkeypatch, tmp_path):
    package = _fitq_package()
    for geometry, tier_pairs in package.MUL1_A8_NATIVE_PAIRS.items():
        for low, high in tier_pairs:
            extra = ["--geometry", geometry, "--capacities", "256,2752", "--bits", f"{low},{high}",
                     "--codebook", "mul1", "--role", "coordinator", "--qualify-mul1-a8"]
            with pytest.raises(ValueError, match="SM120"):
                _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 1))
            recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 0))
            assert sorted(call for _, call in recorded) == sorted(_shipped_exl3(monkeypatch, package, extra, tmp_path))
            assert {name for name, _ in recorded} == {
                f"rtx-tp{tp}/m{rows}{suffix}" for tp in (1, 2) for rows in (256, 2752)
                for suffix in ("", "-qualify-int8")}


@pytest.mark.parametrize("family, experts", [("glm54", {"glm54": "glm"}),
                                             ("ling33", {name: name for name in ("ling33_unclamped", "ling33_clamp10")})])
def test_slot_family_jobs_are_opt_in_and_name_the_programs_its_placement_exports(family, experts):
    opt_in = {name: args for name, _, args in compare_sm.opt_in_jobs("all")}
    jobs = json.loads((ROOT / "scripts/build/placement-jobs.json").read_text())["all"]
    value = lambda args, flag: args[args.index(flag) + 1]
    for label, geometry in experts.items():
        placed = [args for name, _, args in jobs if name.startswith(f"exl3/exl3-{geometry}-kfq")]
        # The placement worker takes the role in the arguments, the comparison appends the global one.
        ordered = lambda args: sorted(" ".join(args).split(" --"))
        named = [compare_sm.comparison_job_args("package_exl3_aot.py", opt_in[f"exl3-{label}-{name}"], "coordinator")
                 for name in ("M", "X")]
        assert sorted(map(ordered, named)) == sorted(map(ordered, placed)) and len(placed) == 2
        assert opt_in[f"exl3-{label}-M"] != opt_in[f"exl3-{label}-X"]
        for name in ("M", "X"):
            spark = opt_in[f"exl3-{label}-{name}-spark"]
            assert value(spark, "--role") == "spark" and value(spark, "--bits") == value(opt_in[f"exl3-{label}-{name}"], "--bits")
    programs = next(args for name, _, args in jobs if name == "programs")
    assert set(value(opt_in[family], "--geometry").split(",")) <= set(value(programs, "--geometry").split(","))
    assert value(opt_in[family], "--live-rows") == family
    dense = opt_in[f"{family}-dense-trellis"]
    assert value(dense, "--dense-trellis-families") == value(dense, "--fitq-a8-decode-families") == family
    assert family in value(programs, "--dense-trellis-families").split(",")
    assert family in value(programs, "--fitq-a8-decode-families").split(",")
    default = {name for name, _, _ in compare_sm.jobs("all")}
    assert not default & {family, f"{family}-dense-trellis", *(f"exl3-{label}-{name}" for label in experts for name in ("M", "X"))}


@pytest.mark.parametrize("role, arch", [("coordinator", (12, 0)), ("spark", (12, 1))])
@pytest.mark.parametrize("slot_class", ["M", "X"])
@pytest.mark.parametrize("label", ["glm54", "ling33_unclamped", "ling33_clamp10"])
def test_slot_family_expert_jobs_match_the_package_build(monkeypatch, tmp_path, label, slot_class, role, arch):
    opt_in = {name: args for name, _, args in compare_sm.opt_in_jobs("all")}
    extra = compare_sm.comparison_job_args(
        "package_exl3_aot.py", opt_in[f"exl3-{label}-{slot_class}" + ("-spark" if role == "spark" else "")], "coordinator")
    package = _fitq_package()
    recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path, arch)
    paths = {json.loads(construction)[-1]["path"] for _, construction in recorded}
    # GLM-5.4 runs in INT8 only. Ling-3.3 also has 16-bit programs.
    assert paths == {"a8_decode", "a8_prefill"} | (set() if label == "glm54" else {"a16_decode", "a16_prefill"})
    if role == "coordinator":
        assert sorted(spec for _, spec in recorded) == sorted(_shipped_exl3(monkeypatch, package, extra, tmp_path))


@pytest.mark.parametrize("flags, unsuffixed", [([], "coordinator"), (["--role", "coordinator"], "coordinator"), (["--role", "spark"], "spark")])
def test_the_global_role_decides_the_slot_family_jobs_that_name_none(tmp_path, monkeypatch, flags, unsuffixed):
    """Through the command line, down to the target the worker compiles for and the ranks it exports."""
    labels = ("glm54", "ling33_unclamped", "ling33_clamp10")
    experts = [f"exl3-{label}-{name}{suffix}" for label in labels for name in ("M", "X") for suffix in ("", "-spark")]
    others = ["glm54", "glm54-dense-trellis", "vision-tower-glm54", "ling33", "ling33-dense-trellis"]
    payloads = {}

    def capture(argv, **_):
        payload = json.loads(argv[-1])
        payloads.setdefault(Path(payload["output"]).parent.name, []).append(payload)

    real_load = compare_sm.load_file
    monkeypatch.setattr(compare_sm, "load_file", lambda name, path:
        SimpleNamespace(check_path=lambda _: None) if name == "cuteafd_build_filesystem" else real_load(name, path))
    monkeypatch.setattr(compare_sm, "require_routed_fitq_pin", lambda _: None)
    monkeypatch.setattr(compare_sm, "compare", lambda *_, **__: dict(programs=[], added_programs=[], removed_programs=[]))
    with monkeypatch.context() as patch:
        patch.setattr(compare_sm.subprocess, "run", capture)
        patch.setattr(sys, "argv", ["compare-sm-exports.py", "--groups", ",".join(experts + others),
                                    "--output-dir", str(tmp_path / "out"), *flags])
        assert compare_sm.main() == 0
    assert set(payloads) == {*experts, *others} and all(len(both) == 2 for both in payloads.values())
    package = _fitq_package()
    for name, both in payloads.items():
        role = "coordinator" if name in others else "spark" if name.endswith("-spark") else unsuffixed
        arch = (12, 1) if role == "spark" else (12, 0)
        assert [compare_sm.worker_capability(payload) for payload in both] == [arch] * 2, name
        if name in experts:
            targets = [target for target, _ in _recorded_exl3(monkeypatch, package, both[0]["args"], tmp_path, arch)]
            assert targets and all(target.startswith("rtx-") == (role == "coordinator") for target in targets), name


# The exporter's own work list, on a machine without torch: the kernels are stand-ins, what the pinned tree offers is not.
DENSE_WORK_LIST = """
import importlib.machinery, importlib.util, json, pathlib, sys, types, unittest.mock

root = pathlib.Path(sys.argv[1])


class Kernels:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "cutlass", "b12x"):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        module = unittest.mock.MagicMock(name=spec.name)
        module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
        return module

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, Kernels())
sys.modules["_pinned_sparkinfer"] = unittest.mock.MagicMock(SOURCE=root / "third_party/sparkinfer", REVISION="test")
sys.path[:0] = [str(root / "python/tools/lib"), str(root / "python/tools/aot")]
import export_b12x_dsv4_aot as exporter
result = []
for args in json.loads(sys.argv[2]):
    manifest, work = exporter.build_worklist(exporter.parse_args(["--output-dir", "unused", *args]), types.SimpleNamespace(major=12, minor=0))
    result.append([manifest["families"]["dense_trellis_k6"], [
        [name, operation, json.loads(json.dumps(params, default=str))]
        for family, name, operation, params, _ in work if family == "dense_trellis_k6"]])
print(json.dumps(result))
"""


@pytest.mark.parametrize("family", ["glm54", "ling33"])
def test_slot_family_dense_jobs_export_every_dense_program_of_a_package_build(family):
    if not (ROOT / "third_party/sparkinfer/b12x").is_dir():
        pytest.skip("the SparkInfer submodule is not checked out")
    release = compare_sm.load_file("test_dense_release_scope", ROOT / "scripts/build/release-scope.py")
    job = next(args for name, _, args in compare_sm.opt_in_jobs("all") if name == f"{family}-dense-trellis")
    # The placement's job, for this family's dense programs alone, with the live rows that a build has besides.
    build = list(next(args for name, _, args in json.loads(
        (ROOT / "scripts/build/placement-jobs.json").read_text())["all"] if name == "programs"))
    for flag, value in (("--geometry", "dense_trellis_k6"), ("--dense-trellis-families", family),
                        ("--fitq-a8-decode-families", family)):
        assert value in build[build.index(flag) + 1].split(",")
        build[build.index(flag) + 1] = value
    build.remove("--p3c-k3-kv")
    assert family in (ROOT / "native/CMakeLists.txt").read_text().split('set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1].split('"', 1)[0].split(";")
    build += ["--live-rows", family]
    dropped = [[arg for i, arg in enumerate(job) if flag not in (arg, job[i - 1])] for flag in ("--live-rows", "--fitq-dense-codes")]
    run = subprocess.run([sys.executable, "-c", DENSE_WORK_LIST, str(ROOT), json.dumps([job, build, *dropped])],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    (dense, programs), (built, shipped), *short = json.loads(run.stdout)
    assert dense == built and sorted(programs, key=str) == sorted(shipped, key=str)
    names = [name for name, *_ in programs]
    assert len(set(names)) == len(names) and any(name.endswith("_a8_decode_live") for name in names)
    # What an image check asks of the family; it notices each of the two options that this job once lacked.
    needs = {family: release.fitq_dense_int8_decode(ROOT)[family]}
    listed = lambda work: [{"family": "dense_trellis_k6", "name": f"dense_trellis_k6_{name}"} for name, *_ in work]
    release.check_fitq_dense_int8_decode(needs, dense, listed(programs))
    for (header, work), message in zip(short, (r"live twin of", r"has no core program in"), strict=True):
        with pytest.raises(ValueError, match=rf"{family}.*{message}"):
            release.check_fitq_dense_int8_decode(needs, header, listed(work))


def test_v41_mul1_k2p53_and_dspark_exports_match_package_build(monkeypatch, tmp_path):
    """#887 Mia DS4.1 opt-in compare jobs match package_exl3_aot.build() on RTX and Sparks, warp-specialized and
    int8 prefill (#898) included."""
    opt_in = {name: (exporter, args) for name, exporter, args in compare_sm.opt_in_jobs("all")}
    expected_opt_in = {
        "v41-dense-trellis",
        "exl3-v41-k2p53-mul1",
        "exl3-v41-k2p53-spark-mul1",
        "exl3-compact-v41-k2p53-mul1",
        "exl3-v41_dspark-k34-mul1",
    }
    assert expected_opt_in <= set(opt_in)
    assert opt_in["v41-dense-trellis"] == (
        "export_b12x_dsv4_aot.py",
        ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "v41"],
    )
    assert opt_in["nemochonk-dense-trellis"] == (
        "export_b12x_dsv4_aot.py",
        ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "nemochonk"],
    )
    default_names = {name for name, _, _ in compare_sm.jobs("all")}
    assert not ((expected_opt_in | {"nemochonk-dense-trellis"}) & default_names)

    package = _fitq_package()
    fake_caps = SimpleNamespace(
        require_routed_mul1=lambda: None,
        require_routed_mul1_k2p5=lambda: None,
        supports_routed_mul1_sm120_decode=lambda: True,
    )
    monkeypatch.setattr(package, "_sparkinfer_capabilities_module", lambda: fake_caps)

    for job_name, compute in (
        ("exl3-v41-k2p53-mul1", (12, 0)),
        ("exl3-v41-k2p53-spark-mul1", (12, 1)),
        ("exl3-compact-v41-k2p53-mul1", (12, 1)),
        ("exl3-v41_dspark-k34-mul1", (12, 0)),
    ):
        _, extra = opt_in[job_name]
        recorded = _recorded_exl3(monkeypatch, package, extra, tmp_path / job_name, compute)
        assert recorded, job_name
        # Build package.build() equivalent for parity.
        compact = "--compact-companions" in extra
        role = "spark" if compact else (extra[extra.index("--role") + 1] if "--role" in extra else "coordinator")
        build_extra = [*extra, *([] if "--role" in extra else ["--role", role])]
        if compact:
            class Captured(Exception):
                pass
            shipped_payloads = []
            monkeypatch.setattr(package, "compile_variants", lambda p, j: (shipped_payloads.extend(p), (_ for _ in ()).throw(Captured()))[1])
            bits = [int(b) for b in extra[extra.index("--bits") + 1].split(",")]
            with pytest.raises(Captured):
                package.build(SimpleNamespace(
                    geometry="v41", role="spark", codebook="mul1", bits=bits,
                    capacities=extra[extra.index("--capacities") + 1], compact_companions=True,
                    output=tmp_path / job_name / "pkg", build_dir=tmp_path / job_name / "bld"))
            shipped = [json.dumps([w, e, r, tk, dt, bits, opts], sort_keys=True)
                       for _, _, _, w, e, r, tk, dt, opts in shipped_payloads if opts.get("compact_weights")]
        else:
            shipped = _shipped_exl3(monkeypatch, package, build_extra, tmp_path / job_name)
        assert sorted(set(c for _, c in recorded)) == sorted(set(shipped)), job_name
        if "k2p53" in job_name:
            for _, construction in recorded:
                width, _, rows, *_, opts = json.loads(construction)
                int8 = opts.get("activations") == "a8"
                able = width in (384, 768, 1152, 2304) and not opts.get("compact_weights")
                assert bool(opts.get("warp_specialized")) == (int8 or (able and rows >= 1024)) and (able or not int8)
                assert not opts.get("wire_input")
                assert not opts.get("row_addresses")
                assert opts.get("route_block", 8) == (64 if int8 or rows >= 1024 else 8)
                assert not opts.get("mul1_routed_decode")
        elif job_name == "exl3-v41_dspark-k34-mul1":
            for _, construction in recorded:
                _, _, rows, *_, opts = json.loads(construction)
                assert bool(opts.get("mul1_routed_decode")) == (rows <= 128)



