"""CPU-only EXLR8 ABI/export registration checks, without importing CUDA."""
import ast
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "third_party/sparkinfer"


def contract():
    # The geometry helpers deliberately have no torch/CUDA dependence.
    tree = ast.parse((FORK / "b12x/integration/cuteafd/exlr8.py").read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("geometry", "scratch_bytes")]
    namespace = {"ABI_VERSION": 3, "CTAS_PER_SM": 4}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "exlr8_contract", "exec"), namespace)
    return namespace


def test_capacity_scratch_matches_native_v3():
    api = contract()
    g = api["geometry"]()
    assert g == dict(abi_version=3, hidden=6144, units=16, top_k=8, max_groups=512,
                     max_rows=64, split_k_blocks=8, fc1_splits=6, ctas_per_sm=4)
    assert api["scratch_bytes"](g) == dict(fc1=805306368, intermediate=33554432, fc2=201326592)


@pytest.mark.parametrize("kwargs", [dict(hidden=127), dict(units=0), dict(top_k=-1),
    dict(max_groups=2**31), dict(hidden=True), dict(units=2**31-1,max_groups=2**31-1),
    dict(top_k=2**26), dict(max_groups=2**27), dict(units=2**24), dict(hidden=2**30)])
def test_invalid_geometry_rejected(kwargs):
    with pytest.raises(ValueError):
        contract()["geometry"](**kwargs)


def test_exlr8_has_separate_comparison_group():
    spec = importlib.util.spec_from_file_location("sm_exports", ROOT / "scripts/build/compare-sm-exports.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jobs = [j for j in module.jobs("all") if j[0] == "exlr8"]
    assert jobs == [("exlr8", "export_b12x_dsv4_aot.py", ["--geometry", "exlr8", "--exlr8-family", "glm"])]
    assert ("exlr8-glmf", "export_b12x_dsv4_aot.py",
            ["--geometry", "exlr8", "--exlr8-family", "glmf"]) in module.jobs("all")


def serving_default():
    """The fork's routed serving default, read without importing CUDA."""
    tree = ast.parse((FORK / "b12x/integration/cuteafd/exlr8.py").read_text())
    return next(node.value.value for node in tree.body
                if isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None) == "DEFAULT_SERVING_VARIANT")


def test_serving_and_glue_export_inventory():
    tree = ast.parse((FORK / "b12x/integration/cuteafd/exlr8_glue.py").read_text())
    builder = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "exlr8_export_programs")
    result = next(n.value for n in builder.body if isinstance(n, ast.Assign) and n.targets[0].id == "result")
    assert [item.elts[0].value for item in result.elts] == [
        "a16_decode", "a16_serving", "group", "shared_a16_serving", "shared_group"]
    for index in (3, 4):
        shared = {k.arg: k.value.value for k in result.elts[index].elts[-1].body.keywords
                  if isinstance(k.value, ast.Constant)}
        assert shared["shared_expert"] is True
        assert shared["top_k"] == 1 and shared["max_groups"] == 4
    assert shared["experts"] == 1
    # The inventory reads the routed default from its function-local import,
    # which the strip below removes; bind the fork's constant instead of
    # hand-copying it, and pin the name the engine's variant contract accepts.
    variant = serving_default()
    assert variant == "k1_k23_coalesced"
    namespace = {"compile_exlr8_group_aot": lambda **kwargs: kwargs, "compile_exlr8_a16_aot": lambda **kwargs: kwargs,
                 "compile_exlr8_reply_aot": lambda **kwargs: kwargs, "DEFAULT_SERVING_VARIANT": variant}
    # Drop the local CUDA-dependent import; constructing the lambdas compiles nothing.
    builder.body = [node for node in builder.body if not isinstance(node, ast.ImportFrom)]
    exec(compile(ast.Module(body=[builder], type_ignores=[]), "exlr8_inventory", "exec"), namespace)
    inventory = namespace["exlr8_export_programs"]
    spark = inventory("spark")
    reply_names = ["a16_serving_core", "reply_1", "reply_2",
                   "a16_grouped_reply1", "a8_grouped_reply1", "a16_grouped64_reply1",
                   "a16_grouped_reply2", "a8_grouped_reply2", "a16_grouped64_reply2"]
    assert [p[0] for p in spark] == [
        "a16_serving", "group", "a16_grouped", "a8_grouped", "grouped_group",
        "a16_grouped64", *reply_names]
    by_name = {p[0]: p for p in spark}
    assert by_name["a16_serving_core"][3]() == {**spark[0][3](), "core_only": True}
    for format in (1, 2):
        epilogue = by_name[f"reply_{format}"][3]()
        assert epilogue["format"] == format and epilogue["variant"] == variant
        for activation in ("a16", "a8"):
            producer = by_name[f"{activation}_grouped_reply{format}"][3]()
            assert producer["grouped"] is True and producer["activations"] == activation
            assert producer["reply_format"] == format
        grouped_reply = by_name[f"a16_grouped64_reply{format}"][3]()
        assert grouped_reply["fc2_partials"] == "f32" and grouped_reply["reply_format"] == format
    a16_grouped = dict(spark[2][2])
    a8_grouped = dict(spark[3][2])
    assert a16_grouped == {"max_rows": 4096} and a8_grouped == {"max_rows": 4096, "activations": "a8"}
    assert spark[2][3]()["grouped"] is True and "activations" not in spark[2][3]()
    assert spark[3][3]() == {**spark[2][3](), "activations": "a8"}
    # The 64-row grouped instance is the only export that must match K1's
    # F32 FC2 partial precision, and it pairs with the existing 64-row glue.
    assert dict(spark[5][2]) == {"max_rows": 64, "fc2_partials": "f32"}
    grouped64 = spark[5][3]()
    assert grouped64["grouped"] is True and grouped64["group_rows"] == 16
    assert grouped64["grouped_rows"] == 64 and grouped64["fc2_partials"] == "f32"
    assert grouped64["max_groups"] == 512
    # Routed decode is the compact-unit routed serving core, declared by
    # variant, so a stale export cannot pass for it.
    assert dict(spark[0][2]) == {"max_rows": 64, "serving_variant": "k1_k23_coalesced"}
    routed = spark[0][3]()
    assert routed["device_count"] is True
    assert routed["serving_variant"] == "k1_k23_coalesced"
    assert not routed.get("shared_expert") and not routed.get("grouped")
    coordinator = inventory("coordinator")
    assert [p[0] for p in coordinator] == [
        "a16_serving", "group", "shared_a16_serving", "shared_group",
        "a16_grouped", "a8_grouped", "grouped_group", "a16_grouped64", *reply_names]
    routed_coordinator = [p for p in coordinator if not p[0].startswith("shared_")]
    assert [p[:3] for p in routed_coordinator] == [p[:3] for p in spark]
    assert [p[3]() for p in routed_coordinator] == [p[3]() for p in spark]
    with pytest.raises(ValueError):
        inventory("unknown")


def test_native_worker_times_requests_without_adding_waits():
    worker = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/service/exlr8.rs").read_text()
    assert "WorkerTiming::from_env(library, config.rank)?" in worker
    # Mapped requests queue every chunk back to back (no per-chunk drain):
    # timing brackets the whole request and publishes when it completes.
    mapped = worker.split("    fn execute(&mut self", 1)[1].split("    fn execute_host(", 1)[0]
    assert mapped.index("route_staging.pack(stage, request)?") < mapped.index("timing.record(0,")
    assert mapped.index("timing.record(0,") < mapped.index("library_copy(") < mapped.index("route_staging.upload(")
    assert mapped.index("route_staging.upload(") < mapped.index("execution.run(") < mapped.index("timing.record(1,")
    assert "copy_route_records(" not in worker
    assert "timing.publish(" not in mapped
    complete = worker.split("    pub(super) fn complete(&mut self)", 1)[1]
    assert "timing.publish(" in complete
    # Host requests keep their blocking copies and per-chunk drain before publishing.
    host = worker.split("    fn execute_host(", 1)[1].split("    /// The arena for", 1)[0]
    assert host.index("copy_h2d(execution.route_weights()?") < host.index("timing.record(0,")
    assert host.index("execution.run(") < host.index("timing.record(1,") < host.index("cuda_stream_synchronize(")
    assert host.index("cuda_stream_synchronize(") < host.index("timing.publish(")
    assert 'identity.3, "exlr8"' in host


def test_local_tp2_input_contract_is_independent_of_partial_dtype():
    rtx = ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/rtx"
    native = (rtx / "exlr8.rs").read_text()
    assert "fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }" in native
    assert "fn uses_fp8_input(&self) -> bool { true }" in native
    trait = rtx.with_suffix(".rs").read_text()
    assert "fn uses_fp8_input(&self) -> bool;" in trait
    pair = (rtx / "pair.rs").read_text()
    assert "backend.uses_fp8_input() == ranks[0].uses_fp8_input()" in pair
    glm = ROOT / "rust/crates/cuteafd-family-glm5/src/families/glm5"
    tp2 = (glm / "engine/tp2.rs").read_text()
    assert tp2.count("if pair.uses_fp8_input()") == 2
    assert "self.ffn(" not in tp2
    # MoE shared_on is strictly rank-local (no mid-FFN core meet), so startup
    # priming calls shared_on directly for both K6/native and EXLR8.
    assert "self.ffn_on(" not in tp2
    assert "self.shared_on(rank, pair.layers[0]" in tp2
    assert "self.shared_on(0, layer" in tp2
    layers = (glm / "engine/layers.rs").read_text()
    assert "e.shared_on(0, index" in layers
    assert "e.shared_on(1, index" in layers


def test_native_layer_remote_fixture_matches_serving_two_plane_norm():
    golden = (ROOT / "rust/crates/cuteafd-family-glm5/src/families/glm5/engine/exlr8/golden.rs").read_text()
    fixture = golden.split("fn native_layer3_same_quant()", 1)[1].split("fn native_prefill_lanes_byte_exact()", 1)[0]
    assert "peer_add_bf16" not in fixture  # The native helper rejects aliased output.
    assert '(engine.recv(0, slot(3, true, 0))?, 2)' in fixture
    assert '("delta1", second)' in fixture
    assert 'Scalar::I32(deltas)' in fixture


def test_no_changes_to_existing_export_builders():
    # The new family remains opt-in; existing geometry lists are unchanged.
    spec = importlib.util.spec_from_file_location("sm_exports", ROOT / "scripts/build/compare-sm-exports.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "exlr8" not in module.GEOMETRIES
    assert "exlr8" not in module.EXL3_GEOMETRIES


@pytest.mark.parametrize("build_kind", ["development", "release"])
def test_engine_build_kind_selects_reply_producers(monkeypatch, build_kind):
    import os
    tree = ast.parse((ROOT / "python/tools/aot/export_b12x_exlr8_aot.py").read_text())
    builder = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "programs")
    builder.body = [n for n in builder.body if not isinstance(n, ast.ImportFrom)]
    names = ["a16_serving", "group", "a16_grouped", "a8_grouped", "grouped_group", "a16_grouped64",
             "a16_serving_core", "reply_1", "reply_2", "a16_grouped_reply1", "a8_grouped_reply1",
             "a16_grouped64_reply1", "a16_grouped_reply2", "a8_grouped_reply2", "a16_grouped64_reply2"]
    inventory = [(name, "kind", {}, lambda: None) for name in names]
    namespace = {"os": os, "exlr8_export_programs": lambda *args, **kwargs: inventory}
    monkeypatch.setenv("CUTEAFD_BUILD_KIND", build_kind)
    exec(compile(ast.Module(body=[builder], type_ignores=[]), "engine_exlr8_policy", "exec"), namespace)
    assert [item[0] for item in namespace["programs"](role="spark")] == (
        names if build_kind == "release" else names[:6])


@pytest.mark.parametrize("build_kind", [None, "development", "release"])
def test_cmake_build_identity_preserves_release_argument(tmp_path, build_kind):
    import subprocess
    cmake = (ROOT / "native/CMakeLists.txt").read_text()
    policy = cmake[cmake.index("if(NOT DEFINED CUTEAFD_BUILD_KIND)"):cmake.index("# Read target")]
    script = tmp_path / "identity.cmake"
    script.write_text(policy + '\nmessage(STATUS "identity=${CUTEAFD_BUILD_KIND}")\n')
    args = ["cmake", *([] if build_kind is None else [f"-DCUTEAFD_BUILD_KIND={build_kind}"]), "-P", str(script)]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    assert f"identity={build_kind or 'development'}" in result.stdout
