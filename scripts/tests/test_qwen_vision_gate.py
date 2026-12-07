"""Qwen tower ABI, interpolation order and head72 export contracts, CPU-only."""
import ast
import ctypes
import re
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_history_policy_removes_unused_route_geometry_probes():
    daemon = ROOT / "rust/crates/cuteafd-daemon/src"
    for family in ("glm5_flash", "qwen4"):
        source = (daemon / "families" / family / "engine.rs").read_text()
        assert "fn draft_geometry(" not in source
        assert "RouteProbe" not in source
    policy = (daemon / "shared/draft/history.rs").read_text()
    assert "DraftHistory::new(spec, length.control())" in policy
    assert "self.history.settle_with_padding(&ids, rows, bucket)" in policy
    # Removing route probes does not move admitted EXL3 onboarding.
    glm = (daemon / "families/glm5_flash/mod.rs").read_text()
    assert glm.index("local.ensure(local_layers[0], stream)?;") < glm.index("engine.install_local(local_layers, experts)?;")


def test_qwen_bucket_projection_registry_matches_pinned_fork():
    fork = ROOT / "third_party/sparkinfer/b12x"
    engine = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/engine.rs").read_text()
    def rust(name):
        return int(re.search(rf"const {name}: usize = (\d+);", engine).group(1))
    skinny = ast.parse((fork / "gemm/bf16_gemv/_skinny.py").read_text())
    threshold = next(n for n in skinny.body if isinstance(n, ast.FunctionDef) and n.name == "skinny_max_rows")
    # Execute only the pure scalar rule, never import CUDA, torch or the exporter.
    scope = {}
    exec(compile(ast.Module(body=[threshold], type_ignores=[]), "pinned skinny rule", "exec"), scope)
    scalar_rule = scope["skinny_max_rows"]
    assert scalar_rule(12800, 2560) == 24
    for n in (512, 1296):
        assert scalar_rule(n, 2560) == 64
    for n in (320, 324):
        assert scalar_rule(n, 10240) == 160
    glm = ast.parse((fork / "integration/cuteafd/_glm_kernels.py").read_text())
    canonical = next(n for n in glm.body if isinstance(n, ast.FunctionDef) and n.name == "glm_projection")
    route = next(n.value for n in canonical.body if isinstance(n, ast.Return))
    assert isinstance(route, ast.Call) and route.func.id == "RoutedBf16Projection"
    cutoff = next(keyword.value for keyword in route.keywords if keyword.arg == "max_skinny_rows")
    assert ast.literal_eval(cutoff) == 0
    fp8 = (fork / "integration/cuteafd/_fp8_weights.py").read_text()
    # One canonical reduction per load at every width: the thin tile the decode programs run at
    # C1 is FP8_GEMV_ROWS, the capacity a multi-tile GEMV over the same warps/groups covers is
    # FP8_DECODE_ROWS, and the registered arithmetic crossover is that capacity (not the tile).
    assert int(re.search(r"FP8_DECODE_ROWS = (\d+)", fp8).group(1)) == rust("FP8_PROJECTION_SKINNY_ROWS")
    assert "self.inner = TmaBf16Projection(n, k, tiles_by_rows=()) if fixed_tma else glm_projection(n, k)" in fp8
    fp8_ast = ast.parse(fp8)
    projection_class = next(n for n in fp8_ast.body if isinstance(n, ast.ClassDef) and n.name == "Fp8Projection")
    init = next(n for n in projection_class.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = {arg.arg: ast.literal_eval(default) for arg, default in zip(init.args.kwonlyargs, init.args.kw_defaults)
                if arg.arg in ("gemv_rows", "wide_rows")}
    assert defaults["gemv_rows"] == int(re.search(r"FP8_GEMV_ROWS = (\d+)", fp8).group(1))
    assert defaults["wide_rows"] == 0
    for filename, contracts in {
        "qwen4_gdn.py": ("fixed = isinstance(g, Qwen4MoeGeometry)",
                         "self.in_proj = projection(p, g.hidden, self.fp8, fixed_bf16=fixed)",
                         "self.o_proj = projection(g.hidden, v, self.fp8, fixed_bf16=fixed)"),
        "qwen4_attention.py": ("self.proj = projection(g.attn_in_width, g.hidden, self.fp8)",
                               "self.proj = projection(g.attn_in_width, g.hidden, fp8, fixed_bf16=isinstance(g, Qwen4MoeGeometry))",
                               "self.o_proj = projection(g.hidden, g.heads * g.head_dim, self.fp8, fixed_bf16=isinstance(g, Qwen4MoeGeometry))"),
        "glmf.py": ("self.proj = RoutedBf16Projection(e, h, out_dtype=cutlass.Float32)",),
    }.items():
        source = (fork / "integration/cuteafd" / filename).read_text()
        for contract in contracts:
            assert contract in source
    qwen = (fork / "integration/cuteafd/qwen4.py").read_text()
    for contract in ("if isinstance(geometry, Qwen4MoeGeometry):",
                     "return TmaBf16Projection(n, k, out_dtype=out_dtype, tiles_by_rows=())",
                     "if (k // 8) % 32:", "return TmaBf16Projection(n, k, out_dtype=out_dtype)",
                     "return RoutedBf16Projection(n, k, out_dtype=out_dtype)",
                     "self.kv = _projection(c + h, g.ple_dim, geometry=g)",
                     "self.di = _projection(self.d_width, c, geometry=g)",
                     "self.up = _projection(c, r, geometry=g)",
                     "self.rows = _shared_rows(g)",
                     "self.gate_up = _projection(self.rows, g.hidden, geometry=g)",
                     "self.down = _projection(g.hidden, i, geometry=g)",
                     "self.fc = _projection(g.hidden, g.hidden, geometry=g)"):
        assert contract in qwen
    assert "QWEN_PLAIN_BUCKETS" not in engine and "QWEN_SPEC_BUCKETS" not in engine
    assert "pad_decode_tables" not in engine
    assert int(re.search(r"pub\(crate\) const FP8_HEAD_ROWS: usize = (\d+);", engine).group(1)) == rust("FP8_PROJECTION_SKINNY_ROWS")
    assert "cap = FP8_DECODE_ROWS if max_rows is None else int(max_rows)" in qwen
    assert "_HeadFp8(vocab, h, max_rows=cap)" in qwen
    tables = {node.targets[0].id: ast.literal_eval(node.value) for node in skinny.body
              if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in ("DECODE_TMA_TILES", "SKINNY_TILES_BY_ROWS")}
    # Qwen's row-tiled shapes are pinned exactly; other families' keys (Step-5's, fork #71)
    # must not alias a Qwen [N, K].
    qwen_tiles = {(2560, 6144), (16480, 2560), (13952, 2560), (2560, 640), (10240, 320)}
    step5_tiles = {(4096, 12288), (4096, 6144), (384, 4096), (3072, 4096)}
    native_hqa_tiles = {(16384, 2048), (8192, 2048), (6144, 16384), (6144, 8192),
                        (18432, 1536), (9216, 1536), (7168, 12288), (7168, 6144),
                        (8192, 8192), (8192, 4096)}
    flash_hqa_tiles = {(4096, 4096), (4096, 8192), (4096, 16384)}
    # Kimi K3's BF16 core: the dense projections at decode and verify widths.
    kimi_tiles = {(2112, 7168), (3584, 7168), (6144, 7168), (24752, 7168),
                  (7168, 3072), (7168, 3584)}
    assert (native_hqa_tiles | flash_hqa_tiles).isdisjoint(qwen_tiles)
    assert kimi_tiles.isdisjoint(qwen_tiles)
    assert set(tables["DECODE_TMA_TILES"]) == \
        qwen_tiles | step5_tiles | native_hqa_tiles | flash_hqa_tiles | kimi_tiles
    for (n, k), entries in tables["SKINNY_TILES_BY_ROWS"].items():
        assert len({t for _, _, _, t in entries}) == 1
        assert entries[-1][0] == scalar_rule(n, k)


def test_head72_uses_the_b12x_le128_tile():
    export = module("python/tools/aot/export_b12x_vision_aot.py", "vision_export")
    assert export.tile_for_head_dim(64) == (128,128)
    assert export.tile_for_head_dim(72) == (128,64)
    assert export.tile_for_head_dim(128) == (128,64)
    for dim in (0,73,136):
        with pytest.raises(ValueError): export.tile_for_head_dim(dim)


def test_vision_pointer_count_abi_matches_c_rust():
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_vision_gate")
    assert ctypes.sizeof(gate.Block) == 96
    assert ctypes.sizeof(gate.common.Spec) == 272
    assert ctypes.sizeof(gate.Spec) == 272
    assert gate.Spec.blocks.offset == 72
    assert gate.Spec.hidden.offset == 80
    assert gate.Spec.patch_bias.offset == 120
    assert gate.Spec.norm1_bias.offset == 224
    assert gate.Spec.perception.offset == 256
    assert gate.Spec.tower.offset == 264
    assert ctypes.sizeof(gate.common.PerceptionSpec) == 96
    assert ctypes.sizeof(gate.common.TowerNorm) == 24
    assert ctypes.sizeof(gate.common.TowerProjector) == 56
    assert ctypes.sizeof(gate.common.TowerExtension) == 304
    assert gate.common.TowerExtension.inv_freq.offset == 64
    assert gate.common.TowerExtension.projectors.offset == 168
    assert gate.common.TowerExtension.post_norm.offset == 280


def test_qwen_patch_lut_uses_host_f64_rescale_then_f32_normalize():
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_lut_gate")
    lut = gate.normalization_lut()
    expected = np.array([np.float32((np.float32(i*(1/255))-.5)/.5) for i in range(256)])
    np.testing.assert_array_equal(lut, np.broadcast_to(expected,(3,256)))
    gh,gw,rgb = gate.common.fixture(256)
    patches = gate.common.patches(rgb,lut).reshape(gh*gw,3,2,16,16)
    np.testing.assert_array_equal(patches[:,:,0],patches[:,:,1])


def test_qwen_calibration_keeps_strict_misses_and_final_output_mean_floor():
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_calibration_gate")
    floor = dict(relative_l2=.040262, mean_cosine=.997386, worst_cosine=.870111, **{"pass":False})
    measured = dict(relative_l2=.037299, mean_cosine=.997565, worst_cosine=.939182, **{"pass":False})
    intermediate = gate.calibrated_metrics(measured,floor,final_output=False)
    assert intermediate["pass"] and not intermediate["strict_pass"]
    assert not gate.calibrated_metrics(measured,floor,final_output=True)["pass"]
    # MiMo's original policy remains unchanged and still fails this intermediate.
    assert not gate.common.calibrated_metrics(measured,floor)["pass"]
    for field,value in (("relative_l2",.042263),("mean_cosine",.997335),("worst_cosine",.869110)):
        assert not gate.calibrated_metrics(dict(measured,**{field:value}),floor,final_output=False)["pass"]
    final = dict(relative_l2=.025771,mean_cosine=.999705,worst_cosine=.995945,**{"pass":True})
    final_floor = dict(relative_l2=.027005,mean_cosine=.999679,worst_cosine=.994904,**{"pass":True})
    assert gate.calibrated_metrics(final,final_floor,final_output=True)["pass"]


def test_qwen_pointwise_launches_cover_every_element():
    source = (ROOT / "native/shared/cuda/vision_qwen.cuh").read_text()
    # Every pointwise kernel using the unchanged capped launcher must grid-stride.
    assert source.count("i+=size_t(gridDim.x)*blockDim.x") == 5
    assert "(cast_float<<<grid_for(" not in source
    for count in (4096*256+1,256*4*1152,4096*4304,4096*2560):
        stride = min((count+255)//256,4096)*256
        first_thread = (count-1)%stride
        visited = range(first_thread,count,stride)
        assert visited[-1] == count-1
    test = (ROOT / "native/tests/vision_pointwise_test.cu").read_text()
    assert "4096*256+1" in test
    for kernel in ("qwen_patch_position","qwen_residual","qwen_biased_gelu","qwen_biased_cast","qwen_cast_float"):
        assert kernel in test


@pytest.mark.parametrize("tokens", [256,1024,2048,4096])
def test_qwen_diagnostic_fixture_geometry(tokens):
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_fixture_gate")
    gh,gw,rgb = gate.fixture(tokens)
    assert gh*gw == tokens*4
    assert gh%2 == gw%2 == 0
    assert rgb.shape == (gh*16,gw*16,3)
    assert rgb.dtype == np.uint8 and rgb.flags.c_contiguous


def test_qwen_cold_replay_echo_has_validated_prefill_decode_execution():
    serve = (ROOT / "rust/crates/cuteafd-daemon/src/shared/qwen/scheduler.rs").read_text()
    api = (ROOT / "rust/crates/cuteafd-api/src/openai/probe.rs").read_text()
    assert serve.index("probe.spec.validate_cold_steps(") < serve.index('probe::admitted(&job.probe, geometry.family,')
    assert "probe.spec.cold_steps.iter().map(|step| step.end).collect(), points: Vec::new()" in serve
    assert "probe.spec.cold_steps.get(p.chunks)" in serve
    assert "let logits = if decode {\n                        engine.score_device(" in serve
    assert "} else { engine.prefill_device(&mut p.placement, chunk, 1, cache.pool())? };" in serve
    assert 'matches!(engine, "mimo_v2" | "glm5_flash" | "qwen4" | "qwen4_moe" | "deepseek_v41")' in api
    assert "else if logits.is_some() { PointPlan::default() } else { plan }" in serve


def test_qwen_unit_table_uploads_are_reserved_at_full_extent_before_startup_body():
    root = ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4"
    engine = (root / "engine.rs").read_text()
    family = (root / "mod.rs").read_text()
    startup = family[family.index("pub fn with_engine<T>"):family.index("    fn local_mtp_experts<'s>")]
    assert startup.index("engine.admit_host_memory(args)?;") < startup.index("engine.prepare_prefill_units()?")
    assert startup.index("engine.prepare_prefill_units()?") < startup.index("let result = body(&engine);")

    prepare = engine[engine.index("    pub(crate) fn prepare_prefill_units("):engine.index("    /// Retain every admitted serving workspace")]
    assert "let Some(shape) = self.prefill_shape else { return Ok(()) };" in prepare
    assert "self.workspace_rows(shape.unit_rows as usize, false," in prepare
    assert "shape.slot_rows() as usize" in prepare
    assert "self.weights.mtp.is_some() && self.mtp_prefill_workspace.borrow().is_none()" in prepare
    assert "self.workspace(self.mtp_prefill_rows(), false, 1)" in prepare
    assert "RetainedUploads::new(" in engine
    stage = engine[engine.index("    fn stage(&self"):engine.index("    fn stage_table")]
    assert "w.staging.borrow_mut().upload(dst, bytes, self.execution_stream())" in stage
    assert "copy_h2d_ordered" not in stage
    assert "begin_staging(" not in engine and "reserve_h2d_ordered(" not in engine


def test_qwen_serving_prepares_every_blas_workspace_and_freezes_creation_before_ready():
    root = ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4"
    engine = (root / "engine.rs").read_text()
    serve = (root / "serve.rs").read_text()
    assert serve.index("engine.prepare_serving_workspaces()?") < serve.index("engine.warm_decode_graphs(")
    assert serve.index("engine.warm_decode_graphs(") < serve.index("scheduler::schedule(")
    assert serve.index("scheduler::schedule(") < serve.index("ready.send(Ok(")
    prepare = engine.split("pub(crate) fn prepare_serving_workspaces(", 1)[1].split("fn allow_workspace_creation(", 1)[0]
    for required in ("self.prepare_prefill_units()?", "for owner in 0..self.gdn_banks.len()",
                     "for decode in [false, true]", "self.on_owner(owner, ||",
                     "self.workspace_slot(owner, decode)?", "self.workspace(rows, decode, logits)?"):
        assert required in prepare
    assert prepare.index("self.drain_state()?") < prepare.index("self.workspaces_prepared.set(true)")
    guard = engine.split("fn allow_workspace_creation(", 1)[1].split("/// Pre-capture", 1)[0]
    assert "!self.workspaces_prepared.get()" in guard
    # All target/MTP/owner request paths reach this guard before allocating even
    # a scratch byte or constructing a private Lt plan; missing preparation fails.
    allocate = engine.split("fn workspace_rows(", 1)[1].split("fn put<T", 1)[0]
    assert allocate.index("self.allow_workspace_creation()?") < allocate.index("WorkspaceFactory {")
    assert allocate.index("WorkspaceFactory {") < allocate.index("}.create(")
    assert "Allocation::new" not in allocate and "HostAllocation::new" not in allocate
    factory = engine.split("impl<'a> WorkspaceFactory", 1)[1].split("/// Address pair", 1)[0]
    alloc_tagged = factory.split("fn alloc_tagged(", 1)[1].split("fn create(", 1)[0]
    assert "Allocation::new(" in alloc_tagged
    assert "self.alloc_tagged(bytes, Tag::workspace(" in factory
    create = factory.split("fn create(", 1)[1]
    assert create.index("self.alloc(VOCABULARY_HEAD_WORKSPACE)?") < create.index("self.library.vocabulary_head_rows(")
    assert create.index("self.alloc(") < create.index("HostAllocation::new(")
    # Serving workspaces are the only construction site; no pre-admission probe remains.
    assert engine.count("WorkspaceFactory {") == 1
    assert "probe_local_moe_workspaces" not in engine and "WorkspaceLimits" not in engine
    startup = (root / "mod.rs").read_text().split("fn with_moe_engine_media<T>", 1)[1]
    assert startup.index("recipe.admit()?") < startup.index("self.load_moe_owners(")
    assert "moe_measurement" not in startup and "qwen4_moe_preweight_observation" not in startup
    admission = (ROOT / "rust/crates/cuteafd-loader/src/serving_capacity/qwen_graphs.rs").read_text()
    assert "let separate_mtp = inputs.prefill_shape.is_some() && inputs.mtp;" in admission
    assert '(Category::Workspace, "prefill MTP step", workspace("prefill MTP step"))' in admission
    # The separate MTP workspace is one single-wave prefill step at the unit rows
    # (engine `self.workspace(self.mtp_prefill_rows(), false, 1)`), under unit prefill only.
    steps = admission.split("pub fn qwen_admission_step_requests(", 1)[1].split("pub fn qwen_admission(", 1)[0]
    unit = steps.split("Some(shape) =>", 1)[1].split("None =>", 1)[0]
    assert 'if inputs.mtp {\n                steps.push(("prefill MTP step", step(shape.unit_rows, 1, false, 0)));' in unit


def test_packed_qwen_metadata_is_uploaded_once_and_only_viewed_inside_layers():
    root = ROOT / "rust/crates/cuteafd-daemon/src/families"
    moe = (root / "qwen4/engine.rs").read_text()
    packed = moe[moe.index("    pub(crate) fn prefill_packed("):moe.index("    pub(crate) fn mtp_prefill_rows(")]
    assert packed.count("self.stage_step_tables(w, &all)?;") == 1
    assert packed.count("self.stage_table(decode, &decode.page_table, &pages).map_err(packed_upload_error)?;") == 1
    assert packed.count("self.stage_table(decode, &decode.pool_table, &pools).map_err(packed_upload_error)?;") == 1
    assert "run_prefill_units(&mut hooks, &[unit], 1)?" in packed
    hooks = moe[moe.index("struct PackedHooks"):moe.index("struct UnitHooks")]
    assert "stage_step_tables" not in hooks and "stage_table(" not in hooks
    assert "self.w.table_view.set(Some(s.first))" in hooks
    assert "self.engine.packed_full(self.w, index, layer, n, table, view)?" in hooks
    assert "self.w.table_view.set(None)" in hooks
    assert "local_seq_first" in moe and "seq_first\", w.first_table()" in moe
    dense = (root / "qwen3_5/engine.rs").read_text()
    packed = dense[dense.index("    pub(crate) fn prefill_packed("):dense.index("    pub(crate) fn packed_head(")]
    assert packed.count("self.row_tables(&all)?;") == 1
    layers = packed[packed.index("for (index, layer)"):]
    assert "row_tables(" not in layers
    for field in ["slots", "seq_first", "positions", "rope_positions", "kv_slots", "page_table"]:
        assert f"planes.{field} = view(" in layers


def test_qwen_joint_host_admission_precedes_lazy_allocations_on_every_layout():
    root = ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4"
    engine = (root / "engine.rs").read_text()
    family = (root / "mod.rs").read_text()
    single, moe = family.split("fn with_engine_media<T>", 1)[1].split("fn with_moe_engine_media<T>", 1)
    moe = moe.split("fn local_mtp_experts", 1)[0]
    dual = (root / "dual.rs").read_text().split("fn with_dual_engine<T>", 1)[1]
    # Flash Next single/dual and the MoE shared startup are separate layout
    # paths. A file-wide count can hide a missing gate in one path.
    assert "return self.with_moe_engine_media(args, media, body)" in single
    assert "return self.with_dual_engine(" in single
    for layout, startup in [("single", single), ("dual", dual), ("moe", moe)]:
        assert startup.count("engine.admit_host_memory(args)?;") == 1, layout
        admit_at = startup.index("engine.admit_host_memory(args)?;")
        assert startup.index("engine.admitted_host = Some(") < admit_at, layout
        assert admit_at < startup.index("crate::shared::memory_report::release_load_staging(&self.library)?;"), layout
        assert admit_at < startup.index("let result = body(&engine);"), layout
        if layout in ("single", "moe"):
            assert admit_at < startup.index("engine.prepare_prefill_units()?"), layout

    admit = engine[engine.index("    pub(super) fn admit_host_memory("):engine.index("    fn future_host_workspaces(")]
    assert "!self.host_memory_admitted" in admit
    assert "prefix.resolve_host_config(layout, self.max_context, *lanes)?" in admit
    assert admit.index("self.future_host_workspaces(") < admit.index("budget::admit_host_memory(")
    assert "config.as_ref().map_or(0, |c| c.bytes)" in admit
    assert admit.index("budget::admit_host_memory(") < admit.index("self.host_prefix_config = config;")
    assert "self.host_memory_admitted = true;" in admit

    future = engine[engine.index("    fn future_host_workspaces("):engine.index("    /// Size every unit-table upload")]
    assert "for owner in 0..self.gdn_banks.len()" in future
    assert "for decode in [false, true]" in future
    assert "self.workspace_slot(owner, decode)?.borrow().is_some() { continue; }" in future
    for field in ["host.staging", "host.logits"]:
        assert field in future
    assert "self.mtp_prefill_workspace.borrow().is_none()" in future
    assert "self.mtp_prefill_rows()" in future
    assert "ple.mapped()" in future
    assert '"staging/mapped-table-worker"' in future
    assert "ple.mapped().host_workspace_bytes()" in future
    assert "HostAllocation::new" not in future

    serve = (root / "serve.rs").read_text()
    assert "args.planner_host_prefix = Some((prefix.clone(), max_sequences));" in serve
    cache = serve[serve.index("fn prefix_cache"):]
    assert "engine.host_prefix_config.clone().map(|config|" in cache
    assert ".host_config(" not in cache and ".resolve_host_config(" not in cache
    assert ".with_scoring(" not in cache


def test_qwen_graph_stats_are_collected_on_request_not_every_update():
    serve = (ROOT / "rust/crates/cuteafd-daemon/src/shared/qwen/scheduler.rs").read_text()
    family = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/serve.rs").read_text()
    startup = family[family.index("let result = opened.with_engine"):family.index("fn prefix_cache")]
    assert "scheduler::schedule(&Qwen4Backend" in startup
    assert "graph_capture_stats" not in startup
    publish = serve[serve.index("fn publish<E:"):serve.index("pub(crate) const MESSAGE_STARTS")]
    assert "graph_capture_stats" not in publish
    api = (ROOT / "rust/crates/cuteafd-daemon/src/shared/api.rs").read_text()
    assert "profile.stats_diagnostics = Some(collect_stats)" in api
    diagnostics = api[api.index("fn collect_stats("):].split("\n}", 1)[0]
    assert "crate::shared::probe::graph_capture_stats(stats)" in diagnostics
    http = (ROOT / "rust/crates/cuteafd-api/src/openai.rs").read_text()
    assert "spawn_blocking(move || collect_stats(&state))" in http
    assert "state.profile.stats_diagnostics" in http


def test_qwen_verify_histogram_uses_existing_timer_and_exact_rows():
    serve = (ROOT / "rust/crates/cuteafd-daemon/src/shared/qwen/scheduler.rs").read_text()
    family = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/serve.rs").read_text()
    timer = serve[serve.index("    let elapsed = timer.elapsed().as_secs_f64();"):]
    assert timer.index("lane.stats.record(tokens.len(), engine.verify_bucket_rows(tokens.len(), spec)") < timer.index("policy.observe_timed(&outcomes,")
    assert '"verify": verify.snapshot()' in serve
    assert serve.count("&cache, media, preparer, &lane.stats,\n") == 2
    assert "fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize {\n        rows\n    }" in family
    assert "fn verify_explore_bucket(" not in family
    assert '"by_real_rows"' in serve and '"by_bucket"' in serve


def test_shared_copy_extensions_precede_grammar_and_exact_verify_width():
    serve = (ROOT / "rust/crates/cuteafd-daemon/src/shared/qwen/scheduler.rs").read_text()
    engine = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/engine.rs").read_text()
    trim = serve[serve.index("    let sequences: Vec<Vec<u32>>"):serve.index("    let starts: Vec<usize>")]
    assert trim.index("state.truncate_proposal") < trim.index("let spec = sequences.iter().any")
    assert "Drafts::Copy" not in serve
    copy = serve.index("policy.shape_with_padding(&mut shaped, geometry.decode_rows")
    assert copy < serve.index("let sequences: Vec<Vec<u32>>")
    policy = (ROOT / "rust/crates/cuteafd-daemon/src/shared/draft/history.rs").read_text()
    assert policy.index("copy::continuation(") < policy.index("self.history.settle_with_padding(&ids, rows, bucket)")
    assert "copy_verify_row_limit" not in engine and "copy_row_limit" not in engine
    gate = engine[engine.index("pub fn check_decode_graphs("):engine.index("pub(crate) fn verify_attention_trace(")]
    assert "self.verify_device_ungraphed" in gate and "self.verify_device(" in gate
    assert "snapshot(&buffers)? == eager_state" in gate


def test_qwen_graph_cache_precedes_ready_and_diagnostics_bypass_capture():
    serve = (ROOT / "rust/crates/cuteafd-daemon/src/shared/qwen/scheduler.rs").read_text()
    engine = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/engine.rs").read_text()
    family = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/serve.rs").read_text()
    startup = family[family.index("let result = opened.with_engine"):family.index("fn prefix_cache")]
    assert "scheduler::schedule(&Qwen4Backend" in startup
    assert startup.index("engine.warm_decode_graphs(") < startup.index("ready.send(Ok(")
    assert startup.index("engine.check_decode_graphs(") < startup.index("ready.send(Ok(")
    scoring = serve[serve.index("|placement, chunk|"):serve.index("|placement, chunk|") + 160]
    assert "engine.score_device(" in scoring
    # Probed decode is served by the same graphed step as unprobed decode (#2898).
    round_ = serve[serve.index("async fn decode_round"):]
    assert "active.iter().any(|a| a.job.probe.is_some())" not in round_
    assert "let step = engine.verify_device(&mut rows, spec, cache.pool())" in round_
    assert "Self::region(&w.select, rows * 4, rows * 4)" in engine
    assert engine.count("decode_graph::begin_capture(") == 1
    replay = engine[engine.index("    fn replay(&self, key: GraphKey"):engine.index("    fn miss_graph(")]
    assert "if !self.graph_capture.get() || !self.graph_warmed.get() {" in replay
    assert "cache_ticket(&key, false, None)" in replay
    assert "self.miss_graph(key);" in replay
    assert "let Some(mut ticket) = ticket else {" in replay
    assert 'crate::shared::decode_graph::note_eager(self.cfg.family_id(), &variant' in engine
    assert "segment()?;\n            return self.ple_consumed(&key);" in replay
    graphed = engine[engine.index("    fn decode_graphed("):engine.index("    fn replay(")]
    assert "real_row_moe" not in graphed
    assert "clear_tail" not in graphed
    assert "self.moe_front(w, index, &layers[index], t, rows)?;" in graphed
    assert "self.moe_experts(w, index, t, rows, true)?;" in graphed
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    census = launcher[launcher.index("shared_graph_census_args() {"):
                      launcher.index('if [[ "${CUTEAFD_GRAPH_CENSUS:-}" == 1 ]]')]
    # Match the shared reserve guard, not preceding family-specific toggles.
    condition = next(line for line in census.splitlines() if line.startswith('if [[ "$family" == mimo_v2 ||'))
    for family in ("mimo_v2", "kimi_k3", "glm5", "glm5_flash", "qwen4", "deepseek_v4", "deepseek_v41", "qwen3_5"):
        assert f'"$family" == {family}' in condition
    assert 'for key in GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP; do' in census
    assert 'graph_census_args+=(-e "CUTEAFD_$key=$(get "$key")")' in census
    assert 'CUTEAFD_GRAPH_TRACE=/run/cuteafd-graph-trace/' in census
    assert "QWEN_STARTUP_GRAPHS" not in launcher


def test_qwen_lazy_init_seeds_observer_without_startup_prewarm():
    engine = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/engine.rs").read_text()

    def check(source):
        start = source.index("    pub fn warm_decode_graphs(")
        end = source.index("    /// Compare exact-row graphed", start)
        warm = source[start:end]
        assert warm.count("self.drain_state()?;") == 1
        assert warm.count("observe_device(self.library, bank.device.id)?;") == 1
        assert warm.index("self.drain_state()?;") < warm.index("observe_device(self.library, bank.device.id)?;")
        assert "self.step(" not in warm
        assert "Ok(0)" in warm
        assert "warm_decode_graphs(" not in source[:start] + source[end:]

    check(engine)
    drain = "        self.drain_state()?;\n"
    warm_start = engine.index("    pub fn warm_decode_graphs(")
    drain_at = engine.index(drain, warm_start)
    with pytest.raises(AssertionError):
        check(engine[:drain_at] + engine[drain_at + len(drain):])
    with pytest.raises(AssertionError):
        check(engine + "\nfn serving_step() { self.warm_decode_graphs(1, false); }\n")


@pytest.mark.parametrize("family", ["qwen4", "qwen4_moe", "mimo_v2", "glm5_flash", "glm5", "mistral_large4"])
@pytest.mark.parametrize("vision", ["off", "auto", "rtx", "spark:1"])
@pytest.mark.parametrize("quota", ["", "0", "2621440"])
def test_media_cache_flag_only_reaches_enabled_vision(family, vision, quota):
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    start = launcher.index('if [[ ( $family == mimo_v2')
    block = launcher[start:launcher.index('if [[ $family == mimo_v2 ]]; then', start)]
    program = '''
family=$1; vision=$2; quota=$3
checkpoint_family=$family
[[ "$family" != mistral_large4 ]] || family=glm5
get() { printf '%s' "$quota"; }
family_args=()
''' + block + '\nif ((${#family_args[@]})); then printf "%s\\n" "${family_args[@]}"; fi\n'
    result = subprocess.run(["bash", "-c", program, "test", family, vision, quota],
                            check=True, capture_output=True, text=True)
    expected = ["--media-cache-bytes", quota] if family in ("qwen4", "qwen4_moe", "mimo_v2", "glm5_flash", "mistral_large4") and vision != "off" and quota else []
    assert result.stdout.splitlines() == expected


def test_qwen_interpolation_is_multiply_then_divide_not_ratio():
    # At rectangular sizes a precomputed ratio changes taps by an FP32 ULP.
    positions = np.arange(256,dtype=np.float32)
    official = positions*np.float32(47)/np.float32(255)
    ratio = positions*np.float32(np.float32(47)/np.float32(255))
    assert np.any(official != ratio)
    source = (ROOT/"native/shared/cuda/vision_qwen.cuh").read_text()
    assert "__fdiv_rn(float(y)*47.f,float(gh-1))" in source
    assert "__fdiv_rn(float(x)*47.f,float(gw-1))" in source


def test_qwen_dead_pool_map_and_route_staging_are_not_retained():
    root = ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4"
    engine = (root / "engine.rs").read_text()
    admission = (root / "admission.rs").read_text()
    prefix = (root / "prefix.rs").read_text()
    for dead in ["pool_logical", "router_host", "map_pools("]:
        assert dead not in engine
    assert "map_pools(" not in prefix
    assert "pub router:" not in admission
    assert "host.router" not in engine


def packed_spec_fields(snapshot, family, placements=None):
    """Execute the actual ctypes packer without allocating checkpoint payloads."""
    import json
    snapshot = Path(snapshot)
    gate = module(f"python/tools/qualify/{family}/qualify-vision.py", f"storage_{family}")
    config = json.loads((snapshot / "config.json").read_text())
    prefix = "visual." if family == "mimo_v2" else "model.visual."
    with (snapshot / "vision.safetensors").open("rb") as source:
        header = json.loads(source.read(int.from_bytes(source.read(8), "little")))

    arena, cursor = {}, [0]

    class SizedBytes(bytes):
        def __new__(cls, size):
            result = super().__new__(cls, b"")
            result.size = size
            return result
        def __len__(self):
            return self.size

    # Exercise the actual elementwise packer operations on every BF16 bit
    # pattern, without materializing the towers' multi-GiB matrix payloads.
    patterns = np.arange(65536, dtype=np.uint16)

    class ShapeOnly:
        def __init__(self, shape, dtype=np.uint16, pieces=(), sample=None):
            self.shape, self.dtype = tuple(shape), np.dtype(dtype)
            self.nbytes = int(np.prod(shape)) * self.dtype.itemsize
            self.pieces = pieces
            self.sample = patterns if sample is None else sample
        def astype(self, dtype):
            return ShapeOnly(self.shape, dtype, self.pieces, self.sample.astype(dtype))
        def __lshift__(self, bits):
            return ShapeOnly(self.shape, self.dtype, self.pieces, self.sample << bits)
        def view(self, dtype):
            return ShapeOnly(self.shape, dtype, self.pieces, self.sample.view(dtype))
        def tobytes(self):
            expected = patterns.tobytes() if self.dtype == np.uint16 else (patterns.astype(np.uint32) << 16).tobytes()
            assert self.sample.tobytes() == expected, self.pieces
            cursor[0] = (cursor[0] + 255) & ~255
            offset = cursor[0]
            for name, count in self.pieces:
                length = count * self.dtype.itemsize
                arena[name] = (offset, length)
                offset += length
            assert offset == cursor[0] + self.nbytes
            cursor[0] = offset
            return SizedBytes(self.nbytes)

    tensors = {name.removeprefix(prefix): ShapeOnly(entry["shape"], pieces=((name.removeprefix(prefix), int(np.prod(entry["shape"]))),))
               for name, entry in header.items() if name.startswith(prefix)}
    concatenate = np.concatenate
    def shapes_only(values, *args, **kwargs):
        if isinstance(values[0], ShapeOnly):
            assert all(value.sample.tobytes() == values[0].sample.tobytes() for value in values)
            return ShapeOnly((sum(value.shape[0] for value in values), *values[0].shape[1:]), values[0].dtype,
                tuple(piece for value in values for piece in value.pieces), values[0].sample)
        return concatenate(values, *args, **kwargs)
    np.concatenate = shapes_only
    try:
        spec, _ = gate.pack_spec(config, tensors)
        # Evaluate the unmodified pre-change packer and fixed-array declaration
        # from this branch's base. No checkpoint allocation or CUDA imports.
        old_common_source = subprocess.check_output(["git", "-C", str(ROOT), "show",
            "34b0d33b1985441746df5e2fe02c2ae3a9a29f6f:python/tools/qualify/mimo_v2/qualify-vision.py"], text=True)
        common_ast = ast.parse(old_common_source)
        selected = [node for node in common_ast.body if isinstance(node, ast.ClassDef)
                    and node.name in ("Block", "Spec")]
        # The second packing run records old placements independently.
        new_arena = dict(arena)
        cursor[0] = 0
        arena.clear()
        scope = {"C": ctypes, "np": np, "NO_OFFSET": (1 << 64) - 1,
                 "FIELDS": gate.common.FIELDS if hasattr(gate, "common") else gate.FIELDS}
        exec(compile(ast.Module(body=selected, type_ignores=[]), "old fixed vision ABI", "exec"), scope)
        import types
        old_common = types.SimpleNamespace(Spec=scope["Spec"], Block=scope["Block"], NO_OFFSET=(1 << 64) - 1)
        old_source = subprocess.check_output(["git", "-C", str(ROOT), "show",
            f"34b0d33b1985441746df5e2fe02c2ae3a9a29f6f:python/tools/qualify/{family}/qualify-vision.py"], text=True)
        nodes = ast.parse(old_source).body
        scope.update(common=old_common, Block=old_common.Block)
        if family != "mimo_v2":
            declaration = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == "Spec")
            exec(compile(ast.Module(body=[declaration], type_ignores=[]), "old tower ABI", "exec"), scope)
        pack = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == "pack_spec")
        exec(compile(ast.Module(body=[pack], type_ignores=[]), "old tower packer", "exec"), scope)
        fixed, _ = scope["pack_spec"](config, tensors)
        assert arena == new_arena
        # Compare every old scalar, complete live block bytes and layer offsets;
        # only storage representation (pointers vs arrays) is allowed to change.
        for name, kind in fixed._fields_:
            if name == "blocks":
                assert bytes(fixed.blocks)[:spec.depth * 96] == ctypes.string_at(spec.blocks, spec.depth * 96)
            elif name in ("norm1_bias", "norm2_bias", "q_norm", "k_norm"):
                assert list(getattr(fixed, name))[:spec.depth] == [getattr(spec, name)[i] for i in range(spec.depth)]
            elif issubclass(kind, ctypes.Array):
                assert bytes(getattr(fixed, name)) == bytes(getattr(spec, name))
            else:
                assert getattr(fixed, name) == getattr(spec, name), name
    finally:
        np.concatenate = concatenate
    # Qwen's probe admits 4096 while serving intentionally admits 1024. Compare
    # the same admitted request capacity rather than changing probe behavior.
    if family == "qwen4":
        spec.max_tokens = 1024
    remap = {}
    if placements is not None:
        # No numerical data is materialized here: BF16 matrices are copied and
        # BF16 vectors are widened identically. Each tensor's full byte extent
        # and destination are checked, including the second fused gate/up part.
        assert set(placements) == set(arena)
        for name, (offset, length) in arena.items():
            destination, expected_length = placements[name]
            assert length == expected_length, name
            remap[offset] = destination
    values = []
    layers = ("blocks", "norm1_bias", "norm2_bias", "q_norm", "k_norm")
    for name, _ in spec._fields_:
        if name in layers or name in ("storage_abi", "perception", "tower"):
            continue
        value = getattr(spec, name)
        if name == "norm_eps":
            import struct
            values.append(int.from_bytes(struct.pack("<f", value), "little"))
        elif name == "merger_extra":
            values.extend(value)
        else:
            if name in ("patch", "merger_norm", "merger_fc1", "merger_fc2", "patch_bias",
                        "pos_embed", "merger_norm_bias", "merger_fc1_bias", "merger_fc2_bias"):
                value = remap.get(value, value)
            values.append(value)
    # Merger extras are offsets, not geometry.
    values[25:33] = [remap.get(value, value) for value in values[25:33]]
    for i in range(spec.depth):
        block = spec.blocks[i]
        values.extend(remap.get(getattr(block, name), getattr(block, name))
                      if name not in ("window", "column_order") else getattr(block, name)
                      for name, _ in block._fields_)
    for name in layers[1:]:
        values.extend(remap.get(getattr(spec, name)[i], getattr(spec, name)[i]) for i in range(spec.depth))
    return values


@pytest.mark.parametrize("depth", [24, 27, 28, 30, 50])
def test_ctypes_storage_is_owned_at_tower_depth(depth):
    import gc
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "owned_depth")
    spec = gate.Spec(depth=depth)
    spec.blocks[depth - 1].norm1 = 1234
    spec.q_norm[depth - 1] = gate.common.NO_OFFSET
    gc.collect()
    assert spec.storage_abi == 5
    assert not spec.perception
    assert len(spec._layer_storage["blocks"]) == depth
    assert spec.blocks[depth - 1].norm1 == 1234
    assert spec.q_norm[depth - 1] == gate.common.NO_OFFSET


def test_moe_real_fixture_panel_and_tail(tmp_path):
    pytest.importorskip("PIL")
    pytest.importorskip("matplotlib")
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_moe_fixture_gate")
    generator = module("scripts/bench/generate-media-fixtures.py", "qwen_real_fixture_generator")
    generator.generate(tmp_path)
    manifest = tmp_path / "fixtures.json"
    cases, digest = gate.fixture_cases([255, 256, 1024], manifest, 1024)
    import hashlib
    assert digest == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert len(cases) == 11
    assert cases["255"][:2] == (30, 34)
    assert cases["real-vision00"][:2] == (32, 32)
    assert cases["1024"][0] * cases["1024"][1] == 4096
    (tmp_path / "code0.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="fixture bytes differ"):
        gate.fixture_cases([255], manifest, 1024)


def test_moe_native_pack_actual_header_contract():
    """Read official header shapes only; no weight payload or numerical oracle allocation."""
    import json
    import os
    snapshot = os.environ.get("QWEN4_REFERENCE_SNAPSHOT")
    if not snapshot:
        pytest.skip("requires official pinned snapshot")
    snapshot = Path(snapshot)
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_moe_pack_gate")
    identity = gate.verify_moe_inventory(snapshot)
    assert identity["weight_payloads_verified"] is False
    cfg = json.loads((snapshot / "config.json").read_text())
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    class ShapeOnly:
        def __init__(self, shape, itemsize):
            self.shape = shape
            self.nbytes = int(np.prod(shape)) * itemsize
        def astype(self, dtype):
            return ShapeOnly(self.shape, np.dtype(dtype).itemsize)
        def __lshift__(self, count):
            assert count == 16
            return self
        def view(self, dtype):
            assert dtype == np.float32
            return self
        def tobytes(self):
            # Structural offset test only; no pretend reference feature data.
            return b""

    visual = {}
    for shard in sorted({s for k, s in index.items() if k.startswith("model.visual.")}):
        with (snapshot / shard).open("rb") as stream:
            header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        visual.update({name.removeprefix("model.visual."): ShapeOnly(entry["shape"], 2)
                       for name, entry in header.items() if name.startswith("model.visual.")})
    spec, _ = gate.pack_spec(cfg, visual)
    assert len(visual) == 333
    assert (spec.output_width, spec.max_tokens, spec.depth) == (2048, 1024, 27)
    assert spec.weight_bytes == 893960264
    assert spec.merger_fc2_bias - spec.merger_fc2 == 2048 * 4608 * 2
    visual["unexpected"] = ShapeOnly([1], 2)
    with pytest.raises(ValueError, match="tensor set"):
        gate.pack_spec(cfg, visual)


def test_qwen_qualify_vision_ctypes_abi_matches_c_headers():
    """Parse native C headers directly so ctypes ABI drift fails immediately on CPU CI."""
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_abi_contract_gate")

    def strip_comments(text):
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        return re.sub(r"//[^\n]*", "", text)

    vision_h = strip_comments((ROOT / "native/shared/include/cuteafd_vision.h").read_text())
    backings_h = strip_comments((ROOT / "native/shared/include/cuteafd_media_backings.h").read_text())
    kinds_h = strip_comments((ROOT / "native/shared/include/cuteafd_memory_kind.h").read_text())

    def c_type_to_ctypes(param):
        # Drop optional trailing parameter name (leaving type + pointer stars).
        cleaned = " ".join(param.strip().split())
        cleaned = re.sub(r"\s*(\*+)\s*", r"\1 ", cleaned).strip()
        match = re.match(r"^((?:const\s+)?[A-Za-z_][A-Za-z0-9_]*\**)(?:\s+[A-Za-z_][A-Za-z0-9_]*)?$", cleaned)
        assert match, f"could not parse C parameter: {param!r}"
        ctype = match.group(1)
        mapping = {
            "const cuteafd_vision_spec*": ctypes.POINTER(gate.Spec),
            "cuteafd_vision_ledger*": ctypes.POINTER(gate.Ledger),
            "const cuteafd_media_tags*": ctypes.POINTER(gate.MediaTags),
            "void**": ctypes.POINTER(ctypes.c_void_p),
            "void*": ctypes.c_void_p,
            "const void*": ctypes.c_void_p,
            "const uint8_t*": ctypes.c_void_p,
            "const float*": ctypes.c_void_p,
            "uint16_t*": ctypes.c_void_p,
            "int32_t": ctypes.c_int32,
            "uint64_t": ctypes.c_uint64,
            "cuteafd_vision_observer": gate.OBSERVER,
        }
        assert ctype in mapping, f"unmapped C parameter type: {ctype!r}"
        return mapping[ctype]

    # 1. Verify cuteafd_media_tags struct fields and memory kind constants.
    tags_match = re.search(r"typedef\s+struct\s+cuteafd_media_tags\s*\{([^}]+)\}\s*cuteafd_media_tags\s*;", backings_h)
    assert tags_match, "missing cuteafd_media_tags in cuteafd_media_backings.h"
    header_fields = []
    field_types = {"uint32_t": ctypes.c_uint32, "const char*": ctypes.c_char_p}
    for stmt in tags_match.group(1).split(";"):
        stmt = " ".join(stmt.strip().split())
        if not stmt:
            continue
        stmt = re.sub(r"\s*(\*+)\s*", r"\1 ", stmt).strip()
        m = re.match(r"^((?:const\s+)?[A-Za-z_][A-Za-z0-9_]*\*?)\s+([A-Za-z_][A-Za-z0-9_]*)$", stmt)
        assert m, f"could not parse cuteafd_media_tags field: {stmt!r}"
        header_fields.append((m.group(2), field_types[m.group(1)]))
    assert gate.MediaTags._fields_ == header_fields
    assert ctypes.sizeof(gate.MediaTags) == 32
    weights_kind = int(re.search(r"CUTEAFD_MEMORY_KIND_WEIGHTS\s*=\s*(\d+)", kinds_h).group(1))
    workspace_kind = int(re.search(r"CUTEAFD_MEMORY_KIND_WORKSPACE\s*=\s*(\d+)", kinds_h).group(1))
    tags = gate.default_media_tags()
    assert tags.weight_kind == weights_kind and tags.weight_owner
    assert tags.workspace_kind == workspace_kind and tags.workspace_owner

    # 2. Verify cuteafd_vision_observer callback signature.
    obs_match = re.search(r"typedef\s+int32_t\s*\(\*cuteafd_vision_observer\)\s*\(([^)]+)\)\s*;", vision_h)
    assert obs_match, "missing cuteafd_vision_observer typedef"
    obs_params = [c_type_to_ctypes(p) for p in obs_match.group(1).split(",")]
    assert gate.OBSERVER._restype_ is ctypes.c_int32
    assert list(gate.OBSERVER._argtypes_) == obs_params

    # 3. Verify every cuteafd_vision_* function bound by bind_vision_library matches cuteafd_vision.h.
    class StubFn:
        argtypes = None
        restype = None

    class StubLib:
        def __init__(self):
            self.symbols = {}
        def __getattr__(self, name):
            return self.symbols.setdefault(name, StubFn())

    stub = gate.bind_vision_library(StubLib())
    expected_symbols = (
        "cuteafd_vision_required",
        "cuteafd_vision_create",
        "cuteafd_vision_upload",
        "cuteafd_vision_encode",
        "cuteafd_vision_get_ledger",
        "cuteafd_vision_destroy",
    )
    assert set(stub.symbols) == set(expected_symbols)
    for name in expected_symbols:
        decl = re.search(rf"int32_t\s+{name}\s*\(([^)]+)\)\s*;", vision_h)
        assert decl, f"missing {name} declaration in cuteafd_vision.h"
        expected_args = [c_type_to_ctypes(p) for p in decl.group(1).split(",")]
        assert stub.symbols[name].argtypes == expected_args, name
        assert stub.symbols[name].restype is ctypes.c_int32, name

    # 4. Verify cudart bindings and call-site arity in qualify-vision.py AST.
    cudart_stub = gate.bind_cudart(StubLib())
    assert cudart_stub.symbols["cudaMemcpy"].argtypes == [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    assert cudart_stub.symbols["cudaMemcpy"].restype is ctypes.c_int
    assert cudart_stub.symbols["cudaMemGetInfo"].argtypes == [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    assert cudart_stub.symbols["cudaMemGetInfo"].restype is ctypes.c_int

    tree = ast.parse((ROOT / "python/tools/qualify/qwen4/qualify-vision.py").read_text())
    create_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "cuteafd_vision_create"
    ]
    assert len(create_calls) == 1
    assert len(create_calls[0].args) == len(stub.symbols["cuteafd_vision_create"].argtypes) == 5


def test_qwen_flashnext_calibration_keeps_strict_09995_bar():
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_flashnext_policy_gate")
    assert gate.FLASHNEXT_CALIBRATION_POLICY == "qwen-bf16-relative-intermediates-final-mean-0.9995-v1"
    assert gate.MOE_CALIBRATION_POLICY != gate.FLASHNEXT_CALIBRATION_POLICY
    high_floor = dict(relative_l2=0.025, mean_cosine=0.99955, worst_cosine=0.991, **{"pass": True})
    below_bar = dict(relative_l2=0.025, mean_cosine=0.99946, worst_cosine=0.991, **{"pass": False})
    assert not gate.calibrated_metrics(below_bar, high_floor, final_output=True)["pass"]
    low_floor = dict(relative_l2=0.035, mean_cosine=0.99908, worst_cosine=0.86, **{"pass": False})
    above_low_floor = dict(relative_l2=0.033, mean_cosine=0.99938, worst_cosine=0.97, **{"pass": False})
    assert not gate.calibrated_metrics(above_low_floor, low_floor, final_output=True)["pass"]


def test_qwen_moe_segment_replay_gate_enforces_strict_kernel_bar():
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_moe_seg_gate")
    good = dict(relative_l2=0.0092, mean_cosine=0.999955, worst_cosine=0.9996, **{"pass": True})
    assert gate.moe_segment_metrics(good)["pass"]
    for bad in (
        dict(good, relative_l2=0.0151),
        dict(good, mean_cosine=0.99989),
        dict(good, worst_cosine=0.9989),
        dict(good, relative_l2=float("nan")),
        dict(good, mean_cosine=float("inf")),
    ):
        assert not gate.moe_segment_metrics(bad)["pass"]


def test_qwen_moe_panel_gate_outlier_parity_and_fail_closed():
    import copy
    gate = module("python/tools/qualify/qwen4/qualify-vision.py", "qwen_moe_panel_gate")

    def mk(rel, cos, wcos):
        return dict(relative_l2=rel, mean_cosine=cos, worst_cosine=wcos,
                    **{"pass": rel <= 0.03 and cos >= 0.9995 and wcos >= 0.99})

    def make_panel():
        # Realistic 11-fixture MoE panel with col-514 BF16-outlier cases (255, real-vision00).
        rows = {
            "255":           (mk(0.0332, 0.999385, 0.9742), mk(0.0395, 0.999092, 0.9636), mk(0.0350, 0.999321, 0.9739), mk(0.0347, 0.999145, 0.9739), mk(0.0360, 0.999303, 0.9692)),
            "256":           (mk(0.0292, 0.999497, 0.9853), mk(0.0284, 0.999546, 0.9893), mk(0.0304, 0.999499, 0.9814), mk(0.0327, 0.999397, 0.9814), mk(0.0354, 0.999191, 0.9352)),
            "1024":          (mk(0.0305, 0.999548, 0.9911), mk(0.0324, 0.999492, 0.9874), mk(0.0316, 0.999523, 0.9888), mk(0.0336, 0.999448, 0.9896), mk(0.0366, 0.999373, 0.9720)),
            "real-vision00": (mk(0.0345, 0.998861, 0.8159), mk(0.0335, 0.999081, 0.8572), mk(0.0328, 0.998969, 0.8216), mk(0.0234, 0.999671, 0.9922), mk(0.0249, 0.999653, 0.9830)),
            "real-vision01": (mk(0.0193, 0.999755, 0.9859), mk(0.0210, 0.999734, 0.9949), mk(0.0201, 0.999749, 0.9890), mk(0.0203, 0.999758, 0.9971), mk(0.0219, 0.999737, 0.9958)),
            "real-vision02": (mk(0.0235, 0.999697, 0.9920), mk(0.0261, 0.999643, 0.9878), mk(0.0241, 0.999676, 0.9911), mk(0.0205, 0.999735, 0.9978), mk(0.0226, 0.999721, 0.9956)),
            "real-vision03": (mk(0.0255, 0.999613, 0.9885), mk(0.0227, 0.999678, 0.9891), mk(0.0236, 0.999664, 0.9894), mk(0.0208, 0.999729, 0.9949), mk(0.0233, 0.999646, 0.9872)),
            "real-vision04": (mk(0.0293, 0.999663, 0.9847), mk(0.0350, 0.999627, 0.9850), mk(0.0502, 0.999377, 0.9472), mk(0.0510, 0.999411, 0.9674), mk(0.0629, 0.999157, 0.9299)),
            "real-vision05": (mk(0.0255, 0.999731, 0.9852), mk(0.0233, 0.999747, 0.9930), mk(0.0250, 0.999687, 0.9859), mk(0.0287, 0.999676, 0.9791), mk(0.0267, 0.999688, 0.9808)),
            "real-vision06": (mk(0.0249, 0.999584, 0.9802), mk(0.0256, 0.999593, 0.9819), mk(0.0259, 0.999608, 0.9836), mk(0.0182, 0.999744, 0.9969), mk(0.0220, 0.999711, 0.9958)),
            "real-vision07": (mk(0.0233, 0.999667, 0.9915), mk(0.0226, 0.999701, 0.9901), mk(0.0230, 0.999692, 0.9878), mk(0.0199, 0.999661, 0.9875), mk(0.0213, 0.999619, 0.9816)),
        }
        g2, ydef, ymath, vs, segs = {}, {}, {}, {}, {}
        for case, (nat, fdef, fmath, vdef, vmath) in rows.items():
            g2[case] = {"30": gate.moe_final_fixture_metrics(nat, fdef, fmath, vdef, vmath)}
            ydef[case] = {"30": fdef}
            ymath[case] = {"30": fmath}
            vs[case] = {"bf16_def": vdef, "bf16_math": vmath}
            segs[case] = {k: gate.moe_segment_metrics(mk(0.004, 0.99998, 0.9998)) for k in gate.MOE_SEGMENT_KEYS}
        return g2, ydef, ymath, vs, segs

    g2, ydef, ymath, vs, segs = make_panel()
    verdict = gate.moe_panel_gate(g2, ydef, ymath, vs, segs)
    assert verdict["pass"] is True
    assert all(verdict["checks"].values())

    # 1. Single segment kernel regression fails immediately (even if caller spoofs pass=True).
    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    p[4]["real-vision06"]["8->12"] = dict(mk(0.020, 0.99995, 0.9998), **{"pass": True})
    res = gate.moe_panel_gate(*p)
    assert not res["pass"] and not res["checks"]["segment_replay_pass"]

    # 2. Single fixture Stage 30 safety or direct vs_bf16 miss fails.
    for mutate in (
        lambda p: p[0]["256"]["30"].update(mean_cosine=0.9984),
        lambda p: p[0]["256"]["30"].update(relative_l2=0.041),
        lambda p: p[0]["256"]["30"].update(worst_cosine=0.74),
        lambda p: p[3]["256"]["bf16_def"].update(mean_cosine=0.9989),
        lambda p: p[3]["256"]["bf16_math"].update(mean_cosine=0.9989),
    ):
        p = copy.deepcopy((g2, ydef, ymath, vs, segs))
        mutate(p)
        res = gate.moe_panel_gate(*p)
        assert not res["pass"] and not res["checks"]["per_fixture_pass"]

    # 3. Panel mean cosine dropping below 0.9995 fails.
    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    for case in p[0]:
        p[0][case]["30"]["mean_cosine"] = 0.99945
    res = gate.moe_panel_gate(*p)
    assert not res["pass"] and not res["checks"]["panel_mean_cosine_pass"]

    # 4. Panel mean_rel_l2, max_rel_l2, min_cos, min_wcos regressions fail.
    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    for case in p[0]:
        p[0][case]["30"]["relative_l2"] = 0.036
    res = gate.moe_panel_gate(*p)
    assert not res["pass"] and not res["checks"]["panel_mean_rel_l2_pass"]

    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    p[0]["real-vision04"]["30"]["relative_l2"] = 0.039
    for case in p[1]:
        p[1][case]["30"]["relative_l2"] = 0.025
        p[2][case]["30"]["relative_l2"] = 0.025
    res = gate.moe_panel_gate(*p)
    assert not res["pass"] and not res["checks"]["panel_max_rel_l2_pass"]

    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    p[0]["real-vision00"]["30"]["mean_cosine"] = 0.99855
    res = gate.moe_panel_gate(*p)
    assert not res["pass"] and not res["checks"]["panel_min_cosine_pass"]

    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    p[0]["real-vision00"]["30"]["worst_cosine"] = 0.76
    res = gate.moe_panel_gate(*p)
    assert not res["pass"] and not res["checks"]["panel_min_worst_cosine_pass"]

    # 5. Broken zero/random/NaN BF16 yardstick fails closed.
    for mutate in (
        lambda p: p[1]["255"]["30"].update(mean_cosine=0.50),
        lambda p: p[2]["255"]["30"].update(mean_cosine=0.997),
        lambda p: p[1]["255"]["30"].update(relative_l2=0.20),
        lambda p: p[2]["255"]["30"].update(worst_cosine=0.50),
        lambda p: p[1]["255"]["30"].update(mean_cosine=float("nan")),
        lambda p: [p[1][c]["30"].update(mean_cosine=0.9985) for c in p[1]],
    ):
        p = copy.deepcopy((g2, ydef, ymath, vs, segs))
        mutate(p)
        res = gate.moe_panel_gate(*p)
        assert not res["pass"] and not res["checks"]["yardstick_valid"]

    # 6. NaN in native metrics (at a non-first fixture) fails closed.
    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    p[0]["real-vision03"]["30"]["mean_cosine"] = float("nan")
    res = gate.moe_panel_gate(*p)
    assert not res["pass"] and not res["checks"]["panel_min_cosine_pass"]

    # 7. Empty panel or missing segment key fails closed.
    assert not gate.moe_panel_gate({}, {}, {}, {}, {})["pass"]
    p = copy.deepcopy((g2, ydef, ymath, vs, segs))
    del p[4]["255"]["27->30"]
    assert not gate.moe_panel_gate(*p)["pass"]
