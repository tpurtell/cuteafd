"""CPU contracts for GLM's ABI2 tower qualification; no CUDA imports."""
import ctypes
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_gate():
    path = ROOT / "python/tools/qualify/glm5_flash/qualify-vision.py"
    spec = importlib.util.spec_from_file_location("glm_vision_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_glm_pointer_count_abi_matches_rust():
    gate = load_gate()
    assert ctypes.sizeof(gate.Block) == 96
    assert gate.Spec.blocks.offset == 72
    assert gate.Spec.hidden.offset == 80
    assert gate.Spec.patch_bias.offset == 120
    assert gate.Spec.norm1_bias.offset == 224
    assert ctypes.sizeof(gate.Spec) == 272
    assert gate.Spec.perception.offset == 256


def test_glm_reference_run_always_has_an_image_for_the_controls():
    gate = load_gate()
    height, width = gate.GRIDS[gate.CONTROL_TOKENS]
    assert height != width
    for tower in gate.TOWERS.values():
        for requested in (None, [16], [16, 187], [1024]):
            sizes = gate.image_sizes(SimpleNamespace(tokens=requested, native_only=False, save_native=None), tower)
            assert sizes.count(gate.CONTROL_TOKENS) == 1 and set(requested or ()) <= set(sizes)
            # The half on the card saves what the comparison will ask for.
            assert gate.image_sizes(SimpleNamespace(tokens=requested, native_only=True, save_native=Path("kept")), tower) == sizes
        assert gate.image_sizes(SimpleNamespace(tokens=[16], native_only=True, save_native=None), tower) == [16]


def test_glm_comparison_needs_every_stage_on_every_side():
    gate = load_gate()
    full = dict.fromkeys(gate.STAGES)
    gate.require_stages(native=full, reference=dict(full))
    for side in ("native", "reference"):
        for missing in gate.STAGES:
            sides = dict(native=dict(full), reference=dict(full))
            del sides[side][missing]
            with pytest.raises(ValueError, match=side):
                gate.require_stages(**sides)
    with pytest.raises(ValueError, match="native"):
        gate.require_stages(native={26: None}, reference=full)
    with pytest.raises(ValueError, match="native"):
        gate.require_stages(native={**full, 3: None}, reference=full)


def test_glm_saved_native_stages_come_back_unchanged(tmp_path):
    gate = load_gate()
    stages = {stage: np.random.default_rng(stage).standard_normal((3, 4), np.float32) for stage in gate.STAGES}
    gate.save_native(tmp_path / "native", 16, stages)
    loaded = gate.load_native(tmp_path / "native", 16)
    gate.require_stages(native=loaded)
    gate.require_saved(tmp_path / "native", [16])
    with pytest.raises(SystemExit, match=r"no native stages for \[187\] image tokens"):
        gate.require_saved(tmp_path / "native", [16, 187])
    assert all(np.array_equal(loaded[stage], value) and loaded[stage].dtype == np.float32 for stage, value in stages.items())


def test_glm_patch_order_duplicates_temporal_axis_and_keeps_merge_units():
    gate = load_gate()
    rgb = np.arange(28 * 56 * 3, dtype=np.uint16).astype(np.uint8).reshape(28, 56, 3)
    lut = gate.common.normalization_lut()
    values = gate.patches(rgb, lut)
    assert values.shape == (8, 1176)
    for patch in range(8):
        unit, within = divmod(patch, 4)
        y, x = within // 2 * 14, unit * 28 + within % 2 * 14
        for channel in range(3):
            expected = lut[channel, rgb[y:y + 14, x:x + 14, channel]].reshape(-1)
            np.testing.assert_array_equal(values[patch, channel * 392:channel * 392 + 196], expected)
            np.testing.assert_array_equal(values[patch, channel * 392 + 196:(channel + 1) * 392], expected)


def test_glm_qualifier_uses_snapshot_normalization_not_fixed_defaults(tmp_path):
    import json
    gate = load_gate()
    processor = dict(patch_size=14, temporal_patch_size=2, merge_size=2,
        do_rescale=True, image_mean=[0.1, 0.2, 0.3], image_std=[0.4, 0.5, 0.6])
    path = tmp_path / "processor_config.json"
    path.write_text(json.dumps({"image_processor": processor}))
    mean, std = np.asarray(processor["image_mean"], np.float32), np.asarray(processor["image_std"], np.float32)
    expected = (np.arange(256, dtype=np.float32)[None, :] * np.float32(1 / 255) - mean[:, None]) / std[:, None]
    np.testing.assert_array_equal(gate.normalization_lut(tmp_path), expected)
    assert not np.array_equal(expected, gate.common.normalization_lut())
    for changed in (dict(patch_size=16), dict(image_std=[0, 1, 1]), dict(do_rescale=False)):
        path.write_text(json.dumps({"image_processor": dict(processor, **changed)}))
        with pytest.raises(ValueError):
            gate.normalization_lut(tmp_path)


def test_glm_shapes_and_calibrated_floor_keep_strict_failure():
    gate = load_gate()
    for count in gate.GRIDS:
        gh, gw, rgb = gate.fixture(count)
        assert gh * gw == count * 4
        assert rgb.shape == (gh * 14, gw * 14, 3)
    floor = dict(relative_l2=0.035, mean_cosine=0.9996, worst_cosine=0.97, pass_=False)
    native = dict(relative_l2=0.036, mean_cosine=0.99957, worst_cosine=0.9695, **{"pass": False})
    measured = gate.common.calibrated_metrics(native, floor)
    assert measured["pass"] and not measured["strict_pass"]
    assert not gate.common.calibrated_metrics(dict(native, mean_cosine=0.99949), floor)["pass"]


@pytest.mark.parametrize("model_type,width,limit,tokens,reserved", [
    ("glm5_next", 4096, 10.0, 4096, 0), ("glm_loop", 6144, None, 8000, 1)])
def test_glm_towers_share_one_packing(model_type, width, limit, tokens, reserved):
    gate = load_gate()
    vision = dict(depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16, out_hidden_size=width,
        patch_size=14, temporal_patch_size=2, spatial_merge_size=2, projection_intermediate_size=10240,
        in_channels=3, rms_norm_eps=1e-5, attention_bias=True, hidden_act="silu")
    if limit is not None:
        vision["swiglu_limit"] = limit
    config = dict(model_type=model_type, text_config=dict(hidden_size=width), vision_config=vision)
    # Zero-filled contiguous views (avoids NumPy's slow 0-stride broadcast concatenate path).
    shapes = gate.shapes(width)
    zero_buf = np.zeros(max(int(np.prod(shape)) for shape in shapes.values()), np.uint16)
    tensors = {name: zero_buf[:int(np.prod(shape))].reshape(shape) for name, shape in shapes.items()}
    assert len(tensors) == 347
    spec, blob = gate.pack_spec(config, tensors)
    assert (spec.output_width, spec.merger_width, spec.max_tokens, spec.geometry_reserved) == (width, width, tokens, reserved)
    assert spec.weight_bytes == len(blob)
    assert max(gate.GRIDS) >= tokens and gate.GRIDS[tokens][0] * gate.GRIDS[tokens][1] == tokens * 4
    other = "glm_loop" if model_type == "glm5_next" else "glm5_next"
    with pytest.raises(ValueError):
        gate.pack_spec(dict(config, model_type=other), tensors)
    with pytest.raises(ValueError):
        gate.pack_spec(config, dict(tensors, extra=tensors["downsample.bias"]))


def test_glm_bf16_relative_floor_preserves_strict_merger_miss():
    gate = load_gate()
    floor = dict(relative_l2=0.35, mean_cosine=0.9968, worst_cosine=0.13, **{"pass": False})
    native = dict(relative_l2=0.20, mean_cosine=0.9987, worst_cosine=0.38, **{"pass": False})
    calibrated = gate.calibrated_metrics(native, floor, "16")
    assert calibrated["pass"] and not calibrated["strict_pass"]
    merger = gate.calibrated_metrics(native, floor, "26")
    assert merger["pass"] and not merger["strict_pass"]
    for changed in (dict(relative_l2=0.353), dict(mean_cosine=0.9967), dict(worst_cosine=0.128)):
        assert not gate.calibrated_metrics(dict(native, **changed), floor, "16")["pass"]


def test_glm_pointwise_kernels_cover_capped_grid_tail():
    import re
    source = (ROOT / "native/shared/cuda/vision_glm.cuh").read_text()
    for name in ("glm_rgb_patches", "glm_bias", "glm_conv_gather"):
        body = re.search(r"__global__ void " + name + r"\(.*?(?=\n(?:__global__|//|int encode_glm))", source, re.S).group()
        # The temporal kernel maps its loop counter to a separate output index.
        loop = re.compile(
            r"for\(size_t (\w+)=size_t\(blockIdx\.x\)\*blockDim\.x\+threadIdx\.x;"
            r"\1<\w+;\1\+=size_t\(gridDim\.x\)\*blockDim\.x\)"
        )
        assert loop.search(re.sub(r"\s*([=;+<*])\s*", r"\1", body)), name
    assert "namespace {" not in source, "included inside the shared owner's anonymous namespace"


def test_glm_g1_reads_actual_nested_processor(tmp_path):
    pytest.importorskip("PIL")
    import json
    path = ROOT / "scripts/qualify/media/preprocess-goldens.py"
    spec = importlib.util.spec_from_file_location("preprocess_goldens_glm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": {}}))
    changed = dict(module.glm_processor_config(tmp_path), min_image_tokens=32, max_image_tokens=1024)
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": changed,
        "video_processor": {"patch_size": 99}}))
    assert module.glm_processor_config(tmp_path) == changed
    for invalid in ({}, {"image_processor": []}, {"image_processor": {"patch_size": 16}}):
        (tmp_path / "processor_config.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            module.glm_processor_config(tmp_path)


def test_glm_memory_diagnostics_do_not_change_cuda_state():
    source = (ROOT / "rust/crates/cuteafd-ffi/src/memory_ledger.rs").read_text()
    binding = source.split("fn loaded_cuda_runtime()", 1)[1].split("fn cuda_pool_snapshot", 1)[0]
    assert "RTLD_NOLOAD" in binding and "2 | 0x4" in binding
    query = source.split("pub fn current_cuda_memory_snapshot()", 1)[1].split("pub fn device_memory", 1)[0]
    for symbol in ("cudaGetDevice", "cudaMemGetInfo", "cudaDeviceGetMemPool", "cudaMemPoolGetAttribute"):
        assert symbol in query
    for forbidden in ("cudaSetDevice", "cudaDeviceSynchronize", "cudaStreamSynchronize",
                      "cudaMemPoolTrimTo", "cudaMalloc", "cudaFree"):
        assert forbidden not in query
    assert "serde_json::Value::Null" in query
    serving = (ROOT / "rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/serve.rs").read_text()
    idle = serving.split("fn extend_stats(", 1)[1].split("fn supports_verify_timing(", 1)[0]
    assert idle.index("if idle") < idle.index("current_cuda_memory_snapshot()")
    assert '"first_prefill_boundaries"' in idle
    assert "first_prefill_sample(&self.first_prefill_seen" in serving
    assert "media encoder preparation precedes this boundary" in serving


def test_blas_handle_diagnostics_log_only_after_successful_creation():
    owner = (ROOT / "native/shared/include/blas_owner.h").read_text()
    assert "pthread_getname_np" in owner and "SYS_gettid" in owner
    assert "thread_id=%ld thread_name=%s owner=%p" in owner
    assert 'if (status == CUBLAS_STATUS_SUCCESS) owner->log("create", tensor ? "lt" : "gemm")' in owner
    assert 'cuteafd_tag_check(CUTEAFD_MEMORY_KIND_WORKSPACE, allocation_owner)' in owner
    assert 'kind=workspace allocation_owner=%s' in owner
    assert "static thread_local" in owner
    bind = owner.split("inline cublasStatus_t bind_blas(", 1)[1]
    assert bind.index("cublasSetStream") < bind.index("cublasSetWorkspace")
    assert "cublasSetMathMode" in bind and "cublasSetAtomicsMode" in bind
    linear = (ROOT / "native/shared/cuda/linear.cu").read_text()
    assert "blas_workspace device=%d thread_id=%ld stream=%p bytes=%zu ptr=%p" in linear
    assert "constexpr size_t kLinearBlasWorkspace = 4 << 20" in linear
    assert "CUTEAFD_TRACK_ALLOC" in linear and "CUTEAFD_TRACK_FREE" in linear


def test_blas_borrowers_include_the_pool_header_directly():
    borrowers = [path for path in (ROOT / "native").rglob("*.cu")
                 if "cuteafd::borrow_blas(" in path.read_text()]
    assert borrowers
    for path in borrowers:
        assert '#include "blas_owner.h"' in path.read_text(), str(path.relative_to(ROOT))


def test_generic_linear_blas_remains_outside_serving():
    # A serving caller needs pre-Ready preparation and named pool/scratch owners.
    forbidden = (".linear_bf16(", "cuteafd_cuda_linear_bf16", "cuteafd_cuda_mla_scalar_qa_batched_norm_candidate_async",
                 "cuteafd_cuda_dspark_terminal_greedy_bf16_async")
    from daemon_sources import daemon_rs_files
    for path in daemon_rs_files(ROOT):
        source = path.read_text()
        assert not any(symbol in source for symbol in forbidden), str(path.relative_to(ROOT))


def test_glmf_blas_owners_follow_resolved_head_not_checkpoint_dtype():
    from daemon_sources import family_dir
    glmf = family_dir(ROOT, "glm5_flash")
    module = (glmf / "mod.rs").read_text()
    runtime = module.split("let blas_head = if fitq2 {", 1)[1].split("let mut inputs = build_glmf_admission_inputs(", 1)[0]
    assert "fitq2::runtime::blas_head(args, &self.view)" in runtime
    fitq = (glmf / "fitq2/runtime.rs").read_text().split("fn blas_head(", 1)[1].split("}", 1)[0]
    assert "fitq2::bf16_head(view)" in fitq
    assert "args.resolved_target_head().blas_head(bf16)" in fitq
    assert ('args.resolved_target_head().blas_head(core.get_weight("lm_head").is_none() '
            '&& !core.native.contains_key("lm_head") && representation.head == head::GlmfHeadFormat::Bf16)') in " ".join(runtime.split())
    layout = (ROOT / "rust/crates/cuteafd-loader-glm5-flash/src/plan/layout/glm5_flash.rs").read_text()
    assert layout.index("representation.head.resolve(") < layout.index("blas_head:")
    selection = layout.split("blas_head:", 1)[1].split("resident, workspace", 1)[0]
    assert 'core.get_weight("lm_head").is_some()' in selection
    assert "representation.head != resident::GlmfHeadFormat::Bf16" in selection
    engine = (ROOT / "rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/engine.rs").read_text()
    assert "native_head: head.bf16().is_none()" in engine
    assert "head: if shape.lead && !self.native_head" in engine
    draft = engine.split("pub fn draft_head(", 1)[1].split("/// Launches", 1)[0]
    packed = draft.split("packed @ GlmfHead::Packed", 1)[1]
    assert "TargetHead::Launch" in packed and "launch_packed(" in packed
    assert "rows, true, None, stream" in packed


def test_glm_text_cold_replay_uses_serving_decode_not_eager_scoring():
    scheduler = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/qwen/scheduler.rs").read_text()
    assert "let logits = if decode { score_appended(engine, &mut p.placement, chunk, cache.pool())? }" in scheduler
    source = (ROOT / "rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/serve.rs").read_text()
    score = source.split("fn score_device(", 1)[1].split("fn bms_pages(", 1)[0]
    text, media = score.split("if !has_media {", 1)[1].split("} else {", 1)
    assert "self.engine.verify_device(" in text and "chunk, false)?" in text
    assert "verify_media_device" not in text
    assert "self.engine.verify_media_device(" in media
    prefill_fn = source.split("fn prefill_device(", 1)[1].split("fn streamed_prefill_scoring(", 1)[0]
    assert "self.engine.prefill_draft_chunk(" in prefill_fn
    assert "media.as_ref(), draft_end)" in prefill_fn
    prefill = (ROOT / "rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/engine.rs").read_text().split(
        "pub fn prefill_draft_chunk(", 1)[1].split("/// Keep ordered", 1)[0]
    assert "self.prefill_units_draft_end(" in prefill and "false, true, media" in prefill
    engine = (ROOT / "rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/engine.rs").read_text()
    scoring = engine.split("pub fn verify_media_device(", 1)[1].split("fn decode_step(", 1)[0]
    assert "let has_media = !media.spans().is_empty();" in scoring
    assert "has_media.then_some(media), has_media)" in scoring, "media teacher-forced scoring remains eager"


def test_glm_serving_admits_and_precreates_all_reachable_workspaces():
    from daemon_sources import family_dir, shared_dir
    glmf = family_dir(ROOT, "glm5_flash")
    source = (glmf / "engine.rs").read_text()
    # Every workspace buffer comes from the loader's arithmetic, which the reserve charges: a lane's
    # own buffers over its GPU's shared temporaries.
    temporaries = source.split("fn temporaries(", 1)[1].split("fn lane(", 1)[0]
    assert "glmf_temporary_bytes(" in temporaries and "self.alloc(bytes.scratch, tag)" in temporaries
    assert 'let tag = Tag::workspace("glmf/temporaries")' in temporaries
    lane = source.split("fn lane(", 1)[1].split("/// ModelOpt NVFP4 dense MLPs", 1)[0]
    assert "glmf_lane_bytes(" in lane and "streams: [alloc(bytes.streams)?" in lane
    assert "fn workspace_reserve(" not in source
    prepare = source.split("pub fn prepare_serving_workspaces(", 1)[1].split("/// Capture the complete", 1)[0]
    for required in ("self.decode_workspace_of(rank)", "self.pipelined()", "self.prefill_waves",
                     "self.prefill_slots_of(rank, lanes)", "drafter.prepare_workspace()", "self.synchronize()"):
        assert required in prepare
    # Scoring borrows ordinary lazy prefill lanes; it has no startup-only owner.
    assert "pub fn prepare_scoring_prefill(" not in source
    # Retained handles are named owners, not a mixed per-workspace residual.
    graphs = (ROOT / "rust/crates/cuteafd-loader-glm5-flash/src/serving_capacity/glmf_graphs.rs").read_text()
    assert "WORKSPACE_RUNTIME_OVERHEAD_BYTES" not in graphs
    admission = (ROOT / "rust/crates/cuteafd-loader-glm5-flash/src/placement/families/glm5_flash/admission.rs").read_text()
    assert 'p::serving::blas_components("sm_120"' in admission
    search = (ROOT / "rust/crates/cuteafd-loader-placement/src/placement/planner/search.rs").read_text()
    solve = search.split("pub fn solve(", 1)[1]
    assert solve.index("recipe.prepare(&request)?") < solve.index("contract.add_driver_page_tables()")
    assert solve.index("contract.add_driver_page_tables()") < solve.index("apply_reserve_override(")
    module = (glmf / "mod.rs").read_text()
    opening = module.split("pub fn with_engine", 1)[1]
    inventory = opening.index("self.admission_inventory(")
    allocation = opening.index("TokenEmbedding::load_with(")
    assert opening.count("self.admission_inventory(") == 1
    assert inventory < opening.index("self.admit_candidate(")
    assert all(inventory < start < allocation for start in (
        match.start() for match in re.finditer(r"self\.admit_candidate\(", opening)))
    # Attach the admitted cache before first-use capture can run.
    startup = opening.index("let result = with_startup_graphs(")
    attach = opening.index("engine.configure_graph_cache(admitted_graphs)?")
    assert startup < attach < opening.index("|| body(engine)")
    assert opening.index("engine.prepare_serving_workspaces()") < startup
    assert startup < opening.index("|| body(engine)")
    assert "if args.serving_graph_policy.is_some()" in opening
    drafter = (shared_dir(ROOT) / "speculation/dflash.rs").read_text()
    from test_resolved_report_settings import production
    drafter_prod, _ = production(drafter)
    prepare = drafter_prod.split("pub fn prepare_workspace(", 1)[1].split("pub fn prime_remote(", 1)[0]
    assert "self.prime_remote()" in prepare
    prime, existing = drafter_prod.split("pub fn prime_remote(", 1)[1].split("fn workspace(", 1)
    assert "self.workspace(self.max_sequences)" in prime
    assert "if self.startup_primed.get() { return Ok(()); }" in prime
    assert "self.prime_metadata()?" in prime
    assert "self.reset_context(0, 0)?" in prime
    assert "DraftContext::Gqa(_) => TAP_ROWS," in prime
    assert "self.reset_context(slot, primed)?" in prime
    assert "self.discard_context(slot)?" in prime
    assert prime.index("self.prime_metadata()?") < prime.index("self.update(") < prime.index("self.draft_from_rank(")
    assert prime.index("self.prime_rank(false)?") < prime.index("split.peer.prime_remote()")
    assert prime.index("split.peer.prime_remote()") < prime.index("split.exchange.add(")
    assert prime.index("self.discard_context(slot)?") < prime.index("self.startup_primed.set(true)")
    assert "prepare_workspace()" not in existing
    assert "prepare_workspace()" not in drafter_prod.split("pub fn prepare_workspace(", 1)[0]
    assert 'if let Some(dspark::Drafter::RemoteDflash(draft))' in opening
    assert opening.index("draft.prime(&engine.embedding, engine.draft_head())?") < startup
