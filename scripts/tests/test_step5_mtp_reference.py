"""Pinned Step-5 native predictor wiring; CPU-only, optional Torch math."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "python/reference/families/step5/mtp.py"
spec = importlib.util.spec_from_file_location("step5_mtp_reference", PATH)
mtp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mtp)


def test_mtp_runtime_gates_coordinator_checkpoint_headers_on_admitted_depth():
    serve = (PATH.parents[4] / "rust/crates/cuteafd-family-step5/src/families/step5/serve.rs").read_text()
    backend = serve.split("fn with_backend<T>(", 1)[1].split("pub async fn", 1)[0]
    selected = backend.index("let view = args.attention.selected_view.clone()")
    validated = backend.index("args.attention.validate_view(&view)?;", selected)
    opened = backend.index(
        "cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_step5::FAMILIES, &view, false, args.mtp > 0)?",
        validated,
    )
    assert selected < validated < opened


def test_mtp_shared_arena_target_history_and_logits_retire_before_prefill_draft():
    root = PATH.parents[4]
    backend = (root / "rust/crates/cuteafd-family-step5/src/families/step5/backend.rs").read_text()
    scheduler = (root / "rust/crates/cuteafd-daemon-shared/src/shared/qwen/scheduler.rs").read_text()

    def ordered(source, *events):
        cursor = 0
        for event in events:
            cursor = source.index(event, cursor) + len(event)

    execute = backend.split("    fn execute(", 1)[1].split("    fn immediate(", 1)[0]
    ordered(execute, "self.execution.enqueue(", "self.execution.terminal_output()?",
            "cache.request_component(history, sequence.sequence)?",
            "super::mtp::slice(output,", "cuda_f32_to_bf16_async(source, destination,",
            "head.device_logits_on(input, rows, meta.stream)", "Ok((step, logits))")
    immediate = backend.split("    fn immediate(", 1)[1].split("impl Drop", 1)[0]
    ordered(immediate, "self.execute(", "step.publish_wave(&mut accepted)?", "Ok(logits)")
    prefill = backend.split("    fn prefill_device(", 1)[1].split("    fn verify_device(", 1)[0]
    ordered(prefill, "self.immediate(", "return Ok(None)", "Ok(Some(logits))")
    draft = backend.split("    fn prefill_draft(", 1)[1].split("    fn draft(", 1)[0]
    assert "mtp.prefill(" in draft

    # These consumers must remain in the final-chunk branch before the hook that
    # aliases target scratch, including retained prompt/probe rows and selection.
    dispatch = scheduler.split("let finished = round_packed(&mut prefills,", 1)[1]
    ordered(dispatch, "if group.len() > 1 {", "return prefill_group_with_kv_tier(",
            "group.iter_mut().map(|p|")
    chunk, committed = dispatch.split("group.iter_mut().map(|p|", 1)[1].split("p.commit_chunk(end, outcome)?;", 1)
    ordered(chunk, "engine.prefill_device(", "if end == p.tokens.len() {",
            "engine.guard_step_consumer(|| {",
            "p.prompt_row = Some(logits.row_host(", "probe::device_rows(",
            "selector.select(&logits, &batch)?",
            "p.first = Some(take(p.constraint.as_mut(), &selected[0])?);",
            "if effective_neural(neural, &p.job.probe) {", "engine.prefill_draft(")
    assert "p.ticket.prefill(" in committed


def test_singleton_packing_diagnostic_copy_is_test_only():
    root = PATH.parents[4]
    backend = (root / "rust/crates/cuteafd-family-step5/src/families/step5/backend.rs").read_text()
    guarded = backend.split("            #[cfg(test)]\n            if rows != 0", 1)[1].split("            if rows == 0", 1)[0]
    assert "kind == cuteafd_transport::ExpertV2SourceKind::Prefill" in guarded
    assert "copy_device_ordered(self.library," in guarded
    assert "input.residual.buffer, output, meta.rows * H * 4" in guarded
    # The direct cfg attribute removes the entire singleton-copy statement in
    # every non-test build, including release; there is no shipping runtime knob.
    assert "#[cfg(test)]\n    pub(super) fn diagnostic_packed_logits" in backend
    serve = (root / "rust/crates/cuteafd-family-step5/src/families/step5/serve.rs").read_text()
    fixture = serve.split("fn live_packed_prefill_matches_singletons_with_private_mtp", 1)[1]
    assert "args.full_prefill_logits = true" not in fixture
    assert "packing_non_inferior(delta_kl, delta_top1)" in fixture
    assert "exceeds official reference fidelity tier" not in fixture


def test_mtp_semantics_provenance_is_complete_and_fail_closed(tmp_path):
    assert mtp.VLLM_COMMIT == "dde9aca41cd3ccceb1ffa902933b6678a09c83ce"
    assert set(mtp.VLLM_SOURCES) == {"vllm/models/step5/nvidia/mtp.py",
        "vllm/models/step5/nvidia/model.py", "vllm/models/step5/nvidia/layernorm.py",
        "vllm/v1/spec_decode/step3p5.py", "vllm/model_executor/layers/logits_processor.py",
        "vllm/models/step5/nvidia/ops/attention_gate.py"}
    for name in mtp.VLLM_SOURCES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("wrong source")
    with pytest.raises(ValueError, match="differs"):
        mtp.provenance(tmp_path)


def test_mtp_teacher_shift_and_geometry():
    assert mtp.teacher_inputs([1, 2, 3], [10, 20, 30], [4, 5, 6]) == (
        [2, 3], [10, 20], [5, 6])
    with pytest.raises(ValueError, match="aligned"):
        mtp.teacher_inputs([1], [10], [4])
    for geometry in [dict(heads=3, groups=2), dict(dim=3), dict(window=0)]:
        with pytest.raises(ValueError, match="geometry"):
            mtp.Stage({}, **geometry)


def _fixture():
    torch = pytest.importorskip("torch")
    torch.manual_seed(274)
    h, heads, groups, dim, intermediate = 8, 4, 2, 4, 12
    shapes = {"enorm.weight": (h,), "hnorm.weight": (h,),
        "input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
        "transformer.shared_head.norm.weight": (h,),
        "eh_proj.weight": (h, 2*h), "self_attn.q_proj.weight": (heads*dim, h),
        "self_attn.k_proj.weight": (groups*dim, h),
        "self_attn.v_proj.weight": (groups*dim, h),
        "self_attn.q_norm.weight": (dim,), "self_attn.k_norm.weight": (dim,),
        "self_attn.g_proj.weight": (heads, h), "self_attn.o_proj.weight": (h, heads*dim),
        "mlp.gate_proj.weight": (intermediate, h), "mlp.up_proj.weight": (intermediate, h),
        "mlp.down_proj.weight": (h, intermediate),
        "transformer.shared_head.output.weight": (17, h)}
    weights = {name: torch.randn(shape)*.2 for name, shape in shapes.items()}
    weights = {name: value if len(value.shape)==1 else value.bfloat16().float()
               for name, value in weights.items()}
    embedding, hidden = torch.randn(7,h), torch.randn(7,h)
    positions = torch.arange(3, 10)
    angles = torch.randn(32,dim//2)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    kwargs = dict(heads=heads, groups=groups, dim=dim, window=3)
    return torch, weights, embedding, hidden, positions, cos, sin, kwargs


def test_mtp_checkpoint_binding_all_three_stages_and_native_precision():
    torch, weights, *_ = _fixture()
    native = {name: value if value.ndim == 1 else value.bfloat16()
              for name, value in weights.items()}
    config = {"model_type": "step5", "num_hidden_layers": 92,
        "num_nextn_predict_layers": 3, "norm_dtype": "float32",
        "fp32_residual_connection": True, "layer_types": ["sliding_attention"]*95,
        "hidden_size": 8, "num_attention_heads": 4, "num_attention_groups": 2,
        "head_dim": 4, "intermediate_size": 12, "vocab_size": 17,
        "sliding_window": 3, "rms_norm_eps": 1e-5, "swiglu_limits_shared": [7.0]*95}
    class Reader:
        def __init__(self, layer):
            self.prefix, self.seen = f"model.layers.{layer}.", []
        def get(self, name):
            assert name.startswith(self.prefix)
            self.seen.append(name)
            return native[name.removeprefix(self.prefix)]
    for stage in range(3):
        reader = Reader(92+stage)
        result = mtp.Stage.from_checkpoint(reader, {"text_config": config}, stage)
        assert len(reader.seen) == 17
        assert set(result.weights) == set(native)
        assert all(value.dtype == torch.float32 for value in result.weights.values())
        assert result.heads == 4 and result.groups == 2 and result.window == 3
    with pytest.raises(ValueError, match="configuration"):
        mtp.Stage.from_checkpoint(Reader(95), config, 3)
    native["enorm.weight"] = native["enorm.weight"].bfloat16()
    with pytest.raises(ValueError, match="shape/dtype"):
        mtp.Stage.from_checkpoint(Reader(92), config, 0)


def test_mtp_concat_narrows_before_zero_centered_norm_embedding_first():
    torch, weights, embedding, hidden, *_ = _fixture()
    actual = mtp.norm_concat(embedding, hidden, weights, 1e-5)
    def independent(x, weight):
        x = x.bfloat16().float()
        return (x * torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)
                * (1+weight)).bfloat16().float()
    expected = torch.cat([independent(embedding,weights["enorm.weight"]),
                          independent(hidden,weights["hnorm.weight"])],-1)
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, expected.flip(-1))


def test_mtp_stage_chunking_rollback_window_and_own_head():
    torch, weights, embedding, hidden, positions, cos, sin, kwargs = _fixture()
    full = mtp.Stage(weights, **kwargs)
    trace = {}
    expected_hidden, expected_logits = full.forward(embedding, hidden, positions, cos, sin, trace=trace)
    untraced = mtp.Stage(weights, **kwargs).forward(embedding, hidden, positions, cos, sin)
    assert torch.equal(untraced[0], expected_hidden)
    assert torch.equal(untraced[1], expected_logits)
    assert set(trace) == {"enorm", "hnorm", "concat", "eh", "input_norm", "qraw", "kraw",
                          "value", "query", "key", "attention", "gated", "attention_delta"}
    assert all(torch.equal(value, value.bfloat16().float()) for value in trace.values())
    assert torch.equal(trace["concat"], torch.cat((trace["enorm"], trace["hnorm"]), -1))
    chunks = mtp.Stage(weights, **kwargs)
    parts = [chunks.forward(embedding[i:i+1], hidden[i:i+1], positions[i:i+1], cos, sin)
             for i in range(len(positions))]
    # CPU F32 GEMMs may select a different reduction for one vs multiple rows.
    torch.testing.assert_close(torch.cat([x[0] for x in parts]), expected_hidden, atol=0, rtol=0)
    torch.testing.assert_close(torch.cat([x[1] for x in parts]), expected_logits, atol=2e-6, rtol=2e-6)
    assert chunks.cache[0].tolist() == [7,8,9]
    for x,y in zip(chunks.cache, full.cache):
        assert torch.equal(x,y)
    with pytest.raises(ValueError,match="rollback"):
        chunks.forward(embedding[-1:], hidden[-1:], positions[-1:], cos, sin)
    chunks.cache = None
    chunks.forward(embedding[:2],hidden[:2],positions[:2],cos,sin)
    snapshot = tuple(value.clone() for value in chunks.cache)
    result = chunks.forward(embedding[2:3],hidden[2:3],positions[2:3],cos,sin)
    chunks.cache = snapshot
    replay = chunks.forward(embedding[2:3],hidden[2:3],positions[2:3],cos,sin)
    assert all(torch.equal(x,y) for x,y in zip(result,replay))
    own = dict(weights)
    own["transformer.shared_head.output.weight"] = -weights["transformer.shared_head.output.weight"]
    stage = mtp.Stage(own,**kwargs)
    other_hidden, other_logits = stage.forward(embedding,hidden,positions,cos,sin)
    assert torch.equal(other_hidden,expected_hidden)
    assert torch.equal(other_logits,-expected_logits)
    assert stage.cache is not full.cache
    bf16_head = mtp.Stage(weights, head_dtype="bfloat16", **kwargs)
    rounded_hidden, rounded_logits = bf16_head.forward(embedding, hidden, positions, cos, sin)
    assert torch.equal(rounded_hidden, expected_hidden)
    assert torch.equal(rounded_logits, expected_logits.bfloat16().float())


def test_mtp_stage_positions_fail_before_cache_publication():
    torch, weights, embedding, hidden, positions, cos, sin, kwargs = _fixture()
    stage = mtp.Stage(weights,**kwargs)
    for bad in [positions.flip(0), positions-10, positions[None]]:
        with pytest.raises(ValueError,match="positions"):
            stage.forward(embedding,hidden,bad,cos,sin)
        assert stage.cache is None
