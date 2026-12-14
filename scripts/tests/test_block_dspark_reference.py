"""The shared block oracle retains GLM math and honors dense tap/Markov semantics."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "python/reference/families/glm5_flash/dspark/reference.py"
GOLDEN = ROOT / "python/reference/families/qwen3_5/golden.py"
GLM_GOLDEN = ROOT / "python/reference/families/glm5_flash/golden.py"


def test_glm_golden_every_constructed_layer_enters_eval():
    tree = ast.parse(GLM_GOLDEN.read_text())
    allocations = [node for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and any(
                       isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                       and child.func.attr == "to_empty" for child in ast.walk(node))]
    assert len(allocations) == 2  # pinned-window and legacy prompt runners
    for node in allocations:
        assert isinstance(node.value, ast.Call)
        assert isinstance(node.value.func, ast.Attribute)
        assert node.value.func.attr == "eval"


@pytest.mark.container_torch
def test_glm_golden_eval_recurses_to_attention_on_cpu():
    torch = pytest.importorskip("torch")
    tree = ast.parse(GLM_GOLDEN.read_text())
    allocations = [node for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and any(
                       isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                       and child.func.attr == "to_empty" for child in ast.walk(node))]

    class Layer(torch.nn.Sequential):
        def to_empty(self, *, device):
            return self  # exercise runner mode transitions without requiring CUDA

    assert len(allocations) == 2
    for allocation in allocations:
        layer = Layer(torch.nn.Sequential(torch.nn.Dropout(0.1)))
        assert all(module.training for module in layer.modules())
        scope = {"layer": layer}
        exec(compile(ast.Module(body=[allocation], type_ignores=[]), str(GLM_GOLDEN), "exec"), scope)
        assert all(not module.training for module in scope["layer"].modules())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dense_tap_argument_keeps_projector_order():
    golden = load(GOLDEN, "dense_taps_golden")
    assert golden.parse_tap_layers("52,4,16,28,40") == [52, 4, 16, 28, 40]
    assert golden.parse_tap_layers("") == []
    for value in ("-1", "4,4"):
        with pytest.raises(argparse.ArgumentTypeError):
            golden.parse_tap_layers(value)


def test_live_chat_template_explicitly_requests_token_ids():
    source = ast.parse(ORACLE.read_text())
    calls = [node for node in ast.walk(source) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "apply_chat_template"]
    assert len(calls) == 2
    for call in calls:
        kwargs = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
        assert kwargs["return_dict"] is False
        assert kwargs["tokenize"] is True
        assert kwargs["enable_thinking"] is True


def test_reference_does_not_use_inherited_spec_generate():
    source = ast.parse(ORACLE.read_text())
    assert not any(isinstance(node, ast.Attribute) and node.attr == "spec_generate"
                   for node in ast.walk(source))
    body = next(node for node in ast.walk(source) if isinstance(node, ast.FunctionDef) and node.name == "body")
    assert "repeat_interleave" in ast.unparse(body)
    assert 'drafter.window is not None' in ORACLE.read_text()


@pytest.mark.container_torch
def test_markov_chain_confidence_and_dense_taps(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    oracle = load(ORACLE, "block_dspark_reference")
    drafter = object.__new__(oracle.Drafter)
    drafter.block, drafter.hidden = 2, 2
    drafter.head = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    drafter.w1 = torch.tensor([[0., 0.], [1., 0.], [0., 1.]])
    drafter.w2 = torch.tensor([[0., 0.], [0., 0.], [4., 0.]])
    drafter.conf_w = torch.tensor([1., 0., 2., 3.])
    drafter.conf_b = torch.tensor(-1.)
    hidden = torch.tensor([[0., 2.], [3., 0.]])
    tokens, confidence = drafter.heads_(1, hidden)
    assert tokens == [2, 0]  # second row uses W1[2], not W1[anchor=1]
    assert confidence == pytest.approx([torch.sigmoid(torch.tensor(1.)).item(),
                                       torch.sigmoid(torch.tensor(5.)).item()])
    values = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16)
    (tmp_path / "layer04.bin").write_bytes(values.view(torch.uint16).numpy().tobytes())
    assert torch.equal(oracle.golden_taps(tmp_path, [4], 2, "cpu", streams=1), values)
    streams = values[:, None].repeat(1, 4, 1)
    (tmp_path / "layer04.bin").write_bytes(streams.view(torch.uint16).numpy().tobytes())
    assert torch.equal(oracle.golden_taps(tmp_path, [4], 2, "cpu"), values)


@pytest.mark.container_torch
def test_scored_logits_offset_is_not_a_target_position(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    oracle = load(ORACLE, "block_dspark_scoring")
    (tmp_path / "meta.json").write_text(json.dumps({"logits_start": 3}))
    np.asarray([[0., 2.], [3., 0.]], dtype="<f4").tofile(tmp_path / "logits.bin")
    assert oracle.greedy_picks(tmp_path, 6, 2) == [-1, -1, -1, 1, 0, -1]


@pytest.mark.container_torch
@pytest.mark.parametrize("wrong_proposals", [False, True])
def test_live_replay_counts_bonus_and_discards_rejected_suffix(wrong_proposals):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from types import SimpleNamespace
    oracle = load(ORACLE, "live_block_reference")
    calls = []

    def evaluate(tokens, positions):
        calls.append(list(tokens))
        logits = torch.full((len(positions), 32), -100.)
        for row, position in enumerate(positions):
            logits[row, tokens[position] + 1] = 1.
        return torch.tensor(tokens)[:, None], logits

    drafter = SimpleNamespace(block=3, window=None, device="cpu")
    drafter.context = lambda taps, positions: taps
    drafter.body = lambda anchor, position, context: anchor
    drafter.heads_ = lambda anchor, hidden: ([anchor + 1, anchor + (9 if wrong_proposals else 2), anchor + 3], [])
    result = oracle.live_decode(drafter, evaluate, [0, 1], 8, set())
    assert result["tokens"] == list(range(2, 10))
    assert sum(result["accepted_lengths"]) == 8
    assert result["spec_accept_length"] == 8 / result["spec_verify_ct"]
    assert result["accepted_lengths"] == ([2, 2, 2, 2] if wrong_proposals else [4, 4])
    assert all(call[:2] == [0, 1] for call in calls)
    stopped = oracle.live_decode(drafter, evaluate, [0, 1], 8, {4})
    assert stopped["tokens"] == [2, 3, 4]
    assert sum(stopped["accepted_lengths"]) == 3
    single = oracle.live_decode(drafter, evaluate, [0, 1], 1, set())
    assert single["tokens"] == [2]
    assert single["spec_accept_length"] == 1


@pytest.mark.container_torch
def test_gqa_block_and_yarn_match_bundled_attention():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    oracle = load(ORACLE, "block_dspark_yarn")
    drafter = object.__new__(oracle.Drafter)
    drafter.device = "cpu"
    drafter.cfg = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
                       num_key_value_heads=1, head_dim=4, rope_parameters=dict(rope_type="yarn", rope_theta=10000.,
                       factor=32., original_max_position_embeddings=8192, beta_fast=32., beta_slow=1.))
    drafter.rope_config = drafter.cfg["rope_parameters"]
    x = torch.arange(24).reshape(3, 2, 4).to(torch.bfloat16) / 10
    positions = torch.tensor([0, 8192, 262143])
    rotary = Qwen3RotaryEmbedding(Qwen3Config(**drafter.cfg))
    cos, sin = rotary(x[None, :, 0], positions[None])
    expected = x * cos[0, :, None] + torch.cat([-x[..., 2:], x[..., :2]], -1) * sin[0, :, None]
    assert torch.equal(drafter.rotary(x, positions), expected)


def test_lithos_parity_fixture_uses_native_config_and_explicit_context_only_window():
    source = ORACLE.read_text()
    tree = ast.parse(source)
    assert '"Qwen3DSparkModel"' in source
    assert '"--context-window"' in source and '"--kv-cache"' in source
    assert '"--fixture-rows"' in source
    assert 'drafter.window = args.context_window' in source
    assert 'drafter.causal =' not in source
    def method(name):
        return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    assert 'self.attention_mask(position, n_ctx)' in ast.unparse(method("body"))
    assert 'self.causal' in ast.unparse(method("attention_mask"))


def test_checkpoint_window_reaches_every_block_attention_entrypoint():
    source = (ROOT / "native/families/glm5_flash/cuda/glmf_dspark.cu").read_text()
    # All nine C ABI reader symbols must forward the checkpoint window to
    # their shared implementation, which passes it through to native attention.
    for reader in ("glmf_dspark_attention", "block_dspark_attention", "block_dspark_attention_paged"):
        for suffix, layout in (("", "Bf16"), ("_fp8", "Fp8"), ("_i8", "I8")):
            body = source.split(f'extern "C" int32_t cuteafd_{reader}{suffix}(', 1)[1].split("}", 1)[0]
            args = body.split(f"return {reader}<RingFormat::{layout}>(", 1)[1]
            assert "max_keys, window, causal" in " ".join(args.split())
        implementation = source.split(f"static int32_t {reader}(", 1)[1].split("\n}", 1)[0]
        args = implementation.split("return cuteafd::draft_attention::launch(", 1)[1]
        assert "max_keys, window, causal != 0" in " ".join(args.split())
    runtime = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/speculation/block_dspark.rs").read_text()
    calls = runtime.split(".block_dspark_attention(")[1:] + runtime.split(".block_dspark_attention_paged(")[1:]
    assert len(calls) == 3  # TP2 partial, paged full, window ring
    for call in calls:
        assert "c.window.unwrap_or(0)" in call.split("?;", 1)[0]


@pytest.mark.container_torch
@pytest.mark.parametrize("window,position", [(17, 2500), (2048, 2500), (3072, 8192)])
def test_reference_block_mask_is_query_relative(window, position):
    torch = pytest.importorskip("torch")
    # body()'s mask, without loading any weights.
    spec = importlib.util.spec_from_file_location("block_dspark_reference_mask_under_test", ORACLE)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    from types import SimpleNamespace
    drafter = SimpleNamespace(block=8, window=window, causal=True, device="cpu")
    mask = reference.Drafter.attention_mask(drafter, position, window)
    keys = torch.arange(position - window, position + 8)
    queries = torch.arange(position, position + 8)
    expected = (keys[None] > queries[:, None] - window) & (keys[None] <= queries[:, None])
    assert torch.equal(mask, expected)
    assert torch.all(mask.sum(-1) == window)
