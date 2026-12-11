"""Dialect causality of the shared block oracle and the pinned Ergo dSpark wrapper (#530).

Configs are the read-only copies of the installed checkpoints that the loader tests
embed; no test reads a live checkpoint path.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.ergo import dspark  # noqa: E402

FIXTURES = ROOT / "rust/crates/cuteafd-loader/src/formats/block_dspark/fixtures"
CONFIGS = {
    "ergo": FIXTURES / "ergo-dspark-config.json",
    "inferact-k31": FIXTURES / "inferact-k31-dspark-config.json",
    "redhat-glmf": FIXTURES / "redhat-glmf-dspark-config.json",
    "qwen38": FIXTURES / "radixark-qwen38-dspark-config.json",
    "lithos": ROOT / "rust/crates/cuteafd-loader/src/families/kimi_k3/fixtures/lithos-dspark-config.json",
}
# SpecForge is always non-causal; Speculators keeps its declared sliding_window_non_causal.
CAUSAL = {"ergo": False, "inferact-k31": True, "redhat-glmf": True, "qwen38": False, "lithos": False}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(name):
    return json.loads(CONFIGS[name].read_text())


@pytest.fixture
def ergo():
    return dspark


def test_pinned_config_matches_the_installed_copy(ergo):
    import hashlib
    raw = CONFIGS["ergo"].read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ergo.CONFIG_SHA256
    cfg = json.loads(raw)
    ergo.check_config(cfg)
    assert (ergo.WINDOW, ergo.CAUSAL, ergo.TAPS) == (cfg["sliding_window"], False,
                                                     tuple(cfg["dflash_config"]["target_layer_ids"]))
    for key in ergo.ABSENT:
        assert key not in cfg


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(sliding_window_non_causal=False),
    lambda c: c.update(speculators_model_type="dspark"),
    lambda c: c.update(sliding_window=4096),
    lambda c: c.update(block_size=7),
    lambda c: c.update(layer_types=["full_attention"] * 5),
    lambda c: c["dflash_config"].update(target_layer_ids=[1, 16, 31, 46, 60]),
    lambda c: c["dflash_config"].update(mask_token_id=5),
    lambda c: c.pop("dflash_config"),
])
def test_config_check_refuses_any_semantic_change(ergo, mutate):
    cfg = config("ergo")
    mutate(cfg)
    with pytest.raises(ValueError):
        ergo.check_config(cfg)


def test_snapshot_check_requires_the_pinned_revision_and_bytes(ergo, tmp_path):
    raw = CONFIGS["ergo"].read_bytes()
    pinned = tmp_path / "models--Amazon-FMR--Ergo-dspark" / "snapshots" / ergo.REVISION
    pinned.mkdir(parents=True)
    (pinned / "config.json").write_bytes(raw)
    assert ergo.check_snapshot(pinned)["sliding_window"] == ergo.WINDOW
    other = pinned.parent / ("0" * 40)
    other.mkdir()
    (other / "config.json").write_bytes(raw)
    with pytest.raises(ValueError):
        ergo.check_snapshot(other)
    # Same value, other bytes: the pin is on the bytes, not only the parsed fields.
    respelled = raw.replace(b'"rms_norm_eps": 1e-12', b'"rms_norm_eps": 1.0e-12')
    assert respelled != raw and json.loads(respelled) == json.loads(raw)
    (pinned / "config.json").write_bytes(respelled)
    with pytest.raises(ValueError):
        ergo.check_snapshot(pinned)


@pytest.mark.parametrize("window", [96, 130, 32768])
def test_pinned_rule_is_the_kernel_lowest_bound(ergo, window):
    block = ergo.BLOCK
    for frontier in (0, window - 1, window, window + 1, 2 * window + 37):
        key_length = frontier + block
        for row in range(block):
            query = frontier + row
            lowest = frontier + row - window + 1
            for key in {0, max(0, lowest - 1), max(0, lowest), max(0, frontier - 1), frontier, frontier + block - 1}:
                if key >= key_length:
                    continue
                kernel = key >= frontier or key >= lowest
                assert ergo.visible(query, key, key_length, window) == kernel, (window, frontier, row, key)


@pytest.mark.container_torch
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_reference_causality_follows_the_dialect(name):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    oracle = load(ROOT / "python/reference/families/glm5_flash/dspark/reference.py", f"dialect_{name}")
    assert oracle.dialect_causal(config(name)) is CAUSAL[name]
    with pytest.raises(ValueError):
        oracle.dialect_causal({"architectures": ["Qwen3ForCausalLM"]})


@pytest.mark.container_torch
@pytest.mark.parametrize("window", [96, 130, 32768])
@pytest.mark.parametrize("block", [1, 8])
def test_shared_oracle_mask_equals_the_pinned_rule(ergo, window, block):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    oracle = load(ROOT / "python/reference/families/glm5_flash/dspark/reference.py", "ergo_mask_oracle")
    drafter = object.__new__(oracle.Drafter)
    drafter.block, drafter.window, drafter.causal, drafter.device = block, window, ergo.CAUSAL, "cpu"
    for frontier in (0, window - 1, window, window + 1, 2 * window + 37):
        # The whole history, and the reference's own window-truncated feed.
        for context in {frontier, min(frontier, window)}:
            actual = drafter.attention_mask(frontier, context)
            assert torch.equal(actual, ergo.pinned_mask(frontier, context, block, window)), (window, frontier, context)


@pytest.mark.container_torch
def test_tap_rows_round_to_nearest_even_in_projector_order(ergo):
    torch = pytest.importorskip("torch")
    hidden = ergo.CONFIG["hidden_size"]
    # 1 + 2^-8 is a BF16 tie: RNE keeps the even mantissa 1.0; 1 + 3 * 2^-8 rounds up.
    residuals = [torch.full((2, hidden), float(i), dtype=torch.float32) for i in range(5)]
    residuals[0][0, 0] = 1 + 2 ** -8
    residuals[0][0, 1] = 1 + 3 * 2 ** -8
    rows = ergo.tap_rows(residuals)
    assert rows.dtype == torch.bfloat16 and rows.shape == (2, 5 * hidden)
    assert rows[0, 0].item() == 1.0 and rows[0, 1].item() == 1 + 2 ** -6
    assert [rows[1, i * hidden].item() for i in range(5)] == [0.0, 1.0, 2.0, 3.0, 4.0]
    with pytest.raises(ValueError):
        ergo.tap_rows(residuals[:4])
    with pytest.raises(ValueError):
        ergo.tap_rows([r.bfloat16() for r in residuals])


def test_oracle_replay_args_are_dense_positions_only():
    """#530 drafter oracle: engine taps are one stream; no greedy scoring."""
    from types import SimpleNamespace

    cli = SimpleNamespace(taps="/t", device="cuda", kv_cache="bf16", positions="64:512:16", out="/o")
    replay = vars(dspark.replay_args(cli))
    assert replay == {"golden": "/t", "streams": 1, "device": "cuda", "kv_cache": "bf16", "score": None,
                      "positions": "64:512:16", "out": "/o"}


@pytest.mark.container_torch
def test_ergo_target_operands_cast_the_native_f32_embedding_and_keep_the_bf16_head(tmp_path):
    """Review #1482 B1: Ergo's target is tok_embeddings F32 and output BF16, not HF names."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from families.glm5_flash.dspark import reference as oracle

    embed = torch.tensor([[1.00390625, -2.5], [1.01171875, 3.0], [7.0, 0.5]], dtype=torch.float32)
    head = torch.tensor([[0.5, 1.0], [2.0, -1.0], [0.25, 4.0]], dtype=torch.bfloat16)
    safetensors.save_file({"tok_embeddings.weight": embed, "output.weight": head,
                           "layers.0.attention.wo.weight": head.clone()}, str(tmp_path / "model-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        name: "model-00001.safetensors" for name in ("tok_embeddings.weight", "output.weight",
                                                     "layers.0.attention.wo.weight")}}))
    names = dspark.target_names()
    assert names[:2] == ("tok_embeddings.weight", "output.weight") and names[2] == torch.float32
    got_embed, got_head = oracle.target_operands(tmp_path, names, "cpu")
    assert got_embed.dtype == torch.bfloat16 and torch.equal(got_embed, embed.to(torch.bfloat16))
    assert got_embed[0, 0].item() == 1.0  # halfway rounds to even, as the engine's cast
    assert got_head.dtype == torch.float32 and torch.equal(got_head, head.float())
    # The HF names are absent, and a native F32 embedding never passes as BF16.
    with pytest.raises(ValueError, match="expected one target embed_tokens.weight"):
        oracle.target_operands(tmp_path, oracle.HF_TARGET, "cpu")
    with pytest.raises(ValueError, match="must be native torch.bfloat16"):
        oracle.target_operands(tmp_path, ("tok_embeddings.weight", "output.weight", torch.bfloat16), "cpu")


def test_oracle_cli_refuses_an_unpinned_drafter(tmp_path):
    with pytest.raises(ValueError, match="is not Amazon-FMR/Ergo-dspark"):
        dspark.main(["--draft", str(tmp_path), "--taps", str(tmp_path), "--target", str(tmp_path),
                     "--positions", "1", "--out", str(tmp_path / "o")])


@pytest.mark.container_torch
def test_layer_major_writes_exits_in_the_engine_tap_layout(tmp_path):
    """#530 tap check: reference exits are [T, hidden] BF16 (round to nearest even) beside int32 tokens."""
    torch = pytest.importorskip("torch")
    import layer_major

    window = {"id": "w0", "tokens": [5, 6, 7]}
    hidden = torch.tensor([[[1.0, 1.00390625, -2.5], [1.01171875, 0.0, 3.0], [7.0, -1.0, 0.5]]])
    path = layer_major.write_exit(tmp_path, window, 16, hidden)
    assert path == tmp_path / "w0" / "layer16.bin"
    rows = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).view(3, 3)
    assert torch.equal(rows, hidden[0].to(torch.bfloat16))
    # 1.00390625 is halfway between BF16 1.0 and 1.0078125: round to even keeps 1.0.
    assert rows[0, 1].item() == 1.0 and rows[1, 0].item() == 1.015625
    tokens = torch.frombuffer(bytearray((tmp_path / "w0" / "tokens.bin").read_bytes()), dtype=torch.int32)
    assert tokens.tolist() == [5, 6, 7]
    assert not list(tmp_path.glob("w0/*.partial"))
    with pytest.raises(ValueError, match="has 2 rows for 3 tokens"):
        layer_major.write_exit(tmp_path, window, 17, hidden[:, :2])


@pytest.mark.container_torch
def test_reused_exit_folder_refuses_another_windows_tokens(tmp_path):
    """Review #1594 (1): a reused output folder never pairs new exits with an old window's
    tokens.bin; the same tokens are accepted and keep their file."""
    torch = pytest.importorskip("torch")
    import layer_major

    hidden = torch.zeros(1, 3, 4)
    layer_major.write_exit(tmp_path, {"id": "w0", "tokens": [5, 6, 7]}, 16, hidden)
    layer_major.write_exit(tmp_path, {"id": "w0", "tokens": [5, 6, 7]}, 17, hidden)
    with pytest.raises(ValueError, match="holds other tokens than window w0"):
        layer_major.write_exit(tmp_path, {"id": "w0", "tokens": [5, 6, 8]}, 31, hidden)
    assert not (tmp_path / "w0" / "layer31.bin").exists()
    assert (tmp_path / "w0" / "tokens.bin").read_bytes() == layer_major.exit_token_bytes({"tokens": [5, 6, 7]})


def test_resume_refuses_requested_exits_an_earlier_run_did_not_capture(tmp_path):
    """Review #1594 (2): exits requested for layers a previous run already completed must
    exist (beside matching tokens), or the resumed run refuses."""
    import layer_major

    windows = [{"id": "w0", "tokens": [1, 2]}, {"id": "w1", "tokens": [3, 4]}]
    for window in windows:
        folder = tmp_path / window["id"]
        folder.mkdir()
        (folder / "tokens.bin").write_bytes(layer_major.exit_token_bytes(window))
        (folder / "layer01.bin").write_bytes(b"\0" * 8)
    # Exit 1 was captured; exit 16 lies beyond the resume point and is produced later.
    layer_major.require_resumed_exits(tmp_path, windows, {1, 16}, completed=5)
    layer_major.require_resumed_exits(tmp_path, windows, set(), completed=63)
    with pytest.raises(ValueError, match="exit layer 2 of window w0 completed in an earlier run"):
        layer_major.require_resumed_exits(tmp_path, windows, {1, 2}, completed=5)
    (tmp_path / "w1" / "tokens.bin").write_bytes(layer_major.exit_token_bytes({"tokens": [3, 9]}))
    with pytest.raises(ValueError, match="holds other tokens than window w1"):
        layer_major.require_resumed_exits(tmp_path, windows, {1}, completed=5)
