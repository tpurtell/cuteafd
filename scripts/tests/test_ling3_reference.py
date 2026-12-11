"""Ling-3.2-flash reference: real-release inventory, operator oracles, prefix invariance and switches."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.ling3 import sources

FIXTURE = ROOT / "scripts/tests/fixtures/ling3-inventory.json"


def test_sources_pins_well_formed():
    for revision in (sources.REVISION, sources.VLLM_REVISION, sources.SGLANG_REVISION):
        assert len(revision) == 40 and int(revision, 16) >= 0
    for digest in (sources.CONFIG_SHA256, sources.INDEX_SHA256, sources.MODELING_SHA256,
                   *sources.VLLM_FILES.values(), *sources.SGLANG_FILES.values()):
        assert len(digest) == 64 and int(digest, 16) >= 0
    assert sources.Numerics().as_dict() == {name: doc[0] for name, doc in sources.NUMERICS_DOC.items()}
    assert all(" L" in doc[2] or ".py:" in doc[2] for doc in sources.NUMERICS_DOC.values())
    # the L1b freeze (#514): the defaults are the values that matched the pinned backend
    assert sources.NUMERICS_FROZEN.startswith("L1b #514") and sources.POSITION_MODE == "vllm"
    assert sources.Numerics().as_dict() == {
        "swiglu_limit": "vllm", "kda_gate": "lower_bound", "kda_beta": "f32", "kda_conv_round": "bf16",
        "kda_l2_eps": 1e-6, "kda_qk_round": "bf16", "kda_onorm_eps": "config", "kda_onorm_gate": "sigmoid",
        "mla_norm_round": "f32", "rope_pairing": "interleaved", "rope_phase_round": "bf16",
        "mrope_layout": "video_rope", "mla_softmax_scale": "qk_head_dim", "mla_gate_input": "normed",
        "mla_gate_round": "bf16", "mtp_main_hidden": "final_norm", "mtp_concat": "embed_first"}
    assert sources.Numerics.parse(["kda_beta=bf16", "kda_l2_eps=1e-5"]) == sources.Numerics(kda_beta="bf16",
                                                                                           kda_l2_eps=1e-5)
    for bad in (["kda_beta=f16"], ["nope=1"], ["kda_l2_eps=-1"], ["kda_beta"]):
        with pytest.raises(ValueError):
            sources.Numerics.parse(bad)
    assert set(sources.POSITION_MODES) == {"hf", "vllm"}


def test_inventory_fixture_is_the_pinned_release():
    fixture = json.loads(FIXTURE.read_text())
    assert hashlib.sha256(fixture["config_json"].encode()).hexdigest() == sources.CONFIG_SHA256
    assert fixture["index_sha256"] == sources.INDEX_SHA256
    assert (fixture["tensors"], fixture["total_bytes"]) == (sources.TENSORS, sources.TOTAL_BYTES)


try:
    import torch
    from families.ling3 import golden, model, vision
except ImportError:  # pragma: no cover - host gate venv without torch
    torch = model = golden = vision = None

container = pytest.mark.container_torch


def _template(name):
    import re
    name = name.replace(".layers.72.", ".layers.MTP.")
    name = re.sub(r"\.layers\.\d+\.", ".layers.N.", name)
    name = re.sub(r"\.experts\.\d+\.", ".experts.E.", name)
    return re.sub(r"\.blocks\.\d+\.", ".blocks.B.", name)


def _real_config():
    return model.Config.parse(json.loads(json.loads(FIXTURE.read_text())["config_json"]))


@container
def test_real_release_inventory_shapes_and_layer_pattern():
    fixture = json.loads(FIXTURE.read_text())
    c = _real_config()
    contract = golden.full_contract(c)
    names = sorted(contract)
    assert len(names) == fixture["tensors"]
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == fixture["names_sha256"]
    assert model.contract_bytes(contract) == fixture["total_bytes"]
    observed = fixture["header_templates"]
    unseen = set(fixture["templates_without_header"])
    checked = 0
    for name, (shape, dtype) in contract.items():
        template = _template(name)
        if template in unseen:
            continue
        assert [dtype, shape] in observed[template], name
        checked += 1
    assert checked > 200_000
    mla = [i for i in range(c.num_hidden_layers) if c.is_mla(i)]
    assert mla == [7, 15, 23, 31, 39, 47, 55, 63, 71] and c.num_hidden_layers - len(mla) == 63
    assert [i for i in range(73) if not c.is_moe(i)] == [0, 1, 2, 3]
    limited = [i for i in range(73) if c.swiglu_limits(i, "vllm") != (None, None)]
    assert limited == list(range(64, 72)) and c.swiglu_limits(64, "vllm") == (10.0, 10.0)
    assert c.swiglu_limits(64, "none") == (None, None) and c.swiglu_limits(72, "vllm") == (None, None)
    assert model.mrope_axes(c) == [1, 2] * 12 + [0] * 8


# --- tiny synthetic configuration ------------------------------------------------------------------

def _tiny_top(**text):
    raw = {
        "model_type": "bailing_hybrid", "num_hidden_layers": 8, "hidden_size": 32, "intermediate_size": 48,
        "first_k_dense_replace": 1, "moe_intermediate_size": 16, "num_experts_per_tok": 2, "num_attention_heads": 2,
        "q_lora_rank": 16, "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
        "num_experts": 8, "num_key_value_heads": 2, "rope_theta": 10000, "mrope_section": [2, 1, 1],
        "rms_norm_eps": 1e-6, "head_dim": 16, "vocab_size": 64, "router_dtype": "fp32",
        "moe_router_enable_expert_bias": True, "routed_scaling_factor": 2.5, "n_group": 4, "topk_group": 2,
        "score_function": "sigmoid", "moe_shared_expert_intermediate_size": 16, "layer_group_size": 4,
        "num_kv_heads_for_linear_attn": 0, "group_norm_size": 1, "short_conv_kernel_size": 4,
        "gated_attention_proj_granularity_type": "head_wise", "no_kda_lora": True, "use_kda_lora": False,
        "kda_safe_gate": True, "kda_lower_bound": -5, "norm_topk_prob": True, "max_position_embeddings": 4096,
        "expert_swiglu_limit_list": [0, 0, 0, 0, 0, 0, 0.5, 0.5],
        "share_expert_swiglu_limit_list": [0, 0, 0, 0, 0, 0, 0.5, 0.5],
    }
    raw.update(text)
    return {"model_type": "bailing_moe_v3_vl", "tie_word_embeddings": False, "text_config": raw,
            "quantization_config": {
                "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128],
                "modules_to_not_convert": ["lm_head", "model.visual", "model.word_embeddings", "linear_proj"]
                + [f"model.layers.{i}.attention.b_proj" for i in range(8)]
                + [f"model.layers.{i}.mlp.gate" for i in range(1, 8)]
                + ["model.layers.3.attention.g_proj", "model.layers.7.attention.g_proj"]},
            "vision_config": {"model_type": "qwen3_moe_vit", "depth": 2, "hidden_size": 16,
                              "hidden_act": "gelu_pytorch_tanh", "intermediate_size": 24, "num_heads": 2,
                              "in_channels": 3, "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
                              "out_hidden_size": 64, "num_position_embeddings": 16, "disable_merger_proj": True,
                              "deepstack_visual_indexes": []}}


def _tiny(**text):
    return model.Config.parse(_tiny_top(**text))


def _value(name, shape, generator):
    if name.endswith(("norm.weight", "layernorm.weight", "norm1.weight", "norm2.weight")):
        return 1 + 0.1 * torch.randn(shape, generator=generator)
    if name.endswith("A_log"):
        return torch.rand(shape, generator=generator) * 2
    if name.endswith("expert_bias"):
        return 0.05 * torch.randn(shape, generator=generator)
    if name.endswith("conv1d.weight"):
        return 0.5 * torch.randn(shape, generator=generator)
    return torch.randn(shape, generator=generator) / math.sqrt(shape[-1] if len(shape) > 1 else 4)


def _weights(c, index, seed=0):
    """F32 layer weights keyed like ``Checkpoint.layer`` (scales dropped, experts in a dict store)."""
    generator = torch.Generator().manual_seed(seed + index)
    prefix = f"model.layers.{index}."
    out = {}
    for name, (shape, _) in model.tensor_contract(c, index).items():
        if not name.endswith("weight_scale_inv"):
            out[name.removeprefix(prefix)] = _value(name, shape, generator)
    if c.is_moe(index):
        out["experts"] = model.DictExpertStore(out)
    return out


def _outer(c, seed=99):
    generator = torch.Generator().manual_seed(seed)
    return {name: _value(name, shape, generator) for name, (shape, _) in model.tensor_contract(c).items()}


# --- operators -------------------------------------------------------------------------------------

@container
def test_fp8_block_dequant_handles_partial_blocks():
    generator = torch.Generator().manual_seed(1)
    weight = (torch.randn(130, 200, generator=generator) * 4).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 2, generator=generator) + 0.5
    value = model.dequant_fp8(weight, scale)
    for r, col in ((0, 0), (127, 127), (128, 5), (3, 128), (129, 199)):
        assert value[r, col] == weight[r, col].float() * scale[r // 128, col // 128]
    with pytest.raises(ValueError):
        model.dequant_fp8(weight, scale[:1])


def _kda_case(length, heads=2, dim=16, seed=3):
    generator = torch.Generator().manual_seed(seed)
    q = model.l2_normalize(torch.randn(length, heads, dim, generator=generator)) * dim ** -0.5
    k = model.l2_normalize(torch.randn(length, heads, dim, generator=generator))
    v = torch.randn(length, heads, dim, generator=generator)
    g = model.kda_log_decay(torch.randn(length, heads, dim, generator=generator),
                            torch.randn(heads, dim, generator=generator), torch.rand(heads, generator=generator), -5.0)
    beta = torch.rand(length, heads, generator=generator)
    state = 0.1 * torch.randn(heads, dim, dim, generator=generator)
    return q, k, v, g, beta, state


@container
def test_kda_chunked_matches_token_recurrence_and_carries_state():
    q, k, v, g, beta, state = _kda_case(150)
    expected, expected_state = model.kda_recurrent(q, k, v, g, beta, state)
    actual, actual_state = model.kda_chunked(q, k, v, g, beta, state)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual_state, expected_state, rtol=1e-4, atol=1e-5)
    first, middle = model.kda_chunked(*(t[:64] for t in (q, k, v, g, beta)), state)
    rest, final = model.kda_chunked(*(t[64:] for t in (q, k, v, g, beta)), middle)
    torch.testing.assert_close(torch.cat((first, rest)), expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(final, expected_state, rtol=1e-4, atol=1e-5)


@container
def test_kda_recurrence_matches_b12x_lower_bound_oracle():
    from b12x.sequence.kda_prefill.reference import recurrent_kda
    generator = torch.Generator().manual_seed(5)
    length, heads, dim = 20, 2, 128
    raw_q, raw_k, v, raw_g = (torch.randn(length, heads, dim, generator=generator) for _ in range(4))
    raw_beta = torch.randn(length, heads, generator=generator)
    a_log, dt_bias = torch.rand(heads, generator=generator), torch.randn(heads, dim, generator=generator)
    oracle, oracle_state, _ = recurrent_kda(raw_q, raw_k, v, raw_g, raw_beta, a_log, dt_bias, lower_bound=-5.0,
                                            initial_state=torch.zeros(heads, dim, dim))
    q = model.l2_normalize(raw_q) * dim ** -0.5
    g = model.kda_log_decay(raw_g, dt_bias, a_log, -5.0)
    ours, state = model.kda_recurrent(q, model.l2_normalize(raw_k), v, g, model.kda_beta(raw_beta))
    torch.testing.assert_close(ours.to(torch.bfloat16), oracle, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state, oracle_state.transpose(-1, -2), rtol=1e-5, atol=1e-5)


@container
def test_kda_gate_is_the_lower_bounded_sigmoid():
    c = _tiny()
    w = _weights(c, 0)
    x = torch.randn(5, c.hidden_size, generator=torch.Generator().manual_seed(2))
    _, _, _, g, beta, _ = model.kda_inputs(x, w, c)
    raw = (x @ w["attention.f_proj.weight"].T).reshape(5, 2, 16)
    rate = w["attention.A_log"].exp()[None, :, None]
    expected = -5 * torch.sigmoid(rate * (raw + w["attention.dt_bias"].reshape(2, 16)))
    torch.testing.assert_close(g, expected)
    assert (g < 0).all() and (g >= -5).all()
    torch.testing.assert_close(beta, torch.sigmoid(x @ w["attention.b_proj.weight"].T))


@container
def test_short_conv_is_causal_depthwise_conv():
    generator = torch.Generator().manual_seed(4)
    x, weight = torch.randn(9, 6, generator=generator), torch.randn(6, 1, 4, generator=generator)
    expected = torch.nn.functional.conv1d(x.T[None], weight, padding=3, groups=6)[0, :, :9].T
    y, tail = model.short_conv(x, weight)
    torch.testing.assert_close(y, torch.nn.functional.silu(expected))
    head, mid = model.short_conv(x[:5], weight)
    rest, _ = model.short_conv(x[5:], weight, mid)
    torch.testing.assert_close(torch.cat((head, rest)), y)
    assert torch.equal(tail, x[-3:])


def _hf_video_rope_scores(q, k, positions, c):
    """Independent HF arithmetic: cat(freqs, freqs) per axis, apply_video_rope, de-interleave, rotate_half."""
    inv = model.inv_freq(c)
    freqs = positions.float()[:, :, None] * inv                       # [3, T, 32]
    emb = torch.cat((freqs, freqs), dim=-1)
    section = [c.mrope_section[0], c.mrope_section[1] + c.mrope_section[2]] * 2
    cos_parts, sin_parts, index = [], [], 0
    for i, sec in enumerate(section[::-1]):
        if i % 2 == 0:
            for j in range(sec):
                row = 1 if j % 2 == 0 else 2
                cos_parts.append(emb[row, :, index:index + 1].cos())
                sin_parts.append(emb[row, :, index:index + 1].sin())
                index += 1
        else:
            cos_parts.append(emb[0, :, index:index + sec].cos())
            sin_parts.append(emb[0, :, index:index + sec].sin())
            index += sec
    cos, sin = torch.cat(cos_parts, -1)[:, None], torch.cat(sin_parts, -1)[:, None]

    def apply(x):
        t, h, d = x.shape
        x = x.view(t, h, d // 2, 2).transpose(-1, -2).reshape(t, h, d)
        return x * cos + torch.cat((-x[..., d // 2:], x[..., :d // 2]), -1) * sin
    return torch.einsum("thd,shd->hts", apply(q), apply(k))


@container
def test_mrope_video_rope_layout_matches_hf_construction():
    c = _tiny(qk_rope_head_dim=64, mrope_section=[8, 12, 12])
    generator = torch.Generator().manual_seed(6)
    q, k = torch.randn(7, 2, 64, generator=generator), torch.randn(7, 2, 64, generator=generator)
    positions = torch.randint(-5, 40, (3, 7), generator=generator)
    # the HF construction is compared in F32; the frozen default rounds the table to BF16 as the backend does
    cos, sin = model.mrope_phase(positions, c, sources.Numerics(rope_phase_round="f32"))
    ours = torch.einsum("thd,shd->hts", model.rotate(q, cos, sin), model.rotate(k, cos, sin))
    torch.testing.assert_close(ours, _hf_video_rope_scores(q, k, positions, c), rtol=1e-5, atol=1e-5)
    text = torch.arange(7)
    for left, right in zip(model.mrope_phase(text, c), model.mrope_phase(text.expand(3, -1), c)):
        assert torch.equal(left, right)


@container
def test_media_positions_hf_and_vllm():
    # text(2) image(grid 1x4x6 -> 2x3 merged = 6 tokens) text(3)
    types = [0, 0] + [1] * 6 + [0] * 3
    hf = model.mrope_positions("hf", types, image_grids=[(1, 4, 6)])
    assert hf[:, :2].tolist() == [[0, 1]] * 3
    assert hf[0, 2:8].tolist() == [2] * 6
    assert hf[1, 2:8].tolist() == [2, 2, 2, 3, 3, 3] and hf[2, 2:8].tolist() == [2, 3, 4, 2, 3, 4]
    assert hf[:, 8:].tolist() == [[5, 6, 7]] * 3                        # start 2 + max(4, 6) // 2
    vl = model.mrope_positions("vllm", types, image_grids=[(1, 4, 6)])
    assert vl[0, 2:8].tolist() == [2] * 6                               # T = 2 * 0 + text 2 + start 0
    assert vl[1, 2:8].tolist() == [2, 2, 2, 3, 3, 3]                    # row - (2 - 1) // 2 + T
    assert vl[2, 2:8].tolist() == [1, 2, 3, 1, 2, 3]                    # col - (3 - 1) // 2 + T
    assert vl[:, 8:].tolist() == [[3, 4, 5]] * 3                        # max T + 1
    # video: 2 frames of 2x2 merged tokens separated by a timestamp token
    video = [0] + [2] * 4 + [0] + [2] * 4 + [0]
    hv = model.mrope_positions("hf", video, video_grids=[(2, 4, 4)])
    assert hv[0].tolist() == [0, 1, 1, 1, 1, 3, 4, 4, 4, 4, 6]
    vv = model.mrope_positions("vllm", video, video_grids=[(2, 4, 4)])
    assert vv[0].tolist() == [0, 1, 1, 1, 1, 2, 3, 3, 3, 3, 4]
    text = [0] * 9
    for mode in ("hf", "vllm"):
        assert torch.equal(model.mrope_positions(mode, text), model.text_positions(9))
    with pytest.raises(ValueError):
        model.mrope_positions("auto", text)
    with pytest.raises(ValueError):
        model.mrope_positions("hf", [0] + [1] * 5, image_grids=[(1, 4, 6)])


@container
def test_group_limited_router_matches_brute_force():
    c = _tiny()
    w = _weights(c, 2)
    x = torch.randn(40, c.hidden_size, generator=torch.Generator().manual_seed(7))
    ids, probs = model.route(x, w, c)
    scores = torch.sigmoid(x @ w["mlp.gate.weight"].T)
    choice = scores + w["mlp.gate.expert_bias"]
    for t in range(len(x)):
        groups = choice[t].view(4, 2).topk(2).values.sum(-1).topk(2).indices.tolist()
        allowed = [e for e in range(8) if e // 2 in groups]
        best = sorted(allowed, key=lambda e: -choice[t, e].item())[:2]
        assert sorted(ids[t].tolist()) == sorted(best)
        expected = scores[t, ids[t]] / scores[t, ids[t]].sum() * 2.5
        torch.testing.assert_close(probs[t], expected)


@container
def test_swiglu_limit_switch_and_moe_against_naive():
    c = _tiny()
    x = torch.randn(30, c.hidden_size, generator=torch.Generator().manual_seed(8)) * 4
    for index, limited in ((5, False), (6, True)):
        w = _weights(c, index)
        for mode in ("vllm", "none"):
            ids, probs = model.route(x, w, c)
            limit = 0.5 if (limited and mode == "vllm") else None
            expected = torch.zeros_like(x)
            for t in range(len(x)):
                for slot in range(2):
                    p = f"mlp.experts.{ids[t, slot].item()}."
                    expected[t] += probs[t, slot] * model.mlp(x[t:t + 1], w, p, limit)[0]
            expected += model.mlp(x, w, "mlp.shared_experts.", limit)
            numerics = sources.Numerics(swiglu_limit=mode)
            torch.testing.assert_close(model.moe(x, w, c, index, numerics), expected, rtol=1e-5, atol=1e-5)
    w = _weights(c, 6)
    assert not torch.allclose(model.moe(x, w, c, 6, sources.Numerics(swiglu_limit="vllm")),
                              model.moe(x, w, c, 6, sources.Numerics(swiglu_limit="none")))
    gate, up = torch.tensor([-3.0, 0.2, 20.0]), torch.tensor([30.0, -30.0, 2.0])
    assert torch.equal(model.swiglu(gate, up, 10.0),
                       torch.nn.functional.silu(gate).clamp(max=10.0) * up.clamp(-10.0, 10.0))
    with pytest.raises(ValueError):
        c.swiglu_limits(6, "gptoss")


@container
def test_gated_mla_matches_naive_causal_attention():
    c = _tiny()
    w = _weights(c, 3)
    x = torch.randn(140, c.hidden_size, generator=torch.Generator().manual_seed(9))
    positions = model.text_positions(140)
    q, k, v, gate = model.mla_qkv(x, w, c, *model.mrope_phase(positions, c))
    scores = torch.einsum("thd,shd->hts", q, k) * c.qk_head_dim ** -0.5
    scores = scores.masked_fill(torch.triu(torch.ones(140, 140, dtype=torch.bool), 1), float("-inf"))
    attended = torch.einsum("hts,shd->thd", scores.softmax(-1), v) * gate
    expected = attended.reshape(140, -1) @ w["attention.dense.weight"].T
    torch.testing.assert_close(model.mla_attention(x, w, c, positions), expected, rtol=1e-5, atol=1e-5)


def _run(c, tokens, seed=0):
    outer = _outer(c)
    hidden = torch.nn.functional.embedding(torch.tensor(tokens), outer[model.OUTER_NAMES[0]])
    for index in range(c.num_hidden_layers):
        hidden = model.layer_forward(hidden, _weights(c, index, seed), c, index)
    features = model.final_hidden(hidden, outer, c)
    return hidden, model.lm_head_logits(features, outer), outer


@container
def test_full_tiny_model_is_bitwise_prefix_invariant():
    if os.environ.get("ATEN_CPU_CAPABILITY") != "default":
        # ATen's SIMD sigmoid/exp round a vector's tail lanes differently from full vectors, so on CPU a
        # row's bits depend on the tensor length. The scalar kernels are length-independent, like CUDA's.
        name = f"{Path(__file__).resolve()}::test_full_tiny_model_is_bitwise_prefix_invariant"
        result = subprocess.run([sys.executable, "-m", "pytest", "--container-torch", "-q", "-p", "no:cacheprovider",
                                 name], env={**os.environ, "ATEN_CPU_CAPABILITY": "default"}, cwd=ROOT,
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
        return
    c = _tiny()
    tokens = torch.randint(0, c.vocab_size, (200,), generator=torch.Generator().manual_seed(10)).tolist()
    _, long_logits, _ = _run(c, tokens)
    _, short_logits, _ = _run(c, tokens[:130])
    assert torch.isfinite(long_logits).all()
    assert torch.equal(long_logits[:130], short_logits)


@container
def test_mtp_layer_reads_next_token_and_main_features():
    c = _tiny()
    tokens = torch.randint(0, c.vocab_size, (12,), generator=torch.Generator().manual_seed(11)).tolist()
    hidden, logits, outer = _run(c, tokens)
    w = _weights(c, c.mtp_index)
    assert c.is_mla(c.mtp_index) and c.is_moe(c.mtp_index)
    nxt = tokens[1:] + [0]
    out, mtp_logits = model.mtp_forward(hidden, nxt, w, outer, c)
    assert out.shape == hidden.shape and mtp_logits.shape == logits.shape
    changed = list(nxt)
    changed[5] = (changed[5] + 1) % c.vocab_size
    _, other = model.mtp_forward(hidden, changed, w, outer, c)
    assert torch.equal(other[:5], mtp_logits[:5]) and not torch.equal(other[5], mtp_logits[5])
    for switch in ({"mtp_main_hidden": "pre_norm"}, {"mtp_concat": "hidden_first"}):
        _, moved = model.mtp_forward(hidden, nxt, w, outer, c, numerics=sources.Numerics(**switch))
        assert not torch.allclose(moved, mtp_logits), switch
    with pytest.raises(ValueError):
        model.layer_forward(hidden, w, c, c.mtp_index)


@container
def test_vision_tower_geometry_and_per_image_attention():
    c = _tiny()
    generator = torch.Generator().manual_seed(12)
    w = {name: _value(name, shape, generator) for name, (shape, _) in vision.contract(c.vision, 32).items()}
    table = w[vision.PREFIX + "pos_embed.weight"]
    native = vision.position_embeddings(table, [[1, 4, 4]], 2)
    expected = table.view(1, 2, 2, 2, 2, -1).permute(0, 1, 3, 2, 4, 5).reshape(16, -1)
    assert torch.equal(native, expected)
    grids = [[1, 4, 6], [2, 2, 4]]
    patches = [t * h * w_ for t, h, w_ in grids]
    pixels = torch.randn(sum(patches), 3 * 2 * 2 * 2, generator=generator)
    joint = vision.image_features(w, pixels, grids, c.vision)
    assert [tuple(f.shape) for f in joint] == [(6, 32), (4, 32)]
    alone = vision.image_features(w, pixels[:patches[0]], grids[:1], c.vision)
    torch.testing.assert_close(alone[0], joint[0], rtol=1e-5, atol=1e-5)
    cos, sin = vision.rotary([[1, 2, 2]], 8, 2, "cpu")
    assert cos.shape == (4, 1, 8) and torch.equal(cos[0], torch.ones(1, 8))


def _write_snapshot(folder, c, top):
    from safetensors.torch import save_file
    folder.mkdir()
    generator = torch.Generator().manual_seed(13)
    tensors = {}
    for name, (shape, dtype) in golden.full_contract(c).items():
        if dtype == "F8_E4M3":
            tensors[name] = (torch.randn(shape, generator=generator) * 3).to(torch.float8_e4m3fn)
        elif name.endswith("weight_scale_inv"):
            tensors[name] = torch.rand(shape, generator=generator) + 0.5
        else:
            tensors[name] = _value(name, shape, generator).to(torch.float32 if dtype == "F32" else torch.bfloat16)
    save_file(tensors, str(folder / "model-00001-of-00001.safetensors"))
    (folder / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {name: "model-00001-of-00001.safetensors" for name in tensors}}))
    (folder / "config.json").write_text(json.dumps(top))
    return tensors


@container
def test_checkpoint_reads_fp8_and_family_checks_inventory(tmp_path, monkeypatch):
    top = _tiny_top()
    c = model.Config.parse(top)
    snapshot = tmp_path / ("0" * 40)
    tensors = _write_snapshot(snapshot, c, top)
    monkeypatch.setattr(sources, "REVISION", snapshot.name)
    monkeypatch.setattr(sources, "CONFIG_SHA256", hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest())
    monkeypatch.setattr(sources, "INDEX_SHA256",
                        hashlib.sha256((snapshot / "model.safetensors.index.json").read_bytes()).hexdigest())
    family = golden.Family(snapshot, "cpu")
    assert family.check_all() == len(tensors)
    name = "model.layers.2.mlp.experts.3.up_proj"
    expected = model.dequant_fp8(tensors[name + ".weight"], tensors[name + ".weight_scale_inv"])
    layer = family.load_layer(2)["weights"]
    assert torch.equal(layer["experts"].get(3, "cpu")[1], expected)
    assert torch.equal(layer["attention.b_proj.weight"], tensors["model.layers.2.attention.b_proj.weight"].float())
    assert torch.equal(layer["attention.q_proj.weight"],
                       model.dequant_fp8(tensors["model.layers.2.attention.q_proj.weight"],
                                         tensors["model.layers.2.attention.q_proj.weight_scale_inv"]))
    hidden = family.embed([1, 2, 3])
    out, _, _ = family.forward(family.load_layer(0), 0, hidden, {})
    assert out.shape == (1, 3, c.hidden_size) and torch.isfinite(out).all()
    family.load_final()
    assert family.final(out[0]).shape == (3, c.vocab_size)
    extra = dict(json.loads((snapshot / "model.safetensors.index.json").read_text()))
    extra["weight_map"]["model.layers.0.attention.unexpected"] = "model-00001-of-00001.safetensors"
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(extra))
    with pytest.raises(ValueError):
        golden.Family(snapshot, "cpu")


@container
def test_config_refuses_unsupported_variants():
    for change in ({"no_kda_lora": False}, {"gated_attention_proj_granularity_type": "element_wise"},
                   {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, {"mrope_section": [2, 2, 0]}):
        with pytest.raises(ValueError):
            _tiny(**change)


@container
@pytest.mark.installed_checkpoint
@pytest.mark.skipif(not os.environ.get("CUTEAFD_LING3_SNAPSHOT"), reason="set CUTEAFD_LING3_SNAPSHOT to the pinned snapshot")
def test_installed_snapshot_headers_match_the_contract():
    family = golden.Family(Path(os.environ["CUTEAFD_LING3_SNAPSHOT"]), "cpu")
    assert family.check_all() == sources.TENSORS


ALTERNATIVES = {"swiglu_limit": "none", "kda_gate": "softplus", "kda_beta": "bf16", "kda_conv_round": "f32",
                "kda_l2_eps": 1e-3, "kda_qk_round": "f32", "rope_phase_round": "f32", "kda_onorm_eps": 1e-2, "kda_onorm_gate": "silu", "mla_norm_round": "bf16",
                "rope_pairing": "half", "mrope_layout": "sections", "mla_softmax_scale": 0.05,
                "mla_gate_input": "residual", "mla_gate_round": "f32"}


@container
@pytest.mark.parametrize("name", sorted(ALTERNATIVES))
def test_every_numerics_switch_moves_the_value_it_governs(name):
    assert set(ALTERNATIVES) | {"mtp_main_hidden", "mtp_concat"} == set(sources.NUMERICS_DOC)
    c = _tiny()
    index = 6 if name == "swiglu_limit" else 7 if name.startswith(("mla", "rope", "mrope")) else 5
    w = _weights(c, index)
    x = torch.randn(40, c.hidden_size, generator=torch.Generator().manual_seed(14)) * 3
    # Media positions (T, H, W differ) so the rotary layout switches are observable.
    positions = model.mrope_positions("vllm", [0] * 4 + [1] * 32 + [0] * 4, image_grids=[(1, 8, 16)])
    base = model.layer_forward(x, w, c, index, positions)
    moved = model.layer_forward(x, w, c, index, positions, numerics=sources.Numerics(**{name: ALTERNATIVES[name]}))
    assert torch.isfinite(moved).all() and not torch.allclose(moved, base), name


@container
def test_switch_semantics():
    c = _tiny()
    w = _weights(c, 1)
    x = torch.randn(9, c.hidden_size, generator=torch.Generator().manual_seed(15))
    beta = model.kda_inputs(x, w, c, numerics=sources.Numerics(kda_beta="bf16"))[4]
    assert torch.equal(beta, torch.sigmoid(x @ w["attention.b_proj.weight"].T).to(torch.bfloat16).float())
    g = model.kda_inputs(x, w, c, numerics=sources.Numerics(kda_gate="softplus"))[3]
    raw = (x @ w["attention.f_proj.weight"].T).reshape(9, 2, 16) + w["attention.dt_bias"].reshape(2, 16)
    torch.testing.assert_close(g, -w["attention.A_log"].exp()[:, None] * torch.nn.functional.softplus(raw))
    assert model.mrope_axes(c, "sections") == [0, 0, 1, 2] and model.mrope_axes(c) == [1, 2, 0, 0]
    cos, sin = model.mrope_phase(torch.arange(5), c, sources.Numerics(rope_pairing="half"))
    assert torch.equal(cos[:, 0, :4], cos[:, 0, 4:])
    assert model.mla_softmax_scale(c) == 16 ** -0.5


@container
def test_source_identity_binds_every_reference_module_the_forward_loads():
    import inspect
    pins = golden.expected_source_identity(numerics=sources.Numerics())
    digests = {value for value in pins.values() if isinstance(value, str)}
    roots = (ROOT / "python/reference", ROOT / "third_party/sparkinfer")
    used = set()
    for owner in (model, vision, golden):
        for value in vars(owner).values():
            module = value if inspect.ismodule(value) else inspect.getmodule(value)
            path = Path(getattr(module, "__file__", None) or "/").resolve()
            if any(path.is_relative_to(root) for root in roots) and path.suffix == ".py":
                used.add(path)
    assert {Path(p).resolve() for p in golden.arithmetic_files().values()} >= used
    for path in used:
        assert hashlib.sha256(path.read_bytes()).hexdigest() in digests, path


def _bench_tool(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts/bench" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@container
def test_finalizer_round_trip_preserves_nondefault_numerics():
    finalizer, packager = _bench_tool("finalize-fidelity-dataset"), _bench_tool("package-reference-only-fidelity")
    chosen = sources.Numerics(kda_beta="bf16", swiglu_limit="none", kda_l2_eps=1e-5)
    pins = golden.expected_source_identity(numerics=chosen)
    meta = {"source_pin": pins, "source_identity_provider": "families.ling3.golden"}
    expected = finalizer.expected_source_pins(meta)
    assert expected == pins and packager.validate_source_pins(pins, expected) == pins
    default = golden.expected_source_identity(numerics=sources.Numerics())
    assert default[golden.NUMERICS_PIN] != pins[golden.NUMERICS_PIN]
    with pytest.raises(ValueError, match="source pin identity differs"):
        packager.validate_source_pins(pins, default)
    with pytest.raises(ValueError):
        golden.expected_source_identity({})
    with pytest.raises(ValueError):
        golden.expected_source_identity({golden.NUMERICS_PIN: default[golden.NUMERICS_PIN]}, numerics=chosen)


@container
def test_official_arm_reaches_router_attention_and_head(monkeypatch):
    c = _tiny()
    w = _weights(c, 7)
    x = torch.randn(150, c.hidden_size, generator=torch.Generator().manual_seed(16))
    positions = model.text_positions(150)
    tiled = model.mla_attention(x, w, c, positions)
    calls = []

    def full(a, b, bias=None):
        calls.append(tuple(a.shape))
        return torch.nn.functional.linear(a, b, bias)
    monkeypatch.setattr(model, "linear", full)
    monkeypatch.setattr(model, "ATTENTION_TILED", False)
    untiled = model.mla_attention(x, w, c, positions)
    torch.testing.assert_close(untiled, tiled, rtol=1e-5, atol=1e-5)
    calls.clear()
    model.route(x, w, c)
    assert calls == [(150, c.hidden_size)]
    outer = _outer(c)
    calls.clear()
    model.lm_head_logits(x, outer, tiled=False)
    assert calls == [(150, c.hidden_size)]


@container
def test_recorded_numerics_round_trip_through_golden_meta(tmp_path):
    chosen = sources.Numerics(kda_beta="bf16", mla_softmax_scale=0.07, kda_l2_eps=1e-5)
    family = golden.Family.__new__(golden.Family)
    family.numerics = chosen
    meta = json.loads(json.dumps({**family.golden_meta(), "source_pin": family.provenance()}))
    assert golden.recorded_numerics(meta) == chosen
    for name, value in (("kda_beta", "f32"), ("kda_l2_eps", 1e-6)):
        bad = json.loads(json.dumps(meta))
        bad["open_decisions"]["numerics"][name] = value
        with pytest.raises(ValueError, match="digest"):
            golden.recorded_numerics(bad)
    missing = json.loads(json.dumps(meta))
    del missing["open_decisions"]["numerics"]["mtp_concat"]
    with pytest.raises(ValueError, match="full selected numerics"):
        golden.recorded_numerics(missing)
    invalid = json.loads(json.dumps(meta))
    invalid["open_decisions"]["numerics"]["kda_beta"] = "f16"
    with pytest.raises(ValueError):
        golden.recorded_numerics(invalid)
    pin = json.loads(json.dumps(meta))
    pin["source_pin"][golden.NUMERICS_PIN] = golden.numerics_digest(sources.Numerics())
    with pytest.raises(ValueError, match="digest"):
        golden.recorded_numerics(pin)


@container
def test_reference_defaults_to_f32_rounding_points_and_says_so(monkeypatch):
    from fidelity_windows import validate_public_metadata
    chosen = sources.Numerics.parse(golden.REFERENCE_NUMERICS)
    assert {n: getattr(chosen, n) for n in golden.ROUNDING_POINTS} == dict.fromkeys(golden.ROUNDING_POINTS, "f32")
    others = lambda n: {k: v for k, v in n.as_dict().items() if k not in golden.ROUNDING_POINTS}
    assert others(chosen) == others(sources.Numerics())
    assert sources.Numerics.parse([*golden.REFERENCE_NUMERICS, "kda_qk_round=bf16"]).kda_qk_round == "bf16"
    monkeypatch.setenv("CUTEAFD_REFERENCE_HARNESS_COMMIT", "a" * 40)
    family = golden.Family.__new__(golden.Family)
    family.numerics = chosen
    definition = family.golden_meta()["reference_definition"]
    assert definition["rounding_points"] == dict.fromkeys(golden.ROUNDING_POINTS, "f32")
    assert definition["tile_geometry"]["linear_rows"] == 128 and definition["harness_commit"] == "a" * 40
    assert definition["statement"].startswith("Deliberately F32") and "option B" in definition["statement"]
    validate_public_metadata(definition)
    assert definition["bf16_rounding_points"] == []
    kept = golden.reference_definition(sources.Numerics())
    assert kept["bf16_rounding_points"] == list(golden.ROUNDING_POINTS)
    assert kept["statement"].startswith("All four official BF16 rounding points kept")
    mixed = golden.reference_definition(sources.Numerics.parse([*golden.REFERENCE_NUMERICS, "mla_gate_round=bf16"]))
    assert mixed["bf16_rounding_points"] == ["mla_gate_round"]
    assert mixed["statement"].startswith("Mixed rounding points: mla_gate_round round to BF16")
    assert "Deliberately F32" not in mixed["statement"] and "All four" not in mixed["statement"]
    for value in (kept, mixed):
        validate_public_metadata(value)


@container
def test_golden_meta_records_the_packager_root_arithmetic():
    family = golden.Family.__new__(golden.Family)
    family.numerics = sources.Numerics()
    assert family.golden_meta()["root_arithmetic"] == sources.ROOT_ARITHMETIC
