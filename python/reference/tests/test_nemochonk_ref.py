"""Pure-CPU unit tests for the standalone Mistral 5 NemoChonk PyTorch reference model.

Covers BOTH Nano-95B-A7B and Flash-422B-A24B architectural features:
  1. Exact MXFP4 E2M1 + UE8M0 block-32 unpack/pack against Mistral's reference math.
  2. Exact Nano MXFP8 core weight conversion (`BF16` + `F32` `qscale_weight` -> E4M3 + UE8M0) & dynamic act quant.
  3. Exact ClampedReLU2 BF16 rounding point (`clamp_scale * tanh(x.float()/clamp_scale) -> bf16 -> relu^2`).
  4. 3-stream Wide Residual + `shortcut_moe_pos1` parallel-read equivalence (routed MoE before mixer == sequential).
  5. Rank-3 Householder GDP step-by-step recurrent decode vs WY chunked prefill parity, optional `lower_bound=-20.0`,
     and exact prefix-cache state snapshot/restore.
  6. DSA Sparse MQA + FP8 indexer + 528-byte FP8 KV cache + `sharing="full"` vs `sharing="shared"` parity.
  7. Latent MoE `NORMALIZED_SIGMOID` routing in `"score"` (Nano) vs `"logit"` (Flash) bias spaces + post-combine norm.
  8. End-to-end synthetic tiny Nano & Flash models (trunk + 3-step MoE MTP + Pixtral Vision GELU-tanh).
  9. Real downloaded checkpoint header-load verification (metadata-only, 0 bytes loaded) on BOTH
     `NemoChonk-Nano-95B-A7B-Preview` (60,861 keys) and `NemoChonk-Flash-422B-A24B-Preview` (77,432 keys),
     including live meta-device model binding verification proving ZERO unmapped or missing keys!
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from families.nemochonk.ops import _linear as _ref_linear  # noqa: E402
from families.nemochonk import (  # noqa: E402
    E2M1_VALUES,
    FP8_KV_ROW_BYTES,
    GDPAttention,
    LatentShortcutMoE,
    NemoChonkConfig,
    NemoChonkForCausalLM,
    NemoChonkForConditionalGeneration,
    NemoChonkKVCache,
    MTPState,
    SparseMQAAttention,
    blocks_of_sublayers,
    causal_conv1d_silu,
    clamped_relu2,
    compute_gdp_log_decay,
    dense_mqa_attention,
    dequantize_fp8_kv_rows,
    dequantize_mxfp4_e8m0,
    dequantize_mxfp8_activations,
    dequantize_mxfp8_weight,
    gdp_chunked,
    gdp_recurrent,
    mxfp8_linear,
    mxfp8_scale_exponents,
    parse_hybrid_layer_pattern,
    quantize_activations_mxfp8,
    quantize_fp8_kv_rows,
    quantize_mxfp4_e8m0,
    quantize_weight_to_mxfp8,
    rms_norm,
    sigmoid_bias_routing,
    stable_topk_indices,
    verify_checkpoint_headers,
)


def _hf_snapshot(repo_dir: str) -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    snaps_root = hf_home / "hub" / repo_dir / "snapshots"
    if not snaps_root.is_dir():
        return None
    snaps = sorted(p for p in snaps_root.iterdir() if (p / "params.json").is_file())
    return snaps[-1] if snaps else None


def _tiny_params(
    *,
    variant: str,
    pattern: str = "M-M*EM*EM",
    sharing: str | None = None,
) -> dict:
    is_nano = variant == "nano"
    if sharing is None:
        # Mark first `*` as "full" and second `*` as "shared" if multiple `*` exist unless overridden
        parts = []
        seen_star = False
        for ch in pattern:
            if ch == "*":
                parts.append("full" if not seen_star else "full")
                seen_star = True
            else:
                parts.append("off")
        sharing = ",".join(parts)

    dim = 64
    raw: dict = {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": 256,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 128,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "nope": "nope",
        "dsa": {
            "topk": 4,
            "n_heads": 4 if is_nano else 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 6,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score" if is_nano else "logit",
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 32,
            "num_channels": 3,
            "image_size": 56,
            "max_image_size": 56,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True if is_nano else False,
            "dsa": {
                "topk": 4,
                "n_heads": 4 if is_nano else 8,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 8,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {
                "activation": "softplus",
                "lower_bound": None if is_nano else -20.0,
            },
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {
                    "init": 0.999,
                    "max_forget": 0.1,
                },
            },
        },
        "converted": {
            "PackMxfp4RoutedExperts": True,
        },
    }
    if is_nano:
        raw["quantization"] = {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        }
    return raw


def _init_random_model(model: NemoChonkForConditionalGeneration, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and "bias" not in name:
                param.copy_(1.0 + 0.05 * torch.randn(param.shape, generator=g).to(param.dtype))
            elif "bias" in name and "dt_bias" not in name and "router_biases" not in name:
                param.copy_(0.05 * torch.randn(param.shape, generator=g).to(param.dtype))
            elif "A_log" in name:
                param.copy_((-1.0 + 0.3 * torch.randn(param.shape, generator=g)).to(param.dtype))
            elif "dt_bias" in name:
                param.copy_((0.1 * torch.randn(param.shape, generator=g)).to(param.dtype))
            elif "retention_logit" in name:
                param.copy_((3.0 + 0.5 * torch.randn(param.shape, generator=g)).to(param.dtype))
            elif "write_logit" in name or "read_logit" in name:
                param.copy_((0.2 * torch.randn(param.shape, generator=g)).to(param.dtype))
            elif "router_biases" in name:
                param.copy_(0.3 * torch.randn(param.shape, generator=g, dtype=torch.float32))
            else:
                param.copy_((0.08 * torch.randn(param.shape, generator=g)).to(param.dtype))

        for name, buf in model.named_buffers():
            if name.endswith("qscale_weight"):
                # Positive power-of-two FP32 scales matching real Nano checkpoints
                exps = torch.randint(120, 127, buf.shape, generator=g, dtype=torch.int32)
                buf.copy_((exps << 23).view(torch.float32))
            elif name.endswith("experts_w1_weight") or name.endswith("experts_w2_weight"):
                if buf.dtype == torch.uint8:
                    buf.copy_(torch.randint(0, 256, buf.shape, generator=g, dtype=torch.uint8))
            elif name.endswith("experts_w1_scale") or name.endswith("experts_w2_scale"):
                buf.copy_(torch.randint(121, 126, buf.shape, generator=g, dtype=torch.uint8))


# ---------------------------------------------------------------------------
# 1. MXFP4 E2M1 + UE8M0 block-32
# ---------------------------------------------------------------------------

def test_mxfp4_e2m1_ue8m0_unpack_matches_mistral_reference():
    torch.manual_seed(0)
    # Build an exact reference tensor from E2M1 nibbles and E8M0 scales and verify bit-exact unpack.
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32)
    nibbles = torch.randint(0, 16, (4, 3, 64), dtype=torch.uint8)
    packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    scales_u8 = torch.tensor(
        [[[125, 129], [127, 124], [130, 126]]] * 4, dtype=torch.uint8
    )

    unpacked = dequantize_mxfp4_e8m0(packed, scales_u8, out_dtype=torch.float32)

    # Independent loop matching Mistral's `mxfp4_utils.py:dequantize_mxfp4_e8m0`
    expected = torch.empty((4, 3, 64), dtype=torch.float32)
    for e in range(4):
        for r in range(3):
            for b in range(2):
                s = 2.0 ** (int(scales_u8[e, r, b].item()) - 127)
                for j in range(16):
                    byte = int(packed[e, r, b * 16 + j].item())
                    expected[e, r, b * 32 + 2 * j] = lut[byte & 0xF] * s
                    expected[e, r, b * 32 + 2 * j + 1] = lut[byte >> 4] * s

    assert torch.equal(unpacked, expected)

    # Round-trip on exact representable block-scaled values (including all-zero block)
    exact_vals = torch.tensor(
        [
            [0.0, 0.5, -1.0, 1.5, 2.0, -3.0, 4.0, -6.0] * 4,
            [0.0] * 32,
            [v * 0.25 for v in [6.0, -4.0, 3.0, -2.0, 1.5, -1.0, 0.5, 0.0] * 4],
        ],
        dtype=torch.bfloat16,
    )
    q_u8, s_u8 = quantize_mxfp4_e8m0(exact_vals)
    reconstructed = dequantize_mxfp4_e8m0(q_u8, s_u8, out_dtype=torch.bfloat16)
    assert torch.equal(reconstructed, exact_vals)


# ---------------------------------------------------------------------------
# 2. Nano MXFP8 core conversion & dynamic activation quantization
# ---------------------------------------------------------------------------

def test_nano_mxfp8_weight_conversion_and_activation_quant():
    torch.manual_seed(1)
    w = (torch.randn(16, 64) * 0.5).to(torch.bfloat16)
    exps = torch.randint(120, 126, (16, 2), dtype=torch.int32)
    qscale = (exps << 23).view(torch.float32)

    assert torch.equal(mxfp8_scale_exponents(qscale), exps.to(torch.uint8))

    qw, e8m0 = quantize_weight_to_mxfp8(w, qscale)
    assert qw.dtype == torch.float8_e4m3fn
    assert e8m0.dtype == torch.uint8
    deq_from_u8 = dequantize_mxfp8_weight(qw, e8m0, out_dtype=torch.bfloat16)
    deq_from_f32 = dequantize_mxfp8_weight(qw, qscale, out_dtype=torch.bfloat16)
    assert torch.equal(deq_from_u8, deq_from_f32)
    torch.testing.assert_close(deq_from_u8.float(), w.float(), atol=0.1, rtol=0.15)

    # Non-power-of-two scale must fail closed
    bad_scale = torch.full((2, 2), 1.5, dtype=torch.float32)
    with pytest.raises(ValueError, match="powers of 2"):
        mxfp8_scale_exponents(bad_scale)

    # Dynamic activation quant preserves zeros cleanly and stays bounded
    x = torch.cat([torch.zeros(1, 64), torch.randn(3, 64) * 3.0], dim=0).to(torch.bfloat16)
    qx, sx = quantize_activations_mxfp8(x)
    assert qx.dtype == torch.float8_e4m3fn and sx.dtype == torch.uint8
    assert torch.all(sx[0] == 0)
    assert torch.all(qx[0].float() == 0.0)


# ---------------------------------------------------------------------------
# 3. ClampedReLU2 BF16 rounding point
# ---------------------------------------------------------------------------

def test_clamped_relu2_bf16_rounding_point():
    x = torch.tensor([-100.0, -0.5, 0.0, 1.0, 8.0, 16.0, 200.0], dtype=torch.bfloat16)
    y = clamped_relu2(x, clamp_scale=16.0, round_before_relu=True)
    # Verify exact Mistral formula: clamp_scale * tanh(x.float() / clamp_scale) -> bf16 -> relu -> square
    expected = torch.relu((16.0 * torch.tanh(x.float() / 16.0)).to(torch.bfloat16)).square()
    assert torch.equal(y, expected)
    assert (y[:3] == 0).all()
    assert y[-1].item() == pytest.approx(256.0, abs=1.0)


# ---------------------------------------------------------------------------
# 4. Wide Residual & `shortcut_moe_pos1` parallel-read equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["nano", "flash"])
def test_wide_residual_shortcut_moe_parallel_equivalence(variant: str):
    cfg = NemoChonkConfig.from_dict(_tiny_params(variant=variant, pattern="M-M*EM*E"))
    model = NemoChonkForConditionalGeneration(cfg, include_mtp=False, include_vision=False)
    _init_random_model(model, seed=10 if variant == "nano" else 11)

    input_ids = torch.tensor([1, 5, 17, 42, 3, 9, 11], dtype=torch.long)
    with torch.no_grad():
        logits_seq = model.language_model(input_ids, routed_first=False)
        logits_par = model.language_model(input_ids, routed_first=True)
    # Routed MoE reads pre-attention residual_streams -> launching before mixer is bitwise identical!
    assert torch.equal(logits_seq, logits_par)


# ---------------------------------------------------------------------------
# 5. GDP recurrent decode vs WY chunked prefill & prefix-cache snapshot/restore
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lower_bound", [None, -20.0])
def test_gdp_recurrent_vs_chunked_prefill_and_prefix_snapshot(lower_bound: float | None):
    torch.manual_seed(42)
    t_len, h, r, dk, dv = 19, 4, 3, 16, 8
    q = torch.randn(t_len, h, dk, dtype=torch.bfloat16) * 0.5
    k = torch.randn(t_len, h, r, dk, dtype=torch.bfloat16) * 0.5
    v = torch.randn(t_len, h, r, dv, dtype=torch.bfloat16) * 0.5
    a_log = torch.randn(h, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(h, dtype=torch.float32) * 0.2
    decay_raw = torch.randn(t_len, h, dtype=torch.bfloat16)
    # Force an extreme negative decay on one row to exercise Flash's `lower_bound=-20.0`.
    decay_raw[5] = 40.0
    g = compute_gdp_log_decay(a_log, decay_raw, dt_bias, lower_bound=lower_bound)
    if lower_bound is not None:
        assert float(g.min().item()) >= lower_bound
    beta = torch.sigmoid(torch.randn(t_len, h, r, dtype=torch.float32))
    init_state = torch.randn(h, dv, dk, dtype=torch.float32) * 0.1

    out_rec, state_rec = gdp_recurrent(q, k, v, g, beta, init_state)
    for cs in (4, 7, 64):
        out_chk, state_chk = gdp_chunked(q, k, v, g, beta, init_state, chunk_size=cs)
        torch.testing.assert_close(out_chk.float(), out_rec.float(), atol=5e-3, rtol=1e-2)
        torch.testing.assert_close(state_chk, state_rec, atol=5e-5, rtol=1e-4)

    # Full GDPAttention layer: prefill(prefix) -> clone snapshot -> step-by-step decode(suffix) == prefill(all)
    cfg = NemoChonkConfig.from_dict(_tiny_params(variant="flash" if lower_bound else "nano"))
    gdp = GDPAttention(cfg.dim, cfg.gdp, cfg.norm_eps)
    with torch.no_grad():
        for name, p in gdp.named_parameters():
            if "o_norm" in name:
                p.copy_(1.0 + 0.05 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))
        x = (torch.randn(13, cfg.dim) * 0.5).to(torch.bfloat16)
        out_full_rec, st_full = gdp(x, mode="recurrent")
        out_full_chk, st_full_chk = gdp(x, mode="chunked", chunk_size=5)
        torch.testing.assert_close(out_full_chk.float(), out_full_rec.float(), atol=5e-3, rtol=1e-2)
        torch.testing.assert_close(st_full_chk.ssm_state, st_full.ssm_state, atol=1e-4, rtol=1e-4)
        assert torch.equal(st_full_chk.conv_state, st_full.conv_state)

        # Prefix cache snapshot at t=7, branch suffix A and restore snapshot for suffix B
        split = 7
        out_pre, st_pre = gdp(x[:split], mode="recurrent")
        snap = st_pre.clone()
        # Mutate live state with junk suffix first to prove snapshot isolation
        gdp(torch.randn(3, cfg.dim, dtype=torch.bfloat16), state=st_pre, mode="recurrent")

        # Restore snapshot and decode remaining tokens one-by-one
        cur_state = snap.clone()
        step_outs = [out_pre]
        for t in range(split, x.shape[0]):
            o_t, cur_state = gdp(x[t : t + 1], state=cur_state, mode="recurrent")
            step_outs.append(o_t)
        out_inc = torch.cat(step_outs, dim=0)
        assert torch.equal(out_inc, out_full_rec)
        assert torch.equal(cur_state.conv_state, st_full.conv_state)
        torch.testing.assert_close(cur_state.ssm_state, st_full.ssm_state, atol=1e-7, rtol=1e-6)


# ---------------------------------------------------------------------------
# 6. DSA Sparse MQA + FP8 KV + FP8 Indexer + `sharing="full"` vs `"shared"`
# ---------------------------------------------------------------------------

def test_dsa_sparse_mqa_fp8_kv_indexer_and_sharing_modes():
    torch.manual_seed(7)
    # 528-byte FP8 KV cache pack/unpack round-trip
    k = torch.randn(9, 256, dtype=torch.bfloat16)
    v = torch.randn(9, 256, dtype=torch.bfloat16)
    packed = quantize_fp8_kv_rows(k, v)
    assert packed.dtype == torch.uint8 and packed.shape == (9, FP8_KV_ROW_BYTES)
    k_deq, v_deq = dequantize_fp8_kv_rows(packed, out_dtype=torch.bfloat16)
    torch.testing.assert_close(k_deq.float(), k.float(), atol=0.15, rtol=0.12)
    torch.testing.assert_close(v_deq.float(), v.float(), atol=0.15, rtol=0.12)

    # Test both `sharing="full"` (own indexer) and `sharing="shared"` (reuses previous layer's topk)
    # plus prefill vs incremental decode exact parity when seq_len > topk!
    cfg = NemoChonkConfig.from_dict(
        _tiny_params(variant="nano", pattern="*E*E", sharing="full,off,shared,off")
    )
    assert cfg.blocks[0].has_indexer is True and cfg.blocks[0].use_sparse is True
    assert cfg.blocks[1].has_indexer is False and cfg.blocks[1].use_sparse is True

    m0 = SparseMQAAttention(
        cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa, has_indexer=True
    )
    m1 = SparseMQAAttention(
        cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa, has_indexer=False
    )
    with torch.no_grad():
        for mod in (m0, m1):
            for name, p in mod.named_parameters():
                if "norm" in name and "bias" not in name:
                    p.copy_(1.0 + 0.05 * torch.randn_like(p))
                else:
                    p.copy_(0.08 * torch.randn_like(p))

        # seq_len = 10 > topk = 4 so sparse selection actively drops tokens
        x = (torch.randn(10, cfg.dim) * 0.5).to(torch.bfloat16)
        out0_full, st0_full, topk_full = m0(x)
        out1_full, st1_full, topk1_full = m1(x, shared_topk_indices=topk_full)
        assert torch.equal(topk1_full, topk_full)
        # Causal check: query t never attends to key > t, and rows with t+1 < topk have -1 padding
        for t in range(10):
            valid = topk_full[t][topk_full[t] >= 0]
            assert (valid <= t).all()
            assert valid.numel() == min(t + 1, cfg.dsa.topk)

        # Prefill 6 tokens then decode 4 tokens one-by-one -> exact match!
        o0_pre, s0, tk_pre = m0(x[:6])
        o1_pre, s1, _ = m1(x[:6], shared_topk_indices=tk_pre)
        o0_steps, o1_steps = [o0_pre], [o1_pre]
        for t in range(6, 10):
            o0_t, s0, tk_t = m0(x[t : t + 1], state=s0)
            o1_t, s1, _ = m1(x[t : t + 1], state=s1, shared_topk_indices=tk_t)
            o0_steps.append(o0_t)
            o1_steps.append(o1_t)

        assert torch.equal(torch.cat(o0_steps, dim=0), out0_full)
        assert torch.equal(torch.cat(o1_steps, dim=0), out1_full)
        assert st0_full.kv_fp8 is not None and s0.kv_fp8 is not None
        assert torch.equal(s0.kv_fp8, st0_full.kv_fp8)
        assert st1_full.kv_fp8 is not None and s1.kv_fp8 is not None
        assert torch.equal(s1.kv_fp8, st1_full.kv_fp8)


# ---------------------------------------------------------------------------
# 7. Router `"score"` vs `"logit"` bias space
# ---------------------------------------------------------------------------

def test_router_score_vs_logit_bias_space_and_scale():
    # Construct logits & bias where score-space and logit-space select DIFFERENT experts!
    # Expert 0: logit=3.0 (sigmoid=0.9526), bias=0.0  -> logit_key=3.0, score_key=0.9526
    # Expert 1: logit=0.0 (sigmoid=0.5000), bias=1.0  -> logit_key=1.0, score_key=1.5000
    # Expert 2: logit=2.0 (sigmoid=0.8808), bias=0.0  -> logit_key=2.0, score_key=0.8808
    # Top-2 in logit space: [0, 2]; Top-2 in score space: [1, 0]!
    logits = torch.tensor([[3.0, 0.0, 2.0, -5.0]], dtype=torch.float32)
    bias = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)

    w_score, ids_score = sigmoid_bias_routing(logits, bias, topk=2, routed_scale=3.16, bias_space="score")
    w_logit, ids_logit = sigmoid_bias_routing(logits, bias, topk=2, routed_scale=3.16, bias_space="logit")

    assert ids_score.tolist() == [[1, 0]]
    assert ids_logit.tolist() == [[0, 2]]
    torch.testing.assert_close(w_score.sum(dim=-1), torch.tensor([3.16]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_logit.sum(dim=-1), torch.tensor([3.16]), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 8. End-to-end synthetic tiny Nano & Flash (trunk + MTP depth=3 + Vision)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["nano", "flash"])
def test_end_to_end_tiny_nano_and_flash_models_with_mtp_and_vision(variant: str):
    cfg = NemoChonkConfig.from_dict(_tiny_params(variant=variant))
    model = NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=True)
    _init_random_model(model, seed=100 if variant == "nano" else 200)

    # Contract & binding self-consistency check
    bindings = model.checkpoint_tensor_bindings()
    contract = cfg.expected_tensor_contract(include_mtp=True, include_vision=True)
    assert set(bindings.keys()) == set(contract.keys())
    for k, t in bindings.items():
        assert tuple(t.shape) == contract[k][1], f"shape mismatch for {k}"

    tokens = torch.tensor([2, 11, 23, 7, 45, 61, 19, 88, 5], dtype=torch.long)
    with torch.no_grad():
        # Full prefill under both default "bf16" and opt-in "mxfp8_w8a8"
        cmode = "mxfp8_w8a8" if variant == "nano" else "bf16"
        logits_full, hidden_full = model.language_model(
            tokens, return_hidden_states=True, core_numerics=cmode
        )
        assert logits_full.dtype == torch.float32
        assert logits_full.shape == (tokens.shape[0], cfg.vocab_size)

        # Prefill prefix (5 tokens) -> clone cache -> decode suffix one token at a time
        cache = NemoChonkKVCache()
        logits_pre, _ = model.language_model(
            tokens[:5], cache=cache, return_hidden_states=True, core_numerics=cmode
        )
        snap = cache.clone()
        # Corrupt live cache to verify snapshot restore independence
        model.language_model(torch.tensor([99, 100]), cache=cache, core_numerics=cmode)

        restored = snap.clone()
        step_logits = [logits_pre]
        for t in range(5, tokens.shape[0]):
            lt, _ = model.language_model(
                tokens[t : t + 1], cache=restored, return_hidden_states=True, core_numerics=cmode
            )
            step_logits.append(lt)
        logits_inc = torch.cat(step_logits, dim=0)
        assert torch.equal(logits_inc, logits_full)

        # Native 1-layer MoE MTP rollout (depth=3, shortcut_moe=True on Nano vs False on Flash)
        assert model.mtp is not None
        assert model.mtp.layers[0].has_shortcut == (variant == "nano")
        assert model.mtp.layers[0].self_attn.dsa.fp8_kv_cache is False
        mtp_state = MTPState()
        # Prime MTP KV with prompt positions [0..T-2] paired with tokens [1..T-1]
        _ = model.mtp(
            model.language_model.model.embed(tokens[1:]),
            hidden_full[:-1],
            state=mtp_state,
            core_numerics=cmode,
        )
        first_tok = logits_full[-1].argmax()
        draft_ids, draft_logits = model.mtp.draft_rollout(
            model.language_model,
            hidden_full[-1],
            first_tok,
            state=mtp_state,
            core_numerics=cmode,
        )
        assert len(draft_ids) == 3 and len(draft_logits) == 3
        assert all(dl.dtype == torch.float32 and dl.shape == (cfg.vocab_size,) for dl in draft_logits)
        assert mtp_state.layer_states[0].seq_len == (tokens.shape[0] - 1) + 3

        # Pixtral Vision tower forward (2x2 spatial merge -> (4/2)*(4/2) = 4 merged tokens)
        assert model.vision_encoder is not None
        img = torch.randn(3, 56, 56, dtype=torch.bfloat16)
        vis_embeds = model.vision_encoder([img])
        assert len(vis_embeds) == 1
        assert vis_embeds[0].shape == (4, cfg.dim)
        assert torch.isfinite(vis_embeds[0]).all()


# ---------------------------------------------------------------------------
# 9. Real Checkpoint Header Coverage Verification (0 bytes loaded!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "repo_dir,expected_blocks,expected_mxfp8,expected_bias_space,expected_mtp_shortcut",
    [
        ("models--mistralai--NemoChonk-Nano-95B-A7B-Preview", 40, True, "score", True),
        ("models--mistralai--NemoChonk-Flash-422B-A24B-Preview", 52, False, "logit", False),
    ],
)
def test_real_checkpoint_headers_100_percent_mapped(
    repo_dir: str,
    expected_blocks: int,
    expected_mxfp8: bool,
    expected_bias_space: str,
    expected_mtp_shortcut: bool,
):
    snap = _hf_snapshot(repo_dir)
    if snap is None:
        pytest.skip(f"Checkpoint snapshot not present in HF_HOME: {repo_dir}")

    summary = verify_checkpoint_headers(snap, include_mtp=True, include_vision=True)
    assert summary["num_blocks"] == expected_blocks
    assert summary["has_mxfp8_core"] is expected_mxfp8
    assert summary["router_bias_space"] == expected_bias_space
    assert summary["mtp_shortcut_moe"] is expected_mtp_shortcut
    assert summary["total_keys"] > 50_000

    # Subset header verification on full real snapshot must also succeed without false unmapped errors.
    summary_no_mtp = verify_checkpoint_headers(snap, include_mtp=False, include_vision=True)
    summary_no_vis = verify_checkpoint_headers(snap, include_mtp=True, include_vision=False)
    summary_trunk = verify_checkpoint_headers(snap, include_mtp=False, include_vision=False)
    assert summary_trunk["total_keys"] < summary_no_mtp["total_keys"] < summary["total_keys"]
    assert summary_trunk["total_keys"] < summary_no_vis["total_keys"] < summary["total_keys"]

    # Also verify live meta-device model binds 100% of checkpoint keys with exact shapes/dtypes!
    cfg = NemoChonkConfig.from_file(snap / "params.json")
    assert len(blocks_of_sublayers(cfg.hybrid_layer_pattern)) == cfg.n_sublayers
    mixers, ffns = parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern)
    assert len(mixers) == expected_blocks and len(ffns) == expected_blocks

    with torch.device("meta"):
        meta_model = NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=True)
    bindings = meta_model.checkpoint_tensor_bindings()
    contract = cfg.expected_tensor_contract(include_mtp=True, include_vision=True)
    assert set(bindings.keys()) == set(contract.keys())
    for k, tensor in bindings.items():
        assert tuple(tensor.shape) == contract[k][1], f"Meta model shape mismatch for {k}"


# ---------------------------------------------------------------------------
# 10. Consolidated safetensors disk write + `from_checkpoint` round-trip
# ---------------------------------------------------------------------------

def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    import json
    import struct

    dtype_map = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint8: "U8",
        torch.float16: "F16",
    }
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        raw = bytes(t.view(torch.uint8).reshape(-1).numpy())
        header[name] = {
            "dtype": dtype_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for c in chunks:
            fp.write(c)


@pytest.mark.parametrize("variant", ["nano", "flash"])
def test_consolidated_safetensors_disk_load_roundtrip(tmp_path: Path, variant: str):
    import json

    params = _tiny_params(variant=variant)
    cfg = NemoChonkConfig.from_dict(params)
    src = NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=True)
    _init_random_model(src, seed=300 if variant == "nano" else 400)

    snap = tmp_path / variant
    snap.mkdir()
    (snap / "params.json").write_text(json.dumps(params))
    bindings = src.checkpoint_tensor_bindings()
    shard_name = "consolidated-00001-of-00001.safetensors"
    _write_safetensors(snap / shard_name, bindings)
    (snap / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in bindings}})
    )

    summary = verify_checkpoint_headers(snap, include_mtp=True, include_vision=True)
    assert summary["total_keys"] == len(bindings)

    loaded = NemoChonkForConditionalGeneration.from_checkpoint(snap, include_mtp=True, include_vision=True)
    loaded_lm = NemoChonkForCausalLM.from_checkpoint(snap)
    loaded_fp8 = NemoChonkForCausalLM.from_checkpoint(snap, core_numerics="mxfp8_w8a8")
    with pytest.raises(ValueError, match="Unsupported core_numerics"):
        NemoChonkForCausalLM.from_checkpoint(snap, core_numerics="invalid")  # type: ignore[arg-type]
    tokens = torch.tensor([1, 4, 15, 29, 7], dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(
            src.language_model(tokens, core_numerics="mxfp8_w8a8"),
            loaded.language_model(tokens, core_numerics="mxfp8_w8a8"),
        )
        assert torch.equal(
            src.language_model(tokens, core_numerics="mxfp8_w8a8"),
            loaded_fp8(tokens),
        )
        assert torch.equal(src(tokens), loaded(tokens))
        assert torch.equal(src.language_model(tokens), loaded_lm(tokens))
        img = torch.randn(3, 56, 56, dtype=torch.bfloat16)
        assert src.vision_encoder is not None and loaded.vision_encoder is not None
        assert torch.equal(src.vision_encoder([img])[0], loaded.vision_encoder([img])[0])


# ---------------------------------------------------------------------------
# 11. Review #3312 & #3311 Regression Tests
# ---------------------------------------------------------------------------

def test_verify_checkpoint_headers_subset_flags_and_unknown_key_rejection(tmp_path: Path):
    import json

    params = _tiny_params(variant="nano")
    cfg = NemoChonkConfig.from_dict(params)
    src = NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=True)
    _init_random_model(src, seed=501)

    snap = tmp_path / "full_snap"
    snap.mkdir()
    (snap / "params.json").write_text(json.dumps(params))
    bindings = src.checkpoint_tensor_bindings()
    shard_name = "consolidated-00001-of-00001.safetensors"
    _write_safetensors(snap / shard_name, bindings)
    (snap / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in bindings}})
    )

    # Full snapshot must verify cleanly under all 4 (include_mtp, include_vision) combinations.
    for inc_mtp, inc_vis in [(True, True), (False, True), (True, False), (False, False)]:
        expected_len = len(cfg.expected_tensor_contract(include_mtp=inc_mtp, include_vision=inc_vis))
        summary = verify_checkpoint_headers(snap, include_mtp=inc_mtp, include_vision=inc_vis)
        assert summary["total_keys"] == expected_len

    # Inject a genuinely unknown key and ensure ALL flag combinations still fail closed.
    bad_snap = tmp_path / "bad_snap"
    bad_snap.mkdir()
    (bad_snap / "params.json").write_text(json.dumps(params))
    bad_bindings = dict(bindings)
    bad_bindings["rogue.unmapped.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)
    _write_safetensors(bad_snap / shard_name, bad_bindings)
    (bad_snap / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in bad_bindings}})
    )
    for inc_mtp, inc_vis in [(True, True), (False, True), (True, False), (False, False)]:
        with pytest.raises(ValueError, match="unmapped"):
            verify_checkpoint_headers(bad_snap, include_mtp=inc_mtp, include_vision=inc_vis)


def test_stable_topk_indices_negative_scores_and_masked_future_positions():
    # Strongly negative finite scores (<= -2.0, down to -FLT_MAX) alongside masked -inf future keys,
    # ties on negative scores, and -0.0 / +0.0 tie-breaking.
    neg_inf = float("-inf")
    flt_min = -torch.finfo(torch.float32).max
    scores = torch.tensor(
        [
            [-100.0, -10.0, -2.0, neg_inf, neg_inf, neg_inf],
            [flt_min, -1e30, -10.0, -10.0, neg_inf, neg_inf],
            [-0.0, 0.0, -2.5, -1000.0, -50.0, neg_inf],
            [neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf],
        ],
        dtype=torch.float32,
    )
    got = stable_topk_indices(scores, topk=5)
    assert got.dtype == torch.int32
    assert got.tolist() == [
        [2, 1, 0, -1, -1],     # -2.0 > -10.0 > -100.0 > masked (-1)
        [2, 3, 1, 0, -1],      # -10.0 tie -> lower key 2 before 3, then -1e30, then -FLT_MAX, then -1
        [0, 1, 2, 4, 3],       # -0.0 == +0.0 -> key 0 before 1, then -2.5, -50.0, -1000.0
        [-1, -1, -1, -1, -1],  # all masked -> all -1
    ]


@pytest.mark.parametrize("fp8_kv_cache", [True, False])
def test_dsa_sharing_off_causal_dense_mqa_and_validation(fp8_kv_cache: bool):
    torch.manual_seed(17)
    # 1. Mixed pattern: dense first ("off"), then "full", then "shared" (`*E*E*E`)
    params = _tiny_params(variant="nano", pattern="*E*E*E", sharing="off,off,full,off,shared,off")
    params["dsa"]["fp8_kv_cache"] = fp8_kv_cache
    cfg = NemoChonkConfig.from_dict(params)
    assert [(b.use_sparse, b.has_indexer) for b in cfg.blocks] == [
        (False, False),
        (True, True),
        (True, False),
    ]

    model = NemoChonkForConditionalGeneration(cfg, include_mtp=False, include_vision=False)
    _init_random_model(model, seed=502)
    bindings = model.checkpoint_tensor_bindings()
    contract = cfg.expected_tensor_contract(include_mtp=False, include_vision=False)
    assert set(bindings.keys()) == set(contract.keys())
    assert not any(k.startswith("layers.0.attention.indexer.") for k in contract)
    assert any(k.startswith("layers.2.attention.indexer.") for k in contract)
    assert not any(k.startswith("layers.4.attention.indexer.") for k in contract)

    # Verify standalone dense MQA layer attends to ALL causal keys (> topk) and matches independent oracle.
    dense_attn = model.language_model.model.layers[0].mixer
    assert isinstance(dense_attn, SparseMQAAttention)
    assert dense_attn.use_sparse is False and dense_attn.indexer is None
    x = (torch.randn(10, cfg.dim) * 0.5).to(torch.bfloat16)  # seq_len=10 > topk=4
    with torch.no_grad():
        out_dense, st_dense, topk_dense = dense_attn(x)
        assert topk_dense is None
        # Independent dense causal MQA oracle
        q = dense_attn.wq(x).reshape(10, cfg.n_heads, cfg.head_dim)
        k_new = dense_attn.wk(x).reshape(10, cfg.head_dim)
        v_new = dense_attn.wv(x).reshape(10, cfg.head_dim)
        if fp8_kv_cache:
            k_all, v_all = dequantize_fp8_kv_rows(quantize_fp8_kv_rows(k_new, v_new), out_dtype=x.dtype)
        else:
            k_all, v_all = k_new, v_new
        expected_out = dense_attn.wo(
            dense_mqa_attention(q, k_all, v_all, sm_scale=cfg.head_dim ** -0.5).reshape(10, -1)
        )
        assert torch.equal(out_dense, expected_out)
        # Prove dense MQA truly attends beyond topk=4 (differs from sparse top-4 on the tail rows).
        scores_stub = torch.arange(10, dtype=torch.float32)[None, :].expand(10, 10)
        q_pos = torch.arange(10)[:, None]
        k_pos = torch.arange(10)[None, :]
        stub_topk = stable_topk_indices(scores_stub.masked_fill(k_pos > q_pos, float("-inf")), cfg.dsa.topk)
        from families.nemochonk import sparse_mqa_attention
        sparse_out = dense_attn.wo(
            sparse_mqa_attention(q, k_all, v_all, stub_topk, sm_scale=cfg.head_dim ** -0.5).reshape(10, -1)
        )
        assert not torch.equal(out_dense[cfg.dsa.topk :], sparse_out[cfg.dsa.topk :])

        # Prefill + incremental decode parity on the full `off -> full -> shared` model
        tokens = torch.tensor([1, 7, 13, 21, 5, 9, 17, 29, 3, 11], dtype=torch.long)
        logits_full = model(tokens)
        cache = NemoChonkKVCache()
        l_pre = model(tokens[:6], cache=cache)
        l_steps = [l_pre] + [model(tokens[t : t + 1], cache=cache) for t in range(6, tokens.shape[0])]
        assert torch.equal(torch.cat(l_steps, dim=0), logits_full)

    # 2. Pattern `full -> off -> shared`: dense layer must preserve shared_topk_indices for later `shared`.
    params_mid = _tiny_params(variant="flash", pattern="*E*E*E", sharing="full,off,off,off,shared,off")
    cfg_mid = NemoChonkConfig.from_dict(params_mid)
    model_mid = NemoChonkForConditionalGeneration(cfg_mid, include_mtp=False, include_vision=False)
    _init_random_model(model_mid, seed=503)
    with torch.no_grad():
        tokens = torch.tensor([2, 4, 6, 8, 10, 12, 14, 16, 18], dtype=torch.long)
        logits_full_mid = model_mid(tokens)
        cache_mid = NemoChonkKVCache()
        parts = [model_mid(tokens[:5], cache=cache_mid)]
        parts.extend(model_mid(tokens[t : t + 1], cache=cache_mid) for t in range(5, tokens.shape[0]))
        assert torch.equal(torch.cat(parts, dim=0), logits_full_mid)

    # 3. Negative checks: invalid combinations fail closed.
    with pytest.raises(ValueError, match="use_sparse=True"):
        SparseMQAAttention(
            cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa, use_sparse=False, has_indexer=True
        )
    bad_sharing_params = _tiny_params(variant="nano", pattern="*E*E", sharing="shared,off,full,off")
    with pytest.raises(ValueError, match="requires a preceding 'full'"):
        NemoChonkConfig.from_dict(bad_sharing_params)


@pytest.mark.parametrize("variant", ["nano", "flash"])
def test_mtp_draft_rollout_state_none_matches_empty_mtp_state(variant: str):
    cfg = NemoChonkConfig.from_dict(_tiny_params(variant=variant))
    model = NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=False)
    _init_random_model(model, seed=601 if variant == "nano" else 602)
    assert model.mtp is not None

    tokens = torch.tensor([3, 14, 27, 9, 41], dtype=torch.long)
    with torch.no_grad():
        logits, hidden = model(tokens, return_hidden_states=True)
        first_tok = logits[-1].argmax()

        ids_none, logits_none = model.mtp.draft_rollout(
            model.language_model, hidden[-1], first_tok, steps=3, state=None
        )
        explicit_state = MTPState()
        ids_empty, logits_empty = model.mtp.draft_rollout(
            model.language_model, hidden[-1], first_tok, steps=3, state=explicit_state
        )

        assert ids_none == ids_empty
        assert len(logits_none) == 3 and len(logits_empty) == 3
        for dl_none, dl_empty in zip(logits_none, logits_empty, strict=True):
            assert torch.equal(dl_none, dl_empty)
        assert explicit_state.layer_states[0].seq_len == 3

        # Verify step 2 actually attends to step 0's cached KV (differs from discarding state each step).
        cur_h = hidden[-1].reshape(1, -1)
        cur_tok = first_tok.reshape(1)
        stateless_logits = []
        for _ in range(3):
            cur_h = model.mtp(model.language_model.model.embed(cur_tok), cur_h, state=None)
            step_l = model.language_model.compute_logits(cur_h)[0]
            stateless_logits.append(step_l)
            cur_tok = torch.tensor([int(step_l.argmax().item())], dtype=torch.long)
        assert torch.equal(logits_none[0], stateless_logits[0])
        assert not torch.equal(logits_none[1], stateless_logits[1])


def test_pixtral_vision_encoder_adapter_bias_true(tmp_path: Path):
    import json

    params_no_bias = _tiny_params(variant="nano")
    params_no_bias["vision_encoder"]["adapter_bias"] = False
    params_bias = _tiny_params(variant="nano")
    params_bias["vision_encoder"]["adapter_bias"] = True

    cfg_no_bias = NemoChonkConfig.from_dict(params_no_bias)
    cfg_bias = NemoChonkConfig.from_dict(params_bias)

    m_no_bias = NemoChonkForConditionalGeneration(cfg_no_bias, include_mtp=False, include_vision=True)
    m_bias = NemoChonkForConditionalGeneration(cfg_bias, include_mtp=False, include_vision=True)
    _init_random_model(m_no_bias, seed=701)

    bindings_bias = m_bias.checkpoint_tensor_bindings()
    contract_bias = cfg_bias.expected_tensor_contract(include_mtp=False, include_vision=True)
    assert set(bindings_bias.keys()) == set(contract_bias.keys())
    assert "vision_language_adapter.w_in.bias" in bindings_bias
    assert "vision_language_adapter.w_out.bias" in bindings_bias

    # Copy all shared weights from m_no_bias -> m_bias and keep biases zero -> bit-exact match.
    with torch.no_grad():
        for k, src_t in m_no_bias.checkpoint_tensor_bindings().items():
            bindings_bias[k].copy_(src_t)
        assert m_no_bias.vision_encoder is not None and m_bias.vision_encoder is not None
        assert m_bias.vision_encoder.adapter_w_in_bias is not None
        assert m_bias.vision_encoder.adapter_w_out_bias is not None
        m_bias.vision_encoder.adapter_w_in_bias.zero_()
        m_bias.vision_encoder.adapter_w_out_bias.zero_()

        torch.manual_seed(702)
        img = torch.randn(3, 56, 56, dtype=torch.bfloat16)
        out_no_bias = m_no_bias.vision_encoder([img])[0]
        out_zero_bias = m_bias.vision_encoder([img])[0]
        assert torch.equal(out_zero_bias, out_no_bias)

        # Set nonzero biases and verify both output change AND exact linear projection math.
        b_in = torch.linspace(-0.5, 0.5, cfg_bias.dim, dtype=torch.bfloat16)
        b_out = torch.linspace(0.75, -0.25, cfg_bias.dim, dtype=torch.bfloat16)
        m_bias.vision_encoder.adapter_w_in_bias.copy_(b_in)
        m_bias.vision_encoder.adapter_w_out_bias.copy_(b_out)
        out_with_bias = m_bias.vision_encoder([img])[0]
        assert not torch.equal(out_with_bias, out_zero_bias)

        # Zero w_in weight so merged input contribution vanishes -> output is purely adapter_w_out(gelu(b_in)) + b_out.
        ve = m_bias.vision_encoder
        saved_w_in = ve.adapter_w_in.clone()
        ve.adapter_w_in.zero_()
        out_bias_only = ve([img])[0]
        expected_row = torch.nn.functional.linear(
            torch.nn.functional.gelu(b_in.float(), approximate="tanh").to(torch.bfloat16).float(),
            ve.adapter_w_out.float(),
            b_out.float(),
        ).to(torch.bfloat16)
        assert torch.equal(out_bias_only, expected_row.unsqueeze(0).expand_as(out_bias_only))
        ve.adapter_w_in.copy_(saved_w_in)

    # Disk round-trip with adapter_bias=True
    snap = tmp_path / "vis_bias_snap"
    snap.mkdir()
    (snap / "params.json").write_text(json.dumps(params_bias))
    shard = "consolidated-00001-of-00001.safetensors"
    _write_safetensors(snap / shard, bindings_bias)
    (snap / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard for k in bindings_bias}})
    )
    verify_checkpoint_headers(snap, include_mtp=False, include_vision=True)
    loaded = NemoChonkForConditionalGeneration.from_checkpoint(snap, include_mtp=False, include_vision=True)
    with torch.no_grad():
        assert loaded.vision_encoder is not None
        assert torch.equal(loaded.vision_encoder([img])[0], out_with_bias)


def test_conditional_generation_forward_text_multimodal_and_refusals():
    cfg = NemoChonkConfig.from_dict(_tiny_params(variant="nano"))
    model = NemoChonkForConditionalGeneration(cfg, include_mtp=False, include_vision=True)
    _init_random_model(model, seed=801)
    assert cfg.vision is not None and model.vision_encoder is not None

    img_tok = cfg.vision.image_token_id
    brk_tok = cfg.vision.image_break_token_id
    end_tok = cfg.vision.image_end_token_id

    torch.manual_seed(802)
    img1 = torch.randn(3, 56, 56, dtype=torch.bfloat16)  # 4x4 patches -> 2x2 merged = 4 image tokens
    img2 = torch.randn(3, 56, 56, dtype=torch.bfloat16)  # 4 image tokens

    with torch.no_grad():
        # 1. Text-only forward delegates identically to language_model
        text_ids = torch.tensor([1, 5, 19, 42, 7], dtype=torch.long)
        logits_cg, hidden_cg = model(text_ids, return_hidden_states=True)
        logits_lm, hidden_lm = model.language_model(text_ids, return_hidden_states=True)
        assert torch.equal(logits_cg, logits_lm)
        assert torch.equal(hidden_cg, hidden_lm)

        # 2. Multimodal forward with Pixtral row-break/end tokens across 2 images
        mm_ids = torch.tensor(
            [
                1,
                img_tok, img_tok, brk_tok, img_tok, img_tok, end_tok,
                25,
                img_tok, img_tok, brk_tok, img_tok, img_tok, end_tok,
                33,
            ],
            dtype=torch.long,
        )
        logits_mm = model(mm_ids, images=[img1, img2])
        # Manual splice reference
        manual_embeds = model.language_model.model.embed(mm_ids).clone()
        vis_cat = torch.cat(model.vision_encoder([img1, img2]), dim=0)
        manual_embeds[mm_ids == img_tok] = vis_cat
        logits_manual = model.language_model(None, inputs_embeds=manual_embeds)
        assert torch.equal(logits_mm, logits_manual)
        assert not torch.equal(logits_mm, model(mm_ids))

        # Multimodal prefill followed by cached text decode step
        cache = NemoChonkKVCache()
        l_prefill = model(mm_ids, images=[img1, img2], cache=cache)
        next_tok = torch.tensor([44], dtype=torch.long)
        l_decode = model(next_tok, cache=cache)
        full_embeds = torch.cat([manual_embeds, model.language_model.model.embed(next_tok)], dim=0)
        assert torch.equal(torch.cat([l_prefill, l_decode], dim=0), model.language_model(None, inputs_embeds=full_embeds))

        # 3. Fail-closed validation on count mismatch, missing input_ids, wrong type, or missing vision encoder
        too_few_ids = torch.tensor([1, img_tok, img_tok, 7], dtype=torch.long)
        with pytest.raises(ValueError, match="placeholder count mismatch"):
            model(too_few_ids, images=[img1])

        too_many_ids = torch.tensor([1, img_tok, img_tok, img_tok, img_tok, img_tok, 7], dtype=torch.long)
        with pytest.raises(ValueError, match="placeholder count mismatch"):
            model(too_many_ids, images=[img1])

        with pytest.raises(ValueError, match="placeholder count mismatch"):
            model(too_few_ids, images=[])

        with pytest.raises(ValueError, match="input_ids is required"):
            model(None, images=[img1])

        with pytest.raises(TypeError, match="sequence"):
            model(mm_ids, images=img1)  # type: ignore[arg-type]

        text_only_model = NemoChonkForConditionalGeneration(cfg, include_mtp=False, include_vision=False)
        with pytest.raises(ValueError, match="vision_encoder is not enabled"):
            text_only_model(mm_ids, images=[img1, img2])


def test_causal_conv1d_silu_and_gdp_one_tap_kernel_cached_multistep():
    torch.manual_seed(901)
    t_len, channels = 9, 16
    x = torch.randn(t_len, channels, dtype=torch.bfloat16)
    w = torch.randn(channels, 1, dtype=torch.bfloat16)

    out_full, st_full = causal_conv1d_silu(x, w)
    assert st_full.shape == (channels, 0)
    expected = torch.nn.functional.silu(x.float() * w[:, 0].float()).to(x.dtype)
    assert torch.equal(out_full, expected)

    # Cached multi-step call with conv_kernel_size=1 must preserve [C, 0] state and match bit-for-bit.
    out_pre, state = causal_conv1d_silu(x[:4], w)
    assert state.shape == (channels, 0)
    step_outs = [out_pre]
    for t in range(4, t_len):
        o_t, state = causal_conv1d_silu(x[t : t + 1], w, conv_state=state)
        assert state.shape == (channels, 0)
        step_outs.append(o_t)
    assert torch.equal(torch.cat(step_outs, dim=0), out_full)

    # Full GDPAttention layer with conv_kernel_size=1
    params = _tiny_params(variant="nano")
    params["gdp"]["conv_kernel_size"] = 1
    cfg = NemoChonkConfig.from_dict(params)
    gdp = GDPAttention(cfg.dim, cfg.gdp, cfg.norm_eps)
    with torch.no_grad():
        for name, p in gdp.named_parameters():
            p.copy_((1.0 + 0.05 * torch.randn_like(p)) if "o_norm" in name else (0.08 * torch.randn_like(p)))
        seq = (torch.randn(8, cfg.dim) * 0.5).to(torch.bfloat16)
        full_y, full_st = gdp(seq, mode="recurrent")
        assert full_st.conv_state.shape == (gdp.q_dim + gdp.k_dim + gdp.v_dim, 0)
        y_pre, cur_st = gdp(seq[:3], mode="recurrent")
        ys = [y_pre]
        for t in range(3, seq.shape[0]):
            yt, cur_st = gdp(seq[t : t + 1], state=cur_st, mode="recurrent")
            assert cur_st.conv_state.shape == (gdp.q_dim + gdp.k_dim + gdp.v_dim, 0)
            ys.append(yt)
        assert torch.equal(torch.cat(ys, dim=0), full_y)


def test_default_core_numerics_bf16_opt_in_mxfp8_w8a8_and_routed_mxfp8_default():
    import inspect

    # 1. Defaults match Ask #301 Option B: core_numerics="bf16" and routed_act_quant="mxfp8".
    nano_cfg = NemoChonkConfig.from_dict(_tiny_params(variant="nano"))
    flash_cfg = NemoChonkConfig.from_dict(_tiny_params(variant="flash"))
    assert nano_cfg.core_numerics == "bf16"
    assert flash_cfg.core_numerics == "bf16"
    assert nano_cfg.quantization_qdynamic_act is True
    assert flash_cfg.quantization_qdynamic_act is False

    for fn in (
        LatentShortcutMoE.forward_routed,
        LatentShortcutMoE.forward,
        NemoChonkForCausalLM.forward,
        NemoChonkForConditionalGeneration.forward,
    ):
        assert inspect.signature(fn).parameters["routed_act_quant"].default == "mxfp8"

    nano_model = NemoChonkForConditionalGeneration(nano_cfg, include_mtp=True, include_vision=False)
    flash_model = NemoChonkForConditionalGeneration(flash_cfg, include_mtp=True, include_vision=False)
    _init_random_model(nano_model, seed=1001)
    _init_random_model(flash_model, seed=1002)

    tokens = torch.tensor([1, 9, 22, 5, 31], dtype=torch.long)
    with torch.no_grad():
        # 2. Default forward equals explicit core_numerics="bf16" + routed_act_quant="mxfp8".
        out_default, hidden_default = nano_model(tokens, return_hidden_states=True)
        out_explicit_bf16 = nano_model(tokens, core_numerics="bf16", routed_act_quant="mxfp8")
        assert torch.equal(out_default, out_explicit_bf16)
        # In "bf16" mode, even passing quantize_act=True must suppress activation quantization.
        assert torch.equal(out_default, nano_model(tokens, core_numerics="bf16", quantize_act=True))

        # 3. Bitwise-identical outputs in "bf16" mode WITH vs WITHOUT qscale_weight — even with
        # wildly scaled qscale_weight tensors (proving ZERO weight rounding in mxfp8_linear and full model!).
        torch.manual_seed(1010)
        x_lin = (torch.randn(5, 64) * 0.7).to(torch.bfloat16)
        w_lin = (torch.randn(32, 64) * 0.4).to(torch.bfloat16)
        wild_qscale = torch.full((32, 2), float(2.0 ** 40), dtype=torch.float32)
        y_lin_no_scale = mxfp8_linear(x_lin, w_lin, None, core_numerics="bf16")
        y_lin_wild_scale = mxfp8_linear(x_lin, w_lin, wild_qscale, core_numerics="bf16")
        y_lin_wild_scale_qact = mxfp8_linear(
            x_lin, w_lin, wild_qscale, core_numerics="bf16", quantize_act=True
        )
        assert torch.equal(y_lin_no_scale, y_lin_wild_scale)
        assert torch.equal(y_lin_no_scale, y_lin_wild_scale_qact)

        # Mutate EVERY qscale_weight buffer on Nano to extreme 2^40 / 2^-40 values -> "bf16" is bitwise identical!
        saved_qscales: dict[str, torch.Tensor] = {}
        for name, buf in nano_model.named_buffers():
            if name.endswith("qscale_weight"):
                saved_qscales[name] = buf.clone()
                buf.fill_(float(2.0 ** 40))
        assert len(saved_qscales) > 0
        out_bf16_wild_scales = nano_model(tokens, core_numerics="bf16")
        assert torch.equal(out_default, out_bf16_wild_scales)

        # Also verify MTP in "bf16" mode ignores wild qscale_weight bitwise-identically.
        assert nano_model.mtp is not None
        first_tok = out_default[-1].argmax()
        mtp_ids_wild, mtp_logits_wild = nano_model.mtp.draft_rollout(
            nano_model.language_model, hidden_default[-1], first_tok, core_numerics="bf16"
        )
        # Restore valid qscales and verify bitwise identity in "bf16" mode.
        for name, buf in nano_model.named_buffers():
            if name in saved_qscales:
                buf.copy_(saved_qscales[name])
        mtp_ids_orig, mtp_logits_orig = nano_model.mtp.draft_rollout(
            nano_model.language_model, hidden_default[-1], first_tok, core_numerics="bf16"
        )
        assert mtp_ids_wild == mtp_ids_orig
        for lw, lo in zip(mtp_logits_wild, mtp_logits_orig, strict=True):
            assert torch.equal(lw, lo)

        # Clone Nano without any qscale_weight buffers (all None) -> bitwise identical in "bf16" mode!
        nano_no_qscales = NemoChonkForConditionalGeneration(nano_cfg, include_mtp=True, include_vision=False)
        nano_no_qscales.load_state_dict(nano_model.state_dict())
        for mod in nano_no_qscales.modules():
            if hasattr(mod, "qscale_weight") and mod.qscale_weight is not None:
                delattr(mod, "qscale_weight")
                mod.qscale_weight = None
        assert torch.equal(out_default, nano_no_qscales(tokens, core_numerics="bf16"))

        # 4. Opt-in "mxfp8_w8a8" mode applies MXFP8 weights + dynamic MXFP8 act quant ONLY on
        # qscale_weight-paired layers (differs from bf16 on Nano; matches bf16 on Flash which has no qscales).
        out_w8a8 = nano_model(tokens, core_numerics="mxfp8_w8a8")
        out_w8a8_explicit = nano_model(tokens, core_numerics="mxfp8_w8a8", quantize_act=True)
        out_w8a16 = nano_model(tokens, core_numerics="mxfp8_w8a8", quantize_act=False)
        assert torch.equal(out_w8a8, out_w8a8_explicit)
        assert not torch.equal(out_w8a8, out_default)
        assert not torch.equal(out_w8a8, out_w8a16)
        assert not torch.equal(out_w8a16, out_default)

        # Config-level opt-in core_numerics="mxfp8_w8a8" matches per-call core_numerics="mxfp8_w8a8".
        nano_cfg_fp8 = NemoChonkConfig.from_dict(_tiny_params(variant="nano"), core_numerics="mxfp8_w8a8")
        nano_model_fp8 = NemoChonkForConditionalGeneration(nano_cfg_fp8, include_mtp=True, include_vision=False)
        nano_model_fp8.load_state_dict(nano_model.state_dict())
        assert torch.equal(nano_model_fp8(tokens), out_w8a8)

        # Flash has no qscale_weight tensors -> "mxfp8_w8a8" keeps all core linears in BF16.
        assert torch.equal(
            flash_model(tokens, core_numerics="bf16"),
            flash_model(tokens, core_numerics="mxfp8_w8a8"),
        )

        # 5. Fail-closed validation on invalid core_numerics strings everywhere.
        for bad_mode in ("fp8", "mxfp8", "w8a8", "BF16", ""):
            with pytest.raises(ValueError, match="Unsupported core_numerics"):
                NemoChonkConfig.from_dict(_tiny_params(variant="nano"), core_numerics=bad_mode)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="Unsupported core_numerics"):
                mxfp8_linear(x_lin, w_lin, None, core_numerics=bad_mode)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="Unsupported core_numerics"):
                nano_model(tokens, core_numerics=bad_mode)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="Unsupported core_numerics"):
                nano_model.language_model(tokens, core_numerics=bad_mode)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="Unsupported core_numerics"):
                nano_model.mtp.draft_rollout(
                    nano_model.language_model, hidden_default[-1], first_tok, core_numerics=bad_mode  # type: ignore[arg-type]
                )

        # 6. LatentShortcutMoE defaults to routed_act_quant="mxfp8" (W4A8) while keeping "bf16" (W4A16).
        moe = next(
            layer.mlp for layer in nano_model.language_model.model.layers if isinstance(layer.mlp, LatentShortcutMoE)
        )
        torch.manual_seed(1003)
        routed_in = (torch.randn(7, nano_cfg.dim) * 0.8).to(torch.bfloat16)
        y_default = moe.forward_routed(routed_in)
        y_mxfp8 = moe.forward_routed(routed_in, routed_act_quant="mxfp8")
        y_bf16 = moe.forward_routed(routed_in, routed_act_quant="bf16")
        assert torch.equal(y_default, y_mxfp8)
        assert not torch.equal(y_bf16, y_mxfp8)
        torch.testing.assert_close(y_mxfp8.float(), y_bf16.float(), atol=0.15, rtol=0.15)

        # Independent manual W4A8 check: dynamic block-32 MXFP8 on BOTH FC1 input and post-clamped_relu2 FC2 input
        router_logits = _ref_linear(routed_in.float(), moe.gate.weight.float())
        topk_w, topk_ids = sigmoid_bias_routing(
            router_logits, moe.router_biases, moe.moe.num_experts_per_tok, moe.moe.routed_scale, moe.moe.router_bias_space
        )
        latent_in = moe.routed_expert_down_proj(routed_in)
        combined = torch.zeros((routed_in.shape[0], moe.moe.expert_latent_dim), dtype=torch.float32)
        for eid in torch.unique(topk_ids).tolist():
            tok_idx, slot_idx = torch.where(topk_ids == eid)
            w1, w2 = moe._expert_w1_w2(eid)
            fc1_in = dequantize_mxfp8_activations(latent_in[tok_idx])
            h = clamped_relu2(
                _ref_linear(fc1_in, w1).to(latent_in.dtype),
                moe.clamp_scale,
                round_before_relu=True,
                out_dtype=torch.float32,
            )
            fc2_in = dequantize_mxfp8_activations(h)
            y_e = _ref_linear(fc2_in, w2).to(latent_in.dtype).float()
            combined.index_add_(0, tok_idx, y_e * topk_w[tok_idx, slot_idx].unsqueeze(-1))
        expected_w4a8 = moe.routed_expert_up_proj(
            rms_norm(combined.to(latent_in.dtype), moe.routed_expert_norm_weight, moe.norm_eps)
        )
        assert torch.equal(y_mxfp8, expected_w4a8)

        # End-to-end routed_first equivalence holds under default W4A8 + both core_numerics modes
        for cmode in ("bf16", "mxfp8_w8a8"):
            assert torch.equal(
                nano_model(tokens, core_numerics=cmode, routed_act_quant="mxfp8", routed_first=False),
                nano_model(tokens, core_numerics=cmode, routed_act_quant="mxfp8", routed_first=True),
            )

        # 7. return_block_outputs=True returns per-block streams for layer bisect
        logits_bo, hidden_bo, block_outs = nano_model(
            tokens, return_hidden_states=True, return_block_outputs=True
        )
        assert torch.equal(logits_bo, out_default)
        assert torch.equal(hidden_bo, hidden_default)
        assert len(block_outs) == nano_cfg.num_blocks
        assert all(b.shape == (tokens.shape[0], nano_cfg.dim * nano_cfg.wide_residual.num_residuals) for b in block_outs)

        with pytest.raises(ValueError, match="Unsupported routed_act_quant"):
            moe.forward_routed(routed_in, routed_act_quant="fp4")  # type: ignore[arg-type]


def test_dense_mqa_attention_tiled_online_softmax_matches_exact():
    from reference.families.nemochonk.ops import dense_mqa_attention

    torch.manual_seed(1101)
    for t_q, past_len in [(17, 0), (11, 19), (1, 27)]:
        t_k = past_len + t_q
        h_q, head_dim = 4, 32
        q = torch.randn(t_q, h_q, head_dim, dtype=torch.float32)
        k = torch.randn(t_k, head_dim, dtype=torch.float32)
        v = torch.randn(t_k, head_dim, dtype=torch.float32)
        scale = head_dim ** -0.5

        # Reference unchunked exact FP32 causal MQA
        qk = torch.einsum("qhd,kd->qhk", q, k) * scale
        q_pos = torch.arange(past_len, past_len + t_q)[:, None]
        k_pos = torch.arange(t_k)[None, :]
        qk = qk.masked_fill((k_pos > q_pos)[:, None, :], float("-inf"))
        expected = torch.einsum("qhk,kd->qhd", torch.softmax(qk, dim=-1), v)

        # Small non-dividing (q_block, k_block) exercises multi-tile online softmax & diagonal masks
        tiled = dense_mqa_attention(q, k, v, q_block=3, k_block=5)
        torch.testing.assert_close(tiled, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            dense_mqa_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), q_block=3, k_block=5).float(),
            dense_mqa_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), q_block=64, k_block=1024).float(),
            atol=1e-2,
            rtol=1e-2,
        )

    # Sparse MQA row-chunking is bitwise-identical across q_block sizes (independent query rows).
    from families.nemochonk import sparse_mqa_attention

    torch.manual_seed(1102)
    qs = torch.randn(11, 4, 32, dtype=torch.bfloat16)
    ks = torch.randn(20, 32, dtype=torch.bfloat16)
    vs = torch.randn(20, 32, dtype=torch.bfloat16)
    idx = torch.randint(-1, 20, (11, 6), dtype=torch.int32)
    idx[4] = -1  # all-masked row edge case
    assert torch.equal(
        sparse_mqa_attention(qs, ks, vs, idx, q_block=3),
        sparse_mqa_attention(qs, ks, vs, idx, q_block=256),
    )


def test_wide_residual_write_keeps_fp32_retention_and_write():
    """Bisect Fix #1: retention, write, and FMA stay FP32 before final cast (`wide_residual.py:179-183`)."""
    from families.nemochonk import wide_residual_write

    torch.manual_seed(1201)
    t_len, dim, n_res = 7, 16, 3
    streams = (torch.randn(t_len, n_res * dim) * 2.5).to(torch.bfloat16)
    update = (torch.randn(t_len, dim) * 1.3).to(torch.bfloat16)
    write_logit = torch.tensor([-0.37, 0.19, 1.13], dtype=torch.bfloat16)
    retention_logit = torch.tensor([-1.7, 0.23, 2.41], dtype=torch.bfloat16)
    max_forget = 0.9

    got = wide_residual_write(streams, update, write_logit, retention_logit, max_forget, n_res)

    write_f32 = (2.0 * torch.sigmoid(write_logit.float())).view(1, n_res, 1)
    ret_f32 = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, n_res, 1)
    expected_fp32_fma = (
        streams.view(t_len, n_res, dim).float() * ret_f32 + update.view(t_len, 1, dim).float() * write_f32
    ).to(torch.bfloat16).reshape(t_len, n_res * dim)
    assert torch.equal(got, expected_fp32_fma)

    # Confirm BF16-truncated retention/write differs on the same inputs (so the regression guard has teeth).
    bf16_truncated = (
        streams.view(t_len, n_res, dim).float() * ret_f32.to(torch.bfloat16).float()
        + update.view(t_len, 1, dim).float() * write_f32.to(torch.bfloat16).float()
    ).to(torch.bfloat16).reshape(t_len, n_res * dim)
    assert not torch.equal(got, bf16_truncated)

    # FP32 `update` (e.g. routed_out.float() + shared_out.float()) must not be prematurely rounded to BF16.
    update_f32 = update.float() + 3.125e-3
    got_f32_upd = wide_residual_write(streams, update_f32, write_logit, retention_logit, max_forget, n_res)
    expected_f32_upd = (
        streams.view(t_len, n_res, dim).float() * ret_f32 + update_f32.view(t_len, 1, dim) * write_f32
    ).to(torch.bfloat16).reshape(t_len, n_res * dim)
    assert torch.equal(got_f32_upd, expected_f32_upd)


def test_clamped_relu2_dense_vs_routed_precision_contracts():
    """Bisect Fixes #2 & #3: dense FFN/shared use FP32 tanh+square (`mlp.py:33-35`); routed uses BF16 tanh + FP32 square (`humming/activation.py:101-105`)."""
    from families.nemochonk import ClampedReLU2FeedForward, clamped_relu2

    # 1. `clamped_relu2(..., round_before_relu=True, out_dtype=torch.float32)` keeps exact FP32 square.
    x_bf16 = torch.tensor([1.0078125, 3.140625, 16.5, -2.0], dtype=torch.bfloat16)
    sq_f32 = clamped_relu2(x_bf16, 16.0, round_before_relu=True, out_dtype=torch.float32)
    sq_bf16 = clamped_relu2(x_bf16, 16.0, round_before_relu=True)
    assert sq_f32.dtype == torch.float32
    assert sq_bf16.dtype == torch.bfloat16
    clamped_bf16 = (16.0 * torch.tanh(x_bf16.float() / 16.0)).to(torch.bfloat16).float()
    assert torch.equal(sq_f32, torch.relu(clamped_bf16).square())
    # Exact FP32 square cannot be represented identically in BF16.
    assert not torch.equal(sq_f32, sq_bf16.float())

    # 2. `ClampedReLU2FeedForward` applies `round_before_relu=False` matching `_clamped_relu2_kernel`.
    torch.manual_seed(1202)
    ffn = ClampedReLU2FeedForward(hidden_size=32, intermediate_size=64, clamp_scale=16.0)
    with torch.no_grad():
        ffn.w1.weight.copy_((torch.randn(64, 32) * 0.25).to(torch.bfloat16))
        ffn.w2.weight.copy_((torch.randn(32, 64) * 0.25).to(torch.bfloat16))
    x = (torch.randn(5, 32) * 1.2).to(torch.bfloat16)
    got = ffn(x)
    h_ref = clamped_relu2(ffn.w1(x), 16.0, round_before_relu=False)
    expected = ffn.w2(h_ref)
    assert torch.equal(got, expected)


def test_moe_decoder_layer_writes_fp32_routed_plus_shared_without_bf16_round():
    """Bisect Fix #4: MoE block accumulates `routed_out.float() + shared_out.float()` directly into wide_residual_write (`wide_residual.py:165-173`)."""
    from families.nemochonk import LatentShortcutMoE, NemoChonkConfig, NemoChonkForConditionalGeneration

    cfg = NemoChonkConfig.from_dict(_tiny_params(variant="nano"))
    model = NemoChonkForConditionalGeneration(cfg, include_mtp=False, include_vision=False)
    _init_random_model(model, seed=1203)
    moe_layer = next(
        layer for layer in model.language_model.model.layers if isinstance(layer.mlp, LatentShortcutMoE)
    )

    torch.manual_seed(1204)
    streams = (torch.randn(6, cfg.dim * cfg.wide_residual.num_residuals) * 1.5).to(torch.bfloat16)
    with torch.no_grad():
        out_streams, _ = moe_layer(streams, core_numerics="bf16", routed_act_quant="mxfp8")

        # Reproduce exact block path manually using FP32 routed+shared sum into `ffn_wide_residual.write`.
        attn_in = moe_layer.attention_wide_residual.read_normed(streams, moe_layer.attention_norm_weight, cfg.norm_eps)
        if moe_layer.spec.is_gdp:
            attn_out, _ = moe_layer.mixer(attn_in, core_numerics="bf16")
        else:
            attn_out, _, _ = moe_layer.mixer(attn_in, core_numerics="bf16")
        mid = moe_layer.attention_wide_residual.write(streams, attn_out)
        assert moe_layer.ffn_wide_residual is not None and moe_layer.ffn_norm_weight is not None
        ffn_in = moe_layer.ffn_wide_residual.read_normed(mid, moe_layer.ffn_norm_weight, cfg.norm_eps)
        assert moe_layer.mlp is not None and isinstance(moe_layer.mlp, LatentShortcutMoE)
        assert moe_layer.mlp.shortcut_wide_residual is not None and moe_layer.mlp.shortcut_norm_weight is not None
        routed_in = moe_layer.mlp.shortcut_wide_residual.read_normed(
            streams, moe_layer.mlp.shortcut_norm_weight, cfg.norm_eps
        )
        routed_out = moe_layer.mlp.forward_routed(routed_in, routed_act_quant="mxfp8")
        shared_out = moe_layer.mlp.forward_shared(ffn_in, core_numerics="bf16")
        expected = moe_layer.ffn_wide_residual.write(mid, routed_out.float() + shared_out.float())
        assert torch.equal(out_streams, expected)
        # Confirm intermediate BF16 rounding of `routed_out + shared_out` differs on these inputs.
        bf16_sum_streams = moe_layer.ffn_wide_residual.write(
            mid, (routed_out.float() + shared_out.float()).to(streams.dtype)
        )
        assert not torch.equal(out_streams, bf16_sum_streams)


def test_gdp_chunked_fp64_cumsum_handles_extreme_a_log():
    """Bisect Fix #5: FP64 per-chunk cumulative decay prevents catastrophic cancellation for Nano A_log ~ 7.84."""
    from families.nemochonk import gdp_chunked, gdp_recurrent

    torch.manual_seed(1205)
    t_len, h_heads, d_k, d_v, r_steps = 80, 4, 16, 16, 2
    q = torch.randn(t_len, h_heads, d_k, dtype=torch.float32) * 0.5
    k = torch.randn(t_len, h_heads, r_steps, d_k, dtype=torch.float32)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = torch.randn(t_len, h_heads, r_steps, d_v, dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn(t_len, h_heads, r_steps, dtype=torch.float32))

    # Head 0 has Nano's observed extreme decay (~ -39,400/tok from A_log=7.844); heads 1..3 span moderate-to-mild.
    decay_rates = torch.tensor([-39401.0, -50.0, -0.35, -0.02], dtype=torch.float32)
    log_decay = decay_rates.view(1, h_heads) * (0.8 + 0.4 * torch.rand(t_len, h_heads, dtype=torch.float32))

    out_rec, state_rec = gdp_recurrent(q, k, v, log_decay, beta)
    out_chk, state_chk = gdp_chunked(q, k, v, log_decay, beta, chunk_size=32)

    assert torch.isfinite(out_chk).all() and torch.isfinite(state_chk).all()
    torch.testing.assert_close(out_chk, out_rec, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state_chk, state_rec, atol=1e-4, rtol=1e-4)


def test_mtp_fp8_kv_cache_default_and_override():
    """Bisect Fix #6: `fp8_kv_cache=None` honors params.json (`mtp.dsa.fp8_kv_cache`), while explicit override selects FP8/BF16 KV."""
    from families.nemochonk import MTPState, NemoChonkConfig, NemoChonkForConditionalGeneration

    params = _tiny_params(variant="nano")
    assert params["mtp"]["dsa"]["fp8_kv_cache"] is False
    cfg = NemoChonkConfig.from_dict(params)
    model = NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=False)
    _init_random_model(model, seed=1206)

    torch.manual_seed(1207)
    hidden = (torch.randn(5, cfg.dim) * 0.6).to(torch.bfloat16)
    toks = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    embeds = model.language_model.model.embed_tokens[toks]

    with torch.no_grad():
        assert model.mtp is not None
        # Default (`fp8_kv_cache=None`): honors `mtp.dsa.fp8_kv_cache=False` -> BF16 KV cache.
        state_bf16 = MTPState()
        out_bf16 = model.mtp(embeds, hidden, state=state_bf16)
        assert state_bf16.layer_states[0].kv_fp8 is None
        assert state_bf16.layer_states[0].k_bf16 is not None

        # Explicit `fp8_kv_cache=True` (matching vLLM global `kv_cache_dtype="fp8_ds_mla"`): packs 528B FP8 KV rows.
        state_fp8 = MTPState()
        out_fp8 = model.mtp(embeds, hidden, state=state_fp8, fp8_kv_cache=True)
        assert state_fp8.layer_states[0].kv_fp8 is not None
        assert state_fp8.layer_states[0].k_bf16 is None
        assert not torch.equal(out_bf16, out_fp8)
        cos = torch.nn.functional.cosine_similarity(out_bf16.float().reshape(1, -1), out_fp8.float().reshape(1, -1)).item()
        assert cos > 0.999




# ---------------------------------------------------------------------------
# Split points for a layer-by-layer causal pass (MCQ #983)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fp8_indexer", [True, False])
def test_sparse_mqa_prefill_in_query_blocks_matches_one_call(fp8_indexer: bool):
    """Chunked prefill: query blocks of any size, threading `SparseMQAState`, give the one-call bits."""
    from dataclasses import replace

    torch.manual_seed(983)
    cfg = NemoChonkConfig.from_dict(_tiny_params(variant="flash", pattern="*E", sharing="full,off"))
    dsa = replace(cfg.dsa, fp8_indexer=fp8_indexer)
    attention = SparseMQAAttention(cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, dsa, has_indexer=True)
    with torch.no_grad():
        for name, p in attention.named_parameters():
            p.copy_(1.0 + 0.05 * torch.randn_like(p) if "norm" in name and "bias" not in name
                    else 0.08 * torch.randn_like(p))
        x = (torch.randn(45, cfg.dim) * 0.5).to(torch.bfloat16)
        whole, whole_state, whole_topk = attention(x)
        assert (whole_topk[-1] >= 0).sum() == cfg.dsa.topk < x.shape[0]
        for block in (1, 7, 16, 32):
            outputs, topks, state = [], [], None
            for start in range(0, x.shape[0], block):
                out, state, topk = attention(x[start:start + block], state=state)
                outputs.append(out)
                topks.append(topk)
            assert torch.equal(torch.cat(topks), whole_topk), block
            assert torch.equal(torch.cat(outputs), whole), block
            for key in ("kv_fp8", "idx_k_fp8", "idx_k_scale", "idx_k_bf16"):
                ours, theirs = getattr(state, key), getattr(whole_state, key)
                assert (ours is None and theirs is None) or torch.equal(ours, theirs), (block, key)


@pytest.mark.parametrize("variant", ["nano", "flash"])
def test_routed_branch_pieces_compose_forward_routed_in_any_row_split(variant: str):
    """`route`, `latent_input`, `expert_forward` on any split of an expert's rows, and `finish_routed`
    give `forward_routed`'s bits; `forward_mixer` + `forward_ffn` give the block's."""
    from families.nemochonk import NemoChonkDecoderLayer, sigmoid_bias_keys

    cfg = NemoChonkConfig.from_dict(_tiny_params(variant=variant))
    model = NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=False)
    _init_random_model(model, seed=983)
    block = next(layer for layer in model.language_model.model.layers if isinstance(layer.mlp, LatentShortcutMoE))
    assert isinstance(block, NemoChonkDecoderLayer)
    moe = block.mlp
    torch.manual_seed(3)
    with torch.no_grad():
        streams = (torch.randn(29, cfg.dim * cfg.wide_residual.num_residuals) * 0.5).to(torch.bfloat16)
        routed_in = block.shortcut_input(streams)
        for mode in ("mxfp8", "bf16"):
            logits, key, weights, ids = moe.route(routed_in)
            scores, expected_key = sigmoid_bias_keys(logits, moe.router_biases, cfg.moe.router_bias_space)
            assert torch.equal(key, expected_key) and logits.dtype == torch.float32
            assert torch.equal(ids, key.topk(cfg.moe.num_experts_per_tok, dim=-1).indices.to(ids.dtype))
            latent_in, latent_eff = moe.latent_input(routed_in, routed_act_quant=mode)
            combined = torch.zeros((routed_in.shape[0], cfg.moe.expert_latent_dim), dtype=torch.float32)
            for eid in sorted(set(ids.flatten().tolist())):
                rows, slots = torch.where(ids == eid)
                w1, w2 = moe._expert_w1_w2(eid)
                # Rows in chunks of 2, as a calibration pass streams them.
                y = torch.cat([moe.expert_forward(latent_eff[part], w1, w2, dtype=latent_in.dtype, routed_act_quant=mode)
                               for part in rows.split(2)])
                h = moe.expert_activation(latent_eff[rows], w1, dtype=latent_in.dtype, routed_act_quant=mode)
                assert torch.equal(y, moe.expert_output(h, w2, dtype=latent_in.dtype))
                combined.index_add_(0, rows, y.float() * weights[rows, slots].unsqueeze(-1))
            routed = moe.finish_routed(combined, dtype=latent_in.dtype)
            assert torch.equal(routed, moe.forward_routed(routed_in, routed_act_quant=mode)), mode

            whole, _ = block(streams, routed_act_quant=mode)
            after, _ = block.forward_mixer(streams)
            assert torch.equal(block.forward_ffn(after, block.ffn_input(after), routed), whole), mode

        mtp_layer = model.mtp.layers[0]
        hidden = (torch.randn(11, cfg.dim) * 0.5).to(torch.bfloat16)
        ffn_out, residual, _ = mtp_layer(hidden)
        mixed, mtp_routed_in, _ = mtp_layer.forward_mixer(hidden)
        assert torch.equal(mixed, residual)
        assert torch.equal(mtp_layer.forward_ffn(mixed, mtp_layer.mlp.forward_routed(mtp_routed_in)), ffn_out)


@pytest.mark.parametrize("variant", ["flash", "nano"])
def test_layer_major_f32_matches_whole_model(tmp_path, monkeypatch, variant):
    """Use the existing checkpoint generator to exercise the actual block bindings and head."""
    import json
    from families.nemochonk import golden

    monkeypatch.setattr(golden.layer_major, "DEVICE", "cpu")
    raw = _tiny_params(variant=variant)
    (tmp_path / "params.json").write_text(json.dumps(raw))
    source = NemoChonkForConditionalGeneration(NemoChonkConfig.from_dict(raw))
    _init_random_model(source, seed=400)
    tensors = source.checkpoint_tensor_bindings()
    shard = "consolidated-00001-of-00001.safetensors"
    _write_safetensors(tmp_path / shard, tensors)
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard for k in tensors}}))
    family = golden.Family(tmp_path)
    assert family.config.has_mxfp8_core == (variant == "nano") and family.config.core_numerics == "bf16"
    assert not family.config.dsa.fp8_indexer and not family.config.dsa.fp8_kv_cache
    whole = NemoChonkForCausalLM(family.config)
    whole.load_state_dict(source.language_model.state_dict())
    tokens = torch.tensor([1, 4, 15, 29, 7])
    with torch.inference_mode():
        expected = whole.float()(tokens, gdp_mode="chunked", routed_act_quant="bf16")
        hidden = family.embed(tokens.tolist())
        family.release_outer()
        for index in range(family.layers):
            family.check_layer(index)
            block = family.load_layer(index)
            hidden, _, _ = family.forward(block, index, hidden, {})
        family.load_final()
        assert torch.equal(family.final(hidden[0]), expected)
        torch.testing.assert_close(family.official_final(hidden[0]), expected)
        family.release_final()


def test_reference_sources_pin_both_official_checkpoints(tmp_path):
    from families.nemochonk import golden, sources

    assert [blocks for _, _, blocks in sources.CHECKPOINTS.values()] == [52, 40]
    flash, nano = (sources.root_arithmetic(revision) for revision in sources.CHECKPOINTS)
    assert "Flash" in flash["source"] and "Nano" in nano["source"] and "qscale_weight" in nano["arithmetic"]
    with pytest.raises(ValueError, match="unknown NemoChonk snapshot revision"):
        sources.root_arithmetic("0" * 40)
    with pytest.raises(ValueError, match="unknown NemoChonk snapshot revision"):
        sources.identity(tmp_path)
    snapshot = tmp_path / sources.NANO_REVISION
    snapshot.mkdir()
    for name in ("params.json", "tekken.json"):
        (snapshot / name).write_text("{}")
    with pytest.raises(ValueError, match="NemoChonk-Nano-95B-A7B-Preview"):
        sources.identity(snapshot)
    family = object.__new__(golden.Family)
    family.revision = sources.NANO_REVISION
    assert family.provenance()["checkpoint"] == sources.NANO_CHECKPOINT
    assert family.golden_meta()["root_arithmetic"] == nano
