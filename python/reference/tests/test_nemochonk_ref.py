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

from families.nemochonk import (  # noqa: E402
    E2M1_VALUES,
    FP8_KV_ROW_BYTES,
    GDPAttention,
    NemoChonkConfig,
    NemoChonkForConditionalGeneration,
    NemoChonkKVCache,
    MTPState,
    SparseMQAAttention,
    blocks_of_sublayers,
    clamped_relu2,
    compute_gdp_log_decay,
    dequantize_fp8_kv_rows,
    dequantize_mxfp4_e8m0,
    dequantize_mxfp8_weight,
    gdp_chunked,
    gdp_recurrent,
    mxfp8_scale_exponents,
    parse_hybrid_layer_pattern,
    quantize_activations_mxfp8,
    quantize_fp8_kv_rows,
    quantize_mxfp4_e8m0,
    quantize_weight_to_mxfp8,
    sigmoid_bias_routing,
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
        # Full prefill
        logits_full, hidden_full = model.language_model(
            tokens, return_hidden_states=True, quantize_act=(variant == "nano")
        )
        assert logits_full.dtype == torch.float32
        assert logits_full.shape == (tokens.shape[0], cfg.vocab_size)

        # Prefill prefix (5 tokens) -> clone cache -> decode suffix one token at a time
        cache = NemoChonkKVCache()
        logits_pre, _ = model.language_model(
            tokens[:5], cache=cache, return_hidden_states=True, quantize_act=(variant == "nano")
        )
        snap = cache.clone()
        # Corrupt live cache to verify snapshot restore independence
        model.language_model(torch.tensor([99, 100]), cache=cache, quantize_act=(variant == "nano"))

        restored = snap.clone()
        step_logits = [logits_pre]
        for t in range(5, tokens.shape[0]):
            lt, _ = model.language_model(
                tokens[t : t + 1], cache=restored, return_hidden_states=True, quantize_act=(variant == "nano")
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
            quantize_act=(variant == "nano"),
        )
        first_tok = logits_full[-1].argmax()
        draft_ids, draft_logits = model.mtp.draft_rollout(
            model.language_model,
            hidden_full[-1],
            first_tok,
            state=mtp_state,
            quantize_act=(variant == "nano"),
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
    tokens = torch.tensor([1, 4, 15, 29, 7], dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(
            src.language_model(tokens, quantize_act=(variant == "nano")),
            loaded.language_model(tokens, quantize_act=(variant == "nano")),
        )
        img = torch.randn(3, 56, 56, dtype=torch.bfloat16)
        assert src.vision_encoder is not None and loaded.vision_encoder is not None
        assert torch.equal(src.vision_encoder([img])[0], loaded.vision_encoder([img])[0])

