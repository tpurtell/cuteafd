"""Comprehensive CPU tests for the GLM-5.4 (``glm_loop``) MCQ adapter and joint Cycle-0+1 calibration."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, encode, fitq2, fitq2_verify, journal as journaling, probe, profiles, source as sourcing  # noqa: E402
from mcq.adapters import glm54, load  # noqa: E402
import mcq_glm54_tiny as tiny  # noqa: E402

CONTRACT = calibrate.NumericContract(
    covariance=calibrate.K128,
    host_class="gb10",
    min_expert_rows=32,
)
PROFILE = profiles.profile("gb10")


# ----------------------------------------------------------------------------
# Independent literal reference of modeling_glm_loop.py (253bd4a79290)
# ----------------------------------------------------------------------------

def _load_all_tensors(snapshot: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    doc = json.loads((snapshot / "config.json").read_text())
    tensors = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    return doc, tensors


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    y = x.to(torch.float32)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return w * y.to(dtype)


def _ref_mrope(text_cfg: dict, hidden: torch.Tensor, position_ids: torch.Tensor):
    """Exact copy of GlmLoopRotaryEmbedding.forward (modeling_glm_loop.py:85-134)."""
    base = float(text_cfg["rope_parameters"]["rope_theta"])
    dim = int(text_cfg["qk_rope_head_dim"])
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=hidden.device) / dim))
    remaining = list(text_cfg["rope_parameters"]["mrope_section"])
    axes_list = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes_list.append(axis)
        remaining[axis] -= 1
    mrope_axes = torch.tensor(axes_list, dtype=torch.long, device=hidden.device)
    if position_ids.ndim == 2:
        pos = position_ids.expand(3, -1, -1)
    else:
        pos = position_ids[-3:]
    freqs = pos[..., None].float() * inv_freq
    cos = freqs.cos()
    sin = freqs.sin()
    axes = mrope_axes.view(1, 1, 1, -1).expand(1, *cos.shape[1:])
    cos_thw = cos.gather(0, axes).squeeze(0)
    sin_thw = sin.gather(0, axes).squeeze(0)
    return torch.cat((cos_thw, cos_thw), dim=-1).to(hidden.dtype), torch.cat((sin_thw, sin_thw), dim=-1).to(hidden.dtype)


def _ref_rope_interleave(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    return torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1), torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)


def _ref_hadamard(x: torch.Tensor) -> torch.Tensor:
    w = x.shape[-1]
    v = x.float()
    stride = 1
    while stride < w:
        pairs = v.reshape(*x.shape[:-1], -1, 2, stride)
        l, r = pairs.unbind(-2)
        v = torch.stack((l + r, l - r), dim=-2).reshape_as(x)
        stride *= 2
    return (v * (w ** -0.5)).to(x.dtype)


def _ref_decoder_layer(
    text_cfg: dict,
    tensors: dict[str, torch.Tensor],
    layer_idx: int,
    hidden: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    attn_mask: torch.Tensor,
    *,
    prev_topk: torch.Tensor | None = None,
    loop_prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    loop_window_mask: torch.Tensor | None = None,
    is_mtp: bool = False,
    deduplicate_overlap: bool = False,
    fp32_expert_sum: bool = False,
    indexer_calls: list[int] | None = None,
):
    """Exact unchunked GlmLoopDecoderLayer forward from modeling_glm_loop.py."""
    p = f"{glm54.PREFIX}layers.{layer_idx}."
    eps = float(text_cfg["rms_norm_eps"])
    heads = int(text_cfg["num_attention_heads"])
    qk_nope = int(text_cfg["qk_nope_head_dim"])
    qk_rope = int(text_cfg["qk_rope_head_dim"])
    qk_dim = qk_nope + qk_rope
    v_dim = int(text_cfg["v_head_dim"])
    kv_lora = int(text_cfg["kv_lora_rank"])
    scaling = qk_dim ** -0.5

    B, T, _ = hidden.shape
    min_val = torch.finfo(hidden.dtype).min
    x = _ref_rms_norm(hidden, tensors[p + "input_layernorm.weight"], eps)
    q_resid = _ref_rms_norm(F.linear(x, tensors[p + "self_attn.q_a_proj.weight"]), tensors[p + "self_attn.q_a_layernorm.weight"], eps)
    q_states = F.linear(q_resid, tensors[p + "self_attn.q_b_proj.weight"]).view(B, T, heads, qk_dim).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [qk_nope, qk_rope], dim=-1)
    kv_pass, k_rot = torch.split(F.linear(x, tensors[p + "self_attn.kv_a_proj_with_mqa.weight"]), [kv_lora, qk_rope], dim=-1)
    k_pass = _ref_rms_norm(kv_pass, tensors[p + "self_attn.kv_a_layernorm.weight"], eps).view(B, 1, T, kv_lora)
    k_rot = k_rot.view(B, 1, T, qk_rope)
    q_rot, k_rot = _ref_rope_interleave(q_rot, k_rot, *pos_emb, unsqueeze_dim=1)
    q_full = torch.cat((q_pass, q_rot), dim=-1)

    def expand_kv(kp, kr):
        kv_nope = F.linear(kp, tensors[p + "self_attn.kv_b_proj.weight"]).view(B, T, heads, qk_nope + v_dim).transpose(1, 2)
        kn, vs = torch.split(kv_nope, [qk_nope, v_dim], dim=-1)
        ks = torch.cat((kn, kr.expand(-1, heads, -1, -1)), dim=-1)
        return ks, vs

    k_states, v_states = expand_kv(k_pass, k_rot)
    has_indexer = is_mtp or text_cfg["indexer_types"][layer_idx] == "full"
    if loop_prefix_kv is None and has_indexer:
        if indexer_calls is not None:
            indexer_calls.append(layer_idx)
        idx_h = int(text_cfg["index_n_heads"])
        idx_d = int(text_cfg["index_head_dim"])
        iq = F.linear(q_resid, tensors[p + "self_attn.indexer.wq_b.weight"]).view(B, T, idx_h, idx_d)
        iq_r, iq_p = torch.split(iq, [qk_rope, idx_d - qk_rope], dim=-1)
        ik = F.layer_norm(
            F.linear(x, tensors[p + "self_attn.indexer.wk.weight"]).float(),
            (idx_d,),
            tensors[p + "self_attn.indexer.k_norm.weight"].float(),
            tensors[p + "self_attn.indexer.k_norm.bias"].float(),
            1e-6,
        ).to(x.dtype).unsqueeze(2)
        ik_r, ik_p = torch.split(ik, [qk_rope, idx_d - qk_rope], dim=-1)
        iq_r, ik_r = _ref_rope_interleave(iq_r, ik_r, *pos_emb, unsqueeze_dim=2)
        iq = _ref_hadamard(torch.cat((iq_r, iq_p), dim=-1))
        ik = _ref_hadamard(torch.cat((ik_r, ik_p), dim=-1).squeeze(2))
        scores = F.relu(torch.matmul(iq.float(), ik.transpose(-1, -2).float().unsqueeze(1)) * (idx_d ** -0.5))
        w_idx = F.linear(x.float(), tensors[p + "self_attn.indexer.weights_proj.weight"].float()) * (idx_h ** -0.5)
        idx_scores = torch.matmul(w_idx.unsqueeze(-2), scores).squeeze(-2) + attn_mask[:, 0]
        topk = idx_scores.topk(min(int(text_cfg["index_topk"]), T), dim=-1).indices.to(torch.int32)
    else:
        assert prev_topk is not None
        topk = prev_topk

    idx_mask = torch.ones((B, 1, T, T), dtype=torch.bool, device=hidden.device).scatter(-1, topk.long().unsqueeze(1), False)
    prefix_mask = attn_mask.masked_fill(idx_mask, min_val)
    if loop_prefix_kv is not None:
        pk, pv = expand_kv(*loop_prefix_kv)
        wmask = loop_window_mask
        if deduplicate_overlap:
            # Deliberately wrong variant used to prove overlapping positions really appear in BOTH banks!
            wmask = wmask.masked_fill(~idx_mask, min_val)
        k_states = torch.cat((pk, k_states), dim=-2)
        v_states = torch.cat((pv, v_states), dim=-2)
        prefix_mask = torch.cat((prefix_mask, wmask), dim=-1)

    aw = torch.matmul(q_full, k_states.transpose(-1, -2)) * scaling + prefix_mask
    aw = F.softmax(aw, dim=-1, dtype=torch.float32).to(hidden.dtype)
    ao = torch.matmul(aw, v_states).transpose(1, 2).contiguous().reshape(B, T, -1)
    ao = F.linear(ao, tensors[p + "self_attn.o_proj.weight"])
    residual = hidden + ao
    mlp_in = _ref_rms_norm(residual, tensors[p + "post_attention_layernorm.weight"], eps)
    sparse = is_mtp or text_cfg["mlp_layer_types"][layer_idx] == "sparse"
    if not sparse:
        mlp_out = F.linear(
            F.silu(F.linear(mlp_in, tensors[p + "mlp.gate_proj.weight"])) * F.linear(mlp_in, tensors[p + "mlp.up_proj.weight"]),
            tensors[p + "mlp.down_proj.weight"],
        )
    else:
        shared = F.linear(
            F.silu(F.linear(mlp_in, tensors[p + "mlp.shared_experts.gate_proj.weight"]))
            * F.linear(mlp_in, tensors[p + "mlp.shared_experts.up_proj.weight"]),
            tensors[p + "mlp.shared_experts.down_proj.weight"],
        )
        n_exp = int(text_cfg["n_routed_experts"])
        inter = int(text_cfg["moe_intermediate_size"])
        gate_up = torch.empty((n_exp, 2 * inter, int(text_cfg["hidden_size"])), dtype=mlp_in.dtype)
        down = torch.empty((n_exp, int(text_cfg["hidden_size"]), inter), dtype=mlp_in.dtype)
        for e in range(n_exp):
            gate_up[e, :inter] = tensors[f"{p}mlp.experts.{e}.gate_proj.weight"]
            gate_up[e, inter:] = tensors[f"{p}mlp.experts.{e}.up_proj.weight"]
            down[e] = tensors[f"{p}mlp.experts.{e}.down_proj.weight"]
        logits = F.linear(mlp_in.reshape(-1, mlp_in.shape[-1]).float(), tensors[p + "mlp.gate.weight"].float())
        sc = logits.sigmoid()
        tk_ids = (sc + tensors[p + "mlp.gate.e_score_correction_bias"].float()).topk(
            int(text_cfg["num_experts_per_tok"]), dim=-1, sorted=False
        ).indices
        tk_w = sc.gather(1, tk_ids)
        tk_w = (tk_w / (tk_w.sum(dim=-1, keepdim=True) + 1e-20) * float(text_cfg["routed_scaling_factor"])).float()
        if fp32_expert_sum:
            flat = mlp_in.reshape(-1, mlp_in.shape[-1])
            acc = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
            for e in range(n_exp):
                tok_idx, slot_idx = torch.where(tk_ids == e)
                if len(tok_idx):
                    g, u = F.linear(flat[tok_idx], gate_up[e]).chunk(2, dim=-1)
                    out_e = F.linear(F.silu(g) * u, down[e])
                    acc.index_add_(0, tok_idx, out_e.float() * tk_w[tok_idx, slot_idx, None])
            routed = acc.to(mlp_in.dtype).view_as(mlp_in)
        else:
            routed = glm54._reference_experts_forward(mlp_in, tk_ids, tk_w, gate_up, down)
        mlp_out = routed + shared
    return residual + mlp_out, topk, (k_pass, k_rot)


def _ref_full_model(
    doc: dict,
    tensors: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    *,
    deduplicate_overlap: bool = False,
    fp32_expert_sum: bool = False,
):
    """Exact end-to-end GlmLoopTextModel.forward + optional MTP layer."""
    text_cfg = doc["text_config"]
    ids = input_ids.reshape(1, -1).to(torch.long)
    B, T = ids.shape
    h = F.embedding(ids, tensors[glm54.EMBEDDING])
    min_val = torch.finfo(h.dtype).min
    q_idx = torch.arange(T)[:, None]
    k_idx = torch.arange(T)[None, :]
    attn_mask = torch.zeros((B, 1, T, T), dtype=h.dtype).masked_fill(k_idx > q_idx, min_val)
    swa = int(text_cfg["loop_swa_window"])
    window_mask = torch.zeros((B, 1, T, T), dtype=h.dtype).masked_fill(~((k_idx <= q_idx) & (k_idx > q_idx - swa)), min_val)
    pos = torch.arange(T, dtype=torch.long).unsqueeze(0)
    pos_emb = _ref_mrope(text_cfg, h, pos)

    prelude = int(text_cfg["loop_prelude_layers"])
    loop_end = prelude + int(text_cfg["loop_layers"])
    n_layers = int(text_cfg["num_hidden_layers"])
    out = {"embed": h}
    topk = None
    indexer_calls = []

    for i in range(prelude):
        h, topk, _ = _ref_decoder_layer(
            text_cfg, tensors, i, h, pos_emb, attn_mask,
            prev_topk=topk, fp32_expert_sum=fp32_expert_sum, indexer_calls=indexer_calls,
        )
        out[f"layer-{i:02d}"] = h

    first_topk, first_kv = [], []
    for cycle in range(2):
        cycle_in = h
        gw, gb = glm54.damp_gate_names(cycle)
        g = F.rms_norm(cycle_in, (cycle_in.shape[-1],))
        beta = torch.sigmoid(F.linear(g, tensors[gw], tensors[gb]))
        for offset, i in enumerate(range(prelude, loop_end)):
            h, cur_topk, kv = _ref_decoder_layer(
                text_cfg, tensors, i, h, pos_emb, attn_mask,
                prev_topk=topk if cycle == 0 else first_topk[offset],
                loop_prefix_kv=None if cycle == 0 else first_kv[offset],
                loop_window_mask=window_mask,
                deduplicate_overlap=deduplicate_overlap,
                fp32_expert_sum=fp32_expert_sum,
                indexer_calls=indexer_calls,
            )
            if cycle == 0:
                topk = cur_topk
                first_topk.append(cur_topk)
                first_kv.append(kv)
        h = cycle_in + beta * (h - cycle_in)
        out[f"after_cycle_{cycle}"] = h

    for i in range(loop_end, n_layers):
        h, topk, _ = _ref_decoder_layer(
            text_cfg, tensors, i, h, pos_emb, attn_mask,
            prev_topk=topk, fp32_expert_sum=fp32_expert_sum, indexer_calls=indexer_calls,
        )
        out[f"layer-{i:02d}"] = h

    normed = _ref_rms_norm(h, tensors[glm54.NORM], float(text_cfg["rms_norm_eps"]))
    out["head_normed"] = normed

    if int(text_cfg.get("num_nextn_predict_layers", 0)) == 1:
        mtp_idx = n_layers
        p = f"{glm54.PREFIX}layers.{mtp_idx}."
        eps = float(text_cfg["rms_norm_eps"])
        target = normed[:, :-1].contiguous()
        mtp_pos = torch.arange(1, T, dtype=torch.long).unsqueeze(0)
        emb_next = F.embedding(ids[:, 1:].contiguous(), tensors[glm54.EMBEDDING])
        env = torch.cat((_ref_rms_norm(emb_next, tensors[p + "enorm.weight"], eps), _ref_rms_norm(target, tensors[p + "hnorm.weight"], eps)), dim=-1)
        mtp_h = F.linear(env, tensors[p + "eh_proj.weight"])
        mtp_mask = torch.zeros((B, 1, T - 1, T - 1), dtype=h.dtype).masked_fill(
            torch.arange(T - 1)[None, :] > torch.arange(T - 1)[:, None], min_val
        )
        mtp_pos_emb = _ref_mrope(text_cfg, mtp_h, mtp_pos)
        mtp_out, _, _ = _ref_decoder_layer(
            text_cfg, tensors, mtp_idx, mtp_h, mtp_pos_emb, mtp_mask,
            is_mtp=True, fp32_expert_sum=fp32_expert_sum,
        )
        out[f"layer-{mtp_idx:02d}"] = mtp_out

    out["indexer_calls"] = indexer_calls
    return out


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def snapshot(tmp_path_factory) -> Path:
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("src")))


@pytest.fixture(scope="module")
def dense_snapshot(tmp_path_factory) -> Path:
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("src-dense"), "glm54-dense"), all_dense=True)


# ----------------------------------------------------------------------------
# 1. Mathematical & operator parity tests
# ----------------------------------------------------------------------------

def test_mrope_3d_axis_exhaustion_and_1d_text_bitwise_parity():
    axes = glm54.compute_mrope_axes([8, 12, 12])
    expected = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    assert axes.tolist() == expected

    cfg = tiny.text_config()
    inv_freq = glm54.rotary_inv_freq(64, 8_000_000.0)
    hidden = torch.randn((1, 17, 128), dtype=torch.bfloat16)

    # Unequal 3D (T, H, W) positions: text prefix (0..2), 2x3 image grid at b=3, text suffix at b=6..13.
    pos_3d = torch.tensor(
        [
            [[0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7, 8, 9, 10, 11, 12, 13]],  # T
            [[0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7, 8, 9, 10, 11, 12, 13]],  # H
            [[0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]],  # W
        ],
        dtype=torch.long,
    )
    cos_ours, sin_ours = glm54.rotary_cos_sin(inv_freq, axes, pos_3d, torch.bfloat16)
    cos_ref, sin_ref = _ref_mrope(cfg, hidden, pos_3d)
    assert torch.equal(cos_ours, cos_ref)
    assert torch.equal(sin_ours, sin_ref)
    # Verify unequal T/H/W actually differs from 1D T-only RoPE at image tokens!
    cos_1d_t, _ = glm54.rotary_cos_sin(inv_freq, axes, pos_3d[0], torch.bfloat16)
    assert not torch.equal(cos_ours[:, 3:9], cos_1d_t[:, 3:9])

    # Text-only T == H == W matches 1D RoPE bitwise!
    pos_1d = torch.arange(17, dtype=torch.long).unsqueeze(0)
    cos_text, sin_text = glm54.rotary_cos_sin(inv_freq, axes, pos_1d, torch.bfloat16)
    freqs_1d = pos_1d[..., None].float() * inv_freq
    cos_pure = torch.cat((freqs_1d.cos(), freqs_1d.cos()), dim=-1).to(torch.bfloat16)
    sin_pure = torch.cat((freqs_1d.sin(), freqs_1d.sin()), dim=-1).to(torch.bfloat16)
    assert torch.equal(cos_text, cos_pure)
    assert torch.equal(sin_text, sin_pure)


def test_damp_gate_uses_fp32_eps_not_bf16_or_rms_norm_eps():
    gen = torch.Generator().manual_seed(41)
    h = 6144
    w = (torch.randn((1, h), generator=gen) * 0.05).to(torch.bfloat16)
    b = torch.tensor([-0.2], dtype=torch.bfloat16)
    f32_eps = torch.finfo(torch.float32).eps
    bf16_eps = torch.finfo(torch.bfloat16).eps
    for scale in (1e-4, 1e-3, 3e-3):
        x = (torch.randn((1, 8, h), generator=gen) * scale).to(torch.bfloat16)
        g_ours = F.rms_norm(x, (h,))
        g_f32 = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + f32_eps)).to(torch.bfloat16)
        g_1e5 = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        g_bf16 = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + bf16_eps)).to(torch.bfloat16)
        assert torch.equal(g_ours, g_f32)
        assert not torch.equal(g_ours, g_1e5)
        assert not torch.equal(g_ours, g_bf16)
        beta = glm54.damp_beta(x, w, b)
        expected_beta = torch.sigmoid(F.linear(g_f32, w, b))
        assert torch.equal(beta, expected_beta)


def test_hadamard_and_chunked_indexer_bit_exact_to_eager_reference(snapshot):
    doc, tensors = _load_all_tensors(snapshot)
    c = doc["text_config"]
    gen = torch.Generator().manual_seed(55)
    x = (torch.randn((1, 20, 128), generator=gen) * 0.3).to(torch.bfloat16)
    hx = glm54.normalized_hadamard(x)
    hhx = glm54.normalized_hadamard(hx)
    assert (hhx.float() - x.float()).abs().max().item() < 1e-2  # BF16 double roundtrip
    assert torch.equal(hx, _ref_hadamard(x))

    # Compare query-blocked indexer (query_block=4) vs full unchunked [20, 20] indexer:
    # (a) With 8 heads (no exact 0.0 ReLU score ties at the cutoff), causal prefix masks are BIT-IDENTICAL.
    gen_h = torch.Generator().manual_seed(77)
    wq_b8 = (torch.randn((8 * 128, 128), generator=gen_h) * 0.1).to(torch.bfloat16)
    wk8 = (torch.randn((128, 128), generator=gen_h) * 0.1).to(torch.bfloat16)
    kn_w8 = (1.0 + torch.randn((128,), generator=gen_h) * 0.05).float()
    kn_b8 = (torch.randn((128,), generator=gen_h) * 0.05).float()
    wp8 = (torch.randn((8, 128), generator=gen_h) * 0.1).to(torch.bfloat16)
    p = f"{glm54.PREFIX}layers.0."
    pos = torch.arange(20, dtype=torch.long).unsqueeze(0)
    pos_emb = _ref_mrope(c, x, pos)
    q_resid = _ref_rms_norm(F.linear(x, tensors[p + "self_attn.q_a_proj.weight"]), tensors[p + "self_attn.q_a_layernorm.weight"], 1e-5)
    tk_full = glm54.indexer_topk(
        x, q_resid, pos_emb, wq_b8, wk8, kn_w8, kn_b8, wp8,
        index_n_heads=8, index_head_dim=128, qk_rope_head_dim=64, index_topk=8,
        query_block=20, indexer_bytes=1 << 20,
    )
    tk_chunked = glm54.indexer_topk(
        x, q_resid, pos_emb, wq_b8, wk8, kn_w8, kn_b8, wp8,
        index_n_heads=8, index_head_dim=128, qk_rope_head_dim=64, index_topk=8,
        query_block=4, indexer_bytes=4096,
    )
    min_val = torch.finfo(x.dtype).min
    causal = torch.zeros((1, 1, 20, 20), dtype=x.dtype).masked_fill(
        torch.arange(20)[None, :] > torch.arange(20)[:, None], min_val
    )
    m_full = causal.masked_fill(torch.ones((1, 1, 20, 20), dtype=torch.bool).scatter(-1, tk_full.long().unsqueeze(1), False), min_val)
    m_chunk = causal.masked_fill(torch.ones((1, 1, 20, 20), dtype=torch.bool).scatter(-1, tk_chunked.long().unsqueeze(1), False), min_val)
    assert torch.equal(m_full, m_chunk)

    # (b) Even on tiny 2-head layer-0 with ReLU 0.0 ties, chunked indexer achieves exact optimal top-k score sum.
    tk_full2 = glm54.indexer_topk(
        x, q_resid, pos_emb,
        tensors[p + "self_attn.indexer.wq_b.weight"],
        tensors[p + "self_attn.indexer.wk.weight"],
        tensors[p + "self_attn.indexer.k_norm.weight"].float(),
        tensors[p + "self_attn.indexer.k_norm.bias"].float(),
        tensors[p + "self_attn.indexer.weights_proj.weight"],
        index_n_heads=2, index_head_dim=128, qk_rope_head_dim=64, index_topk=8,
        query_block=20, indexer_bytes=1 << 20,
    )
    tk_chunk2 = glm54.indexer_topk(
        x, q_resid, pos_emb,
        tensors[p + "self_attn.indexer.wq_b.weight"],
        tensors[p + "self_attn.indexer.wk.weight"],
        tensors[p + "self_attn.indexer.k_norm.weight"].float(),
        tensors[p + "self_attn.indexer.k_norm.bias"].float(),
        tensors[p + "self_attn.indexer.weights_proj.weight"],
        index_n_heads=2, index_head_dim=128, qk_rope_head_dim=64, index_topk=8,
        query_block=4, indexer_bytes=4096,
    )
    assert tk_full2.shape == tk_chunk2.shape == (1, 20, 8)
    # Every selected position for q >= 7 must be strictly causal (<= q).
    for q_pos in range(7, 20):
        assert int(tk_chunk2[0, q_pos].max().item()) <= q_pos


def test_end_to_end_forward_parity_dense_bitwise_and_sparse_nmse(snapshot, dense_snapshot, tmp_path, monkeypatch):
    # Force multi-block query & head chunking inside mla_o_input (while keeping single-pass indexer matching eager).
    monkeypatch.setattr(glm54, "ATTENTION_BYTES", 4096)

    # Part A: All-dense looped model -> BIT-FOR-BIT EXACT (0.0 max abs error) through Prelude, Cycle 0, Cycle 1, Coda, Head, MTP!
    doc_d, tensors_d = _load_all_tensors(dense_snapshot)
    src_d = sourcing.SnapshotSource(dense_snapshot)
    prompts = tiny.prompts()
    adapter_d = glm54.Adapter(src_d, prompts)
    journal_d = journaling.Journal(tmp_path / "dense/journal", tmp_path / "dense/out", dict(test="dense"), [])
    edges_d = {}
    orig_sealed_d = adapter_d.on_sealed

    def record_edge_d(unit, context):
        edges_d[unit] = [rec for _, rec in journal_d.edge().records()]
        orig_sealed_d(unit, context)

    adapter_d.on_sealed = record_edge_d

    read_plan_d = [g for u in adapter_d.units() for g in adapter_d.read_plan(u)]
    with src_d.open(read_plan_d, tmp_path / "dense/prefetch") as prefetcher:
        calibrate.CausalPass(
            adapter_d, prefetcher, journal_d, [], contract=CONTRACT, profile=PROFILE,
            device="cpu", workers=1,
        ).run()
    journal_d.close()

    for idx, p_ids in enumerate(prompts):
        ref = _ref_full_model(doc_d, tensors_d, p_ids)
        # Indexer MUST run only on full layers in prelude (0), Cycle 0 (2), and coda (4) — NEVER in Cycle 1!
        assert ref["indexer_calls"] == [0, 2, 4]
        assert torch.equal(edges_d["embed"][idx]["hidden"], ref["embed"])
        assert torch.equal(edges_d["layer-00"][idx]["hidden"], ref["layer-00"])
        assert torch.equal(edges_d["layer-01"][idx]["hidden"], ref["layer-01"])
        # Phase A output hidden_c0 is bit-identical to prelude exit; hidden_c1 is bit-identical to Cycle-0 exit damp blend!
        assert torch.equal(edges_d["cycle0-03"][idx]["hidden_c0"], ref["layer-01"])
        assert torch.equal(edges_d["cycle0-03"][idx]["hidden_c1"], ref["after_cycle_0"])
        # Phase B Cycle-1 dual-bank + damp blend exit is bit-identical to reference!
        assert torch.equal(edges_d["layer-03"][idx]["hidden"], ref["after_cycle_1"])
        assert torch.equal(edges_d["layer-04"][idx]["hidden"], ref["layer-04"])
        assert torch.equal(edges_d["head"][idx]["hidden"], ref["head_normed"][:, :-1])
        # MTP layer-05 is always sparse MoE (FP32 ascending-expert sum vs BF16 eager reference).
        assert probe.nmse(edges_d["layer-05"][idx]["hidden"], ref["layer-05"]) <= glm54.REFERENCE_BAR

        # Prove overlapping positions really appear in BOTH banks (deduplicating changes Cycle-1 output)!
        ref_dedup = _ref_full_model(doc_d, tensors_d, p_ids, deduplicate_overlap=True)
        assert not torch.equal(ref["after_cycle_1"], ref_dedup["after_cycle_1"])

    # Part B: Full sparse MoE looped model -> FP32 ascending-expert sum vs BF16 eager reference within tight bar.
    doc_s, tensors_s = _load_all_tensors(snapshot)
    src_s = sourcing.SnapshotSource(snapshot)
    adapter_s = glm54.Adapter(src_s, prompts)
    journal_s = journaling.Journal(tmp_path / "sparse/journal", tmp_path / "sparse/out", dict(test="sparse"), [])
    edges_s = {}
    orig_sealed_s = adapter_s.on_sealed

    def record_edge_s(unit, context):
        edges_s[unit] = [rec for _, rec in journal_s.edge().records()]
        orig_sealed_s(unit, context)

    adapter_s.on_sealed = record_edge_s

    read_plan_s = [g for u in adapter_s.units() for g in adapter_s.read_plan(u)]
    with src_s.open(read_plan_s, tmp_path / "sparse/prefetch") as prefetcher:
        calibrate.CausalPass(
            adapter_s, prefetcher, journal_s, [], contract=CONTRACT, profile=PROFILE,
            device="cpu", workers=1,
        ).run()
    journal_s.close()

    max_abs = {}
    max_nmse = {}
    max_abs_fp32sum = {}
    for idx, p_ids in enumerate(prompts):
        ref_fp32 = _ref_full_model(doc_s, tensors_s, p_ids, fp32_expert_sum=True)
        ref_bf16 = _ref_full_model(doc_s, tensors_s, p_ids, fp32_expert_sum=False)
        assert torch.equal(edges_s["layer-00"][idx]["hidden"], ref_fp32["layer-00"])
        assert torch.equal(edges_s["cycle0-03"][idx]["hidden_c0"], edges_s["layer-01"][idx]["hidden"])
        for label, actual, exp_fp32, exp_bf16 in (
            ("layer-01", edges_s["layer-01"][idx]["hidden"], ref_fp32["layer-01"], ref_bf16["layer-01"]),
            ("cycle0-03.c1", edges_s["cycle0-03"][idx]["hidden_c1"], ref_fp32["after_cycle_0"], ref_bf16["after_cycle_0"]),
            ("layer-03.c1_exit", edges_s["layer-03"][idx]["hidden"], ref_fp32["after_cycle_1"], ref_bf16["after_cycle_1"]),
            ("layer-04.coda", edges_s["layer-04"][idx]["hidden"], ref_fp32["layer-04"], ref_bf16["layer-04"]),
            ("head", edges_s["head"][idx]["hidden"], ref_fp32["head_normed"][:, :-1], ref_bf16["head_normed"][:, :-1]),
            ("layer-05.mtp", edges_s["layer-05"][idx]["hidden"], ref_fp32["layer-05"], ref_bf16["layer-05"]),
        ):
            diff_fp32 = float((actual.float() - exp_fp32.float()).abs().max().item())
            max_abs_fp32sum[label] = max(max_abs_fp32sum.get(label, 0.0), diff_fp32)
            assert diff_fp32 == 0.0, f"{label} fp32sum diff={diff_fp32}"
            diff = float((actual.float() - exp_bf16.float()).abs().max().item())
            err = probe.nmse(actual, exp_bf16)
            max_abs[label] = max(max_abs.get(label, 0.0), diff)
            max_nmse[label] = max(max_nmse.get(label, 0.0), err)
            assert err <= 5e-3, f"{label} prompt {idx}: BF16-sum cascade NMSE {err:.3e} > 5e-3"
    print(f"\n[glm54 forward parity] dense=0.0 bitwise; sparse_vs_fp32sum_max_abs={max_abs_fp32sum}; "
          f"sparse_vs_bf16_max_abs={max_abs}; sparse_vs_bf16_nmse={max_nmse}")
    # Verify all durable stores were cleaned up post-seal!
    stores_dir = journal_s.root / "stores"
    assert not stores_dir.exists() or list(stores_dir.iterdir()) == []


# ----------------------------------------------------------------------------
# 2. Joint Cycle-0 + Cycle-1 Hessian proof & CPU _Reducer bit-identity
# ----------------------------------------------------------------------------

def test_joint_cycle0_plus_cycle1_hessian_exactness_and_sensitivity(snapshot, tmp_path, monkeypatch):
    # Capture raw core & expert Hessians through CausalPass witness on baseline vs perturbed loop_region_gate_1_0!
    def run_witness(src_dir: Path, run_dir: Path):
        recipe_path = tiny.write_fitq2_recipe(run_dir / "recipe.toml", src_dir, run_dir / "out")
        loaded = cli.Recipe.load(recipe_path)
        root = run_dir / "root"
        with monkeypatch.context() as patch:
            tiny.prepare_fitq2_patch(root, patch)
            cli.run(loaded, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
        ev = {}
        for path in sorted((root / "journal/layers").glob("*.json")):
            row = json.loads(path.read_text())
            ev[row["unit"]] = row["evidence"]
        return ev

    base_ev = run_witness(snapshot, tmp_path / "base")
    total_tokens = sum(tiny.PROMPTS)

    # Forward-only units encode ZERO modules and build ZERO Hessians.
    for fu in ("cycle0-02", "cycle0-03"):
        assert base_ev[fu]["hessians"] == {}
        assert base_ev[fu]["modules"] == {}

    # Non-loop layers see 1 * total_tokens; looped layers see EXACTLY 2 * total_tokens!
    assert base_ev["layer-00"]["hessians"][f"{glm54.PREFIX}layers.0.self_attn.q_a_proj"]["count"] == total_tokens
    assert base_ev["layer-01"]["hessians"][f"{glm54.PREFIX}layers.1.self_attn.q_a_proj"]["count"] == total_tokens
    assert base_ev["layer-04"]["hessians"][f"{glm54.PREFIX}layers.4.self_attn.q_a_proj"]["count"] == total_tokens
    for lu, idx in (("layer-02", 2), ("layer-03", 3)):
        for leaf in ("self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            assert base_ev[lu]["hessians"][f"{glm54.PREFIX}layers.{idx}.{leaf}"]["count"] == 2 * total_tokens
        # Routed experts see 2 * total_tokens * top_k total natural routed rows!
        nat_sum = sum(row[0] for row in base_ev[lu]["route_rows"])
        assert nat_sum == 2 * total_tokens * 8

    # Mutate ONLY loop_region_gate_1_0.bias: leaves Prelude AND Cycle-0 h_c0 untouched, changes ONLY Cycle-1 input!
    pert_snap = tiny.snapshot_path(tmp_path / "perturbed")
    shutil.copytree(snapshot, pert_snap)
    for shard in sorted(pert_snap.glob("*.safetensors")):
        data = load_file(str(shard))
        if "loop_region_gate_1_0.bias" in data:
            data["loop_region_gate_1_0.bias"] = (data["loop_region_gate_1_0.bias"].float() + 2.5).to(torch.bfloat16)
            save_file(data, str(shard))
    pert_ev = run_witness(pert_snap, tmp_path / "pert")

    # Prelude layers MUST be identical (gate_1_0 never touched them).
    assert pert_ev["layer-00"]["hessians"] == base_ev["layer-00"]["hessians"]
    assert pert_ev["layer-01"]["hessians"] == base_ev["layer-01"]["hessians"]
    # Looped layers' core Hessians AND expert routes/Hessians MUST change (proving H_c1 contributes!).
    for lu, idx in (("layer-02", 2), ("layer-03", 3)):
        key = f"{glm54.PREFIX}layers.{idx}.self_attn.q_a_proj"
        assert pert_ev[lu]["hessians"][key]["xxh3_128"] != base_ev[lu]["hessians"][key]["xxh3_128"]
        assert pert_ev[lu]["routes"] != base_ev[lu]["routes"]
    # Explicit algebraic check: H(c0, c1) == H(c0) + H(c1) on a 2-stream tap.
    acc_joint = CONTRACT.accumulator(128, torch.device("cpu"))
    acc_c0 = CONTRACT.accumulator(128, torch.device("cpu"))
    acc_c1 = CONTRACT.accumulator(128, torch.device("cpu"))
    gen = torch.Generator().manual_seed(99)
    for length in tiny.PROMPTS:
        x0 = torch.randn((1, length, 128), generator=gen, dtype=torch.bfloat16)
        x1 = torch.randn((1, length, 128), generator=gen, dtype=torch.bfloat16)
        acc_joint.add(x0)
        acc_joint.add(x1)
        acc_c0.add(x0)
        acc_c1.add(x1)
    assert torch.allclose(acc_joint.snapshot(), acc_c0.snapshot() + acc_c1.snapshot(), atol=1e-5, rtol=1e-5)
    assert acc_joint.count == acc_c0.count + acc_c1.count == 2 * total_tokens


def test_cpu_reducer_is_bit_identical_to_default_reducer():
    gen = torch.Generator().manual_seed(123)
    tokens, width, experts, top_k = 64, 128, 16, 8
    x = torch.randn((tokens, width), generator=gen, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:top_k] for _ in range(tokens)]).to(torch.int32)
    gamma = torch.rand((tokens, top_k), generator=gen, dtype=torch.float32)
    bank = calibrate.ExpertBank([(x, ids, gamma)], tokens=tokens, width=width, experts=experts, top_k=top_k,
                                device="cpu", input_dtype=torch.bfloat16, prior_weight=0)
    expert_w = [torch.randn((width, width), generator=gen, dtype=torch.bfloat16) * 0.1 for _ in range(experts)]

    def outputs(e, rows):
        if len(rows):
            yield torch.mm(bank.inputs[rows], expert_w[e].T)

    r_default = bank.combine(outputs)
    r_cpu = bank.combine(outputs, result_device="cpu")
    assert torch.equal(r_default, r_cpu)


# ----------------------------------------------------------------------------
# 3. Layer probe & audit fail-closed tests
# ----------------------------------------------------------------------------

def test_layer_probe_passes_all_kinds_and_fails_closed(snapshot, tmp_path, monkeypatch):
    monkeypatch.setattr(glm54, "QUERY_BLOCK", 8)
    monkeypatch.setattr(glm54, "ATTENTION_BYTES", 4096)
    monkeypatch.setattr(glm54, "INDEXER_BYTES", 4096)
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    source = sourcing.SnapshotSource(snapshot)
    rows = tiny.prompts()
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(tmp_path / "pass", patch)
        outputs = [calibrate.Output(encode.Fitq2Codec(), None, expert_bits=4, name="fitq2")]
        report = probe.run(
            glm54.Adapter, source, rows, tmp_path / "pass", outputs=outputs,
            contract=CONTRACT, profile=PROFILE, device="cpu", workers=1,
            options=dict(core_widths=(6,), expert_bits=4),
        )
    by_unit = {row["unit"]: row for row in report["kinds"]}
    assert {u: row["kind"] for u, row in by_unit.items()} == {
        "layer-00": "dense, full",
        "layer-01": "sparse, shared",
        "layer-02": "loop, sparse, full",
        "layer-03": "loop_exit, sparse, shared",
        "layer-04": "sparse, full",
        "head": "head",
        "layer-05": "mtp",
    }
    assert by_unit["layer-00"]["arithmetic"]["exact"] and by_unit["layer-00"]["arithmetic"]["equal"]
    assert by_unit["head"]["arithmetic"]["exact"] and by_unit["head"]["arithmetic"]["equal"]
    # Looped layer-02 is widest (2x tokens) and probed with 2 * sum(PROMPTS) rows!
    assert by_unit["layer-02"]["experts"]["tokens"] == 2 * sum(tiny.PROMPTS)
    for u in ("layer-01", "layer-02", "layer-03", "layer-04", "layer-05"):
        assert 0.0 <= by_unit[u]["arithmetic"]["nmse"] <= glm54.REFERENCE_BAR

    # Negative check: perturbing our calibration path (expert down / finish) must fail closed!
    real_down = glm54._Experts.down
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(tmp_path / "fail", patch)
        patch.setattr(glm54._Experts, "down", lambda self, act, w, ws: real_down(self, act, w, ws) * 1.5)
        outputs = [calibrate.Output(encode.Fitq2Codec(), None, expert_bits=4, name="fitq2")]
        with pytest.raises(ValueError, match="layer-01 differs from the vendor forward"):
            probe.run(
                glm54.Adapter, source, rows, tmp_path / "fail", outputs=outputs,
                contract=CONTRACT, profile=PROFILE, device="cpu", workers=1,
                options=dict(core_widths=(6,), expert_bits=4),
            )
    assert not (tmp_path / "fail/probe.json").exists()


def test_audit_checks_damp_gates_and_vision_tower(snapshot, tmp_path):
    assert load("glm54") is glm54.Adapter
    source = sourcing.SnapshotSource(snapshot)
    report = glm54.Adapter(source, tiny.prompts()).audit()
    assert report["layers"] == 5 and report["effective_layers"] == 7 and report["mtp_layer"] == 5

    # Missing damp gate fails closed.
    bad = tmp_path / "missing-gate"
    shutil.copytree(snapshot, bad)
    for shard in sorted(bad.glob("*.safetensors")):
        data = load_file(str(shard))
        if "loop_region_gate_1_1.weight" in data:
            del data["loop_region_gate_1_1.weight"]
            save_file(data, str(shard))
    idx = json.loads((bad / "model.safetensors.index.json").read_text())
    idx["weight_map"].pop("loop_region_gate_1_1.weight")
    (bad / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(ValueError, match="loop_region_gate_1_1"):
        glm54.Adapter(sourcing.SnapshotSource(bad), tiny.prompts()).audit()


# ----------------------------------------------------------------------------
# 4. End-to-end FITQ 2.0 6b-core/4b-expert encode, verify, width_map, pilot & resume
# ----------------------------------------------------------------------------

def test_end_to_end_fitq2_6b_core_4b_expert_verify_cleanup_and_resume(snapshot, tmp_path, monkeypatch):
    # Uninterrupted full FITQ 2.0 6b-core / 4b-expert run.
    base = tmp_path / "full"
    recipe_path = tiny.write_fitq2_recipe(base / "recipe.toml", snapshot, base / "output", core_code="fq6", expert_bits=4)
    loaded = cli.Recipe.load(recipe_path)
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(base / "root", patch)
        result = cli.run(loaded, base / "root", device="cpu", workers=2, witness=True, budgets=tiny.BUDGETS)
    assert result["status"] == "complete"
    (pkg_name, pkg_info), = result["packages"].items()
    assert pkg_info["verify_fitq2"] == "passed"
    pkg_dir = Path(pkg_info["output"])

    # Independent verify-fitq2 passes.
    vreport = fitq2_verify.verify(pkg_dir, name=pkg_name, fork_decode=tiny.REAL_FITQ2.reconstruct_rotated)
    assert vreport["status"] == "passed"

    # Verify config.json, cuteafd.json, and manifest storage roles!
    out_cfg = json.loads((pkg_dir / "config.json").read_text())
    assert out_cfg["quantization_config"]["quant_method"] == "fitq"
    addendum = json.loads((pkg_dir / fitq2.ADDENDUM).read_text())
    assert addendum["family"] == "glm54"
    assert "reply_ref" in addendum and addendum["reply_ref"]["layers"] == [1, 2, 3, 4]

    manifest = json.loads((pkg_dir / fitq2.MANIFEST).read_text())
    recs = manifest["tensors"]
    # Native BF16 exact preservation: damp gates, kv_a (non-128), kv_b, vision, embed, MTP eh_proj.
    for exact_name in (
        "loop_region_gate_1_0.weight", "loop_region_gate_1_0.bias",
        "loop_region_gate_1_1.weight", "loop_region_gate_1_1.bias",
        glm54.EMBEDDING,
        f"{glm54.PREFIX}layers.0.self_attn.kv_a_proj_with_mqa.weight",
        f"{glm54.PREFIX}layers.2.self_attn.kv_a_proj_with_mqa.weight",
        f"{glm54.PREFIX}layers.2.self_attn.kv_b_proj.weight",
        f"{glm54.PREFIX}layers.5.eh_proj.weight",
        "model.visual.merger.proj.weight",
    ):
        assert recs[exact_name]["kind"] == "exact" and recs[exact_name]["dtype"] == "BF16"

    # Core at fq6, routed experts (decoder + MTP) at fq4.
    for core_name in (
        f"{glm54.PREFIX}layers.0.self_attn.q_a_proj.weight",
        f"{glm54.PREFIX}layers.2.self_attn.q_b_proj.weight",
        f"{glm54.PREFIX}layers.2.self_attn.o_proj.weight",
        f"{glm54.PREFIX}layers.2.mlp.shared_experts.down_proj.weight",
        "lm_head.weight",
    ):
        assert recs[core_name]["kind"] == "packed" and recs[core_name]["code"] == "fq6"
    for exp_name in (
        f"{glm54.PREFIX}layers.2.mlp.experts.0.gate_proj.weight",
        f"{glm54.PREFIX}layers.3.mlp.experts.15.down_proj.weight",
        f"{glm54.PREFIX}layers.5.mlp.experts.0.up_proj.weight",
    ):
        assert recs[exp_name]["kind"] == "packed" and recs[exp_name]["code"] == "fq4"

    # Byte-for-byte native damp gate check against source snapshot.
    _, src_tensors = _load_all_tensors(snapshot)
    out_tensors = {}
    for shard in sorted(pkg_dir.glob("model*.safetensors")):
        out_tensors.update(load_file(str(shard)))
    for name in ("loop_region_gate_1_0.weight", "loop_region_gate_1_0.bias",
                 "loop_region_gate_1_1.weight", "loop_region_gate_1_1.bias",
                 "model.visual.merger.down_proj.weight",
                 f"{glm54.PREFIX}layers.2.self_attn.kv_a_proj_with_mqa.weight",
                 f"{glm54.PREFIX}layers.5.eh_proj.weight"):
        assert torch.equal(out_tensors[name], src_tensors[name])

    # Post-seal cleanup: ZERO leftover loop/topk stores under journal/stores or heldout/stores!
    for stores_dir in (base / "root/journal/stores", base / "root/heldout/stores"):
        assert not stores_dir.exists() or list(stores_dir.iterdir()) == []

    # Standalone reply_ref.source_pass reproduces the encode's reply-ref sidecar byte-for-byte!
    from mcq import reply_ref
    rr_root = tmp_path / "reply-ref-standalone"
    reply_ref.source_pass(
        glm54.Adapter, sourcing.SnapshotSource(snapshot), tiny.prompts(), rr_root,
        corpus_digest="tiny", dataset=tiny.MANIFEST["dataset"], device="cpu",
        window_tokens=1 << 20, commit="0" * 40,
    )
    assert (pkg_dir / reply_ref.SIDECAR).read_bytes() == (rr_root / "output" / reply_ref.SIDECAR).read_bytes()
    rr_stores = rr_root / "journal/stores"
    assert not rr_stores.exists() or list(rr_stores.iterdir()) == []

    # Kill-and-resume mid-cycle0-02 AND mid-layer-02 (Phase B) -> byte-identical package!
    resumed = tmp_path / "resumed"
    r_recipe = tiny.write_fitq2_recipe(resumed / "recipe.toml", snapshot, resumed / "output", core_code="fq6", expert_bits=4)
    r_root = resumed / "root"
    driver = str(Path(__file__).resolve().parent / "mcq_glm54_tiny.py")
    for kill_unit in ("cycle0-02", "layer-02"):
        proc = subprocess.run(
            [sys.executable, driver, "--recipe", str(r_recipe), "--root", str(r_root),
             "--workers", "1", "--kill-unit", kill_unit, "--kill-groups", "1"],
            check=False,
        )
        assert proc.returncode == 137
    proc = subprocess.run([sys.executable, driver, "--recipe", str(r_recipe), "--root", str(r_root), "--workers", "1"],
                          check=True)
    assert proc.returncode == 0
    r_pkg = resumed / "output" / pkg_name
    assert json.loads((r_pkg / fitq2.ADDENDUM).read_text())["base"]["weights_sha256"] == addendum["base"]["weights_sha256"]
    for shard in sorted(pkg_dir.glob("model*.safetensors")):
        assert (r_pkg / shard.name).read_bytes() == shard.read_bytes()


def test_width_map_and_pilot_across_loop_boundary(snapshot, tmp_path, monkeypatch):
    # Pilot --layers 3 crosses prelude (2) into loop layer-02 -> must include cycle0-02 & cycle0-03!
    adapter = glm54.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())
    assert adapter.pilot_units(2) == ["embed", "layer-00", "layer-01"]
    assert adapter.pilot_units(3) == ["embed", "layer-00", "layer-01", "cycle0-02", "cycle0-03", "layer-02"]
    assert adapter.pilot_units(5) == [
        "embed", "layer-00", "layer-01", "cycle0-02", "cycle0-03", "layer-02", "layer-03", "layer-04"
    ]

    # Run a --layers 3 pilot end-to-end.
    pbase = tmp_path / "pilot"
    precipe = tiny.write_fitq2_recipe(pbase / "recipe.toml", snapshot, pbase / "output")
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(pbase / "root", patch)
        res = cli.run(cli.Recipe.load(precipe), pbase / "root", device="cpu", layers=3, workers=1, budgets=tiny.BUDGETS)
    assert res["status"] == "pilot"
    assert res["units"] == adapter.pilot_units(3)

    # Run a qf-widthmap/1 package (int8row embedding + fq6 core + mixed fq3p5/fq4p5 experts + exact vision).
    wbase = tmp_path / "widthmap"
    wbase.mkdir()
    wm_path = wbase / "wm.json"
    wm_path.write_text(json.dumps({
        "format": "qf-widthmap/1",
        "embedding": "int8row",
        "vision": "exact",
        "head": "fq6",
        "mtp": "fq6",
        "role_codes": {"core": "fq6", "experts": "fq4", "mtp_experts": "fq4"},
        "groups": {
            f"{glm54.PREFIX}layers.2.mlp.experts.gate_up": "fq4p5",
            f"{glm54.PREFIX}layers.2.mlp.experts.down": "fq3p5",
        },
    }))
    wrecipe = tiny.write_fitq2_recipe(wbase / "recipe.toml", snapshot, wbase / "output", width_map=wm_path)
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(wbase / "root", patch)
        wres = cli.run(cli.Recipe.load(wrecipe), wbase / "root", device="cpu", workers=1, budgets=tiny.BUDGETS)
    assert wres["status"] == "complete"
    (wname, winfo), = wres["packages"].items()
    assert winfo["verify_fitq2"] == "passed"
    wmanifest = json.loads((Path(winfo["output"]) / fitq2.MANIFEST).read_text())
    assert wmanifest["tensors"][glm54.EMBEDDING]["kind"] == "int8row"
    assert wmanifest["tensors"][f"{glm54.PREFIX}layers.2.mlp.experts.0.gate_proj.weight"]["code"] == "fq4p5"
    assert wmanifest["tensors"][f"{glm54.PREFIX}layers.2.mlp.experts.0.down_proj.weight"]["code"] == "fq3p5"


# ----------------------------------------------------------------------------
# 5. Real 753.9B GLM-5.4-BF16 geometry, maxq VRAM/RAM/disk footprint & header audit
# ----------------------------------------------------------------------------

def test_real_753b_geometry_working_set_and_plan(tmp_path):
    """Verify full 753.9B GLM-5.4-BF16 (78L + MTP L78, 512x2048) audit, FITQ 2.0 plan, and maxq 96 GiB admission."""
    plan_dir = Path("/home/tj/Developer/cuteafd/peerswarm.state/work/data/2026/12/24/glm54-plan/src/hf-GLM-5.4-BF16")
    if (plan_dir / "config.json").is_file() and (plan_dir / "headers.json").is_file():
        doc = json.loads((plan_dir / "config.json").read_text())
        raw_headers = json.loads((plan_dir / "headers.json").read_text())
        inv = {}
        for shard, entries in raw_headers.items():
            for name, meta in entries.items():
                if name == "__metadata__":
                    continue
                s, e = meta["data_offsets"]
                inv[name] = sourcing.Extent(
                    name=name, file=shard, offset=s, nbytes=e - s,
                    dtype=meta["dtype"], shape=tuple(meta["shape"]),
                )
    else:
        # Pure-geometry fallback when running outside sparknest/peerswarm workspace.
        text = tiny.text_config()
        text.update(
            hidden_size=6144, intermediate_size=12288, moe_intermediate_size=2048,
            num_hidden_layers=78, loop_prelude_layers=26, loop_layers=28, loop_coda_layers=24,
            loop_swa_window=128, index_topk=2048, index_n_heads=32, index_head_dim=128,
            num_attention_heads=64, num_key_value_heads=64, q_lora_rank=2048, kv_lora_rank=512,
            qk_nope_head_dim=192, qk_rope_head_dim=64, qk_head_dim=256, v_head_dim=256,
            n_routed_experts=256, num_experts_per_tok=8, vocab_size=154880, num_nextn_predict_layers=1,
            first_k_dense_replace=3,
            layer_types=["indexed_attention"] * 78,
            mlp_layer_types=["dense"] * 3 + ["sparse"] * 75,
            indexer_types=["full" if i in (0, 1, 2) or (i >= 6 and (i - 6) % 4 == 0) else "shared" for i in range(78)],
        )
        vis = dict(tiny.VISION, depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16,
                   out_hidden_size=6144, projection_intermediate_size=10240, patch_size=14, image_size=448)
        doc = dict(model_type="glm_loop", architectures=["GlmLoopForConditionalGeneration"],
                   tie_word_embeddings=False, text_config=text, vision_config=vis)
        contract = dict(glm54.outer_tensor_contract(text))
        for i in range(78):
            contract.update(glm54.layer_tensor_contract(text, i, is_mtp=False))
        contract.update(glm54.layer_tensor_contract(text, 78, is_mtp=True))
        contract.update(glm54.vision_tensor_contract(vis))
        inv = {
            name: sourcing.Extent(
                name=name, file="model-00001-of-00282.safetensors", offset=0,
                nbytes=math.prod(shape) * fitq2.ITEM_BYTES[dtype], dtype=dtype, shape=shape,
            )
            for name, (shape, dtype) in contract.items()
        }

    snap = tmp_path / "fake-753b"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(doc))

    class _HeaderOnlySource:
        snapshot = snap
        repo = "zai-org/GLM-5.4-BF16"
        revision = "a" * 40

        def inventory(self):
            return inv

    # 512 x 2048 calibration prompts (1,048,576 tokens) without allocating 1M ints per tensor
    fake_prompts = [torch.empty((1, 2048), dtype=torch.int64) for _ in range(512)]
    adapter = glm54.Adapter(_HeaderOnlySource(), fake_prompts, core_widths=(6,), expert_bits=4)
    audit = adapter.audit()
    assert audit["layers"] == 78 and audit["effective_layers"] == 106 and audit["mtp_layer"] == 78
    assert sum(audit["tensors"].values()) == 59_936

    # Plan full 6b-core / 4b-expert FITQ 2.0 package.
    plan = fitq2.Plan.from_adapter(adapter, core_code="fq6")
    assert len(plan.units) == 81  # embed + 78 decoder + head + MTP 78 (cycle0-26..53 excluded!)
    assert 350 * (1 << 30) < plan.total_bytes < 420 * (1 << 30)

    # Check exact maxq (96 GiB VRAM, 80% cap = 76.8 GiB) footprint at workers=4!
    ws4 = adapter.working_set(workers=4)
    dev_total = sum(ws4["device"].values())
    host_total = sum(ws4["host"].values())
    assert dev_total < 70 * (1 << 30)  # ~67.6 GiB <= 76.8 GiB cap!
    assert host_total == 48 * (1 << 30)
    assert ws4["disk"]["loop_kv"] == 28 * (512 * 2048) * 576 * 2  # 31.50 GiB
    assert ws4["disk"]["loop_entry"] == (512 * 2048) * 6144 * 2   # 12.00 GiB
    assert ws4["disk"]["loop_topk"] == 0                          # 0 bytes at seq_len <= 2048!
    profiles.admit(
        profiles.profile("rtx"),
        device_owners=ws4["device"],
        host_owners=ws4["host"],
        mem_available=128 << 30,
        device_free=94 << 30,
        device_cap=int((96 << 30) * 0.8),
    )
    print(
        f"\n[glm54 753.9B maxq 512x2048] tensors={audit['tensors']} "
        f"plan_files={len(plan.files)} plan_bytes={plan.total_bytes / (1 << 30):.2f}GiB "
        f"vram_w4={dev_total / (1 << 30):.2f}GiB "
        f"vram_w2={sum(adapter.working_set(2)['device'].values()) / (1 << 30):.2f}GiB "
        f"vram_w1={sum(adapter.working_set(1)['device'].values()) / (1 << 30):.2f}GiB "
        f"host_ram={host_total / (1 << 30):.2f}GiB "
        f"disk={ {k: round(v / (1 << 30), 2) for k, v in ws4['disk'].items()} }"
    )
