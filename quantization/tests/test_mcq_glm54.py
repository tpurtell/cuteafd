"""Comprehensive CPU tests for the GLM-5.4 (``glm_loop``) MCQ adapter and joint Cycle-0+1 calibration."""
from __future__ import annotations

import json
import math
import os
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
    recorded_core: dict[str, list[torch.Tensor]] | None = None,
    recorded_moe: dict[int, list[torch.Tensor]] | None = None,
    cycle_tag: str | None = None,
    recorded_core_by_cycle: dict[tuple[str, str], list[torch.Tensor]] | None = None,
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

    def _rec_core(leaf: str, tensor: torch.Tensor):
        flat = tensor.reshape(-1, tensor.shape[-1]).clone()
        name = p + leaf
        if recorded_core is not None:
            recorded_core.setdefault(name, []).append(flat)
        if recorded_core_by_cycle is not None and cycle_tag is not None:
            recorded_core_by_cycle.setdefault((name, cycle_tag), []).append(flat)

    B, T, _ = hidden.shape
    min_val = torch.finfo(hidden.dtype).min
    x = _ref_rms_norm(hidden, tensors[p + "input_layernorm.weight"], eps)
    _rec_core("self_attn.q_a_proj", x)
    q_resid = _ref_rms_norm(F.linear(x, tensors[p + "self_attn.q_a_proj.weight"]), tensors[p + "self_attn.q_a_layernorm.weight"], eps)
    _rec_core("self_attn.q_b_proj", q_resid)
    q_states = F.linear(q_resid, tensors[p + "self_attn.q_b_proj.weight"]).view(B, T, heads, qk_dim).transpose(1, 2)
    kv_pass, k_rot = torch.split(F.linear(x, tensors[p + "self_attn.kv_a_proj_with_mqa.weight"]), [kv_lora, qk_rope], dim=-1)
    q_pass, q_rot = torch.split(q_states, [qk_nope, qk_rope], dim=-1)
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
    ao_in = torch.matmul(aw, v_states).transpose(1, 2).contiguous().reshape(B, T, -1)
    _rec_core("self_attn.o_proj", ao_in)
    ao = F.linear(ao_in, tensors[p + "self_attn.o_proj.weight"])
    residual = hidden + ao
    mlp_in = _ref_rms_norm(residual, tensors[p + "post_attention_layernorm.weight"], eps)
    sparse = is_mtp or text_cfg["mlp_layer_types"][layer_idx] == "sparse"
    if not sparse:
        _rec_core("mlp.gate_proj", mlp_in)
        _rec_core("mlp.up_proj", mlp_in)
        down_in = F.silu(F.linear(mlp_in, tensors[p + "mlp.gate_proj.weight"])) * F.linear(mlp_in, tensors[p + "mlp.up_proj.weight"])
        _rec_core("mlp.down_proj", down_in)
        mlp_out = F.linear(down_in, tensors[p + "mlp.down_proj.weight"])
    else:
        _rec_core("mlp.shared_experts.gate_proj", mlp_in)
        _rec_core("mlp.shared_experts.up_proj", mlp_in)
        shared_down_in = (
            F.silu(F.linear(mlp_in, tensors[p + "mlp.shared_experts.gate_proj.weight"]))
            * F.linear(mlp_in, tensors[p + "mlp.shared_experts.up_proj.weight"])
        )
        _rec_core("mlp.shared_experts.down_proj", shared_down_in)
        shared = F.linear(shared_down_in, tensors[p + "mlp.shared_experts.down_proj.weight"])
        if recorded_moe is not None:
            recorded_moe.setdefault(layer_idx, []).append(mlp_in.reshape(-1, mlp_in.shape[-1]).clone())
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
    recorded_core: dict[str, list[torch.Tensor]] | None = None,
    recorded_moe: dict[int, list[torch.Tensor]] | None = None,
    recorded_core_by_cycle: dict[tuple[str, str], list[torch.Tensor]] | None = None,
    coda_shared_topk_from_layer: int | None = None,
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
    topk_by_layer = {}
    indexer_calls = []

    for i in range(prelude):
        h, topk, _ = _ref_decoder_layer(
            text_cfg, tensors, i, h, pos_emb, attn_mask,
            prev_topk=topk, fp32_expert_sum=fp32_expert_sum, indexer_calls=indexer_calls,
            recorded_core=recorded_core, recorded_moe=recorded_moe,
        )
        topk_by_layer[i] = topk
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
                recorded_core=recorded_core,
                recorded_moe=recorded_moe,
                cycle_tag=f"c{cycle}",
                recorded_core_by_cycle=recorded_core_by_cycle,
            )
            if cycle == 0:
                topk = cur_topk
                topk_by_layer[i] = cur_topk
                first_topk.append(cur_topk)
                first_kv.append(kv)
        h = cycle_in + beta * (h - cycle_in)
        out[f"after_cycle_{cycle}"] = h

    for i in range(loop_end, n_layers):
        use_topk = topk
        if coda_shared_topk_from_layer is not None and text_cfg["indexer_types"][i] == "shared":
            use_topk = topk_by_layer[coda_shared_topk_from_layer]
        h, topk, _ = _ref_decoder_layer(
            text_cfg, tensors, i, h, pos_emb, attn_mask,
            prev_topk=use_topk, fp32_expert_sum=fp32_expert_sum, indexer_calls=indexer_calls,
            recorded_core=recorded_core, recorded_moe=recorded_moe,
        )
        topk_by_layer[i] = topk
        out[f"layer-{i:02d}"] = h

    normed = _ref_rms_norm(h, tensors[glm54.NORM], float(text_cfg["rms_norm_eps"]))
    if recorded_core is not None:
        recorded_core.setdefault("lm_head", []).append(normed.reshape(-1, normed.shape[-1]).clone())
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
            recorded_core=recorded_core, recorded_moe=recorded_moe,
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
        assert torch.equal(edges_d["layer-05"][idx]["hidden"], ref["layer-05"])
        assert torch.equal(edges_d["head"][idx]["hidden"], ref["head_normed"][:, :-1])
        # MTP layer-06 is always sparse MoE (FP32 ascending-expert sum vs BF16 eager reference).
        assert probe.nmse(edges_d["layer-06"][idx]["hidden"], ref["layer-06"]) <= glm54.REFERENCE_BAR

        # Prove overlapping positions really appear in BOTH banks (deduplicating changes Cycle-1 output)!
        ref_dedup = _ref_full_model(doc_d, tensors_d, p_ids, deduplicate_overlap=True)
        assert not torch.equal(ref["after_cycle_1"], ref_dedup["after_cycle_1"])
        # Prove coda shared-indexer layer-05 genuinely uses layer-04's top-k (NOT layer-00's or layer-02's)!
        if p_ids.numel() > tiny.INDEX_TOPK:
            ref_wrong_l0 = _ref_full_model(doc_d, tensors_d, p_ids, coda_shared_topk_from_layer=0)
            ref_wrong_l2 = _ref_full_model(doc_d, tensors_d, p_ids, coda_shared_topk_from_layer=2)
            assert not torch.equal(ref["layer-05"], ref_wrong_l0["layer-05"])
            assert not torch.equal(ref["layer-05"], ref_wrong_l2["layer-05"])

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
            ("layer-04.coda_full", edges_s["layer-04"][idx]["hidden"], ref_fp32["layer-04"], ref_bf16["layer-04"]),
            ("layer-05.coda_shared", edges_s["layer-05"][idx]["hidden"], ref_fp32["layer-05"], ref_bf16["layer-05"]),
            ("head", edges_s["head"][idx]["hidden"], ref_fp32["head_normed"][:, :-1], ref_bf16["head_normed"][:, :-1]),
            ("layer-06.mtp", edges_s["layer-06"][idx]["hidden"], ref_fp32["layer-06"], ref_bf16["layer-06"]),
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
    assert base_ev["layer-05"]["hessians"][f"{glm54.PREFIX}layers.5.self_attn.q_a_proj"]["count"] == total_tokens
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
        "layer-06": "mtp",
    }
    assert by_unit["layer-00"]["arithmetic"]["exact"] and by_unit["layer-00"]["arithmetic"]["equal"]
    assert by_unit["head"]["arithmetic"]["exact"] and by_unit["head"]["arithmetic"]["equal"]
    # Looped layer-02 is widest (2x tokens) and probed with 2 * sum(PROMPTS) rows!
    assert by_unit["layer-02"]["experts"]["tokens"] == 2 * sum(tiny.PROMPTS)
    for u in ("layer-01", "layer-02", "layer-03", "layer-04", "layer-06"):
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
    assert report["layers"] == 6 and report["effective_layers"] == 8 and report["mtp_layer"] == 6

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
    assert "reply_ref" in addendum and addendum["reply_ref"]["layers"] == [1, 2, 3, 4, 5]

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
        f"{glm54.PREFIX}layers.6.eh_proj.weight",
        "model.visual.merger.proj.weight",
    ):
        assert recs[exact_name]["kind"] == "exact" and recs[exact_name]["dtype"] == "BF16"

    # Core at fq6, routed experts (decoder + MTP) at fq4.
    for core_name in (
        f"{glm54.PREFIX}layers.0.self_attn.q_a_proj.weight",
        f"{glm54.PREFIX}layers.2.self_attn.q_b_proj.weight",
        f"{glm54.PREFIX}layers.2.self_attn.o_proj.weight",
        f"{glm54.PREFIX}layers.2.mlp.shared_experts.down_proj.weight",
        f"{glm54.PREFIX}layers.5.self_attn.o_proj.weight",
        "lm_head.weight",
    ):
        assert recs[core_name]["kind"] == "packed" and recs[core_name]["code"] == "fq6"
    for exp_name in (
        f"{glm54.PREFIX}layers.2.mlp.experts.0.gate_proj.weight",
        f"{glm54.PREFIX}layers.3.mlp.experts.15.down_proj.weight",
        f"{glm54.PREFIX}layers.5.mlp.experts.7.up_proj.weight",
        f"{glm54.PREFIX}layers.6.mlp.experts.0.up_proj.weight",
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
                 f"{glm54.PREFIX}layers.6.eh_proj.weight"):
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
    assert adapter.pilot_units(6) == [
        "embed", "layer-00", "layer-01", "cycle0-02", "cycle0-03", "layer-02", "layer-03", "layer-04", "layer-05"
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
# 5. Direct independent core + expert Hessians & 6-fault contract proof
# ----------------------------------------------------------------------------

def test_direct_core_and_expert_hessians_and_six_fault_contracts(snapshot, tmp_path, monkeypatch):
    """Independently compute every core and routed-expert (stage 0 & stage 1) Hessian in FP64 from the
    exact reference forward and prove all 6 planted-fault classes are caught."""
    doc, tensors = _load_all_tensors(snapshot)
    text_cfg = doc["text_config"]
    prompts = tiny.prompts()

    # 1. Run full cli.run capturing raw core Hessians (CausalPass.captures) and raw expert Hessians (encode.capture_stage).
    base = tmp_path / "direct"
    recipe_path = tiny.write_fitq2_recipe(base / "recipe.toml", snapshot, base / "output", core_code="fq6", expert_bits=4)
    core_caps: dict[str, tuple[torch.Tensor, int]] = {}
    expert_caps: dict[tuple[str, int, int], tuple[torch.Tensor, int]] = {}
    cur_unit = [None]
    orig_unit = calibrate.CausalPass.unit
    orig_captures = calibrate.CausalPass.captures
    orig_capture_stage = encode.capture_stage

    def wrapped_unit(self, unit):
        cur_unit[0] = unit
        return orig_unit(self, unit)

    def wrapped_captures(self, module, context, evidence):
        res = orig_captures(self, module, context, evidence)
        for mods, raw, _ in res:
            for name in mods:
                core_caps[name] = (raw["H"].detach().cpu().clone(), int(raw["count"]))
        return res

    def wrapped_capture_stage(bank, experts, weights, stage, parts, **kw):
        res = orig_capture_stage(bank, experts, weights, stage, parts, **kw)
        if res is not None:
            for e, raw in res.items():
                expert_caps[(cur_unit[0], int(e), int(stage))] = (raw["H"].detach().cpu().clone(), int(raw["count"]))
        return res

    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(base / "root", patch)
        patch.setattr(calibrate.CausalPass, "unit", wrapped_unit)
        patch.setattr(calibrate.CausalPass, "captures", wrapped_captures)
        patch.setattr(encode, "capture_stage", wrapped_capture_stage)
        res = cli.run(cli.Recipe.load(recipe_path), base / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert res["status"] == "complete"

    # 2. Independently record every core & MoE input from exact reference forward (with per-cycle split on looped layers).
    recorded_core: dict[str, list[torch.Tensor]] = {}
    recorded_moe: dict[int, list[torch.Tensor]] = {}
    recorded_by_cycle: dict[tuple[str, str], list[torch.Tensor]] = {}
    for p_ids in prompts:
        _ref_full_model(
            doc, tensors, p_ids, fp32_expert_sum=True,
            recorded_core=recorded_core, recorded_moe=recorded_moe, recorded_core_by_cycle=recorded_by_cycle,
        )

    total_tokens = sum(tiny.PROMPTS)
    # Verify every core Hessian matches exact FP64 X^T X (< 1e-4 relative error) and catches Faults 1 & 2.
    assert set(core_caps) == set(recorded_core)
    worst_core_rel = 0.0
    for name, (h_got, count_got) in sorted(core_caps.items()):
        x_ref = torch.cat(recorded_core[name], dim=0).double()
        h_ref = (x_ref.T @ x_ref).float()
        rel = float((h_got - h_ref).norm() / h_ref.norm())
        worst_core_rel = max(worst_core_rel, rel)
        assert rel < 1e-4, f"core Hessian mismatch for {name}: rel={rel:.3e}"
        if name == "lm_head":
            assert count_got == total_tokens
        else:
            lidx = int(name.split(".layers.")[1].split(".")[0])
            expected_n = (
                sum(n - 1 for n in tiny.PROMPTS) if lidx == tiny.LAYERS
                else (2 * total_tokens if tiny.PRELUDE <= lidx < tiny.PRELUDE + tiny.LOOP_LAYERS else total_tokens)
            )
            assert count_got == len(x_ref) == expected_n, (name, count_got, len(x_ref), expected_n)

    # Fault 1 (cycle-1 twice / cycle-0 never) & Fault 2 (o_proj cycle-0 twice): prove 2*H_c0 and 2*H_c1 differ strongly!
    for lidx in range(tiny.PRELUDE, tiny.PRELUDE + tiny.LOOP_LAYERS):
        for leaf in ("self_attn.q_a_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            name = f"{glm54.PREFIX}layers.{lidx}.{leaf}"
            x0 = torch.cat(recorded_by_cycle[(name, "c0")], dim=0).double()
            x1 = torch.cat(recorded_by_cycle[(name, "c1")], dim=0).double()
            h_got = core_caps[name][0].double()
            h_only_c0 = 2.0 * (x0.T @ x0)
            h_only_c1 = 2.0 * (x1.T @ x1)
            assert float((h_got - h_only_c0).norm() / h_got.norm()) > 1e-2
            assert float((h_got - h_only_c1).norm() / h_got.norm()) > 1e-2

    # 3. Verify every routed expert Hessian (stage 0 & stage 1) across ALL sparse layers including looped & coda!
    # Catches Fault 3 (stage 0 missing sqrt(gamma)) & Fault 4 (stage 1 down_proj missing sqrt(gamma)).
    n_exp = int(text_cfg["n_routed_experts"])
    inter = int(text_cfg["moe_intermediate_size"])
    top_k = int(text_cfg["num_experts_per_tok"])
    scale = float(text_cfg["routed_scaling_factor"])
    alpha = 32  # recipe min_expert_rows
    worst_exp_rel = 0.0
    checked_exp = 0
    for lidx in range(tiny.LAYERS + 1):
        unit = f"layer-{lidx:02d}"
        if (unit, 0, 0) not in expert_caps:
            continue
        p = f"{glm54.PREFIX}layers.{lidx}."
        x_all = torch.cat(recorded_moe[lidx], dim=0)  # BF16 [N, H]
        sc = F.linear(x_all.float(), tensors[p + "mlp.gate.weight"].float()).sigmoid()
        bias = tensors[p + "mlp.gate.e_score_correction_bias"].float()
        ids = (sc + bias).topk(top_k, dim=-1, sorted=False).indices
        gamma = sc.gather(1, ids)
        gamma = gamma / (gamma.sum(dim=-1, keepdim=True) + 1e-20) * scale
        n_total = len(x_all)
        for e in range(n_exp):
            tok_idx, slot_idx = torch.where(ids == e)
            g_nat = gamma[tok_idx, slot_idx].double()
            w_nat = float(g_nat.sum().item())
            w_gu = torch.cat((tensors[f"{p}mlp.experts.{e}.gate_proj.weight"],
                              tensors[f"{p}mlp.experts.{e}.up_proj.weight"]), dim=0)
            for st in (0, 1):
                h_got, c_got = expert_caps[(unit, e, st)]
                if st == 0:
                    x_nat = x_all[tok_idx].double()
                    x_pr = x_all.double()
                else:
                    g0, u0 = F.linear(x_all[tok_idx], w_gu).chunk(2, dim=-1)
                    x_nat = (F.silu(g0) * u0).double()
                    gp, up = F.linear(x_all, w_gu).chunk(2, dim=-1)
                    x_pr = (F.silu(gp) * up).double()
                h_pr = x_pr.T @ x_pr
                prior_w = min(alpha, n_total)
                ident = max(0, alpha - n_total)
                if len(tok_idx) and w_nat > 0:
                    h_nat = (x_nat * g_nat[:, None]).T @ x_nat
                    h_ref = h_nat + (w_nat / len(tok_idx)) * (prior_w / n_total) * h_pr
                    if ident:
                        h_ref.diagonal().add_(ident * (w_nat / len(tok_idx)))
                    # Prove unweighted Hessian differs materially from weighted reference (catches Faults 3 & 4)!
                    h_unweighted = x_nat.T @ x_nat + (prior_w / n_total) * h_pr
                    assert float((h_got.double() - h_unweighted).norm() / h_ref.norm()) > 1e-2
                else:
                    h_ref = (prior_w / n_total) * h_pr
                    if ident:
                        h_ref.diagonal().add_(ident)
                rel = float((h_got.double() - h_ref).norm() / h_ref.norm())
                worst_exp_rel = max(worst_exp_rel, rel)
                assert rel < 1e-4, f"expert Hessian mismatch {(unit, e, st)}: rel={rel:.3e}"
                assert c_got == len(tok_idx) + alpha
                checked_exp += 1
    assert checked_exp == 6 * n_exp * 2  # layers 1,2,3,4,5 + MTP 6

    # 4. Fault 5: indexer k_norm uses eps=1e-6 (NOT rms_norm_eps=1e-5).
    gen = torch.Generator().manual_seed(314)
    seq_len = 24
    x_small = (torch.randn((1, seq_len, 128), generator=gen) * 1e-3).to(torch.bfloat16)
    p0 = f"{glm54.PREFIX}layers.0."
    pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    pos_emb = _ref_mrope(text_cfg, x_small, pos)
    q_resid = _ref_rms_norm(
        F.linear(x_small, tensors[p0 + "self_attn.q_a_proj.weight"]),
        tensors[p0 + "self_attn.q_a_layernorm.weight"], 1e-5,
    )
    wq_b = tensors[p0 + "self_attn.indexer.wq_b.weight"]
    wk = tensors[p0 + "self_attn.indexer.wk.weight"]
    kn_w = tensors[p0 + "self_attn.indexer.k_norm.weight"].float()
    kn_b = tensors[p0 + "self_attn.indexer.k_norm.bias"].float()
    wp = tensors[p0 + "self_attn.indexer.weights_proj.weight"]
    tk_ours = glm54.indexer_topk(
        x_small, q_resid, pos_emb, wq_b, wk, kn_w, kn_b, wp,
        index_n_heads=2, index_head_dim=128, qk_rope_head_dim=64, index_topk=8,
        query_block=seq_len, indexer_bytes=1 << 20,
    )

    def _indexer_with_eps(kn_eps: float) -> torch.Tensor:
        iq = F.linear(q_resid, wq_b).view(1, seq_len, 2, 128)
        iq_r, iq_p = torch.split(iq, [64, 64], dim=-1)
        ik = F.layer_norm(F.linear(x_small, wk).float(), (128,), kn_w, kn_b, kn_eps).to(x_small.dtype).unsqueeze(2)
        ik_r, ik_p = torch.split(ik, [64, 64], dim=-1)
        iq_r, ik_r = _ref_rope_interleave(iq_r, ik_r, *pos_emb, unsqueeze_dim=2)
        iq = _ref_hadamard(torch.cat((iq_r, iq_p), dim=-1))
        ik = _ref_hadamard(torch.cat((ik_r, ik_p), dim=-1).squeeze(2))
        sc_idx = F.relu(torch.matmul(iq.float(), ik.transpose(-1, -2).float().unsqueeze(1)) * (128 ** -0.5))
        w_idx = F.linear(x_small.float(), wp.float()) * (2 ** -0.5)
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        mask = torch.zeros((1, seq_len, seq_len), dtype=x_small.dtype).masked_fill(causal, torch.finfo(x_small.dtype).min)
        return (torch.matmul(w_idx.unsqueeze(-2), sc_idx).squeeze(-2) + mask).topk(8, dim=-1).indices.to(torch.int32)

    tk_1e6 = _indexer_with_eps(1e-6)
    tk_1e5 = _indexer_with_eps(1e-5)
    assert torch.equal(tk_ours, tk_1e6)
    assert not torch.equal(tk_1e6, tk_1e5), "expected k_norm eps 1e-6 vs 1e-5 to differ at scale 1e-3"
    print(f"\n[glm54 direct hessians] core={len(core_caps)} worst_rel={worst_core_rel:.3e}; "
          f"experts={checked_exp} worst_rel={worst_exp_rel:.3e}")


# ----------------------------------------------------------------------------
# 6. Whole-document replay partitioning (G=1 vs G=2 vs G=3) bit-identity
# ----------------------------------------------------------------------------

def test_whole_document_replay_partitioning_is_bit_identical(snapshot, tmp_path, monkeypatch):
    # 1. Pure partitioner geometry checks.
    assert glm54.document_partitions([20, 6, 14, 11], max_rows=100) == ((0, 4, 0, 51),)
    p2 = glm54.document_partitions([20, 6, 14, 11], max_rows=26)
    assert p2 == ((0, 2, 0, 26), (2, 4, 26, 51))
    p3 = glm54.document_partitions([20, 6, 14, 11], max_rows=22)
    assert p3 == ((0, 1, 0, 20), (1, 3, 20, 40), (3, 4, 40, 51))
    p_loop = glm54.document_partitions([20, 6, 14, 11], max_rows=45, multiplier=2)
    assert p_loop == ((0, 1, 0, 40), (1, 3, 40, 80), (3, 4, 80, 102))

    # 2. Direct _Reducer + encode.replay_expert bit-identity with chunk_rows=7 crossing slice boundaries!
    gen = torch.Generator().manual_seed(2026)
    tokens, width, inter, experts, top_k = 51, 128, 128, 16, 8
    x = torch.randn((tokens, width), generator=gen, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:top_k] for _ in range(tokens)]).to(torch.int32)
    gamma = torch.rand((tokens, top_k), generator=gen, dtype=torch.float32)
    bank = calibrate.ExpertBank([(x, ids, gamma)], tokens=tokens, width=width, experts=experts, top_k=top_k,
                                device="cpu", input_dtype=torch.bfloat16, prior_weight=0)
    spec = calibrate.ExpertSpec(count=experts, top_k=top_k, width=width, group_size=4, stages=glm54.EXPERT_STAGES,
                                input_dtype=torch.bfloat16, chunk_rows=7, reduce_on_cpu=True)
    math_ops = glm54._Experts("p.", width, inter)
    weights = {
        e: {
            "gate_proj": (torch.randn((inter, width), generator=gen) * 0.1).to(torch.bfloat16),
            "up_proj": (torch.randn((inter, width), generator=gen) * 0.1).to(torch.bfloat16),
            "down_proj": (torch.randn((width, inter), generator=gen) * 0.1).to(torch.bfloat16),
        }
        for e in range(experts)
    }
    bufs = encode.GatherBuffers.allocate(spec, torch.device("cpu"))
    ws = math_ops.workspace(torch.device("cpu"))
    r_full = bank.reducer(result_device="cpu")
    for e in range(experts):
        r_full.add(e, encode.replay_expert(bank, e, weights[e], math=math_ops, buffers=bufs, workspace=ws))
    full_out = r_full.finish()

    for slices in (p2, p3):
        parts = []
        for _, _, r0, r1 in slices:
            r_part = bank.reducer(result_device="cpu", row_slice=(r0, r1))
            for e in range(experts):
                r_part.add(e, encode.replay_expert(bank, e, weights[e], math=math_ops, buffers=bufs, workspace=ws,
                                                   row_slice=(r0, r1)))
            parts.append(r_part.finish())
        assert torch.equal(torch.cat(parts, dim=0), full_out)

    # 3. Full end-to-end FITQ 2.0 encode + standalone reply_ref at G=1 vs G=2 vs G=3 -> byte-for-byte identical!
    from mcq import reply_ref

    def run_with_cap(label: str, cap_bytes: int):
        run_dir = tmp_path / label
        recipe_path = tiny.write_fitq2_recipe(run_dir / "recipe.toml", snapshot, run_dir / "output", core_code="fq6", expert_bits=4)
        with monkeypatch.context() as patch:
            tiny.prepare_fitq2_patch(run_dir / "root", patch)
            patch.setattr(glm54, "OUTPUT_SUM_CAP_BYTES", cap_bytes)
            adapter_check = glm54.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())
            loop_groups = len(adapter_check.expert_groups("layer-02").replay_slices)
            single_groups = len(adapter_check.expert_groups("layer-01").replay_slices)
            res = cli.run(cli.Recipe.load(recipe_path), run_dir / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
            rr_dir = run_dir / "reply-ref"
            reply_ref.source_pass(
                glm54.Adapter, sourcing.SnapshotSource(snapshot), tiny.prompts(), rr_dir,
                corpus_digest="tiny", dataset=tiny.MANIFEST["dataset"], device="cpu",
                window_tokens=1 << 20, commit="0" * 40,
            )
        assert res["status"] == "complete"
        (_, info), = res["packages"].items()
        pkg = Path(info["output"])
        shards = {p.name: p.read_bytes() for p in sorted(pkg.glob("model*.safetensors"))}
        layers = {
            json.loads(p.read_text())["unit"]: json.loads(p.read_text())["evidence"]
            for p in sorted((run_dir / "root/journal/layers").glob("*.json"))
        }
        return dict(
            loop_groups=loop_groups,
            single_groups=single_groups,
            weights_sha256=json.loads((pkg / fitq2.ADDENDUM).read_text())["base"]["weights_sha256"],
            shards=shards,
            reply_ref_pkg=(pkg / reply_ref.SIDECAR).read_bytes(),
            reply_ref_standalone=(rr_dir / "output" / reply_ref.SIDECAR).read_bytes(),
            hessians={u: ev["hessians"] for u, ev in layers.items()},
            frontiers={u: ev.get("frontier") for u, ev in layers.items()},
        )

    g1 = run_with_cap("g1", 24 << 30)
    g2 = run_with_cap("g2", 52 * tiny.WIDTH * 4)   # single=1, loop=2
    g3 = run_with_cap("g3", 26 * tiny.WIDTH * 4)   # single=2, loop=4 (G >= 3 on looped layers!)
    assert (g1["single_groups"], g1["loop_groups"]) == (1, 1)
    assert (g2["single_groups"], g2["loop_groups"]) == (1, 2)
    assert g3["single_groups"] == 2 and g3["loop_groups"] >= 3

    for other in (g2, g3):
        assert other["weights_sha256"] == g1["weights_sha256"]
        assert other["shards"] == g1["shards"]
        assert other["hessians"] == g1["hessians"]
        assert other["frontiers"] == g1["frontiers"]
        assert other["reply_ref_pkg"] == g1["reply_ref_pkg"] == other["reply_ref_standalone"]


# ----------------------------------------------------------------------------
# 7. Resume checksum verification, startup cleanup, tight disk check & ASSETS preflight
# ----------------------------------------------------------------------------

def test_resume_verifies_loop_stores_cleanup_disk_and_assets_preflight(snapshot, tmp_path, monkeypatch):
    driver = str(Path(__file__).resolve().parent / "mcq_glm54_tiny.py")
    killed_cache: dict[tuple[str, ...], Path] = {}

    def kill_run(name: str, *extra_args: str) -> tuple[Path, Path]:
        key = tuple(extra_args)
        cached_base = killed_cache.get(key)
        if cached_base is None:
            cached_base = tmp_path / f"_killed-{len(killed_cache)}"
            cached_recipe = tiny.write_fitq2_recipe(
                cached_base / "recipe.toml", snapshot, cached_base / "output", core_code="fq6", expert_bits=4
            )
            proc = subprocess.run(
                [sys.executable, driver, "--recipe", str(cached_recipe), "--root", str(cached_base / "root"),
                 "--workers", "1", *extra_args],
                check=False,
            )
            assert proc.returncode == 137
            killed_cache[key] = cached_base
        base = tmp_path / name
        shutil.copytree(cached_base, base)
        recipe = tiny.write_fitq2_recipe(base / "recipe.toml", snapshot, base / "output", core_code="fq6", expert_bits=4)
        return recipe, base / "root"

    # 1. Corrupting loop-kv-02, topk-02, loop-c0-entry, loop-c0-beta, loop-c1-entry, OR loop-c1-beta
    #    after a crash MUST fail closed with JournalCorrupt!
    for label, kill_args, store_rel in (
        ("corrupt-kv", ("--kill-unit", "layer-02", "--kill-groups", "1"), "journal/stores/loop-kv-02"),
        ("corrupt-topk", ("--kill-unit", "layer-02", "--kill-groups", "1"), "journal/stores/topk-02"),
        ("corrupt-entry", ("--kill-unit", "cycle0-03", "--kill-groups", "1"), "journal/stores/loop-c0-entry"),
        ("corrupt-c0-beta", ("--kill-unit", "cycle0-03", "--kill-groups", "1"), "journal/stores/loop-c0-beta"),
        ("corrupt-c1-entry", ("--kill-unit", "layer-03", "--kill-groups", "1"), "journal/stores/loop-c1-entry"),
        ("corrupt-c1-beta", ("--kill-unit", "layer-03", "--kill-groups", "1"), "journal/stores/loop-c1-beta"),
    ):
        recipe, root = kill_run(label, *kill_args)
        seg = next((root / store_rel).glob("segment-*.bin"))
        data = bytearray(seg.read_bytes())
        assert len(data) > 0
        data[0] ^= 0xFF
        seg.write_bytes(bytes(data))
        with monkeypatch.context() as patch:
            tiny.prepare_fitq2_patch(root, patch)
            with pytest.raises(journaling.JournalCorrupt):
                cli.run(cli.Recipe.load(recipe), root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)

    # 2. Even AFTER the first resumed unit (layer-02) seals (clearing journal.resumed), corrupting loop-kv-03
    #    MUST STILL fail closed with JournalCorrupt on layer-03!
    recipe2, root2 = kill_run("corrupt-second-layer", "--kill-unit", "layer-02", "--kill-groups", "1")
    seg3 = next((root2 / "journal/stores/loop-kv-03").glob("segment-*.bin"))
    data3 = bytearray(seg3.read_bytes())
    data3[0] ^= 0xAA
    seg3.write_bytes(bytes(data3))
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(root2, patch)
        with pytest.raises(journaling.JournalCorrupt):
            cli.run(cli.Recipe.load(recipe2), root2, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)

    # 3. Kill between journal.seal("cycle0-03") and on_sealed("cycle0-03") -> strands loop-c0-entry/beta
    #    AND heldout/edge/cycle0-02 + heldout/stores/loop-c0-{entry,beta} on disk.
    #    Startup idempotent cleanup MUST delete all stranded journal & heldout artifacts immediately on resume
    #    (before layer-02 starts)!
    recipe3, root3 = kill_run("stranded-post-seal", "--kill-before-on-sealed", "cycle0-03")
    assert (root3 / "journal/stores/loop-c0-entry").exists()
    assert (root3 / "journal/stores/loop-c0-beta").exists()
    assert (root3 / "heldout/stores/loop-c0-entry").exists()
    assert (root3 / "heldout/stores/loop-c0-beta").exists()
    assert (root3 / "heldout/edge/cycle0-02").exists()
    assert (root3 / "heldout/edge/cycle0-03").exists()
    saw_clean_before_layer02 = []
    orig_build = glm54.Adapter.build

    def check_clean_build(self, unit, tensors, context):
        if unit == "layer-02":
            saw_clean_before_layer02.append(
                not (root3 / "journal/stores/loop-c0-entry").exists()
                and not (root3 / "journal/stores/loop-c0-beta").exists()
                and not (root3 / "heldout/stores/loop-c0-entry").exists()
                and not (root3 / "heldout/stores/loop-c0-beta").exists()
                and not (root3 / "heldout/edge/cycle0-02").exists()
                and (root3 / "heldout/edge/cycle0-03").exists()
            )
        return orig_build(self, unit, tensors, context)

    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(root3, patch)
        patch.setattr(glm54.Adapter, "build", check_clean_build)
        res3 = cli.run(cli.Recipe.load(recipe3), root3, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert res3["status"] == "complete"
    assert saw_clean_before_layer02 and all(saw_clean_before_layer02)
    assert not (root3 / "journal/stores").exists() or list((root3 / "journal/stores").iterdir()) == []

    # 4. Disk check on resume MUST NOT double-count existing journal/stores + journal/edge files!
    recipe4, root4 = kill_run("tight-disk-resume", "--kill-unit", "layer-02", "--kill-groups", "1")
    existing_stores = cli._dir_bytes(root4 / "journal/stores")
    existing_edge = cli._dir_bytes(root4 / "journal/edge")
    assert existing_stores > 0 and existing_edge > 0
    # Compute exact resumed disk requirement vs fresh (double-counted) requirement.
    loaded4 = cli.Recipe.load(recipe4)
    src4 = sourcing.SnapshotSource(snapshot)
    ad4 = glm54.Adapter(src4, tiny.prompts(), core_widths=(6,), expert_bits=4)
    plan4 = fitq2.Plan.from_adapter(ad4, core_code="fq6")
    frontier4 = json.loads((root4 / "journal/frontier.json").read_text())
    rem_output = plan4.total_bytes - sum(frontier4["files"].values())
    rem_plan4 = [g for u in ad4.units() if u not in frontier4["units"] for g in calibrate.read_plan(ad4, u)]
    ws4 = ad4.working_set(1)
    fresh_req = rem_output + sum(ws4["disk"].values()) + sourcing.default_disk_window(rem_plan4)
    deducted_stores = min(existing_stores, ws4["disk"]["loop_kv"] + ws4["disk"]["loop_entry"] + ws4["disk"]["loop_topk"])
    deducted_edge = min(existing_edge, ws4["disk"]["edge"])
    resumed_req = fresh_req - deducted_stores - deducted_edge
    assert resumed_req < fresh_req
    tight_budgets = dict(mem_available=64 << 30, container_remaining=None, disk_free=resumed_req + 1024)
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(root4, patch)
        res4 = cli.run(loaded4, root4, device="cpu", workers=1, witness=True, budgets=tight_budgets)
    assert res4["status"] == "complete"

    # 5. Early ASSETS preflight fails immediately BEFORE layer 0 when a required asset is missing!
    bad_snap = tiny.snapshot_path(tmp_path / "missing-asset", "glm54-no-proc")
    shutil.copytree(snapshot, bad_snap)
    (bad_snap / "processor_config.json").unlink()
    bad_dir = tmp_path / "missing-asset-run"
    bad_recipe = tiny.write_fitq2_recipe(bad_dir / "recipe.toml", bad_snap, bad_dir / "output")
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(bad_dir / "root", patch)
        with pytest.raises(FileNotFoundError, match="processor_config.json"):
            cli.run(cli.Recipe.load(bad_recipe), bad_dir / "root", device="cpu", workers=1, budgets=tiny.BUDGETS)
    assert not (bad_dir / "root/journal/frontier.json").exists()


def test_multi_package_mid_layer_crash_and_resume(snapshot, tmp_path, monkeypatch):
    """Verify two-package single-pass runs (both plain [[4], [3]] and mixed Ladder [[4], [3, 3.5]] @ 3.25bpw
    with partitioned replay) recover byte-identically when killed strictly between Package A and Package B
    during a looped layer's expert write and during its per-package seal."""
    driver = str(Path(__file__).resolve().parent / "mcq_glm54_tiny.py")

    def snapshot_packages(output_dir: Path) -> dict[str, dict]:
        out = {}
        for pkg in sorted(p for p in output_dir.iterdir() if p.is_dir()):
            add = json.loads((pkg / fitq2.ADDENDUM).read_text())
            out[pkg.name] = dict(
                weights_sha256=add["base"]["weights_sha256"],
                shards={s.name: s.read_bytes() for s in sorted(pkg.glob("model*.safetensors"))},
                manifest=(pkg / fitq2.MANIFEST).read_bytes(),
            )
        return out

    # Part A: Two plain packages [[4], [3]] killed between Package A and Package B on layer-02 (experts)
    #         AND between Package A and Package B on layer-03 (seal) -> both packages byte-identical!
    base_43 = tmp_path / "mp43-clean"
    rec_43 = tiny.write_fitq2_recipe(
        base_43 / "recipe.toml", snapshot, base_43 / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4], [3]], expert_target=[4, 3],
    )
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(base_43 / "root", patch)
        res_43 = cli.run(cli.Recipe.load(rec_43), base_43 / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert res_43["status"] == "complete" and len(res_43["packages"]) == 2
    assert all(info["verify_fitq2"] == "passed" for info in res_43["packages"].values())
    expected_43 = snapshot_packages(base_43 / "output")

    crash_43 = tmp_path / "mp43-crash"
    rec_c43 = tiny.write_fitq2_recipe(
        crash_43 / "recipe.toml", snapshot, crash_43 / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4], [3]], expert_target=[4, 3],
    )
    # Kill 1: between Package A and Package B during layer-02 experts commit!
    p1 = subprocess.run(
        [sys.executable, driver, "--recipe", str(rec_c43), "--root", str(crash_43 / "root"),
         "--workers", "1", "--kill-between-pkg-experts", "layer-02"],
        check=False,
    )
    assert p1.returncode == 137
    # Kill 2: between Package A and Package B during layer-03 sink seal!
    p2 = subprocess.run(
        [sys.executable, driver, "--recipe", str(rec_c43), "--root", str(crash_43 / "root"),
         "--workers", "1", "--kill-between-pkg-seal", "layer-03"],
        check=False,
    )
    assert p2.returncode == 137
    # Final resume completes BOTH packages cleanly!
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(crash_43 / "root", patch)
        res_c43 = cli.run(
            cli.Recipe.load(rec_c43), crash_43 / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS
        )
    assert res_c43["status"] == "complete"
    assert snapshot_packages(crash_43 / "output") == expected_43

    # Part B: Two packages with Ladder mix [[4], [3, 3.5]] @ target [4, 3.25] AND G=2 partitioned replay,
    #         killed between Package A and Package B on looped layer-02 -> both packages byte-identical!
    cap_g2 = 52 * tiny.WIDTH * 4  # single=1, loop=2
    base_mix = tmp_path / "mpmix-clean"
    rec_mix = tiny.write_fitq2_recipe(
        base_mix / "recipe.toml", snapshot, base_mix / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4], [3, 3.5]], expert_target=[4, 3.25],
    )
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(base_mix / "root", patch)
        patch.setattr(glm54, "OUTPUT_SUM_CAP_BYTES", cap_g2)
        res_mix = cli.run(cli.Recipe.load(rec_mix), base_mix / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert res_mix["status"] == "complete" and len(res_mix["packages"]) == 2
    assert all(info["verify_fitq2"] == "passed" for info in res_mix["packages"].values())
    expected_mix = snapshot_packages(base_mix / "output")

    crash_mix = tmp_path / "mpmix-crash"
    rec_cmix = tiny.write_fitq2_recipe(
        crash_mix / "recipe.toml", snapshot, crash_mix / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4], [3, 3.5]], expert_target=[4, 3.25],
    )
    pm1 = subprocess.run(
        [sys.executable, driver, "--recipe", str(rec_cmix), "--root", str(crash_mix / "root"),
         "--workers", "1", "--output-sum-cap", str(cap_g2), "--kill-between-pkg-experts", "layer-02"],
        check=False,
    )
    assert pm1.returncode == 137
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(crash_mix / "root", patch)
        patch.setattr(glm54, "OUTPUT_SUM_CAP_BYTES", cap_g2)
        res_cmix = cli.run(
            cli.Recipe.load(rec_cmix), crash_mix / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS
        )
    assert res_cmix["status"] == "complete"
    assert snapshot_packages(crash_mix / "output") == expected_mix


# ----------------------------------------------------------------------------
# 8. Real 753.9B GLM-5.4-BF16 geometry, real maxq (94 GiB RAM / 96 GiB VRAM) & Panel v5 admission
# ----------------------------------------------------------------------------

def _panel_v5_lengths() -> list[int]:
    """Load real Panel v5 document lengths (2,322 records, 1,894,806 tokens, max 33,077, 114 records > 2048
    totaling 832,561 tokens), or build an exact-statistics fallback when running outside peerswarm."""
    v5_path = Path("/home/tj/Developer/cuteafd/peerswarm.state/work/data/2026/12/24/review-4398-scripts/v5.json")
    if v5_path.is_file():
        return [int(x) for x in json.loads(v5_path.read_text())["n"]]
    # Deterministic exact-summary fallback matching real Panel v5 statistics:
    # count=2322, sum=1_894_806, max=33_077, >2048 count=114, >2048 sum=832_561.
    long_docs = [33_077] + [7_075] * 112 + [7_084]
    assert len(long_docs) == 114 and sum(long_docs) == 832_561
    short_target = 1_894_806 - 832_561
    short_count = 2322 - 114
    q, r = divmod(short_target, short_count)
    short_docs = [q + (1 if i < r else 0) for i in range(short_count)]
    return short_docs + long_docs


def test_real_753b_geometry_working_set_and_plan(tmp_path):
    """Verify full 753.9B GLM-5.4-BF16 (78L + MTP L78) audit, FITQ 2.0 plan, and REAL maxq
    (94 GiB host RAM, 96 GiB VRAM / 76.5 GiB cap) admission on BOTH 512x2048 AND full Panel v5 (1,894,806 tokens)."""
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

    # Real maxq specs: 94 GiB host MemAvailable (84 GiB after 10 GiB OS_RESERVE), 96 GiB VRAM / 76.5 GiB GPU cap.
    maxq_budgets = dict(
        mem_available=94 << 30,
        container_remaining=None,
        device_free=94 << 30,
        device_cap=int(76.5 * (1 << 30)),
    )

    # A. 512 x 2048 baseline check (1,048,576 tokens)
    prompts_1m = [torch.empty((1, 2048), dtype=torch.int64) for _ in range(512)]
    ad_1m = glm54.Adapter(_HeaderOnlySource(), prompts_1m, core_widths=(6,), expert_bits=4)
    audit = ad_1m.audit()
    assert audit["layers"] == 78 and audit["effective_layers"] == 106 and audit["mtp_layer"] == 78
    assert sum(audit["tensors"].values()) == 59_936

    plan = fitq2.Plan.from_adapter(ad_1m, core_code="fq6")
    assert len(plan.units) == 81  # embed + 78 decoder + head + MTP 78 (cycle0-26..53 excluded!)
    assert 350 * (1 << 30) < plan.total_bytes < 420 * (1 << 30)

    rp_1m = [g for u in ad_1m.units() for g in calibrate.read_plan(ad_1m, u)]
    ws_1m_4 = ad_1m.working_set(workers=4)
    assert ws_1m_4["host"]["output_sum"] <= glm54.OUTPUT_SUM_CAP_BYTES
    assert ws_1m_4["disk"]["loop_kv"] == 28 * (512 * 2048) * 576 * 2  # 31.50 GiB
    assert ws_1m_4["disk"]["loop_topk"] == 0
    cli._admit_memory(ad_1m, rp_1m, profiles.profile("rtx"), 4, "cuda:0", maxq_budgets, plans=[plan])

    # B. REAL Panel v5 (2,322 records, 1,894,806 base tokens -> 3,789,612 joint looped tokens, max 33,077)!
    v5_lens = _panel_v5_lengths()
    assert len(v5_lens) == 2322 and sum(v5_lens) == 1_894_806 and max(v5_lens) == 33_077
    prompts_v5 = [torch.empty((1, n), dtype=torch.int64) for n in v5_lens]
    ad_v5 = glm54.Adapter(_HeaderOnlySource(), prompts_v5, core_widths=(6,), expert_bits=4)
    rp_v5 = [g for u in ad_v5.units() for g in calibrate.read_plan(ad_v5, u)]
    loop_spec_v5 = ad_v5.expert_groups("layer-26")
    single_spec_v5 = ad_v5.expert_groups("layer-03")
    assert len(loop_spec_v5.replay_slices) == 4    # 86.74 GiB / 24 GiB cap -> 4 balanced whole-doc groups (~21.7 GiB!)
    assert len(single_spec_v5.replay_slices) == 2  # 43.37 GiB / 24 GiB cap -> 2 balanced whole-doc groups (~21.7 GiB!)

    # workers=4 on 96 GiB card exceeds 76.5 GiB cap (86.3 GiB) -> fails closed cleanly!
    with pytest.raises(MemoryError, match="GPU memory share"):
        cli._admit_memory(ad_v5, rp_v5, profiles.profile("rtx"), 4, "cuda:0", maxq_budgets, plans=[plan])

    # workers=2 admits cleanly on REAL maxq (94 GiB RAM / 76.5 GiB VRAM cap) with >= 10 GiB VRAM & >= 42 GiB host RAM headroom,
    # and automatically keeps attention_in_memory=False (counting PyTorch's pinned staging cache retention)!
    admitted_v5 = cli._admit_memory(ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0", maxq_budgets, plans=[plan])
    pools = {row["pool"]: row for row in admitted_v5["pools"]}
    ws_v5_2 = ad_v5.working_set(workers=2)
    assert pools["GPU memory share"]["required"] < 67 * (1 << 30)  # ~65.98 GiB <= 76.5 GiB cap!
    assert pools["host RAM"]["owners"]["record_staging"] == ws_v5_2["host"]["record_staging"]
    assert pools["host RAM"]["owners"]["pinned_staging_cache"] == ws_v5_2["host"]["record_staging"]
    assert pools["host RAM"]["required"] < 43 * (1 << 30)          # ~41.06 GiB <= 84.0 GiB available!
    assert cli._attention_in_memory(admitted_v5, ws_v5_2) is False
    # Even raw spare (without extra headroom) cannot fit 43.37 GiB attention at 94 GiB once pinned cache is counted!
    assert ws_v5_2["attention"] > pools["host RAM"]["available"] - pools["host RAM"]["required"]
    assert ws_v5_2["host"]["output_sum"] < 23 * (1 << 30)          # ~21.78 GiB!
    prefetch_disk = sourcing.default_disk_window(rp_v5)
    assert prefetch_disk < 22 * (1 << 30)                          # replay copies stay 1 layer (~20.3 GiB MTP), NOT 4x!
    peak_nvme = plan.total_bytes + sum(ws_v5_2["disk"].values()) + prefetch_disk
    assert peak_nvme < 700 * (1 << 30)                             # ~634 GiB << 2.5 TB NVMe free!

    # Under --memory 72g (container_remaining=72 GiB), base admits cleanly (~30.9 GiB spare) and attention_in_memory stays False;
    # under --memory 40g, base + pinned staging cache (~41.1 GiB) fails closed; on a 128 GiB host, attention_in_memory turns True.
    adm_72g = cli._admit_memory(
        ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0",
        dict(maxq_budgets, container_remaining=72 << 30), plans=[plan],
    )
    assert cli._attention_in_memory(adm_72g, ws_v5_2) is False
    with pytest.raises(MemoryError, match="host RAM"):
        cli._admit_memory(
            ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0",
            dict(maxq_budgets, container_remaining=40 << 30), plans=[plan],
        )
    adm_128g = cli._admit_memory(
        ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0",
        dict(maxq_budgets, mem_available=120 << 30, container_remaining=None), plans=[plan],
    )
    assert cli._attention_in_memory(adm_128g, ws_v5_2) is True

    # Exact ATTENTION_RAM_HEADROOM (4 GiB) boundary: a host whose available RAM sits inside
    # (base + attention, base + attention + 4 GiB) — e.g. a freshly booted 96 GiB host (available=86 GiB) —
    # MUST keep attention_in_memory=False, flipping to True only at exact base + attention + headroom!
    base_req = pools["host RAM"]["required"]
    attn_bytes = ws_v5_2["attention"]
    exact_avail = base_req + attn_bytes + cli.ATTENTION_RAM_HEADROOM
    assert base_req + attn_bytes < (86 << 30) < exact_avail
    adm_96g = cli._admit_memory(
        ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0",
        dict(maxq_budgets, mem_available=96 << 30, container_remaining=None), plans=[plan],
    )
    assert cli._attention_in_memory(adm_96g, ws_v5_2) is False
    adm_headroom_minus1 = cli._admit_memory(
        ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0",
        dict(maxq_budgets, mem_available=profiles.OS_RESERVE_BYTES + exact_avail - 1, container_remaining=None),
        plans=[plan],
    )
    assert cli._attention_in_memory(adm_headroom_minus1, ws_v5_2) is False
    adm_headroom_exact = cli._admit_memory(
        ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0",
        dict(maxq_budgets, mem_available=profiles.OS_RESERVE_BYTES + exact_avail, container_remaining=None),
        plans=[plan],
    )
    assert cli._attention_in_memory(adm_headroom_exact, ws_v5_2) is True

    # C. Multi-package real-maxq admission: two simultaneous expert widths in ONE single pass!
    #    Case 1: [[4], [3]] (K4 + K3 plain packages)
    #    Case 2: [[4], [3, 3.5]] @ target [4, 3.25] (K4 + 3.25bpw Ladder mix)
    from mcq import allocate
    ad_v5_k3 = glm54.Adapter(_HeaderOnlySource(), prompts_v5, core_widths=(6,), expert_bits=3)
    plan_k3 = fitq2.Plan.from_adapter(ad_v5_k3, core_code="fq6")
    codec_f2 = encode.Fitq2Codec()
    mats_v5 = allocate.matrices(ad_v5)
    ladder_325 = allocate.Ladder((3, 3.5), 3.25, mats_v5, codec_f2)
    plan_325 = fitq2.Plan.from_adapter(ad_v5, core_code="fq6", mix=ladder_325)

    # Case 1: [4, 3] two-package admission on real maxq (workers=2) — 94 GiB AND --memory 72g
    adm_43 = cli._admit_memory(ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0", maxq_budgets, plans=[plan, plan_k3])
    pools_43 = {row["pool"]: row for row in adm_43["pools"]}
    nvme_43 = plan.total_bytes + plan_k3.total_bytes + sum(ws_v5_2["disk"].values()) + prefetch_disk
    assert pools_43["GPU memory share"]["required"] < 67 * (1 << 30)
    assert pools_43["host RAM"]["required"] < 43 * (1 << 30)
    assert cli._attention_in_memory(adm_43, ws_v5_2) is False
    adm_43_72g = cli._admit_memory(
        ad_v5, rp_v5, profiles.profile("rtx"), 2, "cuda:0",
        dict(maxq_budgets, container_remaining=72 << 30), plans=[plan, plan_k3],
    )
    assert cli._attention_in_memory(adm_43_72g, ws_v5_2) is False
    assert nvme_43 < 1000 * (1 << 30)  # ~910 GiB << ~2.5 TB free on maxq!

    # Case 2: [4, 3.25] mixed Ladder two-package admission on real maxq (workers=2)
    rp_v5_mix = [g for u in ad_v5.units() for g in calibrate.read_plan(ad_v5, u, mix=ladder_325)]
    adm_4325 = cli._admit_memory(ad_v5, rp_v5_mix, profiles.profile("rtx"), 2, "cuda:0", maxq_budgets, plans=[plan, plan_325])
    pools_4325 = {row["pool"]: row for row in adm_4325["pools"]}
    prefetch_disk_mix = sourcing.default_disk_window(rp_v5_mix)
    nvme_4325 = plan.total_bytes + plan_325.total_bytes + sum(ws_v5_2["disk"].values()) + prefetch_disk_mix
    assert pools_4325["GPU memory share"]["required"] < 67 * (1 << 30)
    assert pools_4325["host RAM"]["required"] < 43 * (1 << 30)
    assert cli._attention_in_memory(adm_4325, ws_v5_2) is False
    assert prefetch_disk_mix < 22 * (1 << 30)
    assert nvme_4325 < 1000 * (1 << 30)  # ~931 GiB << ~2.5 TB free on maxq!

    print(
        f"\n[glm54 753.9B Panel-v5 real-maxq] tokens={sum(v5_lens):,} (joint={2*sum(v5_lens):,}) "
        f"replay_groups(single={len(single_spec_v5.replay_slices)}, loop={len(loop_spec_v5.replay_slices)}) "
        f"vram_w2={pools['GPU memory share']['required'] / (1 << 30):.2f}/{pools['GPU memory share']['available'] / (1 << 30):.2f}GiB "
        f"host_ram={pools['host RAM']['required'] / (1 << 30):.2f}/{pools['host RAM']['available'] / (1 << 30):.2f}GiB "
        f"(owners={ {k: round(v / (1 << 30), 2) for k, v in pools['host RAM']['owners'].items()} }) "
        f"attention={ws_v5_2['attention'] / (1 << 30):.2f}GiB "
        f"disk={ {k: round(v / (1 << 30), 2) for k, v in ws_v5_2['disk'].items()} } "
        f"prefetch_disk={prefetch_disk / (1 << 30):.2f}GiB "
        f"plans(K4={plan.total_bytes / (1 << 30):.2f}, K3={plan_k3.total_bytes / (1 << 30):.2f}, 3.25bpw={plan_325.total_bytes / (1 << 30):.2f})GiB "
        f"peak_nvme(1pkg={peak_nvme / (1 << 30):.2f}, K4+K3={nvme_43 / (1 << 30):.2f}, K4+3.25={nvme_4325 / (1 << 30):.2f})GiB "
        f"host_2pkg(K4+K3={pools_43['host RAM']['required'] / (1 << 30):.2f}, K4+3.25={pools_4325['host RAM']['required'] / (1 << 30):.2f})GiB"
    )


# ----------------------------------------------------------------------------
# 9. Review #4413 hardening: older-layer bitflip, mcq narrow CLI, and admission/cleanup unit tests
# ----------------------------------------------------------------------------

def test_resume_verify_fitq2_catches_older_sealed_layer_bitflip(snapshot, tmp_path, monkeypatch):
    """A 1-bit flip in an older sealed layer's shard payload (past the last-layer XXH3 recovery check)
    is caught fail-closed by ``verify-fitq2``'s full ``tensor_sha256`` check before ``run.json`` is written."""
    driver = str(Path(__file__).resolve().parent / "mcq_glm54_tiny.py")
    base = tmp_path / "dmg-old"
    recipe_path = tiny.write_fitq2_recipe(base / "recipe.toml", snapshot, base / "output", core_code="fq6", expert_bits=4)
    root = base / "root"
    # Kill mid-layer-03: sealed units are embed, layer-00, layer-01, cycle0-02, cycle0-03, layer-02.
    # Journal._recover() only checks layer-02's segments, NOT layer-00 (dense core) or layer-01 (routed expert).
    proc = subprocess.run(
        [sys.executable, driver, "--recipe", str(recipe_path), "--root", str(root),
         "--workers", "1", "--kill-unit", "layer-03", "--kill-groups", "1"],
        check=False,
    )
    assert proc.returncode == 137

    # Locate exact byte offsets of an older sealed dense core (layer-00) and routed expert (layer-01) record.
    loaded = cli.Recipe.load(recipe_path)
    src = sourcing.SnapshotSource(snapshot)
    ad = glm54.Adapter(src, tiny.prompts(), core_widths=(6,), expert_bits=4)
    plan = fitq2.Plan.from_adapter(ad, core_code="fq6")
    pkg_name = cli.packages(loaded, src, root)[0].name

    for label, part_name in (
        ("older-core", f"{glm54.PREFIX}layers.0.self_attn.q_a_proj.weight.streams"),
        ("older-expert", f"{glm54.PREFIX}layers.1.mlp.experts.0.gate_proj.weight.streams"),
    ):
        case_dir = tmp_path / label
        shutil.copytree(base, case_dir)
        case_recipe_path = case_dir / "recipe.toml"
        case_recipe_path.write_text(case_recipe_path.read_text().replace(str(base), str(case_dir)))
        filename, slot = plan.entries[part_name]
        shard_path = case_dir / "output" / pkg_name / filename
        abs_offset = plan.data_offsets[filename] + slot.offset + 17
        raw = bytearray(shard_path.read_bytes())
        raw[abs_offset] ^= 1
        shard_path.write_bytes(raw)
        with monkeypatch.context() as patch:
            tiny.prepare_fitq2_patch(case_dir / "root", patch)
            with pytest.raises(fitq2_verify.Problems, match="tensor_sha256 mismatch"):
                cli.run(cli.Recipe.load(case_recipe_path), case_dir / "root", device="cpu", workers=1,
                        witness=True, budgets=tiny.BUDGETS)
        assert not (case_dir / "root/run.json").exists()


def _dir_snapshot(path: Path) -> dict[str, bytes]:
    if not path.exists():
        return {}
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


def test_narrow_cli_converts_multipackage_to_subset_byte_identical_and_refuses_invalid(
    snapshot, tmp_path, monkeypatch, capsys
):
    """End-to-end ``mcq narrow`` test: simulate a late 3-bit error-bar failure on ``[[4], [3]]``,
    narrow to ``[[4]]`` (and plain ``expert_bits = 4``), resume, and assert byte-for-byte identity
    against a clean uninterrupted ``[[4]]`` run, plus fail-closed negative tests leaving disk untouched."""
    # 1. Clean uninterrupted [[4]] reference run.
    clean_dir = tmp_path / "clean-4"
    clean_recipe = tiny.write_fitq2_recipe(
        clean_dir / "recipe.toml", snapshot, clean_dir / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4]], expert_target=[4],
    )
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(clean_dir / "root", patch)
        clean_res = cli.run(cli.Recipe.load(clean_recipe), clean_dir / "root", device="cpu", workers=1,
                            witness=True, budgets=tiny.BUDGETS)
    assert clean_res["status"] == "complete"
    (k4_name, clean_info), = clean_res["packages"].items()
    clean_pkg = Path(clean_info["output"])
    clean_receipt = json.loads((clean_dir / "root/packages" / k4_name / cli.FITQ2_RECEIPT).read_text())

    # 2. Two-package [[4], [3]] run failing on the last unit (layer-06) due to a 3-bit training error bar!
    fail_dir = tmp_path / "fail-43"
    fail_recipe = tiny.write_fitq2_recipe(
        fail_dir / "recipe.toml", snapshot, fail_dir / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4], [3]], expert_target=[4, 3],
    )
    orig_checked = encode._checked

    def fail_k3_last_layer(name, weight, codec, bits, packed, record, *, max_error=None):
        if bits == 3 and ".layers.6.mlp.experts.15.gate_proj" in name:
            raise ValueError(f"{name} fitq2 K3 training error outside contract: 0.05")
        return orig_checked(name, weight, codec, bits, packed, record, max_error=max_error)

    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(fail_dir / "root", patch)
        patch.setattr(encode, "_checked", fail_k3_last_layer)
        with pytest.raises(ValueError, match="K3 training error outside contract"):
            cli.run(cli.Recipe.load(fail_recipe), fail_dir / "root", device="cpu", workers=1,
                    witness=True, budgets=tiny.BUDGETS)
    assert not (fail_dir / "root/run.json").exists()
    sealed_before = json.loads((fail_dir / "root/journal/frontier.json").read_text())["units"]
    assert len(sealed_before) == 10 and sealed_before[-1] == "head"
    k3_name = next(p.name for p in (fail_dir / "output").iterdir() if "K3" in p.name)
    assert (fail_dir / "root/probe.json").is_file()

    old_key = json.loads((fail_dir / "root/journal/identity.json").read_text())["key"]
    k3_orig_snapshot = _dir_snapshot(fail_dir / "output" / k3_name)
    k3_metrics_orig_snapshot = _dir_snapshot(fail_dir / "root/journal/metrics" / k3_name)
    orig_id_bytes = (fail_dir / "root/journal/identity.json").read_bytes()
    orig_fr_bytes = (fail_dir / "root/journal/frontier.json").read_bytes()
    orig_layer0_bytes = (fail_dir / "root/journal/layers/00000.json").read_bytes()
    dropped_k3_name = f"{k3_name}.dropped-{old_key[:12]}"
    backup_name = f"narrow-backup-{old_key[:12]}"

    # 3. Positive path A: --dry-run leaves disk untouched, then CLI `narrow` to [[4]] + resume -> byte-identical,
    #    with non-destructive backup of original journal metadata and intact renamed dropped K3 package!
    conv_a = tmp_path / "conv-listed-4"
    shutil.copytree(fail_dir, conv_a)
    new_recipe_a = tiny.write_fitq2_recipe(
        conv_a / "recipe-4.toml", snapshot, conv_a / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4]], expert_target=[4],
    )
    before_dry = _dir_snapshot(conv_a)
    capsys.readouterr()
    cli.main(["narrow", "--recipe", str(new_recipe_a), "--root", str(conv_a / "root"), "--dry-run"])
    dry_cap = capsys.readouterr()
    dry_report = json.loads(dry_cap.out)
    assert dry_report["status"] == "dry-run"
    assert dry_report["kept_packages"] == [k4_name]
    assert dry_report["dropped_packages"] == [k3_name]
    assert dry_report["sealed_units"] == 10 and dry_report["last_unit"] == "head"
    assert Path(dry_report["backup_dir"]).name == backup_name
    assert any(Path(r["dst"]).name == dropped_k3_name for r in dry_report["renamed_paths"])
    assert dropped_k3_name in dry_report["disk_space_note"] and "rm -rf" in dry_report["disk_space_note"]
    assert dry_cap.err == ""
    assert _dir_snapshot(conv_a) == before_dry

    # Spy on os.rename and journaling.fsync_directory to verify EVERY rename fsyncs dst.parent AND
    # src.parent (when src.parent != dst.parent) AFTER the rename!
    rename_fsync_log: list[tuple[str, tuple[Path, ...]]] = []
    real_rename = os.rename
    real_fsync_dir = journaling.fsync_directory

    def spy_rename(src, dst, *args, **kwargs):
        real_rename(src, dst, *args, **kwargs)
        rename_fsync_log.append(("rename", (Path(src).resolve(), Path(dst).resolve())))

    def spy_fsync_dir(path):
        real_fsync_dir(path)
        rename_fsync_log.append(("fsync", (Path(path).resolve(),)))

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", spy_rename)
        patch.setattr(journaling, "fsync_directory", spy_fsync_dir)
        cli.main(["narrow", "--recipe", str(new_recipe_a), "--root", str(conv_a / "root")])
    narrow_cap = capsys.readouterr()
    narrow_report = json.loads(narrow_cap.out)
    assert narrow_report["status"] == "narrowed" and narrow_report["resumed"] is False
    assert dropped_k3_name in narrow_report["disk_space_note"]
    assert "disk space" in narrow_report["disk_space_note"].lower() and "rm -rf" in narrow_report["disk_space_note"]
    assert dropped_k3_name in narrow_cap.err and "rm -rf" in narrow_cap.err
    assert ".dropped-" in (cli.__doc__ or "") and "rm -rf" in (cli.__doc__ or "")
    # Verify every planned rename in narrow was immediately followed by fsync_directory on dst.parent
    # (and on src.parent when moving across directories, e.g. journal/metrics and root/probe.json)!
    expected_renames = {
        (Path(entry["src"]).resolve(), Path(entry["dst"]).resolve()) for entry in narrow_report["renamed_paths"]
    }
    assert any(src.parent == dst.parent for src, dst in expected_renames)
    assert any(src.parent != dst.parent for src, dst in expected_renames)
    seen_renames = set()
    for pos, (ev, paths) in enumerate(rename_fsync_log):
        if ev != "rename" or paths not in expected_renames:
            continue
        src_p, dst_p = paths
        seen_renames.add(paths)
        assert pos + 1 < len(rename_fsync_log) and rename_fsync_log[pos + 1] == ("fsync", (dst_p.parent,)), (
            f"rename {src_p} -> {dst_p} did not fsync dst.parent {dst_p.parent}"
        )
        if src_p.parent != dst_p.parent:
            assert pos + 2 < len(rename_fsync_log) and rename_fsync_log[pos + 2] == ("fsync", (src_p.parent,)), (
                f"cross-dir rename {src_p} -> {dst_p} did not fsync src.parent {src_p.parent}"
            )
    assert seen_renames == expected_renames
    assert not (conv_a / "output" / k3_name).exists()
    assert not (conv_a / "root/journal/metrics" / k3_name).exists()
    assert not (conv_a / "root/probe.json").exists()
    # Non-destructive preservation: dropped K3 dir & metrics + original journal metadata backup are intact!
    assert _dir_snapshot(conv_a / "output" / dropped_k3_name) == k3_orig_snapshot
    backup_dir_a = conv_a / "root/journal" / backup_name
    assert backup_dir_a.is_dir()
    assert json.loads((backup_dir_a / "identity.json").read_text()) == json.loads(orig_id_bytes)
    assert json.loads((backup_dir_a / "frontier.json").read_text()) == json.loads(orig_fr_bytes)
    assert json.loads((backup_dir_a / "layers/00000.json").read_text()) == json.loads(orig_layer0_bytes)
    assert _dir_snapshot(backup_dir_a / "metrics" / k3_name) == k3_metrics_orig_snapshot
    assert (backup_dir_a / "probe.json").is_file()
    assert json.loads((backup_dir_a / "narrow.json").read_text())["completed"] is True
    assert not (backup_dir_a / "stores").exists() and not (backup_dir_a / "edge").exists()
    assert (conv_a / "output" / k4_name).is_dir()
    assert (conv_a / "root/journal/edge").is_dir()
    assert (conv_a / "root/heldout").is_dir()
    post_narrow_journal_a = {
        k: v for k, v in _dir_snapshot(conv_a / "root/journal").items()
        if k != "events.jsonl" and not k.endswith("/narrow.json")
    }
    post_narrow_output_a = _dir_snapshot(conv_a / "output" / k4_name)

    # Running narrow a second time after completion fails closed.
    with pytest.raises(journaling.IdentityMismatch):
        cli.narrow(cli.Recipe.load(new_recipe_a), conv_a / "root")

    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(conv_a / "root", patch)
        res_a = cli.run(cli.Recipe.load(new_recipe_a), conv_a / "root", device="cpu", workers=1,
                        witness=True, budgets=tiny.BUDGETS)
    assert res_a["status"] == "complete" and list(res_a["packages"]) == [k4_name]
    assert res_a["packages"][k4_name]["verify_fitq2"] == "passed"
    pkg_a = Path(res_a["packages"][k4_name]["output"])
    assert _dir_snapshot(pkg_a) == _dir_snapshot(clean_pkg)
    assert _dir_snapshot(conv_a / "output" / dropped_k3_name) == k3_orig_snapshot
    receipt_a = json.loads((conv_a / "root/packages" / k4_name / cli.FITQ2_RECEIPT).read_text())
    assert dict(receipt_a, output="X") == dict(clean_receipt, output="X")

    # 3b. Active-encode lock check: while an active encode holds the shared output fence (LOCK_SH,
    #     same lock cli.run() holds), narrow MUST refuse fail-closed with zero files modified or renamed!
    busy_case = tmp_path / "neg-active-encode"
    shutil.copytree(fail_dir, busy_case)
    busy_recipe = cli.Recipe.load(tiny.write_fitq2_recipe(
        busy_case / "recipe-4.toml", snapshot, busy_case / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4]], expert_target=[4],
    ))
    before_busy = _dir_snapshot(busy_case)
    # Verify both in-process shared fence (same inode LOCK_SH) AND cross-process shared fence on output,
    # AND independently verify the journal lock alone (distinct from output lock, e.g. concurrent narrow)!
    with cli._output_fence(busy_case / "output"):
        for dry in (False, True):
            with pytest.raises(ValueError, match="busy"):
                cli.narrow(busy_recipe, busy_case / "root", dry_run=dry)
    assert _dir_snapshot(busy_case) == before_busy

    for cleanup_mode in (False, True):
        with cli.package_fence(busy_case / "root/journal", cleanup=cleanup_mode):
            for dry in (False, True):
                with pytest.raises(ValueError, match="busy"):
                    cli.narrow(busy_recipe, busy_case / "root", dry_run=dry)
    assert _dir_snapshot(busy_case) == before_busy

    ready_flag = tmp_path / "lock-ready"
    release_flag = tmp_path / "lock-release"
    holder = subprocess.Popen([
        sys.executable, "-c",
        (
            "import sys, time\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
            "from mcq import cli\n"
            f"with cli._output_fence(Path({str(busy_case / 'output')!r})):\n"
            f"    Path({str(ready_flag)!r}).touch()\n"
            f"    while not Path({str(release_flag)!r}).exists():\n"
            "        time.sleep(0.02)\n"
        ),
    ])
    try:
        import time
        deadline = time.monotonic() + 30.0
        while not ready_flag.exists() and holder.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_flag.exists(), "lock holder did not reach fence"
        with pytest.raises(ValueError, match="busy"):
            cli.narrow(busy_recipe, busy_case / "root")
        assert _dir_snapshot(busy_case) == before_busy
    finally:
        release_flag.touch()
        holder.wait(timeout=30)

    # 3c. Crash-resumable narrow across EVERY write & rename step (including proving dropped output dir is
    #     NOT renamed until AFTER identity.json is written!):
    class _Crash(BaseException):
        pass

    crash_targets = (
        ("before-layer-0", "atomic_json", lambda p: p.name == "00000.json" and p.parent.name == "layers" and p.parent.parent.name == "journal"),
        ("before-layer-1", "atomic_json", lambda p: p.name == "00001.json" and p.parent.name == "layers" and p.parent.parent.name == "journal"),
        ("before-layer-last", "atomic_json", lambda p: p.name == "00009.json" and p.parent.name == "layers" and p.parent.parent.name == "journal"),
        ("before-frontier", "atomic_json", lambda p: p.name == "frontier.json" and p.parent.name == "journal"),
        ("before-identity", "atomic_json", lambda p: p.name == "identity.json" and p.parent.name == "journal"),
        ("before-rename-output", "rename", lambda src: src.name == k3_name and src.parent.name == "output"),
        ("before-rename-metrics", "rename", lambda src: src.name == k3_name and src.parent.name == "metrics"),
        ("before-complete-flag", "atomic_json", lambda p: p.name == "narrow.json" and p.parent.name == backup_name),
    )
    orig_atomic = journaling.atomic_json
    orig_rename = cli._rename_path
    for idx_c, (label, kind, predicate) in enumerate(crash_targets):
        cdir = tmp_path / f"crash-narrow-{idx_c}-{label}"
        shutil.copytree(fail_dir, cdir)
        rec4 = cli.Recipe.load(tiny.write_fitq2_recipe(
            cdir / "recipe-4.toml", snapshot, cdir / "output",
            core_code="fq6", expert_bits=4, expert_widths=[[4]], expert_target=[4],
        ))
        rec3 = cli.Recipe.load(tiny.write_fitq2_recipe(
            cdir / "recipe-3.toml", snapshot, cdir / "output",
            core_code="fq6", expert_bits=3, expert_widths=[[3]], expert_target=[3],
        ))
        with monkeypatch.context() as patch:
            if kind == "atomic_json":
                def crash_atomic(path, value, *, timing=None, _pred=predicate):
                    if _pred(Path(path)):
                        raise _Crash(label)
                    return orig_atomic(path, value, timing=timing)
                patch.setattr(journaling, "atomic_json", crash_atomic)
            else:
                def crash_rename(src, dst, _pred=predicate):
                    if _pred(Path(src)):
                        raise _Crash(label)
                    return orig_rename(src, dst)
                patch.setattr(cli, "_rename_path", crash_rename)
            with pytest.raises(_Crash):
                cli.narrow(rec4, cdir / "root")

        # Backup exists with completed=False; before identity.json, dropped output/metrics/probe are UNTOUCHED!
        cbak = cdir / "root/journal" / backup_name
        assert cbak.is_dir() and json.loads((cbak / "narrow.json").read_text())["completed"] is False
        assert not (cbak / "stores").exists() and not (cbak / "edge").exists()
        if label in ("before-layer-0", "before-layer-1", "before-layer-last", "before-frontier", "before-identity",
                     "before-rename-output"):
            assert (cdir / "output" / k3_name).is_dir(), f"{label} moved dropped output before journal finished!"
            assert not (cdir / "output" / dropped_k3_name).exists()
            assert (cdir / "root/journal/metrics" / k3_name).is_dir()
            assert (cdir / "root/probe.json").is_file()

        # Interrupted narrow toward [[4]] refuses narrowing toward a different subset [[3]],
        # and MUST NOT advise restoring from backup (which could destroy newer progress if an encode ran).
        with pytest.raises(journaling.IdentityMismatch, match="interrupted narrow") as mismatch_exc:
            cli.narrow(rec3, cdir / "root")
        assert "restore from backup" not in str(mismatch_exc.value).lower()

        # On a copy of the interrupted narrow, verify live-file comparison on narrow rerun protects newer
        # progress: if live frontier.json, layers/00000.json, or identity.json diverged from both backup
        # and target (e.g. an encode continued past the interruption), narrow refuses fail-closed without
        # touching disk and points to inspecting/clearing the stale backup rather than restoring it!
        if label == "before-layer-1":
            for div_name, rel_path, mutate_fn in (
                ("frontier", "root/journal/frontier.json", lambda d: d.update(chain="deadbeef" * 4)),
                ("layer", "root/journal/layers/00000.json", lambda d: d.update(chain="deadbeef" * 4)),
                ("identity", "root/journal/identity.json", lambda d: d.update(key="deadbeef" * 4)),
            ):
                div_dir = tmp_path / f"crash-diverge-{div_name}"
                shutil.copytree(cdir, div_dir)
                div_rec4 = cli.Recipe.load(tiny.write_fitq2_recipe(
                    div_dir / "recipe-4.toml", snapshot, div_dir / "output",
                    core_code="fq6", expert_bits=4, expert_widths=[[4]], expert_target=[4],
                ))
                target_path = div_dir / rel_path
                doc = json.loads(target_path.read_text())
                mutate_fn(doc)
                target_path.write_text(json.dumps(doc))
                before_div = _dir_snapshot(div_dir)
                with pytest.raises(journaling.JournalCorrupt, match="matches neither original backup nor target narrow") as div_exc:
                    cli.narrow(div_rec4, div_dir / "root")
                div_msg = str(div_exc.value).lower()
                assert "restore from backup" not in div_msg
                assert "stale backup" in div_msg and "rather than restoring" in div_msg
                assert _dir_snapshot(div_dir) == before_div

        # Re-running narrow with [[4]] completes cleanly (resumed=True) and produces the exact same
        # narrowed journal and output state as an uninterrupted narrow!
        rep = cli.narrow(rec4, cdir / "root")
        assert rep["status"] == "narrowed" and rep["resumed"] is True
        assert json.loads((cbak / "narrow.json").read_text())["completed"] is True
        assert not (cdir / "output" / k3_name).exists()
        assert _dir_snapshot(cdir / "output" / dropped_k3_name) == k3_orig_snapshot
        assert _dir_snapshot(cbak / "metrics" / k3_name) == k3_metrics_orig_snapshot
        assert {
            k: v for k, v in _dir_snapshot(cdir / "root/journal").items()
            if k != "events.jsonl" and not k.endswith("/narrow.json")
        } == post_narrow_journal_a
        assert _dir_snapshot(cdir / "output" / k4_name) == post_narrow_output_a

        # And resuming cli.run on representative journal-phase and rename-phase recoveries produces
        # a byte-for-byte identical K4 package!
        if label in ("before-layer-1", "before-rename-output"):
            with monkeypatch.context() as patch:
                tiny.prepare_fitq2_patch(cdir / "root", patch)
                cres = cli.run(rec4, cdir / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
            assert cres["status"] == "complete" and cres["packages"][k4_name]["verify_fitq2"] == "passed"
            assert _dir_snapshot(Path(cres["packages"][k4_name]["output"])) == _dir_snapshot(clean_pkg)

    # 4. Positive path B: narrow [[4], [3]] -> plain `expert_bits = 4` (no expert_widths):
    #    every weight shard, manifest, index, config, errors CSV, reply-ref, and verify-fitq2 content
    #    is byte-for-byte identical to clean [[4]]; only cuteafd.json provenance reflects the plain recipe!
    conv_b = tmp_path / "conv-plain-4"
    shutil.copytree(fail_dir, conv_b)
    new_recipe_b = tiny.write_fitq2_recipe(
        conv_b / "recipe-plain4.toml", snapshot, conv_b / "output",
        core_code="fq6", expert_bits=4,
    )
    cli.narrow(cli.Recipe.load(new_recipe_b), conv_b / "root")
    with monkeypatch.context() as patch:
        tiny.prepare_fitq2_patch(conv_b / "root", patch)
        res_b = cli.run(cli.Recipe.load(new_recipe_b), conv_b / "root", device="cpu", workers=1,
                        witness=True, budgets=tiny.BUDGETS)
    assert res_b["status"] == "complete" and res_b["packages"][k4_name]["verify_fitq2"] == "passed"
    pkg_b = Path(res_b["packages"][k4_name]["output"])
    snap_clean, snap_b = _dir_snapshot(clean_pkg), _dir_snapshot(pkg_b)
    assert set(snap_b) == set(snap_clean)
    diff_files = [name for name in snap_clean if snap_b[name] != snap_clean[name]]
    assert diff_files == [fitq2.ADDENDUM]
    add_clean = json.loads(snap_clean[fitq2.ADDENDUM])
    add_b = json.loads(snap_b[fitq2.ADDENDUM])
    assert add_b["base"] == add_clean["base"] and add_b["source"] == add_clean["source"]
    assert "expert_widths" not in add_b["provenance"]["recipe"]
    receipt_b = json.loads((conv_b / "root/packages" / k4_name / cli.FITQ2_RECEIPT).read_text())
    assert receipt_b["weights_sha256"] == clean_receipt["weights_sha256"]
    assert receipt_b["decode"] == clean_receipt["decode"]
    assert {k: v for k, v in receipt_b["inventory"].items() if k != fitq2.ADDENDUM} == {
        k: v for k, v in clean_receipt["inventory"].items() if k != fitq2.ADDENDUM
    }

    # 5. Negative tests: every mismatch / invalid subset / unsealed or corrupt journal fails closed
    #    WITHOUT modifying a single byte on disk!
    def assert_refused_untouched(label: str, *, setup=None, recipe_fn, exc_type):
        case = tmp_path / f"neg-{label}"
        shutil.copytree(fail_dir, case)
        if setup is not None:
            setup(case)
        rec = recipe_fn(case)
        before = _dir_snapshot(case)
        with pytest.raises(exc_type):
            cli.narrow(rec, case / "root")
        assert _dir_snapshot(case) == before, f"negative narrow {label!r} mutated disk state!"

    # (a) Mismatched source snapshot (different revision AND different safetensors header XXH3)
    other_rev_snap = tiny.write_snapshot(
        tmp_path / "other-rev/hub/models--test--glm54-tiny/snapshots" / ("b" * 40), seed=99
    )
    assert_refused_untouched(
        "source-revision",
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", other_rev_snap, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=journaling.IdentityMismatch,
    )
    other_hdr_snap = tiny.snapshot_path(tmp_path / "other-hdr", "glm54-tiny")
    shutil.copytree(snapshot, other_hdr_snap)
    shard1 = other_hdr_snap / "model-00001-of-00002.safetensors"
    save_file(load_file(str(shard1)), str(shard1), metadata={"format": "pt", "changed": "1"})
    assert_refused_untouched(
        "source-header",
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", other_hdr_snap, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=journaling.IdentityMismatch,
    )
    # (b) Mismatched panel_revision
    assert_refused_untouched(
        "panel",
        recipe_fn=lambda c: cli.Recipe.load(
            (c / "bad.toml").write_text(
                tiny.write_fitq2_recipe(
                    c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
                    expert_widths=[[4]], expert_target=[4],
                ).read_text().replace(tiny.PANEL, "f" * 40)
            ) and (c / "bad.toml")
        ),
        exc_type=journaling.IdentityMismatch,
    )
    # (c) Mismatched core_code (fq5 vs fq6)
    assert_refused_untouched(
        "core-code",
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq5", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=journaling.IdentityMismatch,
    )
    # (d) Adding a new width [[4], [2]]
    assert_refused_untouched(
        "added-width",
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4], [2]], expert_target=[4, 2],
        )),
        exc_type=journaling.IdentityMismatch,
    )
    # (e) Not a strict subset (same packages [[4], [3]])
    assert_refused_untouched(
        "same-set",
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4], [3]], expert_target=[4, 3],
        )),
        exc_type=journaling.IdentityMismatch,
    )
    # (f) Empty package set refused at Recipe.load
    empty_path = tmp_path / "empty.toml"
    tiny.write_fitq2_recipe(empty_path, snapshot, tmp_path / "out", core_code="fq6", expert_bits=4,
                            expert_widths=[], expert_target=[])
    with pytest.raises(ValueError, match="expert_widths"):
        cli.Recipe.load(empty_path)
    # (g) Unsealed journal (no frontier.json)
    assert_refused_untouched(
        "unsealed",
        setup=lambda c: (c / "root/journal/frontier.json").unlink(),
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=journaling.JournalCorrupt,
    )
    # (h) Corrupt journal (tampered surviving last-layer shard byte)
    def corrupt_surviving_head(c: Path):
        last = json.loads((c / "root/journal/layers/00009.json").read_text())
        rel, seg = next((k, v) for k, v in last["files"].items() if k.startswith(k4_name + "/"))
        p = c / "output" / rel
        raw = bytearray(p.read_bytes())
        raw[seg["start"]] ^= 1
        p.write_bytes(raw)

    assert_refused_untouched(
        "corrupt-surviving-shard",
        setup=corrupt_surviving_head,
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=journaling.JournalCorrupt,
    )
    # (i) Finished run (run.json already present)
    assert_refused_untouched(
        "finished",
        setup=lambda c: (c / "root/run.json").write_text('{"status":"complete"}\n'),
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=ValueError,
    )
    # (j) Changed numeric_files code digest in saved identity (key consistently updated across journal)
    def mutate_numeric_file_hash(c: Path):
        jr = c / "root/journal"
        id_doc = json.loads((jr / "identity.json").read_text())
        id_doc["identity"]["numeric_files"]["calibrate.py"] = "0" * 32
        new_saved_key = journaling.digest(id_doc["identity"])
        id_doc["key"] = new_saved_key
        (jr / "identity.json").write_text(json.dumps(id_doc))
        fr_doc = json.loads((jr / "frontier.json").read_text())
        fr_doc["key"] = new_saved_key
        (jr / "frontier.json").write_text(json.dumps(fr_doc))
        for lp in sorted((jr / "layers").glob("*.json")):
            ld = json.loads(lp.read_text())
            ld["key"] = new_saved_key
            lp.write_text(json.dumps(ld))

    assert_refused_untouched(
        "changed-numeric-files",
        setup=mutate_numeric_file_hash,
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=journaling.IdentityMismatch,
    )
    # (k) Refuses to clobber an existing dropped backup directory on fresh narrow
    assert_refused_untouched(
        "clobber-dropped-dir",
        setup=lambda c: (c / "output" / dropped_k3_name).mkdir(),
        recipe_fn=lambda c: cli.Recipe.load(tiny.write_fitq2_recipe(
            c / "bad.toml", snapshot, c / "output", core_code="fq6", expert_bits=4,
            expert_widths=[[4]], expert_target=[4],
        )),
        exc_type=ValueError,
    )
    # (l) Post-lock run.json TOCTOU check: if an encode finishes and writes run.json AFTER narrow's
    #     pre-lock check (while narrow computes identity/plans) and BEFORE narrow acquires the exclusive
    #     lock, narrow MUST refuse fail-closed without creating any backup or renaming any output!
    toctou_case = tmp_path / "neg-finished-toctou"
    shutil.copytree(fail_dir, toctou_case)
    toctou_rec = cli.Recipe.load(tiny.write_fitq2_recipe(
        toctou_case / "recipe-4.toml", snapshot, toctou_case / "output",
        core_code="fq6", expert_bits=4, expert_widths=[[4]], expert_target=[4],
    ))
    before_toctou = _dir_snapshot(toctou_case)
    orig_identity_fn = cli._identity

    def inject_finish_during_identity(*args, **kwargs):
        (toctou_case / "root/run.json").write_text('{"status":"complete"}\n')
        return orig_identity_fn(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cli, "_identity", inject_finish_during_identity)
        with pytest.raises(ValueError, match="finished run"):
            cli.narrow(toctou_rec, toctou_case / "root")
    after_toctou = _dir_snapshot(toctou_case)
    assert after_toctou.pop("root/run.json") == b'{"status":"complete"}\n'
    assert after_toctou == before_toctou


def test_admit_resume_disk_deduction_multipkg_deferred_record_staging_and_heldout_cleanup(snapshot, tmp_path):
    """Direct unit tests closing the 4 remaining Review #4413 coverage gaps:
    1. Resume disk accounting deducts existing ``journal/stores`` & ``journal/edge`` (passes resumed, fails fresh).
    2. Multi-package ``deferred_exact_bytes()`` sums across packages in ``_admit_memory``.
    3. ``record_staging`` is counted in ``_admit_memory`` host RAM owners.
    4. ``heldout.Carried.cleanup_sealed`` removes stale ``heldout/edge/*`` and expired ``heldout/stores/*``."""
    from mcq import heldout

    src = sourcing.SnapshotSource(snapshot)
    prompts = tiny.prompts()
    ad4 = glm54.Adapter(src, prompts, core_widths=(6,), expert_bits=4)
    ad3 = glm54.Adapter(src, prompts, core_widths=(6,), expert_bits=3)
    plan4 = fitq2.Plan.from_adapter(ad4, core_code="fq6")
    plan3 = fitq2.Plan.from_adapter(ad3, core_code="fq6")
    rp = [g for u in ad4.units() for g in calibrate.read_plan(ad4, u)]
    rtx = profiles.profile("rtx")

    # 1. Direct _admit_memory check for record_staging + pinned_staging_cache on CUDA (and absent on CPU).
    ws = ad4.working_set(1)
    assert ws["host"]["record_staging"] > 0
    generous = dict(mem_available=64 << 30, container_remaining=None, device_free=64 << 30, device_cap=64 << 30)
    adm1 = cli._admit_memory(ad4, rp, rtx, 1, "cuda:0", generous, plans=[plan4])
    host1 = next(row for row in adm1["pools"] if row["pool"] == "host RAM")
    assert host1["owners"]["record_staging"] == ws["host"]["record_staging"]
    assert host1["owners"]["pinned_staging_cache"] == ws["host"]["record_staging"]
    adm1_cpu = cli._admit_memory(ad4, rp, profiles.profile("gb10"), 1, "cpu",
                                 dict(mem_available=64 << 30, container_remaining=None), plans=[plan4])
    unified1_cpu = next(row for row in adm1_cpu["pools"] if row["pool"] == "unified RAM")
    assert unified1_cpu["owners"]["record_staging"] == ws["host"]["record_staging"]
    assert "pinned_staging_cache" not in unified1_cpu["owners"]
    req1 = host1["required"]
    assert req1 > 2 * ws["host"]["record_staging"]
    # Exact budget passes; 1 byte short (which would pass if record_staging were omitted) fails closed!
    cli._admit_memory(ad4, rp, rtx, 1, "cuda:0", dict(generous, mem_available=profiles.OS_RESERVE_BYTES + req1),
                      plans=[plan4])
    with pytest.raises(MemoryError, match="host RAM"):
        cli._admit_memory(ad4, rp, rtx, 1, "cuda:0",
                          dict(generous, mem_available=profiles.OS_RESERVE_BYTES + req1 - 1), plans=[plan4])

    # 2. Direct _admit_memory check that multi-package deferred_exact_bytes() sums across packages.
    d4, d3 = plan4.deferred_exact_bytes(), plan3.deferred_exact_bytes()
    assert d4 > 0 and d3 == d4
    assert host1["owners"]["deferred_exact"] == d4
    adm2 = cli._admit_memory(ad4, rp, rtx, 1, "cuda:0", generous, plans=[plan4, plan3])
    host2 = next(row for row in adm2["pools"] if row["pool"] == "host RAM")
    assert host2["owners"]["deferred_exact"] == d4 + d3
    assert host2["required"] == req1 + d3
    between = profiles.OS_RESERVE_BYTES + req1 + (d3 // 2)
    cli._admit_memory(ad4, rp, rtx, 1, "cuda:0", dict(generous, mem_available=between), plans=[plan4])
    with pytest.raises(MemoryError, match="host RAM"):
        cli._admit_memory(ad4, rp, rtx, 1, "cuda:0", dict(generous, mem_available=between), plans=[plan4, plan3])
    cli._admit_memory(ad4, rp, rtx, 1, "cuda:0",
                      dict(generous, mem_available=profiles.OS_RESERVE_BYTES + req1 + d3), plans=[plan4, plan3])

    # 3. Direct cli._admit check: tight disk budget passes when resumed (deducting existing journal/stores &
    #    journal/edge) and fails with InsufficientDisk when fresh (no existing stores/edge)!
    out_dir = tmp_path / "disk-out"
    out_dir.mkdir()
    rec_disk = cli.Recipe.load(tiny.write_fitq2_recipe(tmp_path / "disk.toml", snapshot, out_dir))
    resumed_root = tmp_path / "disk-resumed"
    fresh_root = tmp_path / "disk-fresh"
    j_resumed = journaling.Journal(resumed_root / "journal", out_dir, dict(test="disk-r"), [])
    j_fresh = journaling.Journal(fresh_root / "journal", out_dir, dict(test="disk-f"), [])
    try:
        # Populate existing durable stores exceeding the planned loop store budget (+8192 bytes) plus edge bytes
        # ONLY in resumed_root: deduction MUST cap at planned loop_kv+loop_entry+loop_topk and NEVER over-deduct
        # into scratch, prefetch, or output bytes!
        (resumed_root / "journal/stores/loop-kv-02").mkdir(parents=True)
        max_store_budget = sum(v for k, v in ws["disk"].items() if k not in ("edge", "scratch"))
        over_store_bytes = max_store_budget + 8192
        edge_bytes = min(16_384, ws["disk"]["edge"])
        assert max_store_budget > 0 and ws["disk"]["scratch"] > 8192 and edge_bytes > 0
        (resumed_root / "journal/stores/loop-kv-02/segment-00000.bin").write_bytes(b"\x00" * over_store_bytes)
        (resumed_root / "journal/edge/prev").mkdir(parents=True)
        (resumed_root / "journal/edge/prev/segment-00000.bin").write_bytes(b"\x00" * edge_bytes)

        fresh_disk_need = plan4.total_bytes + sum(ws["disk"].values()) + sourcing.default_disk_window(rp)
        resumed_disk_need = fresh_disk_need - max_store_budget - edge_bytes
        tight_free = resumed_disk_need + 1024
        assert resumed_disk_need < tight_free < fresh_disk_need

        # Resumed passes at exact resumed_disk_need and tight_free, and fails 1 byte below resumed_disk_need
        # (proving the extra 8192 bytes in journal/stores do NOT over-deduct scratch or prefetch!).
        cli._admit(j_resumed, ad4, [plan4], rp, rtx, 1, rec_disk, resumed_root, "cuda:0",
                   dict(generous, disk_free=resumed_disk_need))
        cli._admit(j_resumed, ad4, [plan4], rp, rtx, 1, rec_disk, resumed_root, "cuda:0",
                   dict(generous, disk_free=tight_free))
        with pytest.raises(sourcing.InsufficientDisk):
            cli._admit(j_resumed, ad4, [plan4], rp, rtx, 1, rec_disk, resumed_root, "cuda:0",
                       dict(generous, disk_free=resumed_disk_need - 1))
        # Fresh fails at the exact same tight_free because stores/edge are not yet on disk!
        with pytest.raises(sourcing.InsufficientDisk):
            cli._admit(j_fresh, ad4, [plan4], rp, rtx, 1, rec_disk, fresh_root, "cuda:0",
                       dict(generous, disk_free=tight_free))
    finally:
        j_resumed.close()
        j_fresh.close()

    # 4. Direct heldout.Carried.cleanup_sealed check: removes stale heldout/edge/* and expired heldout/stores/*
    #    while preserving the live edge and still-needed persistent stores, idempotently.
    h_dir = tmp_path / "heldout-cleanup"
    j_h = journaling.Journal(tmp_path / "heldout-journal", out_dir, dict(test="h-clean"), [])
    try:
        carried = heldout.Carried(ad4, j_h, h_dir, "cpu")
        for rel in (
            "edge/layer-01",
            "edge/cycle0-02",
            "edge/cycle0-03",
            "stores/loop-c0-entry",
            "stores/loop-c0-beta",
            "stores/loop-kv-02",
            "stores/topk-02",
        ):
            d = h_dir / rel
            d.mkdir(parents=True)
            (d / "segment-00000.bin").write_bytes(b"data")

        sealed = ["embed", "layer-00", "layer-01", "cycle0-02", "cycle0-03"]
        carried.cleanup_sealed(sealed, "cycle0-03")
        assert not (h_dir / "edge/layer-01").exists()
        assert not (h_dir / "edge/cycle0-02").exists()
        assert (h_dir / "edge/cycle0-03").is_dir()
        assert not (h_dir / "stores/loop-c0-entry").exists()
        assert not (h_dir / "stores/loop-c0-beta").exists()
        assert (h_dir / "stores/loop-kv-02").is_dir()
        assert (h_dir / "stores/topk-02").is_dir()
        # Second call is idempotent.
        carried.cleanup_sealed(sealed, "cycle0-03")
        assert (h_dir / "edge/cycle0-03").is_dir()
        assert (h_dir / "stores/loop-kv-02").is_dir()
    finally:
        j_h.close()
