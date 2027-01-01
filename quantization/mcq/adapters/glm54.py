"""GLM-5.4 (``GlmLoopForConditionalGeneration``, ``glm54``): MCQ family adapter with joint Cycle-0+1 calibration.

Architecture (``transformers`` ``modeling_glm_loop.py``, commit ``253bd4a79290``):
- 78 physical decoder layers -> 106 logical layers (``26`` prelude + ``28 * 2`` looped middle + ``24`` coda),
  plus an optional bundled MTP drafter at physical layer ``78`` (``num_nextn_predict_layers = 1``).
- Every physical layer uses MLA + DeepSeek Sparse Attention (DSA) with 128-pt orthonormal Hadamard rotation on
  indexer Q and K (``21`` full / ``57`` shared indexers) and 3D axis-exhaustion interleaved MRoPE
  (``mrope_section = [8, 12, 12]``, ``rope_theta = 8_000_000``).
- Both Cycle 0 and Cycle 1 apply learned loop damp gates (``loop_region_gate_1_0``, ``loop_region_gate_1_1``)
  using weightless ``F.rms_norm`` (FP32 machine epsilon ``2^-23 = 1.1920929e-7``, NOT ``rms_norm_eps = 1e-5``)
  and BF16 exit blend ``h = x_in + beta * (h - x_in)``.
- Cycle 1 never runs an indexer: it attends with a single concatenated FP32 softmax over Bank A (paired Cycle-0
  KV masked to Cycle-0 top-k) and Bank B (Cycle-1 own KV masked to causal SWA-128 window ``[pos-127, pos]``),
  with overlapping positions appearing in both banks using their distinct Cycle-0 vs Cycle-1 K/V.

Two-stream 1-layer-at-a-time joint Cycle-0 + Cycle-1 calibration (zero multi-layer Hessian spill):
1. Prelude (``layer-00 .. layer-25``): standard 1-stream calibration and quantization.
2. Cycle-0 lightweight forward-only pre-pass (``cycle0-26 .. cycle0-53``; ``is_forward_only = True``, no Hessians
   or quantization): captures ``loop-c0-entry`` / ``loop-c0-beta`` at ``cycle0-26``, streams Cycle-0 activations
   saving compact per-layer compressed latent KV ``[kv_lora + qk_rope = 576]`` BF16 per token (~1.125 GiB/layer at
   1M tokens, 31.5 GiB across 28 layers) and anchor ``topk`` ONLY for records longer than ``index_topk`` (0 bytes
   at ``seq_len <= 2048``), then applies Cycle-0 exit damp blend at ``cycle0-53`` to emit the two-stream edge
   ``(hidden_c0 = h_26_c0, hidden_c1 = h_26_c1)`` and deletes ``loop-c0-entry`` immediately on seal.
3. Single-pass joint-Hessian quantization (``layer-26 .. layer-53``): loads each physical layer ONCE, runs BOTH
   ``hidden_c0`` (Cycle-0 causal MLA+DSA) and ``hidden_c1`` (Cycle-1 dual-bank causal attention reading saved
   ``loop-kv-{L}`` + SWA-128) through the layer, accumulates ``H_total = H_c0 + H_c1`` directly in the single-layer
   Hessian buffer (and routes ``2 * T`` joint rows through one ``ExpertBank`` with host-backed FP32 ``_Reducer``),
   quantizes the physical layer ONCE, and deletes ``loop-kv-{L}`` immediately on seal. At ``layer-53``, applies
   Cycle-1 exit damp blend ``loop_region_gate_1_1`` to collapse back to single-stream ``h_54``.
4. Coda (``layer-54 .. layer-77``), ``head`` (final norm + ``lm_head``), and optional MTP ``layer-78``.

Storage contract (FITQ 2.0):
- ``self_attn.kv_a_proj_with_mqa.weight`` (``[576, 6144]``, ``576 % 128 == 64 != 0``) stays native BF16 whenever
  its output width is not a multiple of 128 (FITQ 2.0 refuses non-128 shapes and zero-padded dead outputs in
  ``fq6``). ``self_attn.kv_b_proj.weight`` stays native BF16 (absorbed into per-head ``w_uk``/``w_uv`` at load).
- ``loop_region_gate_1_{0,1}.{weight,bias}``, ``model.visual.*``, ``embed_tokens``, norms, routers, indexers, and
  MTP ``eh_proj`` (shared role ``mtp_envelope``) stay native BF16 (``e_score_correction_bias`` stays native F32).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .. import calibrate, journal as journaling, source as sourcing
from . import MTP_ENVELOPE as ENVELOPE_ROLE, Module, stays_native
from ._working_set import bf16_swiglu_bytes

PREFIX = "model.language_model."
VISUAL = "model.visual."
EMBEDDING = PREFIX + "embed_tokens.weight"
NORM = PREFIX + "norm.weight"
HEAD = "lm_head.weight"
PARTS = ("gate_proj", "up_proj", "down_proj")
EXPERT_STAGES = (("gate_proj", "up_proj"), ("down_proj",))
ENVELOPE = "eh_proj"
MTP_ENVELOPE_LEAVES = ("enorm", "hnorm", "eh_proj")
SHARED_ROLES = {ENVELOPE: ENVELOPE_ROLE}

GROUP_SIZE = 8                  # experts per read unit: keeps 2-worker VRAM <= 66 GiB on 96 GiB maxq for Panel v5
CHUNK_ROWS = 2048
OUTPUT_SUM_CAP_BYTES = 24 << 30 # cap host-RAM FP32 output_sum per whole-document replay pass (G=4 for Panel v5 -> ~21.7 GiB)
QUERY_BLOCK = 2048              # bounded query block for whole long documents
ATTENTION_BYTES = 512 << 20     # deterministic FP32 score-buffer cap per attention chunk (never reads free VRAM)
INDEXER_BYTES = 256 << 20       # deterministic FP32 score-buffer cap per indexer chunk
PROBE_TOKENS = 256
PROBES = 6
WITNESS_BUDGETS = 4
REFERENCE_BAR = 1e-4
ASSETS = ("LICENSE", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "generation_config.json", "processor_config.json")
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False,
            reasoning_effort="max")
ORIGINAL_CORE_DTYPE = "BF16"


def damp_gate_names(cycle: int) -> tuple[str, str]:
    """Checkpoint tensor names for loop damp gate ``cycle`` (``0`` or ``1``)."""
    return f"loop_region_gate_1_{cycle}.weight", f"loop_region_gate_1_{cycle}.bias"


# ----------------------------------------------------------------------------
# Exact GlmLoop operators (matching transformers modeling_glm_loop.py 253bd4a79290)
# ----------------------------------------------------------------------------

def compute_mrope_axes(mrope_section) -> torch.Tensor:
    """3D axis-exhaustion MRoPE table (``GlmLoopRotaryEmbedding.compute_mrope_axes``).

    For ``mrope_section = [8, 12, 12]`` this produces ``(0, 1, 2) * 8 + (1, 1, 2, 1, 1, 2, 2, 2)``.
    """
    remaining = list(mrope_section)
    axes = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return torch.tensor(axes, dtype=torch.long)


def rotary_inv_freq(qk_rope_head_dim: int, rope_theta: float) -> torch.Tensor:
    """Default inverse RoPE frequencies ``base^(-2j / dim)`` in FP32."""
    return 1.0 / (float(rope_theta) ** (torch.arange(0, qk_rope_head_dim, 2, dtype=torch.float32) / qk_rope_head_dim))


def rotary_cos_sin(
    inv_freq: torch.Tensor,
    mrope_axes: torch.Tensor,
    position_ids: torch.Tensor,
    dtype: torch.dtype,
    attention_scaling: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute interleaved MRoPE ``(cos, sin)`` matching ``GlmLoopRotaryEmbedding.forward``.

    Accepts 1D text ``position_ids`` of shape ``[B, T]``, 3D ``[3, B, T]`` ``(T, H, W)``, or
    4D multimodal ``[4, B, T]`` ``(text, T, H, W)``. For text-only ``T == H == W``, the result
    is bit-identical to 1D RoPE.
    """
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        position_ids = position_ids[-3:]
    if position_ids.ndim == 2:
        pos3 = position_ids.unsqueeze(0).expand(3, -1, -1)
    elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
        pos3 = position_ids
    else:
        raise ValueError(f"unsupported position_ids shape {tuple(position_ids.shape)}")
    freqs = pos3[..., None].float() * inv_freq.to(device=pos3.device, dtype=torch.float32)
    cos = freqs.cos() * attention_scaling
    sin = freqs.sin() * attention_scaling
    axes = mrope_axes.to(device=pos3.device).view(1, 1, 1, -1).expand(1, *cos.shape[1:])
    cos_thw = cos.gather(0, axes).squeeze(0)
    sin_thw = sin.gather(0, axes).squeeze(0)
    return (
        torch.cat((cos_thw, cos_thw), dim=-1).to(dtype=dtype),
        torch.cat((sin_thw, sin_thw), dim=-1).to(dtype=dtype),
    )


def apply_rotary_pos_emb_interleave(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved rotary position embedding matching ``modeling_glm_loop.apply_rotary_pos_emb_interleave``."""
    cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_embed = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
    k_embed = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
    return q_embed, k_embed


def normalized_hadamard(hidden_states: torch.Tensor) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard transform with FP32 butterflies (``modeling_glm_loop.normalized_hadamard``)."""
    width = hidden_states.shape[-1]
    if width <= 0 or (width & (width - 1)) != 0:
        raise ValueError(f"normalized_hadamard requires a power-of-2 width, got {width}")
    values = hidden_states.float()
    stride = 1
    while stride < width:
        pairs = values.reshape(*hidden_states.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(hidden_states)
        stride *= 2
    return (values * (width ** -0.5)).to(hidden_states.dtype)


def rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``GlmLoopRMSNorm``: FP32 variance and ``rsqrt``, cast to input dtype before multiplying by ``weight``."""
    input_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return weight * x.to(input_dtype)


def damp_beta(cycle_input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Loop damp gate coefficient ``beta = sigmoid(W_c @ F.rms_norm(x_in, (H,)) + b_c)``.

    ``F.rms_norm`` without ``eps`` uses FP32 machine epsilon (``2^-23 = 1.1920929e-7``), NOT ``rms_norm_eps``.
    """
    gate_input = F.rms_norm(cycle_input, (cycle_input.shape[-1],))
    return torch.sigmoid(F.linear(gate_input, weight, bias))


def blend_cycle_output(cycle_input: torch.Tensor, hidden_states: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Exact BF16 loop-exit blend: ``x_in + beta * (h - x_in)``."""
    return cycle_input + beta * (hidden_states - cycle_input)


def indexer_topk(
    hidden_states: torch.Tensor,
    q_resid: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    wq_b: torch.Tensor,
    wk: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    weights_proj: torch.Tensor,
    *,
    index_n_heads: int,
    index_head_dim: int,
    qk_rope_head_dim: int,
    index_topk: int,
    query_block: int = QUERY_BLOCK,
    indexer_bytes: int = INDEXER_BYTES,
) -> torch.Tensor:
    """Exact DSA Hadamard indexer returning ``int32 [B, T, min(index_topk, T)]``.

    Computes projections, LayerNorm, RoPE, and Hadamard once over the whole record, then evaluates
    causal ``[q_len, k_prefix]`` scores in deterministic memory-bounded query chunks whose selected
    causal key set is bit-identical to the full ``[B, T, T]`` matrix.
    """
    batch_size, seq_len, _ = hidden_states.shape
    cos, sin = position_embeddings
    q = F.linear(q_resid, wq_b).view(batch_size, seq_len, index_n_heads, index_head_dim)
    q_rot, q_pass = torch.split(q, [qk_rope_head_dim, index_head_dim - qk_rope_head_dim], dim=-1)
    k = F.layer_norm(
        F.linear(hidden_states, wk).float(),
        (index_head_dim,),
        k_norm_w.float(),
        k_norm_b.float(),
        1e-6,
    ).to(hidden_states.dtype).unsqueeze(2)
    k_rot, k_pass = torch.split(k, [qk_rope_head_dim, index_head_dim - qk_rope_head_dim], dim=-1)
    q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
    q = normalized_hadamard(torch.cat((q_rot, q_pass), dim=-1))
    k = normalized_hadamard(torch.cat((k_rot, k_pass), dim=-1).squeeze(2))
    weights = F.linear(hidden_states.float(), weights_proj.float()) * (index_n_heads ** -0.5)

    k_eff = min(index_topk, seq_len)
    scale = index_head_dim ** -0.5
    min_value = torch.finfo(hidden_states.dtype).min
    device = hidden_states.device

    # Deterministic query chunk size from geometry alone (never inspects free VRAM).
    q_step = min(seq_len, query_block, max(1, indexer_bytes // max(1, batch_size * index_n_heads * seq_len * 4)))
    if q_step >= seq_len:
        scores = F.relu(torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * scale)
        index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
        index_scores = index_scores + torch.zeros(
            (1, seq_len, seq_len), dtype=hidden_states.dtype, device=device
        ).masked_fill(causal, min_value)
        return index_scores.topk(k_eff, dim=-1).indices.to(torch.int32)

    out = torch.empty((batch_size, seq_len, k_eff), dtype=torch.int32, device=device)
    k_t_all = k.transpose(-1, -2).float().unsqueeze(1)  # [B, 1, D_idx, T]
    for start in range(0, seq_len, q_step):
        stop = min(seq_len, start + q_step)
        q_len = stop - start
        if stop < k_eff:
            # Every causal position 0..q_pos lies strictly inside 0..stop-1; pad unused slots with 0.
            prefix = torch.cat((
                torch.arange(stop, dtype=torch.int32, device=device),
                torch.zeros(k_eff - stop, dtype=torch.int32, device=device),
            ))
            out[:, start:stop] = prefix.view(1, 1, k_eff).expand(batch_size, q_len, k_eff)
            continue
        scores = F.relu(torch.matmul(q[:, start:stop].float(), k_t_all[..., :stop]) * scale)
        idx_scores = torch.matmul(weights[:, start:stop].unsqueeze(-2), scores).squeeze(-2)
        q_pos = torch.arange(start, stop, device=device)[:, None]
        k_pos = torch.arange(stop, device=device)[None, :]
        mask = torch.zeros((1, q_len, stop), dtype=hidden_states.dtype, device=device).masked_fill(
            k_pos > q_pos, min_value
        )
        idx_scores = idx_scores + mask
        out[:, start:stop] = idx_scores.topk(k_eff, dim=-1).indices.to(torch.int32)
    return out


def _expand_kv_heads(
    kv_norm: torch.Tensor,
    k_rot: torch.Tensor,
    kv_b_weight: torch.Tensor,
    h0: int,
    h1: int,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand compressed latent KV ``(kv_norm [B, 1, S, r], k_rot [B, 1, S, d_r])`` for heads ``[h0, h1)``."""
    batch_size, _, seq_len, _ = kv_norm.shape
    head_stride = qk_nope_head_dim + v_head_dim
    w_slice = kv_b_weight[h0 * head_stride : h1 * head_stride]
    kv_nope = F.linear(kv_norm, w_slice).view(batch_size, seq_len, h1 - h0, head_stride).transpose(1, 2)
    k_nope, v_states = torch.split(kv_nope, [qk_nope_head_dim, v_head_dim], dim=-1)
    k_rot_exp = k_rot.expand(-1, h1 - h0, -1, -1)
    k_states = kv_nope.new_empty(*kv_nope.shape[:-1], qk_nope_head_dim + qk_rope_head_dim)
    k_states[..., :qk_nope_head_dim].copy_(k_nope)
    k_states[..., qk_nope_head_dim:].copy_(k_rot_exp)
    return k_states, v_states


def mla_o_input(
    q_states: torch.Tensor,
    k_pass: torch.Tensor,
    k_rot: torch.Tensor,
    kv_b_weight: torch.Tensor,
    *,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    scaling: float,
    topk: torch.Tensor | None = None,
    cycle0_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    loop_swa_window: int | None = None,
    query_block: int = QUERY_BLOCK,
    attention_bytes: int = ATTENTION_BYTES,
) -> torch.Tensor:
    """Exact MLA attention output before ``o_proj`` (``[B, T, num_heads * v_head_dim]``).

    - When ``cycle0_kv is None`` (prelude, Cycle 0, coda, MTP): single-bank causal DSA masked to ``topk``
      (when ``topk is not None``; when ``topk is None``, all causal tokens are selected).
    - When ``cycle0_kv is not None`` (Cycle 1): single concatenated FP32 softmax over Bank A (Cycle-0 KV
      masked to ``topk``) and Bank B (Cycle-1 own KV masked to causal SWA ``[max(0, q - W + 1), q]``),
      with overlapping tokens present in both banks.
    """
    batch_size, _, seq_len, _ = q_states.shape
    device, dtype = q_states.device, q_states.dtype
    min_value = torch.finfo(dtype).min
    dual = cycle0_kv is not None
    if dual and (loop_swa_window is None or loop_swa_window <= 0):
        raise ValueError("Cycle-1 dual-bank attention requires a positive loop_swa_window")

    # Deterministic query and head chunking from geometry alone (never reads free VRAM).
    q_step = min(seq_len, query_block)
    max_kv_width = seq_len + (min(seq_len, q_step + loop_swa_window) if dual else 0)
    per_head_bytes = max(1, batch_size * q_step * max_kv_width * 4)
    if per_head_bytes > attention_bytes:
        q_step = max(1, attention_bytes // max(1, batch_size * max_kv_width * 4))
        h_step = 1
    else:
        h_step = min(num_heads, max(1, attention_bytes // per_head_bytes))

    out = q_states.new_empty((batch_size, seq_len, num_heads, v_head_dim))
    for h0 in range(0, num_heads, h_step):
        h1 = min(num_heads, h0 + h_step)
        k_own, v_own = _expand_kv_heads(
            k_pass, k_rot, kv_b_weight, h0, h1,
            qk_nope_head_dim=qk_nope_head_dim, qk_rope_head_dim=qk_rope_head_dim, v_head_dim=v_head_dim,
        )
        if dual:
            c0_k_pass, c0_k_rot = cycle0_kv
            k_bank_a, v_bank_a = _expand_kv_heads(
                c0_k_pass, c0_k_rot, kv_b_weight, h0, h1,
                qk_nope_head_dim=qk_nope_head_dim, qk_rope_head_dim=qk_rope_head_dim, v_head_dim=v_head_dim,
            )
        else:
            k_bank_a, v_bank_a = k_own, v_own

        for q0 in range(0, seq_len, q_step):
            q1 = min(seq_len, q0 + q_step)
            q_len = q1 - q0
            q_chunk = q_states[:, h0:h1, q0:q1]
            q_pos = torch.arange(q0, q1, device=device)[:, None]
            k_pos_a = torch.arange(q1, device=device)[None, :]
            mask_a = torch.zeros((batch_size, 1, q_len, q1), dtype=dtype, device=device).masked_fill(
                k_pos_a > q_pos, min_value
            )
            if topk is not None:
                # Out-of-range (>= q1) non-causal indices scatter into discarded dummy slot q1.
                idx = topk[:, q0:q1].long()
                safe_idx = torch.where(idx < q1, idx, q1)
                index_mask = torch.ones((batch_size, 1, q_len, q1 + 1), dtype=torch.bool, device=device)
                index_mask.scatter_(-1, safe_idx.unsqueeze(1), False)
                mask_a = mask_a.masked_fill(index_mask[..., :q1], min_value)

            if dual:
                k_start = max(0, q0 - loop_swa_window + 1)
                k_pos_b = torch.arange(k_start, q1, device=device)[None, :]
                valid_b = (k_pos_b <= q_pos) & (k_pos_b > q_pos - loop_swa_window)
                mask_b = torch.zeros((batch_size, 1, q_len, q1 - k_start), dtype=dtype, device=device).masked_fill(
                    ~valid_b, min_value
                )
                k_cat = torch.cat((k_bank_a[:, :, :q1], k_own[:, :, k_start:q1]), dim=-2)
                v_cat = torch.cat((v_bank_a[:, :, :q1], v_own[:, :, k_start:q1]), dim=-2)
                mask_cat = torch.cat((mask_a, mask_b), dim=-1)
                scores = torch.matmul(q_chunk, k_cat.transpose(-1, -2)) * scaling + mask_cat
                probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
                attn_h = torch.matmul(probs, v_cat)
            else:
                scores = torch.matmul(q_chunk, k_bank_a[:, :, :q1].transpose(-1, -2)) * scaling + mask_a
                probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
                attn_h = torch.matmul(probs, v_bank_a[:, :, :q1])
            out[:, q0:q1, h0:h1] = attn_h.transpose(1, 2)
        del k_own, v_own
        if dual:
            del k_bank_a, v_bank_a
    return out.reshape(batch_size, seq_len, num_heads * v_head_dim).contiguous()


def topk_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
    router_dtype: str = "float32",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``GlmLoopTopkRouter.forward``: sigmoid ``noaux_tc`` router with FP32 normalized weights."""
    x = hidden_states.reshape(-1, weight.shape[1])
    logits = F.linear(x.float(), weight.float()) if router_dtype == "float32" else F.linear(x, weight)
    scores = logits.float().sigmoid()
    topk_indices = (scores + e_score_correction_bias).topk(top_k, dim=-1, sorted=False).indices
    topk_weights = scores.gather(1, topk_indices)
    topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, (topk_weights * routed_scaling_factor).float(), topk_indices


def dense_mlp_down_input(x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor) -> torch.Tensor:
    """Plain SwiGLU ``silu(gate(x)) * up(x)`` (no ``swiglu_limit`` clamp on GLM-5.4 text MLPs)."""
    return F.silu(F.linear(x, gate_w)) * F.linear(x, up_w)


def dense_mlp_forward(x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> torch.Tensor:
    return F.linear(dense_mlp_down_input(x, gate_w, up_w), down_w)


def _reference_experts_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
) -> torch.Tensor:
    """Exact ``GlmLoopExperts.forward`` (used only by ``Adapter.reference`` in the layer probe)."""
    num_experts = gate_up_proj.shape[0]
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    final = torch.zeros_like(flat)
    expert_mask = F.one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        idx = int(expert_idx[0].item())
        if idx == num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[idx])
        current = flat[token_idx]
        gate, up = F.linear(current, gate_up_proj[idx]).chunk(2, dim=-1)
        current = F.linear(F.silu(gate) * up, down_proj[idx])
        current = current * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, current.to(final.dtype))
    return final.view_as(hidden_states)


# ----------------------------------------------------------------------------
# Exact checkpoint tensor contract (verified against zai-org/GLM-5.4-BF16)
# ----------------------------------------------------------------------------

def outer_tensor_contract(text_cfg: dict) -> dict[str, tuple[tuple[int, ...], str]]:
    h, vocab = int(text_cfg["hidden_size"]), int(text_cfg["vocab_size"])
    items = {
        EMBEDDING: ((vocab, h), "BF16"),
        NORM: ((h,), "BF16"),
        HEAD: ((vocab, h), "BF16"),
    }
    for cycle in range(int(text_cfg["loop_cycles"])):
        w_name, b_name = damp_gate_names(cycle)
        items[w_name] = ((1, h), "BF16")
        items[b_name] = ((1,), "BF16")
    return items


def layer_tensor_contract(text_cfg: dict, index: int, *, is_mtp: bool = False) -> dict[str, tuple[tuple[int, ...], str]]:
    h = int(text_cfg["hidden_size"])
    heads = int(text_cfg["num_attention_heads"])
    q_lora = int(text_cfg["q_lora_rank"])
    kv_lora = int(text_cfg["kv_lora_rank"])
    qk_nope = int(text_cfg["qk_nope_head_dim"])
    qk_rope = int(text_cfg["qk_rope_head_dim"])
    v_dim = int(text_cfg["v_head_dim"])
    qk_dim = qk_nope + qk_rope
    idx_heads = int(text_cfg["index_n_heads"])
    idx_dim = int(text_cfg["index_head_dim"])
    p = f"{PREFIX}layers.{index}."

    items: dict[str, tuple[tuple[int, ...], str]] = {
        p + "input_layernorm.weight": ((h,), "BF16"),
        p + "post_attention_layernorm.weight": ((h,), "BF16"),
        p + "self_attn.q_a_proj.weight": ((q_lora, h), "BF16"),
        p + "self_attn.q_a_layernorm.weight": ((q_lora,), "BF16"),
        p + "self_attn.q_b_proj.weight": ((heads * qk_dim, q_lora), "BF16"),
        p + "self_attn.kv_a_proj_with_mqa.weight": ((kv_lora + qk_rope, h), "BF16"),
        p + "self_attn.kv_a_layernorm.weight": ((kv_lora,), "BF16"),
        p + "self_attn.kv_b_proj.weight": ((heads * (qk_nope + v_dim), kv_lora), "BF16"),
        p + "self_attn.o_proj.weight": ((h, heads * v_dim), "BF16"),
    }
    if is_mtp:
        items[p + "enorm.weight"] = ((h,), "BF16")
        items[p + "hnorm.weight"] = ((h,), "BF16")
        items[p + "eh_proj.weight"] = ((h, 2 * h), "BF16")
        items[p + "shared_head.norm.weight"] = ((h,), "BF16")
    has_indexer = is_mtp or text_cfg["indexer_types"][index] == "full"
    if has_indexer:
        items[p + "self_attn.indexer.wq_b.weight"] = ((idx_heads * idx_dim, q_lora), "BF16")
        items[p + "self_attn.indexer.wk.weight"] = ((idx_dim, h), "BF16")
        items[p + "self_attn.indexer.weights_proj.weight"] = ((idx_heads, h), "BF16")
        items[p + "self_attn.indexer.k_norm.weight"] = ((idx_dim,), "BF16")
        items[p + "self_attn.indexer.k_norm.bias"] = ((idx_dim,), "BF16")

    sparse = is_mtp or text_cfg["mlp_layer_types"][index] == "sparse"
    if not sparse:
        inter = int(text_cfg["intermediate_size"])
        items[p + "mlp.gate_proj.weight"] = ((inter, h), "BF16")
        items[p + "mlp.up_proj.weight"] = ((inter, h), "BF16")
        items[p + "mlp.down_proj.weight"] = ((h, inter), "BF16")
    else:
        n_exp = int(text_cfg["n_routed_experts"])
        moe_inter = int(text_cfg["moe_intermediate_size"])
        shared_inter = moe_inter * int(text_cfg["n_shared_experts"])
        items[p + "mlp.gate.weight"] = ((n_exp, h), "BF16")
        items[p + "mlp.gate.e_score_correction_bias"] = ((n_exp,), "F32")
        items[p + "mlp.shared_experts.gate_proj.weight"] = ((shared_inter, h), "BF16")
        items[p + "mlp.shared_experts.up_proj.weight"] = ((shared_inter, h), "BF16")
        items[p + "mlp.shared_experts.down_proj.weight"] = ((h, shared_inter), "BF16")
        for expert in range(n_exp):
            ep = f"{p}mlp.experts.{expert}."
            items[ep + "gate_proj.weight"] = ((moe_inter, h), "BF16")
            items[ep + "up_proj.weight"] = ((moe_inter, h), "BF16")
            items[ep + "down_proj.weight"] = ((h, moe_inter), "BF16")
    return items


def vision_tensor_contract(vision_cfg: dict) -> dict[str, tuple[tuple[int, ...], str]]:
    """Exact tensor contract for ``GlmLoopVisionModel`` (347 BF16 tensors on GLM-5.4)."""
    h = int(vision_cfg["hidden_size"])
    out_h = int(vision_cfg["out_hidden_size"])
    inter = int(vision_cfg["intermediate_size"])
    proj_inter = int(vision_cfg["projection_intermediate_size"])
    heads = int(vision_cfg["num_heads"])
    head_dim = h // heads
    merge = int(vision_cfg["spatial_merge_size"])
    patch = int(vision_cfg["patch_size"])
    temp_patch = int(vision_cfg["temporal_patch_size"])
    in_ch = int(vision_cfg["in_channels"])
    bias = bool(vision_cfg.get("attention_bias", True))

    items: dict[str, tuple[int, ...]] = {
        VISUAL + "patch_embed.proj.weight": (h, in_ch, temp_patch, patch, patch),
        VISUAL + "patch_embed.proj.bias": (h,),
        VISUAL + "post_layernorm.weight": (h,),
        VISUAL + "downsample.weight": (out_h, h, merge, merge),
        VISUAL + "downsample.bias": (out_h,),
        VISUAL + "merger.proj.weight": (out_h, out_h),
        VISUAL + "merger.post_projection_norm.weight": (out_h,),
        VISUAL + "merger.post_projection_norm.bias": (out_h,),
        VISUAL + "merger.gate_proj.weight": (proj_inter, out_h),
        VISUAL + "merger.up_proj.weight": (proj_inter, out_h),
        VISUAL + "merger.down_proj.weight": (out_h, proj_inter),
    }
    for block in range(int(vision_cfg["depth"])):
        b = f"{VISUAL}blocks.{block}."
        items[b + "norm1.weight"] = (h,)
        items[b + "norm2.weight"] = (h,)
        items[b + "attn.qkv.weight"] = (3 * h, h)
        items[b + "attn.proj.weight"] = (h, h)
        items[b + "attn.q_norm.weight"] = (head_dim,)
        items[b + "attn.k_norm.weight"] = (head_dim,)
        items[b + "mlp.gate_proj.weight"] = (inter, h)
        items[b + "mlp.up_proj.weight"] = (inter, h)
        items[b + "mlp.down_proj.weight"] = (h, inter)
        if bias:
            items[b + "attn.qkv.bias"] = (3 * h,)
            items[b + "attn.proj.bias"] = (h,)
            items[b + "mlp.gate_proj.bias"] = (inter,)
            items[b + "mlp.up_proj.bias"] = (inter,)
            items[b + "mlp.down_proj.bias"] = (h,)
    return {name: (shape, "BF16") for name, shape in items.items()}


# ----------------------------------------------------------------------------
# Helpers: alignment, expert workspace, probe helpers, durable stores
# ----------------------------------------------------------------------------

def _fresh(value: torch.Tensor) -> torch.Tensor:
    if value.is_contiguous() and value.data_ptr() % 256 == 0:
        return value
    return value.clone(memory_format=torch.contiguous_format)


def _joined_windows(records, cutoff: int):
    run, previous = [], None
    for record in records:
        source, marker, window = record["id"].rpartition("/w")
        key = (source, int(window)) if marker and source and window.isdigit() else None
        if key is None:
            run, previous = [], None
            continue
        if previous is None or key != (previous[0], previous[1] + 1):
            run = []
        run, previous = run + list(record["input_ids"]), key
        if len(run) >= cutoff:
            return run
    return None


def _probe_topk(layer_idx: int, seq_len: int, index_topk: int, device: torch.device) -> torch.Tensor | None:
    """Deterministic causal top-k indices for standalone probe of a shared-indexer layer."""
    if seq_len <= index_topk:
        return None
    k_eff = min(index_topk, seq_len)
    gen = torch.Generator(device="cpu").manual_seed(17_003 + 97 * layer_idx + seq_len)
    out = torch.zeros((1, seq_len, k_eff), dtype=torch.int32)
    for q in range(seq_len):
        if q + 1 <= k_eff:
            out[0, q, : q + 1] = torch.arange(q + 1, dtype=torch.int32)
        else:
            perm = torch.randperm(q, generator=gen)[: k_eff - 1]
            chosen = torch.cat((perm, torch.tensor([q], dtype=torch.long))).to(torch.int32)
            out[0, q] = chosen
    return out.to(device)


def _open_persistent_store(path: Path) -> journaling.RecordStore:
    shutil.rmtree(path, ignore_errors=True)
    return journaling.RecordStore(path, durable=True)


def _remove_persistent_store(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def document_partitions(
    lengths: list[int], max_rows: int, *, multiplier: int = 1
) -> tuple[tuple[int, int, int, int], ...]:
    """Partition whole documents into balanced contiguous ``(rec_start, rec_stop, row_start, row_stop)`` slices
    each holding at most ``max_rows`` rows (except when a single document exceeds ``max_rows``)."""
    if not lengths or max_rows <= 0:
        return ()
    doc_rows = [int(n) * multiplier for n in lengths]
    total = sum(doc_rows)
    if total <= max_rows or len(doc_rows) == 1:
        return ((0, len(doc_rows), 0, total),)

    def pack(limit: int) -> list[tuple[int, int, int, int]]:
        parts, rec_start, row_start, cur = [], 0, 0, 0
        for idx, rows in enumerate(doc_rows):
            if cur > 0 and cur + rows > limit:
                parts.append((rec_start, idx, row_start, row_start + cur))
                rec_start, row_start, cur = idx, row_start + cur, rows
            else:
                cur += rows
        parts.append((rec_start, len(doc_rows), row_start, row_start + cur))
        return parts

    target_groups = len(pack(max_rows))
    lo = max(max(doc_rows), (total + target_groups - 1) // target_groups)
    hi = max(max_rows, lo)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(pack(mid)) <= target_groups:
            hi = mid
        else:
            lo = mid + 1
    return tuple(pack(lo))


class _Workspace:
    """One worker's native BF16 SwiGLU buffers (plain SiLU * up, no clamp)."""

    def __init__(self, width: int, intermediate: int, device, rows: int = CHUNK_ROWS):
        def bank(features, dtype):
            return torch.empty((rows, features), dtype=dtype, device=device)

        self.scaled_in = bank(width, torch.float32)
        io = self.scaled_in.view(torch.bfloat16).view(2, rows, width)
        self.inputs, self.outputs = io[0], io[1]
        self.fused = bank(intermediate * 2, torch.bfloat16)
        self.gamma_sqrt = self.fused.view(torch.float32).reshape(-1)[:rows]
        self.activated = bank(intermediate, torch.bfloat16)
        self.scaled = bank(intermediate, torch.float32)
        self._owner = self._gate_up = None

    def scale(self, gamma: torch.Tensor) -> torch.Tensor:
        weights = self.gamma_sqrt[: len(gamma)]
        torch.clamp_min(gamma, 0.0, out=weights)
        return weights.sqrt_()

    def activate(self, chunk: torch.Tensor, weights: dict[str, torch.Tensor]) -> torch.Tensor:
        if self._owner is not weights["gate_proj"]:
            self._gate_up = torch.cat((weights["gate_proj"], weights["up_proj"]), dim=0)
            self._owner = weights["gate_proj"]
        count = len(chunk)
        inputs, fused = self.inputs[:count], self.fused[:count]
        inputs.copy_(chunk)
        torch.mm(inputs, self._gate_up.T, out=fused)
        gate, up = fused.chunk(2, dim=-1)
        F.silu(gate, inplace=True)
        torch.mul(gate, up, out=self.activated[:count])
        return self.activated[:count]


class _Experts:
    """GLM-5.4 routed expert arithmetic (plain SwiGLU, no clamp)."""

    def __init__(self, prefix: str, width: int, intermediate: int):
        self.prefix, self.width, self.intermediate = prefix, width, intermediate

    def workspace(self, device):
        return _Workspace(self.width, self.intermediate, device)

    def name(self, expert: int, part: str) -> str:
        return f"{self.prefix}mlp.experts.{expert}.{part}"

    def weights(self, tensors: dict[str, torch.Tensor], expert: int) -> dict[str, torch.Tensor]:
        return {part: tensors[self.name(expert, part) + ".weight"] for part in PARTS}

    def capture(self, stage: int, chunk, weights, gamma, workspace) -> torch.Tensor:
        if stage == 0:
            scale = workspace.scale(gamma)
            scaled = workspace.scaled_in[: len(chunk)]
            torch.mul(chunk, scale[:, None], out=scaled)
            return scaled
        activation = workspace.activate(chunk, weights)
        scale = workspace.scale(gamma)
        scaled = workspace.scaled[: len(chunk)]
        torch.mul(activation, scale[:, None], out=scaled)
        return scaled

    def down_input(self, chunk, weights, workspace) -> torch.Tensor:
        return workspace.activate(chunk, weights)

    def down(self, activation, weights, workspace) -> torch.Tensor:
        out = workspace.outputs[: len(activation)]
        torch.mm(activation, weights["down_proj"].T, out=out)
        return out

    def forward(self, chunk, weights, workspace) -> torch.Tensor:
        return self.down(self.down_input(chunk, weights, workspace), weights, workspace)


# ----------------------------------------------------------------------------
# Adapter
# ----------------------------------------------------------------------------

class Adapter:
    name = "glm54"
    assets = ASSETS
    chat = CHAT
    original_core_dtype = ORIGINAL_CORE_DTYPE
    reference_bar = REFERENCE_BAR
    whole_documents = True
    fitq_names = dict(embedding=EMBEDDING, head=HEAD, layers=f"{PREFIX}layers.", experts="mlp.experts")

    @property
    def numeric_files(self):
        return (__file__,)

    def pins(self):
        return dict(glm_loop_reference="transformers#52355@253bd4a79290")

    def __init__(self, source, prompts, *, core_widths=(8, 6), expert_bits=4, units=None):
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())
        text = self.config = self.document.get("text_config")
        if (
            self.document.get("model_type") != "glm_loop"
            or self.document.get("architectures") != ["GlmLoopForConditionalGeneration"]
            or not isinstance(text, dict)
            or text.get("model_type") != "glm_loop_text"
            or self.document.get("quantization_config")
            or text.get("quantization_config")
        ):
            raise ValueError("expected a native BF16 GLM-5.4 (glm_loop) checkpoint")
        if (
            text.get("loop_cycles") != 2
            or text.get("scoring_func") != "sigmoid"
            or text.get("topk_method") != "noaux_tc"
            or text.get("n_group") != 1
            or text.get("topk_group") != 1
            or text.get("norm_topk_prob") is not True
            or not text.get("rope_interleave", True)
            or not text.get("indexer_rope_interleave", True)
            or text.get("hidden_act") != "silu"
            or text.get("attention_bias", False)
            or text.get("tie_word_embeddings", False)
        ):
            raise ValueError("unreviewed GLM-5.4 loop, router, or attention contract")

        self.layers = int(text["num_hidden_layers"])
        self.width = int(text["hidden_size"])
        self.prelude = int(text["loop_prelude_layers"])
        self.loop_layers = int(text["loop_layers"])
        self.coda = int(text["loop_coda_layers"])
        self.loop_end = self.prelude + self.loop_layers
        if self.prelude < 0 or self.loop_layers <= 0 or self.coda < 0 or self.loop_end + self.coda != self.layers:
            raise ValueError("unreviewed GLM-5.4 loop layer partition")
        if int(text.get("loop_swa_window", 0)) <= 0:
            raise ValueError("GLM-5.4 requires a positive loop_swa_window")

        self.indexer_types = list(text["indexer_types"])
        self.mlps = list(text["mlp_layer_types"])
        self.layer_types = list(text["layer_types"])
        if (
            len(self.indexer_types) != self.layers
            or len(self.mlps) != self.layers
            or len(self.layer_types) != self.layers
            or set(self.indexer_types) - {"full", "shared"}
            or set(self.mlps) - {"dense", "sparse"}
            or set(self.layer_types) - {"indexed_attention"}
            or self.indexer_types[0] != "full"
            or self.indexer_types[self.prelude] != "full"
        ):
            raise ValueError("unreviewed GLM-5.4 layer or indexer schedule")

        rope_params = text["rope_parameters"]
        if rope_params.get("rope_type", "default") != "default":
            raise ValueError(f"unreviewed GLM-5.4 rope_type {rope_params.get('rope_type')!r}")
        qk_rope = int(text["qk_rope_head_dim"])
        mrope_section = list(rope_params["mrope_section"])
        if len(mrope_section) != 3 or any(x < 0 for x in mrope_section) or sum(mrope_section) != qk_rope // 2:
            raise ValueError(f"invalid GLM-5.4 mrope_section {mrope_section!r} for qk_rope_head_dim={qk_rope}")
        idx_dim = int(text["index_head_dim"])
        if idx_dim < qk_rope or (idx_dim & (idx_dim - 1)) != 0:
            raise ValueError(f"index_head_dim must be a power of 2 >= qk_rope_head_dim, got {idx_dim}")

        mtp_count = int(text.get("num_nextn_predict_layers", 0))
        if mtp_count not in (0, 1):
            raise ValueError(f"unreviewed num_nextn_predict_layers={mtp_count}")
        self.has_mtp = mtp_count == 1
        if self.has_mtp and not any(n.startswith(f"{PREFIX}layers.{self.layers}.") for n in self.inventory):
            raise ValueError(f"config declares num_nextn_predict_layers=1 but layer {self.layers} is absent")

        self.inv_freq = rotary_inv_freq(qk_rope, float(rope_params["rope_theta"]))
        self.mrope_axes = compute_mrope_axes(mrope_section)
        self.kv_a_quantizable = ((int(text["kv_lora_rank"]) + qk_rope) % 128) == 0

        # Precompute indexer anchor and last consumer for every physical layer 0..layers-1.
        self._anchor: dict[int, int] = {}
        current_anchor = None
        for i in range(self.layers):
            if self.indexer_types[i] == "full":
                current_anchor = i
            assert current_anchor is not None
            self._anchor[i] = current_anchor

        # Track which unit is the final consumer of each persistent topk store.
        self._topk_consumers: dict[int, list[str]] = {}
        for i in range(self.layers):
            anchor = self._anchor[i]
            if i == anchor:
                # Loop anchors are consumed in Phase B too (by layer-anchor itself in Cycle 1).
                if self.prelude <= i < self.loop_end:
                    self._topk_consumers.setdefault(anchor, []).append(self._unit(i))
            else:
                if self.prelude <= i < self.loop_end:
                    self._topk_consumers.setdefault(anchor, []).append(self._cycle0_unit(i))
                    self._topk_consumers.setdefault(anchor, []).append(self._unit(i))
                else:
                    self._topk_consumers.setdefault(anchor, []).append(self._unit(i))

        self.core_widths, self.expert_bits = tuple(core_widths), expert_bits
        self.prompts = [ids.reshape(1, -1).to(torch.int64) for ids in prompts]

        # Full causal unit schedule: prelude -> cycle0 pre-pass -> looped joint pass -> coda -> head -> optional MTP.
        self._all = [
            "embed",
            *[self._unit(i) for i in range(self.prelude)],
            *[self._cycle0_unit(i) for i in range(self.prelude, self.loop_end)],
            *[self._unit(i) for i in range(self.prelude, self.loop_end)],
            *[self._unit(i) for i in range(self.loop_end, self.layers)],
            "head",
            *([self._unit(self.layers)] if self.has_mtp else []),
        ]
        self._units = list(self._all if units is None else units)
        if [u for u in self._all if u in self._units] != self._units or self._units[:1] != ["embed"]:
            raise ValueError("units must start at the embedding and keep the causal order")
        if self.has_mtp and self._unit(self.layers) in self._units and any(ids.numel() < 2 for ids in self.prompts):
            raise ValueError("MTP drafter pairs each position with the next token: every prompt needs two or more")

        # Determine final sealing unit for each topk anchor within self._all.
        order = {u: pos for pos, u in enumerate(self._all)}
        self._topk_last_unit: dict[int, str] = {}
        for anchor, consumers in self._topk_consumers.items():
            if consumers:
                self._topk_last_unit[anchor] = max(consumers, key=order.__getitem__)

        self._modules_cache: dict[str, tuple[Module, ...]] = {}
        self._replay_slices_cache: dict[tuple[bool, bool, int], tuple[tuple[int, int, int, int], ...]] = {}
        self._roles = self._assign_roles()

    # ------------------------------------------------------------------------
    # Unit schedule & helpers
    # ------------------------------------------------------------------------

    @staticmethod
    def _unit(index: int) -> str:
        return f"layer-{index:02d}"

    @staticmethod
    def _cycle0_unit(index: int) -> str:
        return f"cycle0-{index:02d}"

    def is_forward_only(self, unit: str) -> bool:
        return unit.startswith("cycle0-")

    def _index(self, unit: str) -> int:
        if unit.startswith("cycle0-"):
            return int(unit.removeprefix("cycle0-"))
        return int(unit.removeprefix("layer-"))

    def _is_loop_layer(self, index: int) -> bool:
        return self.prelude <= index < self.loop_end

    def _is_loop_joint(self, unit: str) -> bool:
        return unit.startswith("layer-") and self._is_loop_layer(self._index(unit))

    def _is_mtp(self, unit: str) -> bool:
        return self.has_mtp and unit == self._unit(self.layers)

    def _sparse(self, index: int) -> bool:
        return index == self.layers or self.mlps[index] == "sparse"

    def _layer_prefix(self, index: int) -> str:
        return f"{PREFIX}layers.{index}."

    def units(self) -> list[str]:
        return list(self._units)

    def pilot_units(self, layers: int) -> list[str]:
        """Causal unit prefix reaching physical layer ``layers - 1`` (includes ``cycle0-*`` when crossing loop entry)."""
        if type(layers) is not int or not 0 < layers <= self.layers:
            raise ValueError(f"layers must be between 1 and {self.layers}, got {layers!r}")
        if layers <= self.prelude:
            return ["embed", *[self._unit(i) for i in range(layers)]]
        if layers <= self.loop_end:
            return [
                "embed",
                *[self._unit(i) for i in range(self.prelude)],
                *[self._cycle0_unit(i) for i in range(self.prelude, self.loop_end)],
                *[self._unit(i) for i in range(self.prelude, layers)],
            ]
        return [
            "embed",
            *[self._unit(i) for i in range(self.prelude)],
            *[self._cycle0_unit(i) for i in range(self.prelude, self.loop_end)],
            *[self._unit(i) for i in range(self.prelude, self.loop_end)],
            *[self._unit(i) for i in range(self.loop_end, layers)],
        ]

    @property
    def complete(self) -> bool:
        return self._units == self._all

    def tokens(self, unit: str) -> int:
        if self._is_mtp(unit):
            return sum(ids.numel() - 1 for ids in self.prompts)
        total = sum(ids.numel() for ids in self.prompts)
        if self._is_loop_joint(unit):
            return 2 * total
        return total

    def _taps(self, index: int) -> dict[str, tuple[str, ...]]:
        """Core projections of physical layer ``index`` grouped by shared input, in capture/sealing order."""
        mlp = "mlp.shared_experts." if self._sparse(index) else "mlp."
        x_leaves = ("q_a_proj", "kv_a_proj_with_mqa") if self.kv_a_quantizable else ("q_a_proj",)
        attention = dict(x=x_leaves, q_b=("q_b_proj",), o=("o_proj",))
        tapped_eh = index == self.layers and not stays_native(SHARED_ROLES[ENVELOPE])
        envelope = dict(eh=(ENVELOPE,)) if tapped_eh else {}
        return {
            **envelope,
            **{tap: tuple("self_attn." + leaf for leaf in leaves) for tap, leaves in attention.items()},
            "normalized": (mlp + "gate_proj", mlp + "up_proj"),
            "down": (mlp + "down_proj",),
        }

    def _core_leaves(self, index: int) -> list[str]:
        return [leaf for leaves in self._taps(index).values() for leaf in leaves]

    def modules(self, unit: str) -> list[Module]:
        cached = self._modules_cache.get(unit)
        if cached is not None:
            return list(cached)
        if unit == "embed" or self.is_forward_only(unit):
            rows: list[Module] = []
        elif unit == "head":
            rows = [self._module("lm_head", self.core_widths)]
        else:
            index = self._index(unit)
            prefix = self._layer_prefix(index)
            rows = [self._module(prefix + leaf, self.core_widths) for leaf in self._core_leaves(index)]
            if self._sparse(index):
                rows += [
                    self._module(
                        f"{prefix}mlp.experts.{expert}.{part}",
                        (self.expert_bits,),
                        expert=True,
                        drafter=(index == self.layers),
                    )
                    for expert in range(int(self.config["n_routed_experts"]))
                    for part in PARTS
                ]
        self._modules_cache[unit] = tuple(rows)
        return list(rows)

    def _module(self, name: str, bits, expert: bool = False, drafter: bool = False) -> Module:
        extent = self.inventory.get(name + ".weight")
        if extent is None or extent.dtype != "BF16" or len(extent.shape) != 2 or extent.shape[1] % 128:
            raise ValueError(f"missing or unreviewed projection: {name}")
        return Module(name, extent.shape[1], extent.shape[0], tuple(bits), expert, drafter)

    # ------------------------------------------------------------------------
    # Role assignment & fail-closed audit
    # ------------------------------------------------------------------------

    def _assign_roles(self) -> dict[str, str]:
        roles, owners = {}, {}
        selected = {module.source: module for unit in self._all for module in self.modules(unit)}
        damp_names = {n for c in range(2) for n in damp_gate_names(c)}
        max_layer = self.layers if self.has_mtp else self.layers - 1
        for name in self.inventory:
            if name.startswith(VISUAL) or name == EMBEDDING or name in damp_names:
                roles[name], owners[name] = "native", "embed"
            elif name in (NORM, HEAD):
                roles[name], owners[name] = ("core" if name in selected else "native"), "head"
            elif name.startswith(f"{PREFIX}layers."):
                index_str, _ = name.removeprefix(f"{PREFIX}layers.").split(".", 1)
                if not index_str.isdigit() or int(index_str) > max_layer:
                    raise ValueError(f"source tensor outside the layer schedule: {name}")
                owners[name] = self._unit(int(index_str))
                module = selected.get(name)
                roles[name] = (
                    "native" if module is None else
                    "drafter" if module.drafter else
                    "expert" if module.expert else "core"
                )
            else:
                raise ValueError(f"source tensor has no role: {name}")
        missing = selected.keys() - roles.keys()
        if missing:
            raise ValueError(f"quantized projection is absent from the source: {sorted(missing)[:4]}")
        self._owners = owners
        core_by_unit: dict[str, list] = {}
        for name, extent in self.inventory.items():
            if roles[name] not in ("expert", "drafter"):
                core_by_unit.setdefault(owners[name], []).append(extent)
        self._unit_core_extents = {
            unit: tuple(sorted(extents, key=lambda extent: (extent.file, extent.offset)))
            for unit, extents in core_by_unit.items()
        }
        return roles

    def role(self, name: str) -> str:
        return self._roles[name]

    def audit(self) -> dict:
        """Fail-closed inventory: verify every outer, decoder, optional MTP, and vision tensor name, shape, and dtype."""
        expected = dict(outer_tensor_contract(self.config))
        for index in range(self.layers):
            expected.update(layer_tensor_contract(self.config, index, is_mtp=False))
        if self.has_mtp:
            expected.update(layer_tensor_contract(self.config, self.layers, is_mtp=True))
        vision_cfg = self.document.get("vision_config")
        if vision_cfg is not None:
            expected.update(vision_tensor_contract(vision_cfg))

        actual = {name: (tuple(extent.shape), extent.dtype) for name, extent in self.inventory.items()}
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        mismatch = sorted(
            name for name in (expected.keys() & actual.keys())
            if actual[name] != expected[name]
        )
        if missing or extra or mismatch:
            raise ValueError(
                f"GLM-5.4 checkpoint inventory differs from contract: "
                f"missing={missing[:4]} extra={extra[:4]} mismatch={mismatch[:4]}"
            )

        counts, sizes = {}, {}
        for name, role in self._roles.items():
            counts[role] = counts.get(role, 0) + 1
            sizes[role] = sizes.get(role, 0) + self.inventory[name].nbytes
        return dict(
            adapter=self.name,
            layers=self.layers,
            effective_layers=self.prelude + 2 * self.loop_layers + self.coda,
            loop_prelude_layers=self.prelude,
            loop_layers=self.loop_layers,
            loop_coda_layers=self.coda,
            mtp_layer=self.layers if self.has_mtp else None,
            units=len(self._all),
            tensors=counts,
            source_bytes=sizes,
            prompts=len(self.prompts),
            tokens=sum(ids.numel() for ids in self.prompts),
        )

    # ------------------------------------------------------------------------
    # Memory & disk working set
    # ------------------------------------------------------------------------

    def _routed_core_bytes(self) -> int:
        best = 0
        for unit in self._all:
            if self.is_forward_only(unit) or self.expert_groups(unit) is None:
                continue
            total = 0
            for extent in self._unit_core_extents.get(unit, ()):
                name = extent.name
                if name.endswith(".shared_head.norm.weight"):
                    continue
                widen = extent.dtype == "BF16" and (
                    "e_score_correction_bias" in name or "indexer.k_norm" in name
                )
                total += extent.nbytes * (2 if widen else 1)
            if total > best:
                best = total
        return best

    def _replay_slices(self, unit: str) -> tuple[tuple[int, int, int, int], ...]:
        if not self.prompts or unit in ("embed", "head"):
            return ()
        index = self._index(unit)
        if not self._sparse(index):
            return ()
        is_mtp = self._is_mtp(unit)
        is_loop_joint = self._is_loop_joint(unit)
        key = (is_mtp, is_loop_joint, OUTPUT_SUM_CAP_BYTES)
        cached = self._replay_slices_cache.get(key)
        if cached is not None:
            return cached
        lengths = (
            [ids.numel() - 1 for ids in self.prompts]
            if is_mtp
            else [ids.numel() for ids in self.prompts]
        )
        multiplier = 2 if is_loop_joint else 1
        max_rows = max(1, OUTPUT_SUM_CAP_BYTES // (self.width * 4))
        result = document_partitions(lengths, max_rows, multiplier=multiplier)
        self._replay_slices_cache[key] = result
        return result

    def working_set(self, workers: int) -> dict:
        """Peak named device, host RAM, and scratch disk owners for the two-stream joint Cycle-0+1 algorithm."""
        base_tokens = self.tokens("embed")
        peak_tokens = 2 * base_tokens
        width = self.width
        intermediate = int(self.config["moe_intermediate_size"])
        top_k = int(self.config["num_experts_per_tok"])
        kv_width = int(self.config["kv_lora_rank"]) + int(self.config["qk_rope_head_dim"])
        index_topk = int(self.config["index_topk"])

        # Host-backed FP32 _Reducer (reduce_on_cpu=True) partitioned into whole-document slices keeps
        # output_sum off VRAM and bounded in host RAM (<= OUTPUT_SUM_CAP_BYTES).
        input_bank = peak_tokens * width * 2
        routes = calibrate.ExpertBank.device_bytes(
            tokens=peak_tokens, width=width, top_k=top_k, input_dtype=torch.bfloat16
        ) - input_bank
        device = dict(
            input_bank=input_bank,
            routes=routes,
            core=self._routed_core_bytes(),
            **bf16_swiglu_bytes(width, intermediate, workers=workers, group_size=GROUP_SIZE, chunk_rows=CHUNK_ROWS),
        )
        peak_sum_rows = max(
            (stop - start for u in self._all if self.expert_groups(u) is not None
             for _, _, start, stop in self._replay_slices(u)),
            default=peak_tokens,
        )
        max_len = max((ids.numel() for ids in self.prompts), default=0)
        edge_rec = 2 * max_len * width * 2
        stage_buf = (
            max(journaling.STAGE_BYTES, 1 << (journaling._aligned(edge_rec) - 1).bit_length())
            if edge_rec else 0
        )
        mlp_rec = max_len * width * 2
        mlp_buf = (
            max(journaling.STAGE_BYTES, 1 << (journaling._aligned(mlp_rec) - 1).bit_length())
            if mlp_rec else 0
        )
        # Active RecordStore staging pools during finish (edge reader + next_edge writer + mlp reader).
        record_staging = (2 * journaling.STAGE_DEPTH * stage_buf + journaling.STAGE_DEPTH * mlp_buf) if stage_buf else 0
        host = dict(output_sum=peak_sum_rows * width * 4, record_staging=record_staging)

        # Peak number of simultaneously live persistent topk-{anchor} stores across the pass.
        created_at = {
            (self._cycle0_unit(anchor) if self._is_loop_layer(anchor) else self._unit(anchor)): anchor
            for anchor in self._topk_last_unit
        }
        deleted_at: dict[str, list[int]] = {}
        for anchor, last_u in self._topk_last_unit.items():
            deleted_at.setdefault(last_u, []).append(anchor)
        live = peak_topk_stores = 0
        for u in self.units():
            if u in created_at:
                live += 1
                peak_topk_stores = max(peak_topk_stores, live)
            live -= len(deleted_at.get(u, ()))
        long_topk_tokens = sum(ids.numel() for ids in self.prompts if ids.numel() > index_topk)
        disk = dict(
            edge=2 * peak_tokens * width * 2,
            loop_kv=self.loop_layers * base_tokens * kv_width * 2,
            loop_entry=base_tokens * (width * 2 + 2),
            loop_topk=peak_topk_stores * long_topk_tokens * index_topk * 4,
            scratch=peak_tokens * width * 2,
        )
        return dict(device=device, host=host, disk=disk, attention=peak_tokens * width * 2)

    # ------------------------------------------------------------------------
    # Read plan & module materialization
    # ------------------------------------------------------------------------

    def read_plan(self, unit: str):
        if self.is_forward_only(unit):
            index = self._index(unit)
            owner_unit = self._unit(index)
            core = list(self._unit_core_extents.get(owner_unit, ()))
            if index == self.prelude:
                for name in damp_gate_names(0):
                    core.append(self.inventory[name])
            plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
            spec = self.expert_groups(unit)
            if spec is not None:
                prefix = self._layer_prefix(index)
                for start in range(0, spec.count, spec.group_size):
                    extents = tuple(
                        self.inventory[f"{prefix}mlp.experts.{expert}.{part}.weight"]
                        for expert in range(start, min(start + spec.group_size, spec.count))
                        for part in PARTS
                    )
                    plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", extents, unit))
            return plan

        core = list(self._unit_core_extents.get(unit, ()))
        if unit == self._unit(self.prelude) or unit == self._unit(self.loop_end - 1):
            # Cycle-1 damp gate (owned by embed, written once there; read here for loop entry/standalone exit probe).
            for name in damp_gate_names(1):
                core.append(self.inventory[name])
        if self._is_mtp(unit):
            core.append(self.inventory[EMBEDDING])
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
        spec = self.expert_groups(unit)
        if spec is not None:
            index = self._index(unit)
            prefix = self._layer_prefix(index)
            for start in range(0, spec.count, spec.group_size):
                extents = tuple(
                    self.inventory[f"{prefix}mlp.experts.{expert}.{part}.weight"]
                    for expert in range(start, min(start + spec.group_size, spec.count))
                    for part in PARTS
                )
                plan.append(sourcing.ReadUnit(
                    f"{unit}/experts-{start:03d}", extents, unit, keep_original=(index == self.layers)
                ))
        return plan

    def build(self, unit: str, tensors: dict[str, torch.Tensor], context):
        device = context.device

        def owned(name: str, dtype=None) -> torch.Tensor:
            t = tensors[name].to(device, copy=True)
            return t if dtype is None else t.to(dtype)

        if unit == "embed":
            return SimpleNamespace(embedding=owned(EMBEDDING))
        if unit == "head":
            return SimpleNamespace(norm_w=owned(NORM), head=owned(HEAD))

        index = self._index(unit)
        p = self._layer_prefix(index)
        is_mtp = index == self.layers
        sparse = self._sparse(index)
        has_indexer = is_mtp or self.indexer_types[index] == "full"

        w: dict[str, torch.Tensor] = {
            "input_layernorm": owned(p + "input_layernorm.weight"),
            "post_attention_layernorm": owned(p + "post_attention_layernorm.weight"),
            "self_attn.q_a_proj": owned(p + "self_attn.q_a_proj.weight"),
            "self_attn.q_a_layernorm": owned(p + "self_attn.q_a_layernorm.weight"),
            "self_attn.q_b_proj": owned(p + "self_attn.q_b_proj.weight"),
            "self_attn.kv_a_proj_with_mqa": owned(p + "self_attn.kv_a_proj_with_mqa.weight"),
            "self_attn.kv_a_layernorm": owned(p + "self_attn.kv_a_layernorm.weight"),
            "self_attn.kv_b_proj": owned(p + "self_attn.kv_b_proj.weight"),
            "self_attn.o_proj": owned(p + "self_attn.o_proj.weight"),
        }
        if has_indexer:
            w["indexer.wq_b"] = owned(p + "self_attn.indexer.wq_b.weight")
            w["indexer.wk"] = owned(p + "self_attn.indexer.wk.weight")
            w["indexer.weights_proj"] = owned(p + "self_attn.indexer.weights_proj.weight")
            w["indexer.k_norm_w"] = owned(p + "self_attn.indexer.k_norm.weight", torch.float32)
            w["indexer.k_norm_b"] = owned(p + "self_attn.indexer.k_norm.bias", torch.float32)

        if sparse:
            w["mlp.gate.weight"] = owned(p + "mlp.gate.weight")
            w["mlp.gate.e_score_correction_bias"] = owned(p + "mlp.gate.e_score_correction_bias", torch.float32)
            w["mlp.shared_experts.gate_proj"] = owned(p + "mlp.shared_experts.gate_proj.weight")
            w["mlp.shared_experts.up_proj"] = owned(p + "mlp.shared_experts.up_proj.weight")
            w["mlp.shared_experts.down_proj"] = owned(p + "mlp.shared_experts.down_proj.weight")
        else:
            w["mlp.gate_proj"] = owned(p + "mlp.gate_proj.weight")
            w["mlp.up_proj"] = owned(p + "mlp.up_proj.weight")
            w["mlp.down_proj"] = owned(p + "mlp.down_proj.weight")

        if unit == self._cycle0_unit(self.prelude):
            gw, gb = damp_gate_names(0)
            w["damp_gate.weight"] = owned(gw)
            w["damp_gate.bias"] = owned(gb)
        if unit in (self._unit(self.prelude), self._unit(self.loop_end - 1)):
            gw, gb = damp_gate_names(1)
            w["damp_gate.weight"] = owned(gw)
            w["damp_gate.bias"] = owned(gb)

        embedding_cpu = None
        if is_mtp:
            w["enorm"] = owned(p + "enorm.weight")
            w["hnorm"] = owned(p + "hnorm.weight")
            w["eh_proj"] = owned(p + "eh_proj.weight")
            embedding_cpu = tensors[EMBEDDING].cpu().clone()

        return SimpleNamespace(
            layer_idx=index,
            is_mtp=is_mtp,
            sparse=sparse,
            has_indexer=has_indexer,
            w=w,
            embedding_cpu=embedding_cpu,
            ref_gate_up=None,
            ref_down=None,
        )

    # ------------------------------------------------------------------------
    # Core forward & two-stream Cycle-0 / Cycle-1 math
    # ------------------------------------------------------------------------

    def _mlp_weights(self, block) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = block.w
        if block.sparse:
            return w["mlp.shared_experts.gate_proj"], w["mlp.shared_experts.up_proj"], w["mlp.shared_experts.down_proj"]
        return w["mlp.gate_proj"], w["mlp.up_proj"], w["mlp.down_proj"]

    def _mtp_hidden(self, block, state: dict, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target, positions = state["hidden"], state["position_ids"]
        shifted = ids[:, 1:].contiguous()
        if shifted.shape != target.shape[:2] or positions.shape != target.shape[:2]:
            raise ValueError("GLM-5.4 MTP requires matching shifted tokens, positions, and target hidden states")
        embedded = F.embedding(shifted, block.embedding_cpu).to(target.device)
        embedded = torch.where(positions.unsqueeze(-1) == 0, torch.zeros_like(embedded), embedded)
        eps = float(self.config["rms_norm_eps"])
        envelope = torch.cat((rms_norm(embedded, block.w["enorm"], eps), rms_norm(target, block.w["hnorm"], eps)), dim=-1)
        return F.linear(envelope, block.w["eh_proj"]), envelope

    def _position_ids(self, hidden: torch.Tensor, state: dict | None) -> torch.Tensor:
        if state is not None and "position_ids" in state:
            return state["position_ids"]
        return torch.arange(hidden.shape[1], dtype=torch.long, device=hidden.device).unsqueeze(0)

    def _layer_inputs(
        self,
        block,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        prev_topk: torch.Tensor | None = None,
        run_indexer: bool = True,
        cycle0_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute all core tap inputs, attention output, normalized MoE input, KV latents, and topk for one stream."""
        w = block.w
        c = self.config
        eps = float(c["rms_norm_eps"])
        num_heads = int(c["num_attention_heads"])
        qk_nope = int(c["qk_nope_head_dim"])
        qk_rope = int(c["qk_rope_head_dim"])
        qk_dim = qk_nope + qk_rope
        v_dim = int(c["v_head_dim"])
        kv_lora = int(c["kv_lora_rank"])
        scaling = qk_dim ** -0.5

        batch_size, seq_len, _ = hidden.shape
        x = rms_norm(hidden, w["input_layernorm"], eps)
        q_resid = rms_norm(F.linear(x, w["self_attn.q_a_proj"]), w["self_attn.q_a_layernorm"], eps)
        q_states = F.linear(q_resid, w["self_attn.q_b_proj"]).view(batch_size, seq_len, num_heads, qk_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [qk_nope, qk_rope], dim=-1)

        kv_pass, k_rot = torch.split(F.linear(x, w["self_attn.kv_a_proj_with_mqa"]), [kv_lora, qk_rope], dim=-1)
        k_pass = rms_norm(kv_pass, w["self_attn.kv_a_layernorm"], eps).view(batch_size, 1, seq_len, kv_lora)
        k_rot = k_rot.view(batch_size, 1, seq_len, qk_rope)
        cos, sin = rotary_cos_sin(self.inv_freq, self.mrope_axes, position_ids, hidden.dtype)
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=1)
        q_full = torch.cat((q_pass, q_rot), dim=-1)

        if cycle0_kv is None and block.has_indexer and run_indexer:
            topk = indexer_topk(
                x, q_resid, (cos, sin),
                w["indexer.wq_b"], w["indexer.wk"], w["indexer.k_norm_w"], w["indexer.k_norm_b"],
                w["indexer.weights_proj"],
                index_n_heads=int(c["index_n_heads"]),
                index_head_dim=int(c["index_head_dim"]),
                qk_rope_head_dim=qk_rope,
                index_topk=int(c["index_topk"]),
            )
            effective_topk = None if seq_len <= int(c["index_topk"]) else topk
        else:
            topk = prev_topk
            effective_topk = None if (prev_topk is None or seq_len <= int(c["index_topk"])) else prev_topk

        o_in = mla_o_input(
            q_full, k_pass, k_rot, w["self_attn.kv_b_proj"],
            num_heads=num_heads, qk_nope_head_dim=qk_nope, qk_rope_head_dim=qk_rope, v_head_dim=v_dim,
            scaling=scaling, topk=effective_topk, cycle0_kv=cycle0_kv,
            loop_swa_window=int(c["loop_swa_window"]) if cycle0_kv is not None else None,
        )
        attn_out = F.linear(o_in, w["self_attn.o_proj"])
        residual = hidden + attn_out
        normalized = rms_norm(residual, w["post_attention_layernorm"], eps)
        gate_w, up_w, _ = self._mlp_weights(block)
        down_in = dense_mlp_down_input(normalized, gate_w, up_w)
        return dict(
            x=x,
            q_b=q_resid,
            o=o_in,
            attention=attn_out,
            normalized=normalized,
            down=down_in,
            k_pass=k_pass,
            k_rot=k_rot,
            topk=topk,
        )

    def _store_path(self, context, name: str) -> Path:
        if context.persistent is None:
            raise ValueError(f"persistent store {name!r} requested without persistent store factory")
        return context.persistent(name)

    def _topk_store_name(self, anchor: int) -> str:
        return f"topk-{anchor:02d}"

    def _kv_store_name(self, index: int) -> str:
        return f"loop-kv-{index:02d}"

    def _iter_topk_records(self, context, index: int):
        anchor = self._anchor[index]
        path = self._store_path(context, self._topk_store_name(anchor))
        for _, rec in journaling.RecordStore.load(path, verify=True).records(device=context.device):
            yield rec.get("topk")

    def _iter_kv_records(self, context, index: int):
        path = self._store_path(context, self._kv_store_name(index))
        for _, rec in journaling.RecordStore.load(path, verify=True).records("kv_norm", "k_pe", device=context.device):
            yield rec["kv_norm"].unsqueeze(1), rec["k_pe"].unsqueeze(1)

    def _standalone_loop_pair(self, block, state: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic ``(h_c0, h_c1, position_ids)`` for standalone probe of a looped layer."""
        h_c1 = state["hidden"]
        h_c0 = torch.roll(h_c1, shifts=1, dims=1).contiguous()
        return h_c0, h_c1, self._position_ids(h_c1, state)

    def stages(self, module, context):
        unit, device = context.unit, context.device
        if unit == "embed":
            return
        if unit == "head":
            eps = float(self.config["rms_norm_eps"])
            yield calibrate.Capture(
                modules={"lm_head": module.head},
                widths=self.core_widths,
                rows=lambda: (rms_norm(record["hidden"], module.norm_w, eps) for _, record in context.edge("hidden")),
            )
            return

        block = module
        index = block.layer_idx
        prefix = self._layer_prefix(index)
        index_topk_limit = int(self.config["index_topk"])

        # --------------------------------------------------------------------
        # Phase A: Lightweight Cycle-0 forward-only pre-pass (cycle0-P .. cycle0-{E-1})
        # --------------------------------------------------------------------
        if self.is_forward_only(unit):
            mlp = context.state["mlp"] = context.routed_inputs()
            kv_store = _open_persistent_store(self._store_path(context, self._kv_store_name(index)))
            need_save_topk = block.has_indexer and index in self._topk_last_unit
            topk_store = (
                _open_persistent_store(self._store_path(context, self._topk_store_name(index)))
                if need_save_topk else None
            )
            c0_entry_store = c0_beta_store = None
            if index == self.prelude:
                c0_entry_store = _open_persistent_store(self._store_path(context, "loop-c0-entry"))
                c0_beta_store = _open_persistent_store(self._store_path(context, "loop-c0-beta"))

            topk_iter = None if block.has_indexer else self._iter_topk_records(context, index)
            for _, state in context.edge():
                h_c0 = state["hidden"]
                pos = self._position_ids(h_c0, state)
                if c0_entry_store is not None:
                    c0_entry_store.append(dict(hidden=h_c0))
                    beta_0 = damp_beta(h_c0, block.w["damp_gate.weight"], block.w["damp_gate.bias"])
                    c0_beta_store.append(dict(beta=beta_0))
                prev_topk = None if topk_iter is None else next(topk_iter)
                seen = self._layer_inputs(block, h_c0, pos, prev_topk=prev_topk, run_indexer=block.has_indexer)
                kv_store.append(dict(kv_norm=seen["k_pass"].squeeze(1), k_pe=seen["k_rot"].squeeze(1)))
                if topk_store is not None:
                    if h_c0.shape[1] <= index_topk_limit:
                        topk_store.append(dict(all_causal=torch.empty(0, dtype=torch.uint8)))
                    else:
                        topk_store.append(dict(topk=seen["topk"]))
                mlp.append(dict(attention=seen["attention"], normalized=seen["normalized"]))
                del seen, state
            mlp.complete()
            kv_store.complete()
            if topk_store is not None:
                topk_store.complete()
            if c0_entry_store is not None:
                c0_entry_store.complete()
                c0_beta_store.complete()
            return

        captures = {
            tap: {prefix + leaf: block.w[leaf] for leaf in leaves}
            for tap, leaves in self._taps(index).items()
        }
        mlp = context.state["mlp"] = context.routed_inputs()

        # --------------------------------------------------------------------
        # Phase B: Joint Cycle-0 + Cycle-1 single-pass quantization (layer-P .. layer-{E-1})
        # --------------------------------------------------------------------
        if self._is_loop_joint(unit):
            standalone = context.persistent is None
            c1_entry_store = c1_beta_store = None
            if not standalone and index == self.prelude:
                c1_entry_store = _open_persistent_store(self._store_path(context, "loop-c1-entry"))
                c1_beta_store = _open_persistent_store(self._store_path(context, "loop-c1-beta"))

            def iter_loop_pairs(*, write_c1_entry: bool):
                if standalone:
                    for _, state in context.edge():
                        h_c0, h_c1, pos = self._standalone_loop_pair(block, state)
                        probe_tk = (
                            None if block.has_indexer
                            else _probe_topk(index, h_c0.shape[1], index_topk_limit, device)
                        )
                        seen_c0 = self._layer_inputs(block, h_c0, pos, prev_topk=probe_tk, run_indexer=block.has_indexer)
                        c0_kv = (seen_c0["k_pass"], seen_c0["k_rot"])
                        seen_c1 = self._layer_inputs(
                            block, h_c1, pos, prev_topk=seen_c0["topk"], run_indexer=False, cycle0_kv=c0_kv
                        )
                        yield seen_c0, seen_c1
                    return
                kv_iter = self._iter_kv_records(context, index)
                topk_iter = self._iter_topk_records(context, index)
                for (_, state), c0_kv, c0_topk in zip(context.edge(), kv_iter, topk_iter, strict=True):
                    h_c0, h_c1 = state["hidden_c0"], state["hidden_c1"]
                    pos = self._position_ids(h_c0, state)
                    if write_c1_entry and c1_entry_store is not None:
                        c1_entry_store.append(dict(hidden=h_c1))
                        beta_1 = damp_beta(h_c1, block.w["damp_gate.weight"], block.w["damp_gate.bias"])
                        c1_beta_store.append(dict(beta=beta_1))
                    # Cycle 0 reuses Phase A's exact topk (source activations are bit-identical).
                    seen_c0 = self._layer_inputs(block, h_c0, pos, prev_topk=c0_topk, run_indexer=False)
                    # Cycle 1 never runs any indexer: dual-bank causal attention over Cycle-0 KV@topk + SWA-128.
                    seen_c1 = self._layer_inputs(
                        block, h_c1, pos, prev_topk=c0_topk, run_indexer=False, cycle0_kv=c0_kv
                    )
                    yield seen_c0, seen_c1

            if context.hessian is not None:
                hessians = {
                    tap: context.hessian(next(iter(weights.values())).shape[1])
                    for tap, weights in captures.items()
                }
                with calibrate.HessianFeed(hessians, device) as feed:
                    for seen_c0, seen_c1 in iter_loop_pairs(write_c1_entry=True):
                        feed.add({tap: _fresh(seen_c0[tap]) for tap in hessians})
                        feed.add({tap: _fresh(seen_c1[tap]) for tap in hessians})
                        mlp.append(dict(attention=seen_c0["attention"], normalized=seen_c0["normalized"]))
                        mlp.append(dict(attention=seen_c1["attention"], normalized=seen_c1["normalized"]))
                        del seen_c0, seen_c1
                mlp.complete()
                if c1_entry_store is not None:
                    c1_entry_store.complete()
                    c1_beta_store.complete()
                for tap, weights in captures.items():
                    yield calibrate.Capture(modules=weights, widths=self.core_widths, hessian=hessians.pop(tap))
                return

            for seen_c0, seen_c1 in iter_loop_pairs(write_c1_entry=True):
                mlp.append(dict(attention=seen_c0["attention"], normalized=seen_c0["normalized"]))
                mlp.append(dict(attention=seen_c1["attention"], normalized=seen_c1["normalized"]))
                del seen_c0, seen_c1
            mlp.complete()
            if c1_entry_store is not None:
                c1_entry_store.complete()
                c1_beta_store.complete()

            def loop_rows(tap):
                def gen():
                    for seen_c0, seen_c1 in iter_loop_pairs(write_c1_entry=False):
                        yield seen_c0[tap]
                        yield seen_c1[tap]
                return gen

            for tap, weights in captures.items():
                yield calibrate.Capture(modules=weights, rows=loop_rows(tap), widths=self.core_widths)
            return

        # --------------------------------------------------------------------
        # Prelude (0..P-1), Coda (E..N-1), and optional MTP (N)
        # --------------------------------------------------------------------
        is_mtp = block.is_mtp
        standalone = context.persistent is None
        need_save_topk = (not is_mtp) and (not standalone) and block.has_indexer and (index in self._topk_last_unit)
        topk_store = (
            _open_persistent_store(self._store_path(context, self._topk_store_name(index)))
            if need_save_topk else None
        )

        def iter_single(*, write_topk: bool):
            topk_iter = (
                None if (is_mtp or block.has_indexer or standalone)
                else self._iter_topk_records(context, index)
            )
            items = (
                zip(context.edge(), self.prompts, strict=True) if is_mtp
                else ((rec, None) for rec in context.edge())
            )
            for (_, state), ids in items:
                if is_mtp:
                    hidden, envelope = self._mtp_hidden(block, state, ids)
                    pos = state["position_ids"]
                else:
                    hidden = state["hidden"]
                    envelope = None
                    pos = self._position_ids(hidden, state)
                if is_mtp or block.has_indexer:
                    prev_topk = None
                elif standalone:
                    prev_topk = _probe_topk(index, hidden.shape[1], index_topk_limit, device)
                else:
                    prev_topk = next(topk_iter)
                seen = self._layer_inputs(
                    block, hidden, pos, prev_topk=prev_topk, run_indexer=(is_mtp or block.has_indexer)
                )
                if envelope is not None and "eh" in captures:
                    seen["eh"] = envelope
                if write_topk and topk_store is not None:
                    if hidden.shape[1] <= index_topk_limit:
                        topk_store.append(dict(all_causal=torch.empty(0, dtype=torch.uint8)))
                    else:
                        topk_store.append(dict(topk=seen["topk"]))
                yield seen

        if context.hessian is not None:
            hessians = {
                tap: context.hessian(next(iter(weights.values())).shape[1])
                for tap, weights in captures.items()
            }
            with calibrate.HessianFeed(hessians, device) as feed:
                for seen in iter_single(write_topk=True):
                    feed.add({tap: _fresh(seen[tap]) for tap in hessians})
                    mlp.append(dict(attention=seen["attention"], normalized=seen["normalized"]))
                    del seen
            mlp.complete()
            if topk_store is not None:
                topk_store.complete()
            for tap, weights in captures.items():
                yield calibrate.Capture(modules=weights, widths=self.core_widths, hessian=hessians.pop(tap))
            return

        for seen in iter_single(write_topk=True):
            mlp.append(dict(attention=seen["attention"], normalized=seen["normalized"]))
            del seen
        mlp.complete()
        if topk_store is not None:
            topk_store.complete()

        def single_rows(tap):
            return lambda: (seen[tap] for seen in iter_single(write_topk=False))

        for tap, weights in captures.items():
            yield calibrate.Capture(modules=weights, rows=single_rows(tap), widths=self.core_widths)

    def expert_groups(self, unit: str):
        if unit in ("embed", "head"):
            return None
        index = self._index(unit)
        if not self._sparse(index):
            return None
        max_rows = max(1, OUTPUT_SUM_CAP_BYTES // (self.width * 4))
        return calibrate.ExpertSpec(
            count=int(self.config["n_routed_experts"]),
            top_k=int(self.config["num_experts_per_tok"]),
            width=self.width,
            group_size=GROUP_SIZE,
            stages=EXPERT_STAGES,
            bits=self.expert_bits,
            input_dtype=torch.bfloat16,
            chunk_rows=CHUNK_ROWS,
            reduce_on_cpu=True,
            replay_slices=self._replay_slices(unit),
            output_sum_max_rows=max_rows,
        )

    def routes(self, module, context):
        w = module.w
        top_k = int(self.config["num_experts_per_tok"])
        scale = float(self.config["routed_scaling_factor"])
        router_dtype = str(self.config.get("moe_router_dtype", "float32"))
        for _, record in context.state["mlp"].records("normalized", device=context.device):
            hidden = record["normalized"].reshape(-1, self.width)
            _, gamma, ids = topk_router(
                hidden, w["mlp.gate.weight"], w["mlp.gate.e_score_correction_bias"],
                top_k=top_k, routed_scaling_factor=scale, router_dtype=router_dtype,
            )
            yield hidden, ids, gamma

    def expert_math(self, module, context):
        return _Experts(
            self._layer_prefix(self._index(context.unit)),
            self.width,
            int(self.config["moe_intermediate_size"]),
        )

    def _finish_stream(self, block, hidden: torch.Tensor, kept: dict, combined, offset: int, eps: float):
        residual = hidden + kept["attention"]
        x = rms_norm(residual, block.w["post_attention_layernorm"], eps)
        if not torch.equal(x, kept["normalized"]):
            raise ValueError(f"layer {block.layer_idx} attention boundary is not reproducible on this device")
        gate_w, up_w, down_w = self._mlp_weights(block)
        output = dense_mlp_forward(x, gate_w, up_w, down_w)
        if combined is not None:
            length = x.shape[1]
            routed = combined.narrow(0, offset, length).to(device=output.device, dtype=output.dtype).view_as(x)
            output = routed + output
            offset += length
        return residual + output, offset

    def finish(self, module, context, combined, bank):
        unit, device = context.unit, context.device
        eps = float(self.config["rms_norm_eps"])
        if unit == "embed":
            for ids in self.prompts:
                yield dict(hidden=F.embedding(ids.to(device), module.embedding))
            return
        if unit == "head":
            if self.has_mtp:
                for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True):
                    frontier = record["hidden"]
                    if frontier.ndim != 3 or frontier.shape[1] < 2 or ids.shape != frontier.shape[:2]:
                        raise ValueError("GLM-5.4 MTP requires matching [B,S,H] and int64 [B,S] tokens")
                    yield dict(
                        hidden=rms_norm(frontier, module.norm_w, eps)[:, :-1].contiguous(),
                        position_ids=torch.arange(1, ids.shape[1], device=device).unsqueeze(0),
                    )
            else:
                for _, record in context.edge("hidden"):
                    yield dict(hidden=rms_norm(record["hidden"], module.norm_w, eps))
            return

        block = module
        index = block.layer_idx
        offset = 0
        rec_slice = context.record_slice
        rec_start = 0 if rec_slice is None else rec_slice[0]
        rec_stop = None if rec_slice is None else rec_slice[1]

        def _check_consumed():
            if combined is not None and offset != len(combined):
                raise ValueError(f"{unit}: finish consumed {offset} routed rows, expected {len(combined)}")

        # Phase A: cycle0-P .. cycle0-{E-1}
        if self.is_forward_only(unit):
            if index == self.loop_end - 1:
                c0_entry_iter = journaling.RecordStore.load(
                    self._store_path(context, "loop-c0-entry"), verify=True
                ).records("hidden", start=rec_start, stop=rec_stop, device=device)
                c0_beta_iter = journaling.RecordStore.load(
                    self._store_path(context, "loop-c0-beta"), verify=True
                ).records("beta", start=rec_start, stop=rec_stop, device=device)
                for (_, state), (_, kept), (_, entry), (_, beta_rec) in zip(
                    context.edge("hidden", start=rec_start, stop=rec_stop),
                    context.state["mlp"].records(start=rec_start, stop=rec_stop, device=device),
                    c0_entry_iter,
                    c0_beta_iter,
                    strict=True,
                ):
                    h_out, offset = self._finish_stream(block, state["hidden"], kept, combined, offset, eps)
                    x_in_0 = entry["hidden"]
                    h_26_c1 = blend_cycle_output(x_in_0, h_out, beta_rec["beta"])
                    yield dict(hidden_c0=x_in_0, hidden_c1=h_26_c1)
                _check_consumed()
                return
            for (_, state), (_, kept) in zip(
                context.edge("hidden", start=rec_start, stop=rec_stop),
                context.state["mlp"].records(start=rec_start, stop=rec_stop, device=device),
                strict=True,
            ):
                h_out, offset = self._finish_stream(block, state["hidden"], kept, combined, offset, eps)
                yield dict(hidden=h_out)
            _check_consumed()
            return

        # Phase B: layer-P .. layer-{E-1} (two-stream joint pass)
        if self._is_loop_joint(unit):
            standalone = context.persistent is None
            mlp_start = 2 * rec_start
            mlp_stop = None if rec_stop is None else 2 * rec_stop
            mlp_iter = iter(context.state["mlp"].records(start=mlp_start, stop=mlp_stop, device=device))
            if standalone:
                for _, state in context.edge("hidden", start=rec_start, stop=rec_stop):
                    h_c0, h_c1, _ = self._standalone_loop_pair(block, state)
                    _, kept_c0 = next(mlp_iter)
                    _, kept_c1 = next(mlp_iter)
                    _, offset = self._finish_stream(block, h_c0, kept_c0, combined, offset, eps)
                    h_c1_out, offset = self._finish_stream(block, h_c1, kept_c1, combined, offset, eps)
                    if index == self.loop_end - 1:
                        beta_1 = damp_beta(h_c1, block.w["damp_gate.weight"], block.w["damp_gate.bias"])
                        h_c1_out = blend_cycle_output(h_c1, h_c1_out, beta_1)
                    yield dict(hidden=h_c1_out)
                if next(mlp_iter, None) is not None:
                    raise ValueError(f"{unit}: unconsumed mlp records after standalone finish")
                _check_consumed()
                return

            if index == self.loop_end - 1:
                c1_entry_iter = journaling.RecordStore.load(
                    self._store_path(context, "loop-c1-entry"), verify=True
                ).records("hidden", start=rec_start, stop=rec_stop, device=device)
                c1_beta_iter = journaling.RecordStore.load(
                    self._store_path(context, "loop-c1-beta"), verify=True
                ).records("beta", start=rec_start, stop=rec_stop, device=device)
                for (_, state), (_, entry), (_, beta_rec) in zip(
                    context.edge("hidden_c0", "hidden_c1", start=rec_start, stop=rec_stop),
                    c1_entry_iter,
                    c1_beta_iter,
                    strict=True,
                ):
                    _, kept_c0 = next(mlp_iter)
                    _, kept_c1 = next(mlp_iter)
                    _, offset = self._finish_stream(block, state["hidden_c0"], kept_c0, combined, offset, eps)
                    h_c1_out, offset = self._finish_stream(block, state["hidden_c1"], kept_c1, combined, offset, eps)
                    h_54 = blend_cycle_output(entry["hidden"], h_c1_out, beta_rec["beta"])
                    yield dict(hidden=h_54)
                if next(mlp_iter, None) is not None:
                    raise ValueError(f"{unit}: unconsumed mlp records after loop-exit finish")
                _check_consumed()
                return

            for _, state in context.edge("hidden_c0", "hidden_c1", start=rec_start, stop=rec_stop):
                _, kept_c0 = next(mlp_iter)
                _, kept_c1 = next(mlp_iter)
                h_c0_out, offset = self._finish_stream(block, state["hidden_c0"], kept_c0, combined, offset, eps)
                h_c1_out, offset = self._finish_stream(block, state["hidden_c1"], kept_c1, combined, offset, eps)
                yield dict(hidden_c0=h_c0_out, hidden_c1=h_c1_out)
            if next(mlp_iter, None) is not None:
                raise ValueError(f"{unit}: unconsumed mlp records after loop finish")
            _check_consumed()
            return

        # Prelude, Coda, and optional MTP
        is_mtp = block.is_mtp
        prompt_slice = self.prompts if rec_slice is None else self.prompts[rec_start:rec_stop]
        items = (
            zip(
                context.edge("hidden", "position_ids", start=rec_start, stop=rec_stop),
                context.state["mlp"].records(start=rec_start, stop=rec_stop, device=device),
                prompt_slice,
                strict=True,
            )
            if is_mtp
            else (
                (state, kept, None)
                for state, kept in zip(
                    context.edge("hidden", start=rec_start, stop=rec_stop),
                    context.state["mlp"].records(start=rec_start, stop=rec_stop, device=device),
                    strict=True,
                )
            )
        )
        for (_, state), (_, kept), ids in items:
            hidden = self._mtp_hidden(block, state, ids)[0] if is_mtp else state["hidden"]
            h_out, offset = self._finish_stream(block, hidden, kept, combined, offset, eps)
            yield dict(hidden=h_out)
        _check_consumed()

    def on_sealed(self, unit: str, context) -> None:
        """Delete expired durable loop/topk stores strictly AFTER ``journal.seal(unit)``."""
        if context.persistent is None:
            return
        if unit == self._cycle0_unit(self.loop_end - 1):
            _remove_persistent_store(context.persistent("loop-c0-entry"))
            _remove_persistent_store(context.persistent("loop-c0-beta"))
        if self._is_loop_joint(unit):
            index = self._index(unit)
            _remove_persistent_store(context.persistent(self._kv_store_name(index)))
            if index == self.loop_end - 1:
                _remove_persistent_store(context.persistent("loop-c1-entry"))
                _remove_persistent_store(context.persistent("loop-c1-beta"))
        for anchor, last_unit in self._topk_last_unit.items():
            if unit == last_unit:
                _remove_persistent_store(context.persistent(self._topk_store_name(anchor)))

    # ------------------------------------------------------------------------
    # Package metadata
    # ------------------------------------------------------------------------

    def expert_patterns(self) -> list[str]:
        layers = [
            self._index(unit)
            for unit in self._units
            if not self.is_forward_only(unit) and self.expert_groups(unit) is not None and not self._is_mtp(unit)
        ]
        if not layers:
            return []
        experts = "|".join(map(str, range(int(self.config["n_routed_experts"]))))
        return [
            rf"^model\.language_model\.layers\.(?:{'|'.join(map(str, layers))})\.mlp\.experts"
            rf"\.(?:{experts})\.(?:{'|'.join(PARTS)})$"
        ]

    def view_config(self, view, config, index):
        declaration = config["quantization_config"]
        declaration["safetensors_index"] = index
        if view != "original" and "core_bits" in declaration:
            declaration["head_bits"] = declaration["core_bits"]
        config["text_config"]["quantization_config"] = dict(declaration)
        return config

    # ------------------------------------------------------------------------
    # Layer probe & reference forward
    # ------------------------------------------------------------------------

    @property
    def reference_tokens(self) -> int:
        cutoff = max(int(self.config["index_topk"]), int(self.config["loop_swa_window"]))
        return max(cutoff + 16, WITNESS_BUDGETS * int(self.config["index_topk"]))

    def probes(self, records):
        cutoff = max(int(self.config["index_topk"]), int(self.config["loop_swa_window"])) + 16
        rows = [torch.tensor(record["input_ids"][-PROBE_TOKENS:]) for record in records[:PROBES]]
        witness = next((record["input_ids"] for record in records if len(record["input_ids"]) >= cutoff), None)
        if witness is None:
            witness = _joined_windows(records, cutoff)
        if witness is None:
            raise ValueError(f"no held-out record reaches the {cutoff}-token DSA/SWA witness length")
        return [*rows, torch.tensor(witness[-self.reference_tokens:])]

    def kind(self, unit: str) -> str | None:
        if unit == "embed" or self.is_forward_only(unit):
            return None
        if unit == "head":
            return "head"
        index = self._index(unit)
        if self.has_mtp and index == self.layers:
            return "mtp"
        base = f"{self.mlps[index]}, {self.indexer_types[index]}"
        if index == self.loop_end - 1:
            return f"loop_exit, {base}"
        if self._is_loop_layer(index):
            return f"loop, {base}"
        return base

    def exact(self, unit: str) -> bool:
        return self.expert_groups(unit) is None

    def load_experts(self, module, tensors: dict[str, torch.Tensor]) -> None:
        """Reference only: populate dense 3D expert tensors for ``reference()``."""
        n_exp = int(self.config["n_routed_experts"])
        inter = int(self.config["moe_intermediate_size"])
        device = module.w["mlp.gate.weight"].device
        if module.ref_gate_up is None:
            module.ref_gate_up = torch.empty((n_exp, 2 * inter, self.width), dtype=torch.bfloat16, device=device)
            module.ref_down = torch.empty((n_exp, self.width, inter), dtype=torch.bfloat16, device=device)
        for name, value in tensors.items():
            expert_str, part = name.removesuffix(".weight").rsplit(".", 2)[-2:]
            expert = int(expert_str)
            if part == "gate_proj":
                module.ref_gate_up[expert, :inter].copy_(value)
            elif part == "up_proj":
                module.ref_gate_up[expert, inter:].copy_(value)
            elif part == "down_proj":
                module.ref_down[expert].copy_(value)

    def _reference_layer_one_stream(
        self,
        block,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        prev_topk: torch.Tensor | None = None,
        run_indexer: bool = True,
        cycle0_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        """Unchunked eager reference forward of one ``GlmLoopDecoderLayer`` stream."""
        c = self.config
        w = block.w
        eps = float(c["rms_norm_eps"])
        num_heads = int(c["num_attention_heads"])
        qk_nope = int(c["qk_nope_head_dim"])
        qk_rope = int(c["qk_rope_head_dim"])
        qk_dim = qk_nope + qk_rope
        v_dim = int(c["v_head_dim"])
        kv_lora = int(c["kv_lora_rank"])
        scaling = qk_dim ** -0.5

        batch_size, seq_len, _ = hidden.shape
        device, dtype = hidden.device, hidden.dtype
        min_value = torch.finfo(dtype).min

        x = rms_norm(hidden, w["input_layernorm"], eps)
        q_resid = rms_norm(F.linear(x, w["self_attn.q_a_proj"]), w["self_attn.q_a_layernorm"], eps)
        q_states = F.linear(q_resid, w["self_attn.q_b_proj"]).view(batch_size, seq_len, num_heads, qk_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [qk_nope, qk_rope], dim=-1)

        kv_pass, k_rot = torch.split(F.linear(x, w["self_attn.kv_a_proj_with_mqa"]), [kv_lora, qk_rope], dim=-1)
        k_pass = rms_norm(kv_pass, w["self_attn.kv_a_layernorm"], eps).view(batch_size, 1, seq_len, kv_lora)
        k_rot = k_rot.view(batch_size, 1, seq_len, qk_rope)
        cos, sin = rotary_cos_sin(self.inv_freq, self.mrope_axes, position_ids, dtype)
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=1)
        q_full = torch.cat((q_pass, q_rot), dim=-1)

        # Causal mask [B, 1, T, T]
        q_idx = torch.arange(seq_len, device=device)[:, None]
        k_idx = torch.arange(seq_len, device=device)[None, :]
        causal_mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=dtype, device=device).masked_fill(
            k_idx > q_idx, min_value
        )

        # Expand own KV (eager full matrix)
        k_own, v_own = _expand_kv_heads(
            k_pass, k_rot, w["self_attn.kv_b_proj"], 0, num_heads,
            qk_nope_head_dim=qk_nope, qk_rope_head_dim=qk_rope, v_head_dim=v_dim,
        )

        if cycle0_kv is None and block.has_indexer and run_indexer:
            topk = indexer_topk(
                x, q_resid, (cos, sin),
                w["indexer.wq_b"], w["indexer.wk"], w["indexer.k_norm_w"], w["indexer.k_norm_b"],
                w["indexer.weights_proj"],
                index_n_heads=int(c["index_n_heads"]),
                index_head_dim=int(c["index_head_dim"]),
                qk_rope_head_dim=qk_rope,
                index_topk=int(c["index_topk"]),
                query_block=seq_len,
                indexer_bytes=max(INDEXER_BYTES, batch_size * int(c["index_n_heads"]) * seq_len * seq_len * 4),
            )
        else:
            topk = prev_topk

        if topk is not None:
            index_mask = torch.ones((batch_size, 1, seq_len, seq_len), dtype=torch.bool, device=device).scatter(
                -1, topk.long().unsqueeze(1), False
            )
            prefix_mask = causal_mask.masked_fill(index_mask, min_value)
        else:
            prefix_mask = causal_mask

        if cycle0_kv is not None:
            k_a, v_a = _expand_kv_heads(
                cycle0_kv[0], cycle0_kv[1], w["self_attn.kv_b_proj"], 0, num_heads,
                qk_nope_head_dim=qk_nope, qk_rope_head_dim=qk_rope, v_head_dim=v_dim,
            )
            swa_w = int(c["loop_swa_window"])
            valid_swa = (k_idx <= q_idx) & (k_idx > q_idx - swa_w)
            window_mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=dtype, device=device).masked_fill(
                ~valid_swa, min_value
            )
            k_states = torch.cat((k_a, k_own), dim=-2)
            v_states = torch.cat((v_a, v_own), dim=-2)
            full_mask = torch.cat((prefix_mask, window_mask), dim=-1)
        else:
            k_states, v_states, full_mask = k_own, v_own, prefix_mask

        attn_weights = torch.matmul(q_full, k_states.transpose(-1, -2)) * scaling + full_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(dtype)
        attn_out = torch.matmul(attn_weights, v_states).transpose(1, 2).contiguous().reshape(batch_size, seq_len, -1)
        attn_out = F.linear(attn_out, w["self_attn.o_proj"])

        residual = hidden + attn_out
        mlp_in = rms_norm(residual, w["post_attention_layernorm"], eps)
        gate_w, up_w, down_w = self._mlp_weights(block)
        mlp_out = dense_mlp_forward(mlp_in, gate_w, up_w, down_w)
        if block.sparse:
            _, gamma, ids = topk_router(
                mlp_in, w["mlp.gate.weight"], w["mlp.gate.e_score_correction_bias"],
                top_k=int(c["num_experts_per_tok"]),
                routed_scaling_factor=float(c["routed_scaling_factor"]),
                router_dtype=str(c.get("moe_router_dtype", "float32")),
            )
            mlp_out = mlp_out + _reference_experts_forward(mlp_in, ids, gamma, block.ref_gate_up, block.ref_down)
        return residual + mlp_out, topk, (k_pass, k_rot)

    def reference(self, unit: str, module, context):
        """Eager reference forward matching ``modeling_glm_loop.py`` for the layer probe."""
        if unit == "embed":
            return None
        eps = float(self.config["rms_norm_eps"])
        if unit == "head":
            def head_gen():
                if self.has_mtp:
                    for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True):
                        target = rms_norm(record["hidden"], module.norm_w, eps)
                        yield dict(
                            hidden=target[:, :-1].contiguous(),
                            position_ids=torch.arange(1, ids.shape[1], device=context.device).unsqueeze(0),
                        )
                else:
                    for _, record in context.edge("hidden"):
                        yield dict(hidden=rms_norm(record["hidden"], module.norm_w, eps))
            return head_gen()

        block = module
        index = block.layer_idx
        index_topk_limit = int(self.config["index_topk"])

        if block.is_mtp:
            def mtp_gen():
                for (_, state), ids in zip(context.edge("hidden", "position_ids"), self.prompts, strict=True):
                    hidden, _ = self._mtp_hidden(block, state, ids)
                    h_out, _, _ = self._reference_layer_one_stream(
                        block, hidden, state["position_ids"], run_indexer=True
                    )
                    yield dict(hidden=h_out)
            return mtp_gen()

        if self._is_loop_joint(unit):
            def loop_gen():
                for _, state in context.edge("hidden"):
                    h_c0, h_c1, pos = self._standalone_loop_pair(block, state)
                    probe_tk = (
                        None if block.has_indexer
                        else _probe_topk(index, h_c0.shape[1], index_topk_limit, context.device)
                    )
                    _, c0_topk, c0_kv = self._reference_layer_one_stream(
                        block, h_c0, pos, prev_topk=probe_tk, run_indexer=block.has_indexer
                    )
                    h_c1_out, _, _ = self._reference_layer_one_stream(
                        block, h_c1, pos, prev_topk=c0_topk, run_indexer=False, cycle0_kv=c0_kv
                    )
                    if index == self.loop_end - 1:
                        beta_1 = damp_beta(h_c1, block.w["damp_gate.weight"], block.w["damp_gate.bias"])
                        h_c1_out = blend_cycle_output(h_c1, h_c1_out, beta_1)
                    yield dict(hidden=h_c1_out)
            return loop_gen()

        def single_gen():
            for _, state in context.edge("hidden"):
                hidden = state["hidden"]
                pos = self._position_ids(hidden, state)
                probe_tk = (
                    None if block.has_indexer
                    else _probe_topk(index, hidden.shape[1], index_topk_limit, context.device)
                )
                h_out, _, _ = self._reference_layer_one_stream(
                    block, hidden, pos, prev_topk=probe_tk, run_indexer=block.has_indexer
                )
                yield dict(hidden=h_out)
        return single_gen()
