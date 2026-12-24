"""Independent IEEE-F32 reference of the DFly drafter bundled with Hy4-flash and Hy4.1-flash.

One proposal runs a block of rows (the bonus token, then mask tokens) through five MLA layers. Draft layer ``i``
attends over the latent KV records that target layer ``target_kv_layers[i]`` holds, limited to the positions that
layer's indexer recalled for the last committed row, and causally over the block itself. Both releases share this;
their configs select the rest:

    Hy4-flash    the target's hidden state enters row 0; row k + 1 predicts draft k; each hidden row is corrected
                 with the embedding of the previous draft before the LM head
    Hy4.1-flash  it enters rows 0 to 2 through one gate each; row k predicts draft k; a low-rank term of the hidden
                 row and the previous draft is added to the logits of all rows' single LM head pass
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from families.hy4_common import SPARSE, dense, mla_projections, norm, project
from families.hy4_flash.model import mrope_phase, _section
from shape_invariant import linear

PREFIX = "model.dfly_layers."
KEYS = {
    "dfly_num_hidden_layers", "dfly_target_kv_layers", "dfly_target_index_layer", "dfly_target_index_topk",
    "dfly_mask_token_id", "dfly_context_local_window", "dfly_mtp_fusion", "dfly_use_mtp_fuse012",
    "dfly_enable_hidden_correction", "dfly_hidden_correction_intermediate_size", "dfly_enable_logit_correction",
    "dfly_logit_correction_rank", "dfly_logit_correction_intermediate_size", "dfly_logit_correction_num_slots",
    "dfly_sample_from_anchor", "dfly_block_size", "dfly_attn_causal", "dfly_attn_post_proj_norm", "dfly_mlp_type",
    "dfly_intermediate_size", "dfly_rms_norm_eps", "dfly_enable_ihc", "dfly_has_own_lm_head",
    "dfly_enable_lm_head_fp32", "dfly_enable_confidence_head", "dfly_confidence_head_with_lc",
}


@dataclass(frozen=True)
class Drafter:
    target_layers: tuple
    recall: int
    mask_token: int
    intermediate: int
    eps: float
    fused_rows: int
    sample_from_anchor: bool
    correction_width: int
    logit_rank: int | None
    logit_slots: int
    confidence_width: int | None
    depth: int

    @property
    def rows(self):
        return self.depth if self.sample_from_anchor else self.depth + 1

    @classmethod
    def parse(cls, raw, c):
        """The checkpoint's drafter; every key or value outside the two releases is refused by name."""
        if unknown := sorted(key for key in raw if key.startswith("dfly_") and key not in KEYS):
            raise ValueError(f"unknown DFly config keys: {unknown}")

        def value(name, default):
            found = raw.get(f"dfly_{name}")
            return default if found is None else found

        def require(name, default, *allowed):
            if (found := value(name, default)) not in allowed:
                raise ValueError(f"unsupported dfly_{name}={found!r}, expected one of {allowed}")
            return found

        def positive(name, default=None):
            found = value(name, default)
            if type(found) is not int or found < 1:
                raise ValueError(f"dfly_{name} must be a positive integer, found {found!r}")
            return found

        layers = tuple(raw["dfly_target_kv_layers"])
        if (positive("num_hidden_layers") != len(layers) or layers != tuple(raw["dfly_target_index_layer"])
                or len(set(layers)) != len(layers) or any(c.layer_types[layer] != SPARSE for layer in layers)):
            raise ValueError("dfly_target_kv_layers and dfly_target_index_layer must name the same distinct sparse layers")
        if positive("target_index_topk") != c.compressed_indexer_candidate_topk:
            raise ValueError("dfly_target_index_topk differs from the target's recall")
        require("context_local_window", 0, 0)
        require("attn_causal", True, True)
        require("attn_post_proj_norm", True, True)
        require("mlp_type", "dense", "dense")
        require("enable_ihc", False, False)
        require("has_own_lm_head", False, False)
        logit = require("enable_logit_correction", False, False, True)
        if require("enable_hidden_correction", not logit, False, True) == logit:
            raise ValueError("exactly one of dfly_enable_hidden_correction and dfly_enable_logit_correction must be true")
        fuse012 = require("use_mtp_fuse012", False, False, True)
        fusion = require("mtp_fusion", "fuse012" if fuse012 else "slot0", "slot0", "fuse012")
        if raw.get("dfly_use_mtp_fuse012") is not None and fuse012 != (fusion == "fuse012"):
            raise ValueError("dfly_use_mtp_fuse012 contradicts dfly_mtp_fusion")
        anchor = require("sample_from_anchor", False, False, True)
        # The block size counts the rows that the target verifies: the bonus token and every draft.
        depth = raw.get("dfly_block_size")
        depth = depth - 1 if depth is not None else (raw.get("speculative_config") or {}).get("num_speculative_tokens")
        if type(depth) is not int or depth < 1:
            raise ValueError("the config gives no draft length: dfly_block_size and "
                             "speculative_config.num_speculative_tokens are missing or invalid")
        slots = positive("logit_correction_num_slots") if logit else 0
        if logit and slots < depth:
            raise ValueError(f"dfly_logit_correction_num_slots {slots} is below the draft length {depth}")
        rank = positive("logit_correction_rank") if logit else None
        confidence = require("enable_confidence_head", False, False, True)
        with_logit = require("confidence_head_with_lc", False, False, True)
        if with_logit and not (confidence and logit):
            raise ValueError("dfly_confidence_head_with_lc needs the confidence head and the logit correction")
        return cls(target_layers=layers, recall=c.compressed_indexer_candidate_topk, mask_token=raw["dfly_mask_token_id"],
                   # The first release omits the FFN width; its tensors have this one.
                   intermediate=positive("intermediate_size", 9216), eps=value("rms_norm_eps", c.rms_norm_eps),
                   fused_rows=3 if fusion == "fuse012" else 1, sample_from_anchor=anchor,
                   correction_width=positive(f"{'logit' if logit else 'hidden'}_correction_intermediate_size", c.hidden_size),
                   logit_rank=rank, logit_slots=slots,
                   confidence_width=c.hidden_size + (rank if with_logit else 0) if confidence else None, depth=depth)


def gate_names(d):
    return ["mtp_fusion.gate", "mtp_fusion.gate1", "mtp_fusion.gate2"][:d.fused_rows]


def tensor_contract(d, c):
    """Name (without ``PREFIX``) -> shape of every BF16 tensor that a proposal reads."""
    h, q, kv, i = c.hidden_size, c.q_lora_rank, c.kv_lora_rank, d.intermediate
    items = {"final_norm.weight": (h,), "mtp_fusion.enorm.weight": (h,), "mtp_fusion.hnorm.weight": (h,),
             "mtp_fusion.eh_proj.weight": (h, 2 * h), **{name: (h,) for name in gate_names(d)}}
    for stage, layer in enumerate(d.target_layers):
        nh, nope, rope, v = c.attention(layer)
        for name, shape in {
            "input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
            "self_attn.q_a_proj.weight": (q, h), "self_attn.q_a_layernorm.weight": (q,),
            "self_attn.q_b_proj.weight": (nh * (nope + rope), q),
            "self_attn.kv_a_proj_with_mqa.weight": (kv + rope, h), "self_attn.kv_a_layernorm.weight": (kv,),
            "self_attn.kv_b_proj.weight": (nh * (nope + v), kv), "self_attn.linear_gate.weight": (nh * v, h),
            "self_attn.o_proj.weight": (h, nh * v), "self_attn.post_proj_norm.weight": (h,),
            "self_attn.learnable_sink_param": (nh,),
            "mlp.gate_proj.weight": (i, h), "mlp.up_proj.weight": (i, h), "mlp.down_proj.weight": (h, i),
        }.items():
            items[f"{stage}.{name}"] = shape
    p, w = ("hidden_correction.", h) if d.logit_rank is None else ("logit_correction.", d.logit_rank)
    items |= {p + "hidden_norm.weight": (h,), p + "embed_norm.weight": (h,),
              p + "gate_proj.weight": (d.correction_width, 2 * h), p + "up_proj.weight": (d.correction_width, 2 * h),
              p + "down_proj.weight": (w, d.correction_width)}
    if d.logit_rank is not None:
        items |= {p + "out_proj.weight": (c.vocab_size, d.logit_rank), p + "slot_scale": (d.logit_slots,)}
    if d.confidence_width is not None:
        items |= {"confidence_head.proj.weight": (1, d.confidence_width), "confidence_head.proj.bias": (1,)}
    return items


def fuse(block, target_hidden, w, d):
    joined = torch.cat((norm(block[0], w["mtp_fusion.enorm.weight"], d.eps),
                        norm(target_hidden, w["mtp_fusion.hnorm.weight"], d.eps)))
    fused = project(joined[None], w, "mtp_fusion.eh_proj")[0]
    out = block.clone()
    for row, gate in zip(range(len(block)), gate_names(d)):
        out[row] += w[gate] * fused
    return out


def attention(x, w, c, d, stage, positions, latents, rope_keys):
    """``latents`` [n, 512] and ``rope_keys`` [n, 64] are the recalled records of the paired target layer."""
    layer = d.target_layers[stage]
    h, nope, rope, vdim = c.attention(layer)
    cos, sin = mrope_phase(positions, rope, c.rope_parameters[SPARSE]["rope_theta"], _section(c, SPARSE))
    _, q, k, v, gate, sink = mla_projections(x, w, c, h, nope, rope, vdim, cos, sin, qa_kva_eps=d.eps)
    past_k, past_v = project(latents, w, "self_attn.kv_b_proj").reshape(len(latents), h, nope + vdim).split([nope, vdim], -1)
    past_k = torch.cat((past_k, rope_keys[:, None].expand(-1, h, -1)), dim=-1)
    q, k, v = q.transpose(0, 1), torch.cat((past_k, k)).transpose(0, 1), torch.cat((past_v, v)).transpose(0, 1)
    future = torch.ones(len(x), len(x), dtype=torch.bool, device=x.device).triu(1)
    score = (q @ k.transpose(-1, -2)) * (nope + rope) ** -.5
    score = score.masked_fill(F.pad(future, (len(latents), 0)), -torch.inf)
    score = torch.cat((score, sink.expand(-1, len(x), -1)), dim=-1)
    out = (score.softmax(-1)[..., :-1] @ v).transpose(0, 1) * gate
    return norm(project(out.flatten(1), w, "self_attn.o_proj"), w["self_attn.post_proj_norm.weight"], d.eps)


def correction(hidden, previous, w, d, prefix):
    joined = torch.cat((norm(hidden, w[prefix + "hidden_norm.weight"], d.eps),
                        norm(previous, w[prefix + "embed_norm.weight"], d.eps)), dim=-1)
    return dense(joined, w, prefix)


def block_hidden(bonus, position, target_hidden, records, w, embed, c, d, rope_delta=0):
    """Final-norm output of every block row. ``records[i]`` is the (latents, rope_keys) pair of draft layer ``i``."""
    tokens = torch.full((d.rows,), d.mask_token, dtype=torch.long, device=target_hidden.device)
    tokens[0] = bonus
    x = fuse(F.embedding(tokens, embed).float(), target_hidden, w, d)
    positions = position + rope_delta + torch.arange(d.rows, device=x.device)
    for stage, (latents, rope_keys) in enumerate(records):
        prefix = f"{stage}."
        local = {name.removeprefix(prefix): tensor for name, tensor in w.items() if name.startswith(prefix)}
        x = x + attention(norm(x, local["input_layernorm.weight"], d.eps), local, c, d, stage, positions, latents, rope_keys)
        x = x + dense(norm(x, local["post_attention_layernorm.weight"], d.eps), local, "mlp.")
    return norm(x, w["final_norm.weight"], d.eps)


def propose(bonus, position, target_hidden, records, w, embed, head, c, d, rope_delta=0):
    """Greedy drafts for the token ``bonus`` at ``position``: tokens, logits and, with its head, acceptance scores."""
    hidden = block_hidden(bonus, position, target_hidden, records, w, embed, c, d, rope_delta)
    hidden = hidden[-d.depth:]
    base = linear(hidden, head) if d.logit_rank is not None else None
    tokens, logits, scores, previous = [], [], [], bonus
    for step in range(d.depth):
        row, last = hidden[step:step + 1], F.embedding(torch.tensor([previous], device=hidden.device), embed).float()
        if d.logit_rank is None:
            row = row + correction(row, last, w, d, "hidden_correction.")
            step_logits, seen = linear(row, head)[0], row
        else:
            low = correction(row, last, w, d, "logit_correction.") * w["logit_correction.slot_scale"][step]
            step_logits = base[step] + linear(low, w["logit_correction.out_proj.weight"])[0]
            seen = torch.cat((row, low), dim=-1) if d.confidence_width != c.hidden_size else row
        if d.confidence_width is not None:
            scores.append(linear(seen, w["confidence_head.proj.weight"], w["confidence_head.proj.bias"]).sigmoid()[0, 0])
        previous = int(step_logits.argmax())
        tokens.append(previous)
        logits.append(step_logits)
    return tokens, torch.stack(logits), torch.stack(scores) if scores else None
