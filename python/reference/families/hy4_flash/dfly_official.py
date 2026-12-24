#!/usr/bin/env python3
"""Compare ``dfly.py`` with the vendor's drafter code on a small random model.

The vendor classes run unchanged: SGLang's fusion, corrections, confidence head, layer order and proposal loop, and
Transformers' eager MLA with learned sinks. Only what surrounds them is replaced by plain single-GPU layers. Both sides
get the same recalled KV records, so the choice of the recalled positions is not part of this comparison.

    dfly_official.py --sglang CHECKOUT --transformers CHECKOUT
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Callable, Iterable, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from families.hy4_common import SPARSE, configure_f32
from families.hy4_flash import dfly
from families.hy4_flash.model import Config, mrope_phase, _section
import layer_major

SGLANG_REVISION = "fcde9ef1921cc97766d78ec0750712a6bb995dc8"  # PR 61121
TRANSFORMERS_REVISION = "aac86b4686cb8d29465a21ff9fb40c3c08b82098"  # PR 50903
SOURCES = {
    "draft": ("sglang", "python/sglang/srt/models/hunyuan_v4_dfly.py", "5ef8413d1a770dbcf91ef6d9a0307a28d06d7a71c8f7c2338b9bc260d77ae252"),
    "flash": ("sglang", "python/sglang/srt/models/hunyuan_v4_flash_dfly.py", "b31b16ae36546a776c371285a8e86e3406a3b63674cf72f8b678c5477b061b4d"),
    "target": ("transformers", "src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py", "53305da1cedd8c34391af6832b7773f98cb8ccfd9febe83f484ba523de581075"),
}
NEW = {"dfly_enable_logit_correction": True, "dfly_enable_hidden_correction": False, "dfly_logit_correction_rank": 8,
       "dfly_logit_correction_intermediate_size": 48, "dfly_logit_correction_num_slots": 7, "dfly_mtp_fusion": "fuse012",
       "dfly_use_mtp_fuse012": True, "dfly_sample_from_anchor": True, "dfly_block_size": 8,
       "dfly_enable_confidence_head": True, "dfly_confidence_head_with_lc": True}
OLD = {"dfly_enable_hidden_correction": True, "dfly_mtp_fusion": "slot0", "speculative_config": {"num_speculative_tokens": 5}}


def tiny_config(release):
    """Both releases' drafter settings over a target of 32 hidden units."""
    rope = {"rope_type": "default", "mrope_interleaved": True, "rope_theta": 1e7, "mrope_section": [2, 1, 1]}
    text = dict(hidden_act="silu", attention_bias=False, enable_ihc=True, use_mla=True, gated_mla=True,
                enable_lm_head_fp32=True, moe_router_enable_expert_bias=True, moe_router_use_sigmoid=True,
                compressed_indexer_key_pooling="gated", compressed_indexer_skip_fine_select=True,
                dsa_skip_attn_post_norm=False, num_hidden_layers=3, layer_types=[SPARSE] * 3,
                mlp_layer_types=["dense"] * 3, rope_parameters={SPARSE: rope}, hidden_size=32, vocab_size=96,
                q_lora_rank=24, kv_lora_rank=16, num_attention_heads=4, qk_nope_head_dim=8, qk_rope_head_dim=8,
                v_head_dim=12, compressed_indexer_candidate_topk=12, compressed_indexer_compress_ratio=4, rms_norm_eps=1e-5, engram_pad_id=0)
    raw = dict(model_type="hy_v4_flash", text_config=text, image_token_id=94, video_token_id=95,
               dfly_num_hidden_layers=2, dfly_target_kv_layers=[1, 2], dfly_target_index_layer=[1, 2],
               dfly_target_index_topk=12, dfly_mask_token_id=93, dfly_context_local_window=None,
               dfly_intermediate_size=40, **release)
    return raw, Config.parse(raw)


def tiny_model(c, d, seed):
    """Random weights and one request's inputs: (weights, embedding, head, target hidden state, recalled records)."""
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=generator).bfloat16().float()

    w = {}
    for name, shape in dfly.tensor_contract(d, c).items():
        w[name] = rand(*shape) * (.5 if len(shape) == 1 else shape[-1] ** -.5)
        if "norm" in name:
            w[name] = 1 + .2 * w[name]
    records = [(rand(d.recall, c.kv_lora_rank), rand(d.recall, c.qk_rope_head_dim)) for _ in d.target_layers]
    return w, rand(c.vocab_size, c.hidden_size), rand(c.vocab_size, c.hidden_size), rand(c.hidden_size), records


class Linear(nn.Module):
    """One GPU's share of any vendor linear layer; a list of outputs is one merged weight."""

    def __init__(self, inputs, outputs, **_):
        super().__init__()
        self.output_size_per_partition = sum(outputs) if isinstance(outputs, list) else outputs
        self.weight = nn.Parameter(torch.empty(self.output_size_per_partition, inputs))
        self.tp_group = self.quant_method = None

    def forward(self, x):
        return F.linear(x, self.weight), None


class Merged(Linear):
    pass


class SiluAndMul(nn.Module):
    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up


def vendor(source, wanted, namespace):
    """Execute only the named definitions of a vendor file."""
    body = [node for node in ast.parse(source).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
    if {node.name for node in body} != set(wanted):
        raise ValueError(f"vendor source lacks {set(wanted) - {node.name for node in body}}")
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(future + body, []), "<vendor>", "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in wanted})


def load_vendor(roots):
    text = {}
    for key, (root, path, digest) in SOURCES.items():
        if layer_major.digest(roots[root] / path) != digest:
            raise ValueError(f"not the pinned vendor source: {path}")
        text[key] = (roots[root] / path).read_text()

    def same(*_, **__):
        return lambda function: function

    target = vendor(text["target"], ["HYV4FlashRMSNorm", "rotate_half", "apply_rotary_pos_emb", "repeat_kv",
                                     "eager_attention_forward", "HYV4FlashAttention"], {
        "torch": torch, "nn": nn, "F": F, "Callable": Callable, "deprecate_kwarg": same,
        "conditional_kv_expansion": lambda function: function, "use_kernel_func_from_hub": same, "use_kernel_forward_from_hub": same,
        "ALL_ATTENTION_FUNCTIONS": SimpleNamespace(get_interface=lambda _, eager: eager)})
    shared = {"torch": torch, "nn": nn, "F": F, "Optional": Optional, "Tuple": Tuple, "Iterable": Iterable,
              "RMSNorm": target.HYV4FlashRMSNorm, "ReplicatedLinear": Linear, "ColumnParallelLinear": Linear,
              "RowParallelLinear": Linear, "MergedColumnParallelLinear": Merged, "SiluAndMul": SiluAndMul,
              "CompressedTensorsLinearMethod": (), "BumpAllocator": lambda **_: None,
              "get_parallel": lambda: SimpleNamespace(
                  tp_size=1, tp_rank=0, tp_group=SimpleNamespace(world_size=1, rank=0)),
              "get_attn_tp_context": lambda: SimpleNamespace(set_attn_inputs=lambda _: None),
              "AttentionInputs": lambda *_: None}
    draft = vendor(text["draft"], ["HYV4DFlyFusion", "HYV4DFlyHiddenCorrection", "HYV4DFlyLogitCorrection",
                                   "HYV4DFlyConfidenceHead", "_lm_head_shard_range", "_use_fp32_draft_lm_head",
                                   "DFlyDraftModel"], shared)
    flash = vendor(text["flash"], ["HYV4FlashDFlyLayer", "HYV4FlashDFly"], {**shared, **vars(draft),
                                                                           "DFlyDecoderLayer": nn.Module})
    return target, draft, flash


class Records:
    """The target layer's recalled records in front of the block's own, as a Transformers cache."""

    def __init__(self, latents, rope_keys):
        self.past = latents[None, None], rope_keys[None, None]

    def update(self, latents, rope_keys, _layer, **_):
        return tuple(torch.cat(pair, dim=2) for pair in zip(self.past, (latents, rope_keys)))


def fill(module, w, prefix):
    state = {}
    for name in module.state_dict():
        if name == "gate_up_proj.weight":
            state[name] = torch.cat((w[prefix + "gate_proj.weight"], w[prefix + "up_proj.weight"]))
        else:
            state[name] = w[prefix + {"sinks": "learnable_sink_param", "gate_proj.weight": "linear_gate.weight"}.get(name, name)]
    module.load_state_dict(state)
    return module


def vendor_propose(code, c, d, bonus, position, w, embed, head, target_hidden, records):
    target, draft, flash = code
    norm = target.HYV4FlashRMSNorm
    config = SimpleNamespace(hidden_size=c.hidden_size, rms_norm_eps=d.eps, vocab_size=c.vocab_size)
    positions = position + torch.arange(d.rows)
    phases = [phase[:, 0][None] for phase in mrope_phase(positions, c.qk_rope_head_dim,
                                                         c.rope_parameters[SPARSE]["rope_theta"], _section(c, SPARSE))]
    # The vendor repeats the first half of the phases in pairs, mrope_phase returns the pairs.
    phases = [torch.cat((phase[..., ::2], phase[..., ::2]), dim=-1) for phase in phases]
    mask = torch.zeros(d.rows, d.recall + d.rows)
    mask[:, d.recall:] = torch.full((d.rows, d.rows), torch.finfo(torch.float32).min).triu(1)

    def layer(stage):
        settings = SimpleNamespace(**c.text, num_key_value_heads=c.num_attention_heads, attention_dropout=0.,
                                   learnable_sink_init=0., _attn_implementation="eager")
        settings.layer_types, settings.rms_norm_eps, settings.per_layer_config = ["external"], d.eps, [settings]
        attention = fill(target.HYV4FlashAttention(settings, 0), w, f"{stage}.self_attn.").eval()
        parts = {name: norm(c.hidden_size, d.eps) for name in ("input_layernorm", "post_attention_layernorm")}
        for name, module in parts.items():
            fill(module, w, f"{stage}.{name}.")
        post = fill(norm(c.hidden_size, d.eps), w, f"{stage}.self_attn.post_proj_norm.")

        def attend(_positions, x, _batch, _allocator):
            return post(attention(x[None], phases, mask, cache=Records(*records[stage]))[0][0])

        def mlp(x, p=f"{stage}.mlp."):
            up = F.silu(F.linear(x, w[p + "gate_proj.weight"])) * F.linear(x, w[p + "up_proj.weight"])
            return F.linear(up, w[p + "down_proj.weight"])

        view = SimpleNamespace(self_attn=SimpleNamespace(prepare_qkv_latent=None), _attend=attend, mlp=mlp, **parts)
        return lambda *args: flash.HYV4FlashDFlyLayer.forward(view, *args)

    model = flash.HYV4FlashDFly.__new__(flash.HYV4FlashDFly)
    nn.Module.__init__(model)
    model.config, model.confidence_head_with_lc = config, d.confidence_width not in (None, c.hidden_size)
    model.dfly_config = SimpleNamespace(spec=SimpleNamespace(
        sample_from_anchor=d.sample_from_anchor, num_speculative_tokens=d.depth, enable_lm_head_fp32=True, has_own_lm_head=False))
    model.__dict__["layers"] = [layer(stage) for stage in range(len(records))]
    model.__dict__["embed_tokens"] = lambda ids: F.embedding(ids, embed)
    model.lm_head = Linear(c.hidden_size, c.vocab_size)
    model.lm_head.load_state_dict({"weight": head})
    model.norm = fill(norm(c.hidden_size, d.eps), w, "final_norm.")
    model.mtp_fusion = fill(draft.HYV4DFlyFusion(config, mode="fuse012" if d.fused_rows == 3 else "slot0"), w, "mtp_fusion.")
    model.hidden_correction = model.logit_correction = model.confidence_head = None
    if d.logit_rank is None:
        model.hidden_correction = fill(draft.HYV4DFlyHiddenCorrection(config, d.correction_width), w, "hidden_correction.")
    else:
        model.logit_correction = fill(draft.HYV4DFlyLogitCorrection(
            config, rank=d.logit_rank, intermediate_size=d.correction_width, num_slots=d.logit_slots), w, "logit_correction.")
    if d.confidence_width is not None:
        model.confidence_head = fill(draft.HYV4DFlyConfidenceHead(d.confidence_width), w, "confidence_head.")
    logits, argmax = [], model._argmax_vocab_shard
    model._argmax_vocab_shard = lambda values, **kw: (logits.append(values[0].clone()), argmax(values, **kw))[1]
    scores = torch.zeros(1, d.depth) if d.confidence_width is not None else None
    block = torch.full((1, d.rows), d.mask_token)
    block[0, 0] = bonus
    tokens = model.propose(block, positions, target_hidden[None], None, confidence_out=scores)
    return tokens[0].tolist(), torch.stack(logits), scores if scores is None else scores[0]


def compare(code, release, seeds=range(32)):
    raw, c = tiny_config(release)
    d = dfly.Drafter.parse(raw, c)
    worst, distinct = 0., set()
    for seed in seeds:
        w, embed, head, hidden, records = tiny_model(c, d, seed)
        bonus, position = 7 + seed, 40 + 3 * seed
        ours = dfly.propose(bonus, position, hidden, records, w, embed, head, c, d)
        theirs = vendor_propose(code, c, d, bonus, position, w, embed, head, hidden, records)
        if ours[0] != theirs[0]:
            raise AssertionError(f"seed {seed}: tokens differ: {ours[0]} and {theirs[0]}")
        for a, b in zip(ours[1:], theirs[1:]):
            if (a is None) != (b is None):
                raise AssertionError(f"seed {seed}: only one side has confidence scores")
            if a is not None:
                worst = max(worst, ((a - b).norm() / b.norm()).item())
        distinct.update(ours[0])
    return worst, len(distinct), d


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sglang", type=Path, required=True)
    parser.add_argument("--transformers", type=Path, required=True)
    args = parser.parse_args()
    configure_f32()
    with torch.no_grad():
        code = load_vendor(vars(args))
        for name, release in (("Hy4-flash", OLD), ("Hy4.1-flash", NEW)):
            worst, distinct, d = compare(code, release)
            print(f"{name}: {d.depth} drafts from {d.rows} rows, 32 random models: tokens equal ({distinct} different ones), "
                  f"largest relative logit or score difference {worst:.2e}")
            if worst > 1e-5:
                raise SystemExit("the reference differs from the vendor code")


if __name__ == "__main__":
    main()
