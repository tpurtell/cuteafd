#!/usr/bin/env python3
"""LiquidAI/LFM3-1.7B-DFlash2 against the official LFM3 module, stage by stage.

The official BF16 target (families/lfm3/model.py) generates greedily from each
prompt; forward hooks on its decoder layers give the drafter's taps (the output
of layer i for every i in target_layer_ids, the residual after its FFN, as
lfm3-metal's residual(..., tap_i) takes them). The drafter is the shared
DFlash2 oracle (families/glm5/dflash2/reference.py) in the checkpoint's native
layout: at every anchor position p of the generated text the context holds the
taps of positions 0..p-1 and the block is [tokens[p], pad x 15] at p..p+15.

Writes per prompt i (anchors at --stride over the generated positions):
  tokens-i.bin    i32 [T]                 prompt + generated tokens
  taps-i.bin      bf16 [T, 5 * hidden]    target layer outputs, concatenated
  fused-i.bin     bf16 [T, hidden]        hidden_norm(fc(taps))
  hidden-i.bin    bf16 [N, 16, hidden]    final-norm block output per anchor
  drafts-i.bin    i32 [N, 15]             greedy selector path per anchor
  meta.json       anchors, accepted prefix per anchor against the target's own
                  continuation, means, source pins

--ablate runs the same anchors with one reading changed at a time (tap layer
off by one either way, rotate-half RoPE, gate/up swapped, no dynamic kernel,
unary argmax without the selector): a reading that is wrong shows as a lower
mean accepted prefix. window-N keeps only the last N context rows, the
engine's drafter ring. Every run also drafts with the engine's weight order
(each head's even q/k rows first, then the odd, under rotate-half RoPE) and
fails if a draft differs from the checkpoint's own order.

  scripts/build/cuteafd-dev.sh cpu -- python3 -m cpu_reference -u \
    /workspace/cuteafd/python/reference/families/lfm3/dflash2.py \
    --draft SNAP --target SNAP --prompts FILE.jsonl --out DIR --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from families.glm5.dflash2 import reference as dflash2  # noqa: E402
from families.lfm3.model import REVISION as TARGET_REVISION, greedy_ids, load_model  # noqa: E402
from reference_precision import configure_reference_precision  # noqa: E402

CHECKPOINT = "LiquidAI/LFM3-1.7B-DFlash2"
REVISION = "2e5428869729d8afd7824b06d88c531d06593a92"
SOURCE_HASHES = {
    "config.json": "606d41e0c076ed9629abe7021c0677f344a1591a854ea6c7577feb6fae27f87b",
    "model.safetensors": "1270d95484a5bdc4c241007403c93e801882736e82ac27c4048f21749aea2ce8",
}
# Liquid4All/lfm3-metal, the engine the model card names: lfm.py (GGUF names back to the checkpoint's),
# lfm.mm (draft, draft_block, residual's taps) and lfm.metal (draft_ctx_kv, draft_rope, add_conv_norm,
# the "_conv" epilogue, df2_top, df2_lattice) are what this reading was checked against.
LFM3_METAL_REVISION = "2ac2333bb1f6509d193813f2d3620618c7a16dfc"


def verify_source(snapshot: Path) -> None:
    if snapshot.name != REVISION:
        raise ValueError(f"LFM3 DFlash2 reference needs the official {REVISION} snapshot")
    for name, expected in SOURCE_HASHES.items():
        with (snapshot / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"drafter snapshot hash mismatch for {name}")


def target_run(model, prompt: list[int], generate: int, taps: list[int]):
    """Greedy continuation, then one full-sequence forward for the tap rows of every position."""
    tokens = prompt + greedy_ids(model, prompt, generate)
    rows: dict[int, torch.Tensor] = {}
    hooks = [model.model.layers[i].register_forward_hook(
        lambda _m, _a, out, i=i: rows.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[0]))
        for i in taps]
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([tokens], device=model.device), use_cache=False).logits[0]
    for h in hooks:
        h.remove()
    # Position p's taps depend on tokens[..p] only, so the cached greedy text stays the truth the drafts are scored on.
    agree = int((logits[len(prompt) - 1:-1].argmax(-1).cpu() == torch.tensor(tokens[len(prompt):])).sum())
    return tokens, torch.cat([rows[i] for i in taps], -1).to(torch.bfloat16), agree


ABLATIONS = ("taps-1", "taps+1", "rope-neox", "gate-up-swapped", "static-conv", "unary-argmax", "window-2048", "window-256")
# The engine's loading: each head's even q/k rows and norm entries first, then the odd, under rotate-half RoPE.
# The same network as the reference, so it runs with it and must draft the same tokens.
ENGINE_ROPE = "rope-rows-reordered"


def ablated(drafter: dflash2.Drafter, name: str) -> dflash2.Drafter:
    import copy

    d = copy.copy(drafter)
    d.w = dict(drafter.w)
    if name == ENGINE_ROPE:
        d.rope = dflash2.rope
        dim = d.head_dim
        order = torch.cat([torch.arange(0, dim, 2), torch.arange(1, dim, 2)])
        for k in [k for k in d.w if k.endswith(("self_attn.q_proj.weight", "self_attn.k_proj.weight"))]:
            w = d.w[k]
            d.w[k] = w.view(-1, dim, w.shape[-1])[:, order].reshape(w.shape)
        for k in [k for k in d.w if k.endswith(("self_attn.q_norm.weight", "self_attn.k_norm.weight"))]:
            d.w[k] = d.w[k][order]
    elif name == "rope-neox":
        d.rope = dflash2.rope
    elif name == "gate-up-swapped":
        for k in [k for k in d.w if k.endswith("mlp.gate_proj.weight")]:
            up = k.replace("gate_proj", "up_proj")
            d.w[k], d.w[up] = d.w[up], d.w[k]
    elif name == "static-conv":
        for k in [k for k in d.w if k.endswith("kernel_projection.weight")]:
            d.w[k] = torch.zeros_like(d.w[k])
    elif name == "unary-argmax":
        d.w["candidate_selector.hidden_projection.weight"] = torch.zeros_like(
            d.w["candidate_selector.hidden_projection.weight"])
    return d


def accepted(drafts: list[int], truth: list[int]) -> int:
    return next((i for i, (d, t) in enumerate(zip(drafts, truth)) if d != t), min(len(drafts), len(truth)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON lines of {\"messages\": [...]}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generate", type=int, default=192)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--f32", action="store_true", help="BF16 checkpoints, IEEE F32 forwards (CPU)")
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    verify_source(args.draft)
    precision = configure_reference_precision()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.target), local_files_only=True, trust_remote_code=True)
    model = load_model(args.target, args.device)
    drafter = dflash2.Drafter(args.draft, args.target, args.device)
    if args.f32:
        model = model.float()
        drafter.w = {k: v.float() for k, v in drafter.w.items()}
        drafter.embed, drafter.lm_head = drafter.embed.float(), drafter.lm_head.float()
    variants = {"reference": drafter, ENGINE_ROPE: ablated(drafter, ENGINE_ROPE)}
    if args.ablate:
        variants.update({name: ablated(drafter, name) for name in ABLATIONS})
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    block = drafter.block
    results, totals = [], {name: [] for name in variants}
    for index, prompt in enumerate(prompts):
        ids = list(tokenizer.apply_chat_template(prompt["messages"], add_generation_prompt=True, tokenize=True,
                                                 return_dict=False))
        tap_sets = {0: drafter.taps}
        if args.ablate:
            tap_sets[-1] = [i - 1 for i in drafter.taps]
            tap_sets[1] = [i + 1 for i in drafter.taps]
        taps = {}
        for shift, layer_ids in tap_sets.items():
            tokens, taps[shift], agree = target_run(model, ids, args.generate, layer_ids)
        anchors = list(range(len(ids), len(tokens) - 1, args.stride))
        entry = {"prompt": index, "prompt_tokens": len(ids), "tokens": len(tokens), "anchors": anchors,
                 "full_forward_agrees": agree, "accepted": {}}
        with torch.inference_mode():
            for name, d in variants.items():
                rows = taps[{"taps-1": -1, "taps+1": 1}.get(name, 0)].to(d.w["fc.weight"].dtype)
                ctx = d.context(rows, torch.arange(len(tokens), device=args.device))
                drafts, hidden = [], []
                for p in anchors:
                    first = max(0, p - int(name.split("-")[1])) if name.startswith("window-") else 0
                    h = d.body(tokens[p], p, [(k[first:p], v[first:p]) for k, v in ctx])
                    drafts.append(d.select(tokens[p], h)[0])
                    hidden.append(h.to(torch.bfloat16).cpu())
                lengths = [accepted(t, tokens[p + 1:p + block]) for t, p in zip(drafts, anchors)]
                if name == "reference":
                    reference_drafts = drafts
                elif name == ENGINE_ROPE and drafts != reference_drafts:
                    raise ValueError(f"prompt {index}: reordered q/k rows under rotate-half RoPE draft other tokens")
                entry["accepted"][name] = lengths
                totals[name].extend(lengths)
                if name == "reference":
                    torch.tensor(tokens, dtype=torch.int32).numpy().tofile(args.out / f"tokens-{index}.bin")
                    taps[0].cpu().view(torch.int16).numpy().tofile(args.out / f"taps-{index}.bin")
                    fused = dflash2.rms(torch.nn.functional.linear(rows, d.w["fc.weight"]), d.w["hidden_norm.weight"], d.eps)
                    fused.to(torch.bfloat16).cpu().view(torch.int16).numpy().tofile(args.out / f"fused-{index}.bin")
                    torch.stack(hidden).view(torch.int16).numpy().tofile(args.out / f"hidden-{index}.bin")
                    torch.tensor(drafts, dtype=torch.int32).numpy().tofile(args.out / f"drafts-{index}.bin")
                print(f"prompt {index} {name}: {len(anchors)} anchors, mean accepted {sum(lengths) / max(1, len(lengths)):.2f}",
                      flush=True)
        results.append(entry)
    means = {name: sum(v) / max(1, len(v)) for name, v in totals.items()}
    (args.out / "meta.json").write_text(json.dumps({
        "drafter": CHECKPOINT, "drafter_revision": REVISION, "target_revision": TARGET_REVISION,
        "lfm3_metal_revision": LFM3_METAL_REVISION, "arithmetic": "f32" if args.f32 else "bf16",
        "precision": precision, "torch": torch.__version__, "block": block, "mask": drafter.mask,
        "taps": drafter.taps, "generate": args.generate, "stride": args.stride,
        "mean_accepted": means, "prompts": results}, indent=1))
    for name, mean in means.items():
        print(f"{name}: mean accepted prefix {mean:.3f} of {block - 1} over {len(totals[name])} anchors")


if __name__ == "__main__":
    main()
