"""Recompute the engine's DFly proposals in F32 and compare the drafted tokens.

The engine writes each proposal's inputs with ``hy4f-golden --resume-at P --resume-dfly2 --dump-dir DIR`` (one GPU, BF16
KV) to ``DIR/P/draft``. ``--snapshot`` is the vendor's checkpoint; only its drafter, embedding and LM head are read.

    python -m families.hy4_flash.dfly_replay --snapshot SNAPSHOT DIR/2048/draft DIR/5000/draft
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from families.hy4_common import configure_f32
from families.hy4_flash import dfly
from families.hy4_flash.model import Config


def bf16(path, columns):
    raw = torch.from_numpy(np.fromfile(path, dtype=np.int16).copy())
    return raw.view(torch.bfloat16).float().reshape(-1, columns)


def recalled(position, most, group):
    """Records recalled with ``position`` committed rows: all, or whole groups and the last row's own as far as filled."""
    return position if position <= most else most - group + (position - 1) % group + 1


def load(directory, c, d):
    """One written proposal: (request, target hidden state, recalled (latents, rope keys) per draft layer)."""
    request = json.loads((directory / "request.json").read_text())
    width = c.kv_lora_rank + c.qk_rope_head_dim
    records = [bf16(directory / f"records.{stage}.bf16", width).split([c.kv_lora_rank, c.qk_rope_head_dim], dim=-1)
               for stage in range(len(d.target_layers))]
    recall = recalled(request["position"], d.recall, c.compressed_indexer_compress_ratio)
    if any(len(latents) != recall for latents, _ in records):
        raise ValueError(f"{directory}: expected {recall} recalled records a layer, got {[len(k) for k, _ in records]}")
    return request, bf16(directory / "hidden.bf16", c.hidden_size)[0], records


def replay(directory, w, embed, head, c, d):
    """(engine's drafts, reference's drafts, per step the reference's logit lead over the engine's token)."""
    request, hidden, records = load(directory, c, d)
    drafts = request["drafts"]
    tokens, logits, _ = dfly.propose(request["bonus"], request["position"], hidden, records, w, embed, head, c, d,
                                     request["rope_delta"])
    return drafts, tokens, [float(row.max() - row[token]) for row, token in zip(logits, drafts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("proposals", type=Path, nargs="+")
    args = parser.parse_args()
    configure_f32()
    raw = json.loads((args.snapshot / "config.json").read_text())
    c = Config.parse(raw)
    d = dfly.Drafter.parse(raw, c)
    shards = json.loads((args.snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(name):
        with safe_open(args.snapshot / shards[name], framework="pt") as shard:
            return shard.get_tensor(name).float()

    same = total = 0
    with torch.no_grad():
        w = {name: tensor(dfly.PREFIX + name) for name in dfly.tensor_contract(d, c)}
        embed, head = tensor("model.embed_tokens.weight"), tensor("lm_head.weight")
        for directory in args.proposals:
            drafts, tokens, leads = replay(directory, w, embed, head, c, d)
            # After the first difference the two sides draft from different tokens.
            equal = next((i for i, (a, b) in enumerate(zip(drafts, tokens)) if a != b), len(drafts))
            same, total = same + equal, total + len(drafts)
            lead = "" if equal == len(drafts) else f"; reference leads the engine's token by {leads[equal]:.4f} there"
            print(f"{directory}: {equal} of {len(drafts)} drafts equal, engine {drafts}, reference {tokens}{lead}")
    print(f"{same} of {total} drafts equal up to the first difference")


if __name__ == "__main__":
    main()
