#!/usr/bin/env python3
"""Same-format oracles for the Ling #505 routed-expert owner hardware gates.

Writes one safetensors file the ignored owner tests read
(``CUTEAFD_LING_ORACLE``): the 128 authentic L1b (#514) rows of layers 63
(once0), 64 and 71 (post10) and, per layer, the oracle of each owner's output on
exactly those rows. No reference math lives here: every value comes from the
SparkInfer fork's Ling #505 kernel-oracle helpers (``--fork``, a tree with
``tests/integration/_ling505_oracle.py``):

* ``rows/<layer>/{x,ids,weights}``: ``authentic_rows(inputs, layer, 128)``.
* ``fp8/<layer>/out`` (BF16): the FP8 chain oracle of
  ``test_ling505_fp8_clamp_gpu`` (F64 blockwise E4M3 x scale, the kernel's
  storage roundings, slot-order FP32 combine rounded once to BF16).
* ``exl3/<layer>/w<width>r<rank>`` (F64): the top-8 weighted sum of the
  unrounded F64 MUL1 expert forward of ``_exl3_mul1_reference`` restricted to
  intermediate columns ``[rank * width, (rank + 1) * width)``: the routed partial
  that TP rank's owner replies with (``output_e2e`` of the EXL3 kernel oracle).

Runs on CPU (PyTorch in the dev container); reads only the experts the rows route to.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROWS = 128
SLICES = ((1280, 0), (640, 0), (640, 1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fork", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--fp8-snapshot", type=Path)
    parser.add_argument("--k4-snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from cpu_reference import disable_thp
    disable_thp()
    sys.path.insert(0, str(args.fork))
    import torch
    from safetensors.torch import save_file

    oracle = importlib.import_module("tests.integration._ling505_oracle")
    tensors: dict[str, torch.Tensor] = {}
    rows = {}
    for layer in sorted(oracle.LAYERS):
        x, ids, w, provenance = oracle.authentic_rows(args.inputs, layer, ROWS)
        rows[layer] = (x, ids, w)
        tensors[f"rows/{layer}/x"] = x
        tensors[f"rows/{layer}/ids"] = ids
        tensors[f"rows/{layer}/weights"] = w
        print(f"layer {layer} ({oracle.LAYERS[layer]}): rows {provenance}", flush=True)

    if args.fp8_snapshot:
        fp8 = importlib.import_module("tests.integration.test_ling505_fp8_clamp_gpu")
        shards = fp8._Shards(args.fp8_snapshot)
        for layer, (x, ids, w) in rows.items():
            experts = sorted(set(ids.flatten().tolist()))
            planes = [dict() for _ in range(6)]
            for expert in experts:
                stem = f"model.layers.{layer}.mlp.experts.{expert}"
                for index, (proj, shape, dtype) in enumerate((
                        ("gate_proj", (fp8.INTER, fp8.HIDDEN), None), ("up_proj", (fp8.INTER, fp8.HIDDEN), None),
                        ("down_proj", (fp8.HIDDEN, fp8.INTER), None))):
                    weight = torch.empty(shape, dtype=torch.float8_e4m3fn)
                    scale = torch.empty((shape[0] // 128, shape[1] // 128), dtype=torch.float32)
                    shards.read_into(f"{stem}.{proj}.weight", weight)
                    shards.read_into(f"{stem}.{proj}.weight_scale_inv", scale)
                    planes[2 * index][expert], planes[2 * index + 1][expert] = weight, scale
            weights = tuple(planes)
            limit = fp8._limit_of(layer)
            act_limit = None if limit == 0.0 else limit
            gate_o, up_o, _, pairs_expert = fp8._chain_oracle(limit, weights, x, ids, w)
            gate_r = oracle.round_f64(gate_o, torch.bfloat16)
            up_r = oracle.round_f64(up_o, torch.bfloat16)
            act = oracle.round_f64(oracle.silu_reference(gate_r, up_r, act_limit), torch.bfloat16)
            y = oracle.round_f64(fp8._fc2(act, pairs_expert, weights), torch.bfloat16)
            tensors[f"fp8/{layer}/out"] = fp8._combine(y, w).contiguous()
            print(f"fp8 layer {layer}: {len(experts)} experts, limit {limit}", flush=True)

    if args.k4_snapshot:
        reference = importlib.import_module("tests.integration._exl3_mul1_reference")
        index = json.loads((args.k4_snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        limit_of = {"once0": None, "post10": 10.0}
        for layer, (x, ids, w) in rows.items():
            flat = ids.reshape(-1).long()
            pairs = {piece: torch.zeros(ROWS * 8, 4096, dtype=torch.float64) for piece in SLICES}
            limit = limit_of[oracle.LAYERS[layer]]
            for expert in sorted(set(flat.tolist())):
                names = [f"model.layers.{layer}.mlp.experts.{expert}.{p}.{s}" for p in ("gate_proj", "up_proj", "down_proj")
                         for s in ("trellis", "suh", "svh", "mul1")]
                loaded = {}
                for file in sorted({index[name] for name in names}):
                    loaded.update(oracle.read_safetensors(args.k4_snapshot / file, [n for n in names if index[n] == file]))
                stem = f"model.layers.{layer}.mlp.experts.{expert}."
                full = reference.Expert.from_checkpoint({name[len(stem):]: value for name, value in loaded.items()})
                routes = (flat == expert).nonzero().flatten()
                tokens = routes // 8
                for width, rank in SLICES:
                    piece = full.slice(rank * width, (rank + 1) * width)
                    pairs[(width, rank)][routes] = piece.forward(x[tokens], limit)
            for (width, rank), pair in pairs.items():
                tensors[f"exl3/{layer}/w{width}r{rank}"] = (
                    pair.reshape(ROWS, 8, 4096) * w.double()[:, :, None]).sum(1).contiguous()
            print(f"exl3 layer {layer}: limit {limit}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    print(f"wrote {len(tensors)} tensors to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
