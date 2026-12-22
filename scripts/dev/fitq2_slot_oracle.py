#!/usr/bin/env python3
"""Compare the engine's FITQ 2.0 slot programs with SparkInfer's references, on a real Qwen4 MoE layer (#1053).

Three steps, all in the dev container with ``--sparkinfer third_party/sparkinfer``:

1. ``prepare`` (CPU): write random rows and routes for one layer of the checkpoint and one package layout.
2. ``cargo test ... fitq2_slot_programs_device -- --ignored`` (GPU): the engine stages the layer and runs every program
   of the layout (``exl3/execution/fitq2_slot_device_tests.rs``).
3. ``check`` (the same kind of GPU): compare with weights decoded from the checkpoint by the CPU references.

- 16 bits, decode and prefill: bit for bit against ``reference_fitq_routed_moe``, the independent A16 routed oracle.
- INT8 decode: bit for bit against the CPU reference of ``fitq2_routed_a8_decode.py``.
- INT8 prefill: SparkInfer's emulator standard (``emulator_compare``). The down projection and the route sum are bit
  for bit from the card's own activations; the activations may differ by one step in at most 2 of 32768 values. It
  runs on the first and last rows, and every row count and capacity must give the same rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

import qwen4_int8_decode_oracle as common
from qwen4_int8_decode_oracle import EXPERTS, HIDDEN, TOPK, Checkpoint, reference, same

EMULATED = 256


def programs(layout: Path) -> dict[str, dict]:
    found = {path.parent.name: json.loads(path.read_text()) for path in layout.glob("m*/v41_exl3.json")}
    return dict(sorted(found.items(), key=lambda item: (item[1]["capacity"], item[0])))


def row_counts(capacity: int) -> list[int]:
    return sorted({rows for rows in (1, 5, capacity // 2 + 1, capacity) if rows <= capacity})


def prepare(out: Path, layout: Path, layer: int, world: int, rank: int) -> None:
    common.fresh(out)
    found = programs(layout)
    most = max(manifest["capacity"] for manifest in found.values())
    generator = torch.Generator().manual_seed(1053)
    x = torch.randn(most, HIDDEN, generator=generator) * torch.exp(torch.randn(most, 1, generator=generator)) * 0.05
    x[:, :128] *= 40.0
    x[3, 128:256] = 0.0
    ids = torch.rand(most, EXPERTS, generator=generator).argsort(dim=1)[:, :TOPK]
    weights = torch.softmax(torch.randn(most, TOPK, generator=generator), dim=-1)
    (out / "x.bin").write_bytes(common.bf16_bytes(x))
    ids.to(torch.int32).numpy().tofile(out / "ids.bin")
    weights.numpy().tofile(out / "weights.bin")
    (out / "case.json").write_text(json.dumps(dict(
        layer=layer, world=world, rank=rank, most=most,
        runs=[[name, row_counts(manifest["capacity"])] for name, manifest in found.items()])))


class Projection(SimpleNamespace):
    """One projection's part of a TP rank in the layout of SparkInfer's ``FitqProjection``, decoded on the CPU."""

    @classmethod
    def load(cls, checkpoint: Checkpoint, stem: str, outputs: slice, inputs: slice):
        record = checkpoint.modules[f"model.language_model.layers.{stem}.weight"]
        n, k = record["shape"]
        part = {name: checkpoint.tensor(key) for name, key in record["parts"].items()}
        ref, code = reference(record["code"]), record["code"]
        streams = part["streams"][inputs.start // 16:inputs.stop // 16, outputs.start // 16:outputs.stop // 16]
        q = ref.untile(ref.decode_codes(streams.astype(np.int64), code)).T
        signs = checkpoint.signs(checkpoint.tensor(checkpoint.modules[record["sign_in"]]["parts"]["bits"]), k)
        half = lambda values, cut: torch.from_numpy(values[cut].astype(np.float16))
        srow = torch.from_numpy(part["s_row"][outputs].astype(np.float32))
        return cls(code=code, q=q.to(torch.uint8), trellis=torch.from_numpy(np.ascontiguousarray(streams).view(np.int16)),
                   suh=half(signs, inputs), svh=half(checkpoint.signs(part["out_signs"], n), outputs), srow=srow,
                   fragments=ref.bf16_fragment(q, code).contiguous().to(torch.float16), scale=ref.engine_scale(srow, code))

    def module(self) -> dict:
        return dict(code=self.code, q=self.q, s_row=self.srow, sign_in=self.suh, sign_out=self.svh)


def read(out: Path, name: str, rows: int, manifest: dict) -> torch.Tensor:
    dtype = torch.float32 if manifest["output_dtype"] == "fp32" else torch.bfloat16
    return common.read(out / f"{name}.m{rows}.out.bin", dtype, (rows, HIDDEN))


def emulate(label, manifest, shift, layer, x, ids, weights, activated, got, window) -> bool:
    from tests.moe import test_fitq_routed_experts as base
    from tests.moe import test_fitq2_slots_ws_a8 as slots
    markers = {name: marker for marker, name in base.FITQ2_NAMES.items()}
    codes = sorted({p.code for side in layer for p in side}, key=markers.get)
    base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS = ([codes.index(p.code) for p in side] for side in layer)
    options = manifest["fitq_ws_a8"]
    intermediate = manifest["intermediate"]
    parts = lambda side: [dict(trellis=p.trellis, srow=p.srow, suh=p.suh, svh=p.svh) for p in side]
    act = activated.reshape(-1, TOPK, activated.shape[-1])[window].reshape(-1, activated.shape[-1])
    problems = []
    rotation = options.get("shared_fc1_rotation", False) or not options["prerotate"]
    for gate in ("fp16", "s10"):  # the manifest does not name the gate row's number format
        record = dict(label=f"{label} gate={gate} rot16={rotation}", act=act, got=got[window].to(torch.bfloat16),
                      x=x[window], ids=ids[window], w=weights[window], gate=parts(layer[0]), up=parts(layer[1]),
                      down=parts(layer[2]), fc1=(), fc2=(), codes=tuple(markers[code] for code in codes),
                      inter=intermediate, top_k=TOPK,
                      kw=dict(gate_mode=gate, rot16_mode=rotation, broadcast_suh=options.get("broadcast_suh", False),
                              accum_shift=shift, accum_bits=options["accum_bits"]))
        try:
            slots.emulator_compare(record, SimpleNamespace(setattr=lambda *_: None))  # the codes are set above
            print(f"{record['label']} rows {window.start}..{window.stop}: meets the emulator standard")
            return True
        except AssertionError as error:
            problems.append(str(error).splitlines()[0])
    print(f"{label} rows {window.start}..{window.stop}: FAILS\n  " + "\n  ".join(problems))
    return False


def check(checkpoint: Checkpoint, out: Path, layout: Path) -> bool:
    from tests.moe import test_fitq_routed_experts as base
    torch.cuda.set_per_process_memory_fraction(0.3)
    case, found = json.loads((out / "case.json").read_text()), programs(layout)
    most, shifts = case["most"], json.loads((out / "shifts.json").read_text())
    width = 512 // case["world"]
    part, whole = slice(case["rank"] * width, (case["rank"] + 1) * width), slice(0, HIDDEN)
    stem = f"{case['layer']}.mlp.experts"
    layer = [[Projection.load(checkpoint, f"{stem}.{e}.{name}_proj", *cut) for e in range(EXPERTS)]
             for name, cut in (("gate", (part, whole)), ("up", (part, whole)), ("down", (whole, part)))]
    codes = "+".join(sorted({p.code for side in layer for p in side}))
    x = common.read(out / "x.bin", torch.bfloat16, (most, HIDDEN))
    ids = torch.from_numpy(np.fromfile(out / "ids.bin", dtype=np.int32)).reshape(most, TOPK)
    weights = torch.from_numpy(np.fromfile(out / "weights.bin", dtype=np.float32)).reshape(most, TOPK)
    print(f"layer {case['layer']} rank {case['rank']}/{case['world']} codes {codes}")

    gpu = [[SimpleNamespace(fragments=p.fragments, scale=p.scale.cuda()) for p in side] for side in layer]
    stack = lambda side, name: torch.stack([getattr(p, name) for p in side]).cuda()
    gate, up, down = layer
    rotations = SimpleNamespace(gate_suh=stack(gate, "suh"), up_suh=stack(up, "suh"), down_svh=stack(down, "svh"),
                                intermediate=torch.cat((stack(gate, "svh"), stack(up, "svh"), stack(down, "suh")), dim=1))
    a16 = base.reference_fitq_routed_moe(x.cuda(), ids.cuda(), weights.cuda(), *gpu, rotations, activation="silu",
                                         swiglu_limit=None, output_dtype=torch.float32, tile_k=64).cpu()
    decode = [m["capacity"] for name, m in found.items() if name.endswith("-a8-decode")]
    if decode:
        rows = max(decode)
        experts = {f"{e}.{name}": side[e].module() for name, side in zip(("gate", "up", "down"), layer) for e in range(EXPERTS)}
        int8 = common.routed_int8(x[:rows].cuda(), ids[:rows].numpy(), weights[:rows].cuda(), experts).cpu()
    good = True
    prefill = {}
    for name, counts in case["runs"]:
        manifest = found[name]
        for rows in counts:
            got = read(out, name, rows, manifest)
            label = f"{name} rows {rows}"
            if name.endswith("-a8"):
                stride = manifest["fitq_ws_a8"]["activated_stride_bytes"]
                activated = torch.from_numpy(np.fromfile(out / f"{name}.m{rows}.activated.bin", dtype=np.uint8))
                prefill[name, rows] = got, activated.reshape(rows * TOPK, stride)
                continue
            want = int8 if name.endswith("-a8-decode") else a16
            good &= same(label, got, want[:rows].to(got.dtype))
    if prefill:
        first = next(key for key in prefill if key[1] >= EMULATED)
        last = max(prefill, key=lambda key: key[1])
        for (name, rows), start in ((first, 0), (last, last[1] - EMULATED)):
            got, activated = prefill[name, rows]
            good &= emulate(f"{name} rows {rows}", found[name], shifts[name], layer, x, ids, weights, activated, got,
                            slice(start, start + EMULATED))
        for (name, rows), (got, activated) in prefill.items():
            good &= same(f"{name} rows {rows} against {last[0]}", got, prefill[last][0][:rows])
            equal = torch.equal(activated, prefill[last][1][:rows * TOPK])
            print(f"{name} rows {rows}: activations {'equal' if equal else 'DIFFER'}")
            good &= equal
    return good


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "check"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True, help="a slot package's layout directory")
    parser.add_argument("--sparkinfer", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    sys.path.insert(0, str(args.sparkinfer))
    if args.step == "prepare":
        prepare(args.out, args.layout, args.layer, args.world, args.rank)
        return 0
    return 0 if check(Checkpoint(args.snapshot), args.out, args.layout) else 1


if __name__ == "__main__":
    raise SystemExit(main())
