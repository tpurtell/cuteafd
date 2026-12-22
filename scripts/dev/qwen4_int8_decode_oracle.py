#!/usr/bin/env python3
"""Compare the engine's FITQ 2.0 INT8 decode of a Qwen4 MoE checkpoint with SparkInfer's CPU reference (#1057).

Three steps, all in the dev container with ``--sparkinfer third_party/sparkinfer``:

1. ``prepare`` (CPU): write random inputs and routes, and decode the experts they reach.
2. ``cargo test ... int8_decode_device -- --ignored`` (GPU): the engine runs them with its own programs and buffers
   (``fitq2_int8_decode_qualification.rs``).
3. ``check`` (CPU; the routed part needs an SM120 or SM121 GPU for a few seconds): compare bit for bit.

The INT8 GEMMs come from ``tests/_reference/fitq2_a8_decode.py`` and ``fitq2_routed_a8_decode.py``, on codes decoded
from the checkpoint. The routed rotations, activation and route sum are the A16 oracle's helpers, as in SparkInfer's own
``tests/moe/test_fitq2_routed_a8_decode.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROWS = (1, 2, 5, 16, 17, 33, 64)
MOST = max(ROWS)
HIDDEN, EXPERTS, TOPK = 2048, 256, 8
STEMS = {"qkv": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z", "out": "linear_attn.out_proj",
         "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
         "index_qk": "self_attn.indexer.index_qk_proj", "o": "self_attn.o_proj",
         "shared.gate": "mlp.shared_expert.gate_proj", "shared.up": "mlp.shared_expert.up_proj",
         "shared.down": "mlp.shared_expert.down_proj"}


def reference(code: str):
    """SparkInfer's CPU reference of a code: ``fitq2_lowbit`` below 2 bits, ``fitq2_trellis`` from 2 bits up."""
    from tests._reference import fitq2_lowbit, fitq2_trellis
    return fitq2_lowbit if code in fitq2_lowbit.CODES else fitq2_trellis


class Checkpoint:
    def __init__(self, snapshot: Path):
        from safetensors import safe_open
        self.modules = json.loads((snapshot / "fitq_manifest.json").read_text())["tensors"]
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        self._file = lambda key: safe_open(snapshot / index[key], "np")
        self._open = {}
        self._index = index

    def tensor(self, key: str) -> np.ndarray:
        name = self._index[key]
        if name not in self._open:
            self._open[name] = self._file(key)
        return self._open[name].get_tensor(key)

    def signs(self, words: np.ndarray, count: int) -> np.ndarray:
        """Packed sign words, LSB first, bit 1 = multiply by -1."""
        return np.where(np.unpackbits(words.astype("<u4").view(np.uint8), bitorder="little")[:count] == 1, -1.0, 1.0)

    def module(self, stem: str):
        """``(code, q [K, N] unsigned, s_row [N], input signs [K], output signs [N])``."""
        name = f"model.language_model.layers.{stem}.weight"
        record = self.modules[name]
        ref = reference(record["code"])
        n, k = record["shape"]
        parts = {part: self.tensor(key) for part, key in record["parts"].items()}
        q = ref.untile(ref.decode_codes(parts["streams"].astype(np.int64), record["code"])).T
        sign_in = self.tensor(self.modules[record["sign_in"]]["parts"]["bits"])
        return record["code"], q, parts["s_row"], self.signs(sign_in, k), self.signs(parts["out_signs"], n)


def bf16_bytes(x: torch.Tensor) -> bytes:
    return x.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def read(path: Path, dtype, shape) -> torch.Tensor:
    data = np.fromfile(path, dtype=np.int16 if dtype == torch.bfloat16 else np.float32)
    x = torch.from_numpy(data)
    return (x.view(torch.bfloat16) if dtype == torch.bfloat16 else x).reshape(shape)


def rows_of(generator, k: int, scale: float) -> torch.Tensor:
    """Heavy-tailed rows with one large and one zero block, as SparkInfer's test draws them."""
    x = torch.randn(MOST, k, generator=generator) * torch.exp(torch.randn(MOST, 1, generator=generator)) * scale
    x[:, :128] *= 40.0
    x[3, 128:256] = 0.0
    return x


def fresh(out: Path) -> None:
    """An empty case folder: files of an earlier run, engine outputs above all, must not be compared."""
    if out.exists() and any(out.iterdir()) and not (out / "case.json").is_file():
        raise SystemExit(f"{out} is not a case folder; choose another")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)


def prepare(checkpoint: Checkpoint, out: Path, dense, routed) -> None:
    fresh(out)
    generator = torch.Generator().manual_seed(1057)
    for k in sorted({checkpoint.modules[f"model.language_model.layers.{layer}.{STEMS[name]}.weight"]["shape"][1]
                     for layer, name in dense}):
        (out / f"dense.k{k}.x.bin").write_bytes(bf16_bytes(rows_of(generator, k, 1.0)))
    for layer in routed:
        ids = torch.stack([torch.randperm(EXPERTS, generator=generator)[:TOPK] for _ in range(MOST)])
        weights = torch.softmax(torch.randn(MOST, TOPK, generator=generator), dim=-1)
        (out / f"routed.{layer}.x.bin").write_bytes(bf16_bytes(rows_of(generator, HIDDEN, 0.05)))
        ids.to(torch.int32).numpy().tofile(out / f"routed.{layer}.ids.bin")
        weights.numpy().tofile(out / f"routed.{layer}.weights.bin")
        experts = {}
        for expert in sorted(set(ids.flatten().tolist())):
            for projection in ("gate", "up", "down"):
                code, q, s_row, sign_in, sign_out = checkpoint.module(f"{layer}.mlp.experts.{expert}.{projection}_proj")
                experts[f"{expert}.{projection}"] = dict(code=code, q=q.to(torch.uint8), s_row=torch.from_numpy(s_row),
                                                         sign_in=torch.from_numpy(sign_in), sign_out=torch.from_numpy(sign_out))
        torch.save(experts, out / f"routed.{layer}.experts.pt")
    (out / "case.json").write_text(json.dumps(dict(rows=ROWS, dense=dense, routed=routed)))


def same(label: str, got: torch.Tensor, want: torch.Tensor) -> bool:
    bits = torch.int16 if got.dtype == torch.bfloat16 else torch.int32
    differ = int((got.contiguous().view(bits) != want.contiguous().view(bits)).sum())
    print(f"{label}: {'bit-identical' if not differ else f'{differ} of {got.numel()} values differ'}")
    return not differ


def check_dense(checkpoint: Checkpoint, out: Path, dense) -> bool:
    from tests._reference import fitq2_a8_decode as a8d
    from tests._reference import fitq2_trellis as ref
    good = True
    for layer, name in dense:
        code, q, s_row, _, _ = checkpoint.module(f"{layer}.{STEMS[name]}")
        k, n = q.shape
        inverse = torch.argsort(ref.a16_perm_index(k))
        whole = None
        for rows in ROWS:
            load = lambda what, dtype, shape: read(out / f"dense.{layer}.{name}.m{rows}.{what}.bin", dtype, shape)
            rotated = load("rotated", torch.bfloat16, (rows, k))[:, inverse]
            scales = np.fromfile(out / f"dense.{layer}.{name}.m{rows}.scales.bin", dtype=np.float16).astype(np.float32)
            want = a8d.forward(rotated.float().numpy(), a8d.s8_weights(q, code), s_row, code, scales)
            label = f"dense layer {layer} {name} {code} K{k} N{n} rows {rows}"
            good &= same(label, load("core", torch.float32, (rows, n)), torch.from_numpy(want))
            # A row's result must not depend on the rows beside it.
            result = load("out", torch.bfloat16, (rows, n))
            whole = result if rows == MOST else whole
        for rows in ROWS:
            alone = read(out / f"dense.{layer}.{name}.m{rows}.out.bin", torch.bfloat16, (rows, n))
            good &= bool(torch.equal(alone.view(torch.int16), whole[:rows].contiguous().view(torch.int16)))
    return good


def routed_int8(x: torch.Tensor, ids: np.ndarray, weights: torch.Tensor, experts: dict) -> torch.Tensor:
    """The FP32 route sums ``[rows, H]`` of the INT8 decode reference, for BF16 ``x`` and FP32 ``weights`` on a GPU."""
    from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import a8r_fragment
    from tests._reference import fitq2_routed_a8_decode as a8ref
    from tests.moe.test_mul1_routed_experts import (_run_exact_fc2_rot_f32, _run_exact_had128_f32,
                                                    _run_exact_inter_rot_act_f16)

    def gemm(a16, module):
        mul, offset = a8r_fragment(module["code"])
        ref = reference(module["code"])
        unit = ref.f32(ref.CODES[module["code"]].unit_bits)
        half = unit if mul == 1 else unit * torch.tensor(0.5, dtype=torch.float32)
        fragment = mul * module["q"].to(torch.int64) - offset
        return torch.from_numpy(a8ref.gemm(a16, fragment, module["s_row"].float() * half)).cuda()

    routes = torch.zeros((*ids.shape, HIDDEN), dtype=torch.float32, device="cuda")
    for expert in sorted(set(ids.flatten().tolist())):
        token, slot = (torch.from_numpy(at).cuda() for at in np.nonzero(ids == expert))
        gate, up, down = (experts[f"{expert}.{p}"] for p in ("gate", "up", "down"))
        half = lambda signs: signs.to(torch.float16).cuda()
        rows = x.index_select(0, token).to(torch.float16).float()
        rotate = lambda m: _run_exact_had128_f32((rows * half(m["sign_in"]).float()).half().float()).half()
        act = _run_exact_inter_rot_act_f16(gemm(rotate(gate), gate), gemm(rotate(up), up),
                                           torch.cat([half(gate["sign_out"]), half(up["sign_out"]), half(down["sign_in"])]),
                                           activation="silu", swiglu_limit=None)
        routes[token, slot] = _run_exact_fc2_rot_f32(gemm(act, down), half(down["sign_out"]))
    total = torch.zeros((ids.shape[0], HIDDEN), dtype=torch.float32, device="cuda")
    for s in range(ids.shape[1]):
        total = torch.addcmul(total, routes[:, s], weights[:, s:s + 1])
    return total


def check_routed(out: Path, routed) -> bool:
    torch.cuda.set_per_process_memory_fraction(0.2)
    good = True
    for layer in routed:
        x = read(out / f"routed.{layer}.x.bin", torch.bfloat16, (MOST, HIDDEN)).cuda()
        ids = np.fromfile(out / f"routed.{layer}.ids.bin", dtype=np.int32).reshape(MOST, TOPK)
        weights = torch.from_numpy(np.fromfile(out / f"routed.{layer}.weights.bin", dtype=np.float32)).reshape(MOST, TOPK).cuda()
        experts = torch.load(out / f"routed.{layer}.experts.pt")
        total = routed_int8(x, ids, weights, experts)
        want = (total + 0.0).to(torch.bfloat16).cpu()  # the engine adds the shared expert, zero here, and rounds once
        for rows in ROWS:
            got = read(out / f"routed.{layer}.m{rows}.out.bin", torch.bfloat16, (rows, HIDDEN))
            codes = "+".join(sorted({m["code"] for m in experts.values()}))
            good &= same(f"routed layer {layer} {codes} rows {rows}", got, want[:rows])
    return good


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "check-dense", "check-routed"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sparkinfer", type=Path, required=True)
    parser.add_argument("--dense", default="0:qkv,0:z,0:out,0:shared.gate,0:shared.down,3:q,3:index_qk,3:o",
                        help="layer:projection, one per dense program shape")
    parser.add_argument("--routed", default="0", help="layers")
    args = parser.parse_args()
    sys.path.insert(0, str(args.sparkinfer))
    dense = [(int(layer), name) for layer, name in (item.split(":") for item in args.dense.split(","))]
    routed = [int(layer) for layer in args.routed.split(",")]
    if args.step == "check-routed":
        return 0 if check_routed(args.out, routed) else 1
    checkpoint = Checkpoint(args.snapshot)
    if args.step == "prepare":
        prepare(checkpoint, args.out, dense, routed)
        return 0
    return 0 if check_dense(checkpoint, args.out, dense) else 1


if __name__ == "__main__":
    raise SystemExit(main())
