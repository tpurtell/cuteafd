"""One core matrix in each FITQ 2.0 code below 2 bits, written and decoded by stock FITQ (v2.0.1).

FITQ's encoder of these codes needs a GPU. Every ring of bits is a valid stream of them, so the streams here are random:
FITQ's writer stores them, and its reference decoder (reader2) gives the values, row scales and signs a loader has to find.
`<name>.y` are the outputs of the decoded matrix for the two rows of inputs in `<name>.x`.

    scripts/build/cuteafd-dev.sh cpu -- python3 make_cases.py FITQ_SOURCE OUT

FITQ_SOURCE is a checkout of https://github.com/Morrowmake/fitq at tag v2.0.1. OUT gets the package and `decoded.safetensors`.
"""
import sys
from pathlib import Path

source, out = map(Path, sys.argv[1:3])
sys.path[:0] = [str(source), str(source / "reader2")]
import numpy as np
import torch
from safetensors.torch import save_file

import fitq
assert Path(fitq.__file__).is_relative_to(source) and fitq.__version__ == "2.0.1", fitq.__file__
import fitq_codec
from fitq.format.codes import CodeChoice
from fitq.format.records import PackedTensor, SignVector
from fitq.format.writer import write
from fitq_read import FitqFile

# Two cards share the outputs of a [256, 128] matrix and the inputs of a [128, 256] one.
CASES = {"fq0p5": ("0.attention.q_proj", (256, 128)), "fq0p75": ("0.attention.o_proj", (128, 256)),
         "fq1": ("0.mlp.gate_proj", (256, 128)), "fq1p25": ("0.mlp.down_proj", (128, 256)),
         "fq1p5": ("1.attention.k_proj", (256, 128)), "fq1p75": ("1.attention.o_proj", (128, 256))}
rng = np.random.default_rng(1430)
records, names = [], {}
for layer_stem, (rows, cols) in CASES.values():
    layer, stem = layer_stem.split(".", 1)
    records.append(SignVector(key=f"L{layer}.in.{stem}", neg=torch.from_numpy(rng.integers(0, 2, cols) == 1), block=128))
for code, (layer_stem, (rows, cols)) in CASES.items():
    layer, stem = layer_stem.split(".", 1)
    name = names[code] = f"model.layers.{layer_stem}.weight"
    choice = CodeChoice(code, snapshot="2.0")
    steps, step_bits = 256 // choice.V, choice.kS
    ring = rng.integers(0, 2, (rows * cols // 256, steps * step_bits), dtype=np.int64)
    # The state of a step is the 32 bits of the ring that end with its own, the first one highest.
    ends = (np.arange(steps)[:, None] + 1) * step_bits - 32 + np.arange(32)
    states = (ring[:, ends % ring.shape[1]] << np.arange(31, -1, -1)).sum(-1)
    scales = rng.uniform(0.01, 0.1, rows).astype(np.float32) * rng.choice(np.float32([-1, 1]), rows)
    records.append(PackedTensor(name=name, layer=int(layer), shape=(rows, cols), code=choice.describe(),
                                states=torch.from_numpy(states.reshape(rows // 16, cols // 16, steps)), s_row=torch.from_numpy(scales),
                                sign_in=f"L{layer}.in.{stem}", rot_in=128, out_neg=torch.from_numpy(rng.integers(0, 2, rows) == 1),
                                rot_out=128, role="core"))
write(out, records, dict(snapshot="2.0", partial=None, a8_block_size=128, names=dict(
    layers="model.layers.", experts="mlp.experts", embedding="model.word_embeddings.weight", head="lm_head.weight")))

reader, decoded = FitqFile(str(out)), {}
for code, name in names.items():
    entry = reader.tensors[name]
    assert entry["code"] == code
    values, _, matrix = reader.decode(name)
    decoded[name] = torch.from_numpy(np.ascontiguousarray(values).astype(np.uint8))
    x = rng.integers(-127, 128, (2, entry["shape"][1])).astype(np.float32)
    decoded[f"{name}.x"] = torch.from_numpy(x)
    decoded[f"{name}.y"] = torch.from_numpy((x.astype(np.float64) @ np.asarray(matrix, np.float64).T).astype(np.float32))
    decoded[f"{name}.s_row"] = torch.from_numpy(reader.part(name, "s_row").view("<f4").copy())
    # 1 is a negative sign.
    decoded[f"{name}.inputs"] = torch.from_numpy(reader._signs(entry["sign_in"]).astype(np.uint8))
    decoded[f"{name}.outputs"] = torch.from_numpy(fitq_codec.sign_bits(reader.part(name, "out_signs"), entry["shape"][0]).astype(np.uint8))
    print(code, name, entry["shape"], "values", decoded[name].min().item(), "to", decoded[name].max().item())
save_file(decoded, out / "decoded.safetensors", metadata=dict(decoder="fitq v2.0.1 reader2"))
