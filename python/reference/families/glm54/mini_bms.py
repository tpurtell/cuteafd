#!/usr/bin/env python3
"""The layers of ``mini``'s small GLM-5.4 with i4m records, to compare the engine with (#1206).

i4m keeps 4 bits a value, so correct records alone move the first layer's output by 0.110 of its norm, and records whose
pages were never sealed by 0.120: against mini's own reference the size of an error says nothing. Here every logical layer
starts from that reference and reads its keys and values back from records as the engine stores them. A full page is
sealed, the last one is open with an empty header. The arithmetic is BF16 like the engine's, because rounding in front of
the records moves some values to the next step: FP32 and BF16 differ by 0.043 in the first layer.

Reads --mini, writes i4m.safetensors into it: hidden.NN and raw.NN as in reference.safetensors. With --engine, a folder
with the rows of a card run (alone.<state>.f32), it also prints how far the engine is from them.

The engine's test takes one file only, by its SHA-256 (BMS_RECORDS in cuteafd-family-glm54's small_tests.rs). It is kept
next to the reference that it belongs to, in the folder of #1211's small model (CUTEAFD_GLM54_SMALL of the card tests):
work/data/2026/12/24/glm54-mini/i4m.safetensors under the PeerSwarm state on raptor. Made anew, it is the same file bit for
bit on raptor (x86-64 with AVX-512, Ryzen Threadripper 9970X) in the image cuteafd-coordinator-dev (PyTorch
2.12.0a0+5aff3928d8.nv26.05) with OMP_NUM_THREADS=8, no GPU, transformers 253bd4a7 and USE_HUB_KERNELS=0. Another CPU,
PyTorch or thread count may round differently: its file is as good a reference, but the test needs its SHA-256 then.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "python/reference"), str(ROOT / "third_party/sparkinfer")]
from b12x.attention._shared.kv_int_quant import (
    mla_bms_page_layout, pack_mla_record_torch, parse_mla_kv_cache, seal_mla_bms_page_torch, unpack_mla_bms_page_torch)
import layer_major
from families.glm54 import mini
from families.glm54.golden import Family

PAGE = 64


def stored(latent, rope, layout, sealed=True):
    """The rows [T, 512] and [T, 64] from position 0 on, as attention reads them from their records."""
    import torch
    size = mla_bms_page_layout(layout, page_rows=PAGE)
    pages = []
    for start in range(0, len(latent), PAGE):
        rows = [x[start:start + PAGE] for x in (latent, rope)]
        count = len(rows[0])
        a, b = (torch.cat((x, x.new_zeros(PAGE - count, x.shape[1]))) for x in rows)
        if sealed and count == PAGE:
            page = seal_mla_bms_page_torch(a, b, layout)
        else:
            page = torch.zeros(size.page_stride_bytes, dtype=torch.uint8)
            page[:size.headers_offset] = pack_mla_record_torch(a, b, layout).reshape(-1)
        pages.append([x[:count] for x in unpack_mla_bms_page_torch(page, layout)])
    return [torch.cat(part) for part in zip(*pages)]


@contextmanager
def records(reference, sealed=True):
    """Both passes expand their keys and values from i4m records."""
    layout = parse_mla_kv_cache("i4m")
    expand = reference.GlmLoopAttention.expand_kv

    def from_records(module, latent, rope, **kwargs):
        read = stored(latent[0, 0].bfloat16(), rope[0, 0].bfloat16(), layout, sealed)
        return expand(module, *(x[None, None].to(latent.dtype) for x in read), **kwargs)
    with mini.replaced(reference.GlmLoopAttention, "expand_kv", from_records):
        yield


def main():
    import numpy as np
    from safetensors.torch import load_file, save_file
    import torch
    from transformers.models.glm_loop import modeling_glm_loop
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mini", type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    args = parser.parse_args()
    layer_major.DEVICE = "cpu"
    plain = load_file(args.mini / "reference.safetensors")
    tokens = plain["tokens"].tolist()
    with mini.stand_in(modeling_glm_loop):
        family = Family(args.mini / "checkpoint", "cpu")
        family.configure()
        source = mini.run(family, tokens)
        # Whether this is the same model. Another type of CPU rounds a little differently, and then the file has another SHA-256.
        off = max(mini.relative(value, plain[name])[0] for name, value in source.states().items())
        if off > 0.001:
            raise ValueError(f"this is not the model of reference.safetensors: {off}")
        runs = {}
        for sealed in (True, False) if args.engine else (True,):
            with records(modeling_glm_loop, sealed):
                runs[sealed] = mini.run(family, tokens, source=source, single=True, bf16=True).states()
    states = {name: value.contiguous().clone() for name, value in runs[True].items()}
    mini.write(args.mini / "i4m.safetensors", lambda partial: save_file(states, partial))
    if args.engine:
        print("engine against: reference, these records, records that were never sealed")
        for name in sorted(states):
            rows = torch.from_numpy(np.fromfile(args.engine / f"alone.{name}.f32", "<f4")).reshape(len(tokens), -1)
            print(f"  {name}", *(f"{mini.relative(rows, wanted[name])[0]:.5f}" for wanted in (plain, runs[True], runs[False])))


if __name__ == "__main__":
    main()
