#!/usr/bin/env python3
"""Byte compare ERNIE fused MoE join/post against the unfused shipping AOT.

Prepare inputs once with the pinned BF16 reference and real fidelity token
rows. Test repeats those captured operands, not synthetic weights/activations.
No model inference or checkpoint files are needed in the hardware run.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

import torch
from safetensors.torch import load_file, save_file


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def prepare(snapshot: Path, tokens_from: Path, destination: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/reference"))
    from families.ernie55_flash import model, sources

    assert snapshot.name == sources.REVISION
    assert digest(snapshot / "config.json") == sources.CONFIG_SHA256
    assert digest(snapshot / "model.safetensors.index.json") == sources.INDEX_SHA256
    model.configure_f32()
    cfg = model.Config.parse(json.loads((snapshot / "config.json").read_bytes()))
    checkpoint = model.Checkpoint(snapshot, "cpu")
    ids = load_file(str(tokens_from))["next_token_ids"][:16].long()
    assert ids.shape == (16,)
    # Gather only the rows in the real panel. Pread avoids mmap of the
    # entire multi-GB embedding (SparkNest), as in the pinned reader.
    name = model.OUTER_NAMES[0]
    desc = checkpoint.descriptor(name)
    shard = checkpoint.index[name]
    assert desc["dtype"] == "BF16" and desc["shape"][1] == 4096
    offset = checkpoint.header_offsets[shard] + desc["data_offsets"][0]
    with (snapshot / shard).open("rb") as stream:
        raw = bytearray()
        for token in ids.tolist():
            assert 0 <= token < desc["shape"][0]
            block = os.pread(stream.fileno(), 8192, offset + token * 8192)
            assert len(block) == 8192
            raw.extend(block)
    hidden = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(-1, 1, 4096).float()
    hidden = hidden.expand(-1, 4, -1).contiguous()
    positions = torch.arange(len(ids))
    # The first routed FFN sees its actual post-attention input after the
    # preceding dense layer(s), not invented random input.
    layer = cfg.first_k_dense_replace
    for index in range(layer):
        hidden = model.layer_forward(hidden, checkpoint.layer(cfg, index, load_experts=False),
                                     cfg, index, positions)
    weights = checkpoint.layer(cfg, layer, load_experts=False)
    post, comb, x = model.mhc_pre(hidden, weights, "self_attention_hyper_connection",
                                  weights["input_layernorm.weight"], cfg)
    if cfg.is_dsa_layer(layer):
        attention = model.mla_dsa_attention(x, weights, cfg, positions)
    else:
        attention = model.hca_attention(x, weights, cfg, positions, rope_mode="yarn")
    residual = model.mhc_post(attention, hidden, post, comb)
    post, comb, x = model.mhc_pre(residual, weights, "mlp_hyper_connection",
                                  weights["post_attention_layernorm.weight"], cfg)
    # Observe the two already-real F32 reference projections before their
    # final addition; do not create a second implementation of the model.
    p = "block_sparse_moe."
    routed_weight = weights[p + "fc2_latent_proj.weight"]
    shared_weight = weights[p + "shared_experts.w2.weight"]
    outputs = {}
    linear = model.linear

    def capture(inp, weight, *args, **kwargs):
        out = linear(inp, weight, *args, **kwargs)
        if weight is routed_weight:
            outputs["routed"] = out.bfloat16().contiguous()
        elif weight is shared_weight:
            outputs["shared"] = out.bfloat16().contiguous()
        return out

    try:
        model.linear = capture
        model.latent_moe_ffn(x, weights, cfg)
    finally:
        model.linear = linear
    tensors = dict(outputs, residual=residual.bfloat16().contiguous(),
                   post=post.squeeze(-1).float().contiguous(), comb=comb.float().contiguous())
    assert set(tensors) == {"routed", "shared", "residual", "post", "comb"}
    assert all(t.isfinite().all() for t in tensors.values())
    save_file(tensors, str(destination), metadata={
        "revision": snapshot.name, "token_panel_sha256": digest(tokens_from),
        "layer": str(layer), "token_rows": str(len(ids)),
    })
    print(f"fixture layer={layer}, rows={len(ids)}, sha256={digest(destination)}", flush=True)


class ProgramInfo(ct.Structure):
    _fields_ = [("name", ct.c_char * 128), ("pointers", ct.c_uint32),
                ("scalars", ct.c_uint32), ("scalar_kinds", ct.c_char * 16)]


def check(baseline_path: str, candidate_path: str, fixture: Path):
    # Establish the current device context before an AOT program load.
    source = load_file(str(fixture), device="cuda")
    baseline, candidate = ct.CDLL(baseline_path), ct.CDLL(candidate_path)
    baseline.cuteafd_dsv4_program_info.argtypes = [ct.c_uint32, ct.POINTER(ProgramInfo)]
    baseline.cuteafd_dsv4_program_load.argtypes = [ct.c_uint32]
    baseline.cuteafd_dsv4_program_launch.argtypes = [
        ct.c_uint32, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_uint64), ct.c_void_p,
    ]
    add = baseline.cuteafd_add_tp2_shared_async
    add.argtypes = [ct.c_void_p] * 3 + [ct.c_uint64, ct.c_void_p]
    fused = candidate.cuteafd_ernie55_target_moe_post
    fused.argtypes = [ct.c_void_p] * 6 + [ct.c_int, ct.c_void_p]
    indices = []
    for i in range(baseline.cuteafd_dsv4_program_count()):
        info = ProgramInfo()
        assert baseline.cuteafd_dsv4_program_info(i, ct.byref(info)) == 0
        if info.name == b"ernie55f_mhc_post":
            assert (info.pointers, info.scalars, info.scalar_kinds) == (5, 1, b"i")
            indices.append(i)
    assert len(indices) == 1
    index, = indices
    assert baseline.cuteafd_dsv4_program_load(index) == 0
    assert all(t.isfinite().all() for t in source.values())
    n = source["routed"].shape[0]
    assert all(t.shape[0] == n for t in source.values())
    assert n >= 16
    columns = ("routed", "shared", "residual", "post", "comb")
    assert [source[k].dtype for k in columns] == [torch.bfloat16] * 3 + [torch.float32] * 2
    assert [list(source[k].shape[1:]) for k in columns] == [[4096], [4096], [4, 4096], [4], [4, 4]]
    widths = (1, 2, 4, 8, 16, 31, 64, 112, 128, 256, 1024, 2752, 4096)
    print("device", torch.cuda.get_device_name(), "fixture", digest(fixture), flush=True)

    def arms(inputs, out_a, out_b):
        routed, shared, residual, post, comb = [inputs[k] for k in columns]
        rows = len(routed)
        delta = torch.empty_like(routed)
        args = (ct.c_void_p * 5)(*[t.data_ptr() for t in (delta, residual, post, comb, out_a)])
        scalar = (ct.c_uint64 * 1)(rows)

        def previous():
            stream = torch.cuda.current_stream().cuda_stream
            assert add(routed.data_ptr(), shared.data_ptr(), delta.data_ptr(), rows * 4096, stream) == 0
            assert baseline.cuteafd_dsv4_program_launch(index, args, scalar, stream) == 0

        def current():
            stream = torch.cuda.current_stream().cuda_stream
            assert fused(*[inputs[k].data_ptr() for k in columns], out_b.data_ptr(), rows, stream) == 0

        return previous, current

    def measure(graph, count=100):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / count

    expected = None
    for rows in widths:
        def repeated(t, shift=0):
            return t.roll(shift, 0).repeat(math.ceil(rows / n), *([1] * (t.ndim - 1)))[:rows].contiguous()

        inputs = {k: repeated(source[k]) for k in columns}
        a, b = torch.empty_like(inputs["residual"]), torch.empty_like(inputs["residual"])
        previous, current = arms(inputs, a, b)
        previous()
        current()
        torch.cuda.synchronize()
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"unfused/fused difference at {rows}"
        if expected is None:
            expected = b[0].clone()
        assert torch.equal(expected.view(torch.int16), b[0].view(torch.int16)), f"row0 changed at {rows}"
        graphs = []
        for launch in (previous, current):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch()
            graph.replay()  # untimed warm-up
            graphs.append(graph)
        for k in columns:
            inputs[k].copy_(repeated(source[k], shift=1))
        graphs[0].replay()
        graphs[1].replay()
        torch.cuda.synchronize()
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"changed graph input difference at {rows}"
        assert not torch.equal(expected.view(torch.int16), b[0].view(torch.int16)), "graph input did not change"
        times = [[], []]
        for order in ((0, 1), (1, 0), (0, 1)):
            for i in order:
                times[i].append(measure(graphs[i]))
        x, y = map(statistics.median, times)
        print(json.dumps({"rows": rows, "baseline_us": x, "fused_us": y, "speedup": x / y,
                          "order_medians_us": times, "exact": True}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--prepare-snapshot", type=Path)
    parser.add_argument("--tokens-from", type=Path)
    parser.add_argument("--baseline-library")
    parser.add_argument("--candidate-library")
    args = parser.parse_args()
    if args.prepare_snapshot:
        assert args.tokens_from and not args.baseline_library and not args.candidate_library
        prepare(args.prepare_snapshot, args.tokens_from, args.fixture)
    else:
        assert args.baseline_library and args.candidate_library
        check(args.baseline_library, args.candidate_library, args.fixture)
