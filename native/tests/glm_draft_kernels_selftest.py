"""GLM 5.3 Flash drafter kernels: the vocabulary head's tensor-op launch and the FP8 GEMM modes.

Usage: python native/tests/glm_draft_kernels_selftest.py /path/to/libcuteafd_native.so
           [--head SHARD.safetensors] [--head-shape VOCAB WIDTH] [--head-only]
           [--head-rows 8,64] [--profile-head] [--quick]
           [--mimo-forward SNAPSHOT/dflash --fp8-rows 8,64 --profile-mimo --fp8-baseline LIB]
           [--body-only] [--attention-only --attention-partition-arm LABEL=LIB ...]

The opt-in partition profile expects d128 and d64 DFlash2 attention/workspace
symbols in every library. It reports launch-inclusive eager CUDA-event medians
for a bounded geometry/concurrency/context matrix; it does not change policy.

Run with Python containing CUDA PyTorch, on one GPU.

1. Vocabulary head (`cuteafd_vocabulary_head_launch_tensor_op`, `--draft-head tensor`): BF16
   tensor cores with FP32 accumulation against an FP64 reference and against the pedantic FP32
   path (`cuteafd_vocabulary_head_launch_width`) and the few-row kernel (`cuteafd_vocab_head_rows`).
   Reports the drafter's top-16 agreement (BF16-rounded logits, larger first, lower index on
   ties, as `glm_dflash_topk` ranks them) and times each path by row count. Rank changes qualify
   only within adjacent FP64 near-ties (1e-5 relative per row).
   `--head-input` qualifies each file at its serving row count, not as one concatenated GEMM.
   `--head` reads `lm_head.weight` from a checkpoint shard; otherwise the weight is synthetic.
2. FP8 GEMMs (`cuteafd_fp8_linear`, `--draft-linear`): mode 1 (wide) must equal mode 0 (W8A16)
   bit for bit at every row count, and both modes (plus `cuteafd_fp8_w8a16_linear`) must satisfy
   true batch row invariance (`first m rows of a large batch == batch of m`, bit for bit in both
   FP32 and BF16 across all row counts including >256 and 2048 rows and exact-workspace chunking).
   Mode 2 (W8A8 past 8 rows) must equal mode 0 bit for bit up to 8 rows, satisfy bitwise row
   invariance within its 9..64 split-K regime and within its >64 2D-grid regime (crossing the
   512 -> >512 `gran=32 -> gran=64` switch and multi-tile boundaries), match mode 0 to
   accumulation rounding on activations that E4M3 holds exactly (every row and 128-wide K block
   scaled to an amax of 448 times a power of two), and match bit for bit on ternary operands,
   whose every partial sum is exact in any accumulator (a fragment-layout slip misses by O(1)
   either way). The drafters take BF16 outputs: in every mode and at every row count the BF16
   output must be the FP32 output rounded to nearest even, bit for bit (the plain W8A16 entry
   point too). `--fp8-baseline` keeps exact bit equality for unchanged mode 2 at 9..64 rows and
   compares changed regimes against a sealed baseline library under a tight per-row numerical
   tolerance (exact zeros, bounded FP32/BF16 relative error) because K-split order and activation
   format can differ across library revisions, and times each mode on the drafter's GEMM shapes
   (including hidden dims 2304, 6144, 7168, and 8192).
3. DFlash2 body kernels (`--body-only`, also run by default) and attention (`--attention-only`,
   also run by default unless profiling/filtering): verify `rmsnorm`, `conv`, `conv_residual_norm`
   (separate and in-place aliased), `silu_mul`, and `qk_rope` (against an independent pure-PyTorch
   RMSNorm + rotate-half RoPE oracle and exact V source for both `d128` and `d64`, plus BF16/FP8/I8
   row invariance) across hidden dims {2304, 4096, 6144, 7168, 8192} and rows up to 2048, plus
   `head_dim = 128` and `head_dim = 64` attention over BF16, FP8, and I8 rings with ring-wrap and
   `248`/`249` partition-boundary coverage, per-sequence/per-block-row FP64 oracles, workspace
   guards, and `first m of large batch == batch of m` bitwise row/batch invariance.
"""
import argparse
import ctypes as C
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import torch

P = C.c_void_p
DEFAULT_HEAD_SHAPE = (154880, 4096)
# The DFlash2 drafter's GEMMs (k, n): attention and MLP convolutions, q|k|v, o, gate|up, down,
# the selector projection, the context update's fc and k|v rows, plus non-4096 drafter hidden
# dims {2304, 6144, 7168, 8192}.
SHAPES = [
    (4096, 1024), (4096, 6144), (4096, 4096), (4096, 24576), (12288, 4096),
    (4096, 256), (20480, 4096), (4096, 2048),
    (2304, 2304), (6144, 6144), (7168, 7168), (8192, 8192),
]
QUICK_SHAPES = [(4096, 1024), (4096, 6144), (2304, 2304), (8192, 8192)]
CONTEXT_2048_SHAPES = {(4096, 1024), (4096, 4096), (2304, 2304), (8192, 8192)}
BODY_HIDDEN_DIMS = (2304, 4096, 6144, 7168, 8192)


def bind(path):
    lib = C.CDLL(path)
    sig = {
        "cuteafd_vocab_head_rows": ([P, P, P, C.c_int32, C.c_int32, C.c_int32, P], C.c_int32),
        "cuteafd_vocabulary_head_create_vocab": ([P, C.c_uint64, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.POINTER(P)],
                                                 C.c_int32),
        "cuteafd_vocabulary_head_launch_width": ([P, P, P, P, C.c_int32, P], C.c_int32),
        "cuteafd_vocabulary_head_launch_tensor_op": ([P, P, P, P, C.c_int32, P], C.c_int32),
        "cuteafd_v41_markov_destroy": ([P], C.c_int32),
        "cuteafd_glm_dflash_topk_workspace": ([C.c_int32], C.c_uint64),
        "cuteafd_glm_dflash_topk": ([P, P, P, P, C.c_int32, C.c_int32, C.c_int32, C.c_int32, P], C.c_int32),
        "cuteafd_fp8_w8a16_pack": ([P, P, P, C.c_int32, C.c_int32, C.c_int32, P], C.c_int32),
        "cuteafd_fp8_w8a16_workspace": ([C.c_int32, C.c_int32, C.c_int32], C.c_size_t),
        "cuteafd_fp8_w8a16_linear": ([P, P, P, P, C.c_int32, C.c_int32, C.c_int32, C.c_int32, P, C.c_size_t, P],
                                     C.c_int32),
        "cuteafd_fp8_linear_workspace": ([C.c_int32, C.c_int32, C.c_int32, C.c_int32], C.c_size_t),
        "cuteafd_fp8_linear": ([P, P, P, P, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32, P, C.c_size_t, P],
                               C.c_int32),
    }
    for name, (args, ret) in sig.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, ret
    return lib


def read_head(path, vocab, width):
    """Load just the requested BF16 lm_head.weight from a safetensors shard."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        meta = header["lm_head.weight"]
        assert meta["dtype"] == "BF16" and meta["shape"] == [vocab, width], meta
        start, end = meta["data_offsets"]
        assert end - start == vocab * width * 2, meta
        f.seek(8 + size + start)
        data = bytearray(f.read(end - start))
    return torch.frombuffer(data, dtype=torch.bfloat16).view(vocab, width).cuda()


def timed(fn, runs):
    stream = torch.cuda.current_stream()
    fn()
    times = []
    for _ in range(runs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(stream)
        fn()
        b.record(stream)
        b.synchronize()
        times.append(a.elapsed_time(b))
    times.sort()
    return times[len(times) // 2]


def top16(logits):
    """The drafter's top 16 of each row: BF16-rounded logits, larger first, lower index on ties."""
    rounded = logits.to(torch.bfloat16).float()
    index = torch.arange(logits.shape[1], device=logits.device, dtype=torch.float64)
    # Exact for |logit| < 2^20 at this vocabulary: the BF16 value, then the lower index.
    key = rounded.double() * 2.0 ** 20 - index / 2.0 ** 18
    return torch.topk(key, 16, dim=1).indices



def topk_check(lib, args):
    """Exact old-library bytes, row invariance, tails, ties and bounded timing."""
    baseline = bind(args.topk_baseline) if args.topk_baseline else None
    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(923)
    results = []
    # LFM3 (8-slot tier & boundary), GLM/Flash, Kimi, MiMo, Muse, then enough
    # entries/thread to exercise discarding local candidates beyond the register top-16.
    for vocab in (128000, 131072, 131073, 154880, 163840, 152576, 196608, 196609, 202048, 1000000, 16, 17):
        logits = torch.randint(-128, 129, (16, vocab), device="cuda").float() / 16
        logits[:, -1] = 32
        logits[:, max(0, vocab - 257)] = 32
        if vocab == 1000000:
            # More than 16 winners owned by one thread in one chunk.
            logits[:, torch.arange(31, device="cuda") * 256] = 40
        wanted = torch.argsort(logits[1::2].to(torch.bfloat16).float(), dim=1,
                               descending=True, stable=True)[:, :16]
        singleton = []
        for row in range(8):
            values, ids, _ = launch_topk(lib, logits[row * 2:row * 2 + 2], 1, vocab, stream)
            singleton.append((values.clone(), ids.clone()))
        for rows in (1, 4, 8):
            values, ids, launch = launch_topk(lib, logits, rows, vocab, stream)
            torch.cuda.synchronize()
            assert torch.equal(ids.long(), wanted[:rows]), ("top-k oracle", vocab, rows)
            assert torch.equal(values, logits[1:2 * rows:2].gather(1, ids.long()).to(torch.bfloat16).float())
            for row in range(rows):
                assert torch.equal(ids[row], singleton[row][1][0]), ("row ids", vocab, rows, row)
                assert torch.equal(values[row].view(torch.int32), singleton[row][0][0].view(torch.int32)), (
                    "row bytes", vocab, rows, row)
            entry = dict(vocab=vocab, rows=rows, oracle=True, row_invariant=True)
            if baseline is not None and 1024 <= vocab <= 196608:
                old_values, old_ids, old_launch = launch_topk(baseline, logits, rows, vocab, stream)
                torch.cuda.synchronize()
                assert torch.equal(ids, old_ids), ("old/new ids", vocab, rows)
                assert torch.equal(values.view(torch.int32), old_values.view(torch.int32)), (
                    "old/new value bytes", vocab, rows)
                entry["old_byte_identical"] = True
            if vocab in (154880, 202048):
                entry["candidate_ms"] = timed(launch, 20)
                if baseline is not None and 1024 <= vocab <= 196608:
                    entry["old_ms"] = timed(old_launch, 20)
                    entry["candidate_over_old"] = entry["candidate_ms"] / entry["old_ms"]
            results.append(entry)
            print("topk:", json.dumps(entry, sort_keys=True), flush=True)
    # All-equal logits deterministically force the total_cand > 256 exact fallback
    # across every chunk for both 8-slot (<=131072) and 12-slot (>131072) tiers.
    for vocab in (128000, 131072, 131073):
        logits = torch.full((16, vocab), 1.5, device="cuda", dtype=torch.float32)
        wanted = torch.arange(16, device="cuda", dtype=torch.long).expand(8, 16)
        for rows in (1, 4, 8):
            values, ids, _ = launch_topk(lib, logits, rows, vocab, stream)
            torch.cuda.synchronize()
            assert torch.equal(ids.long(), wanted[:rows]), ("all-equal top-k oracle", vocab, rows)
            assert torch.equal(values, torch.full((rows, 16), 1.5, device="cuda", dtype=torch.float32))
            entry = dict(vocab=vocab, rows=rows, all_equal=True, oracle=True)
            if baseline is not None:
                old_values, old_ids, _ = launch_topk(baseline, logits, rows, vocab, stream)
                torch.cuda.synchronize()
                assert torch.equal(ids, old_ids), ("all-equal old/new ids", vocab, rows)
                assert torch.equal(values.view(torch.int32), old_values.view(torch.int32)), (
                    "all-equal old/new value bytes", vocab, rows)
                entry["old_byte_identical"] = True
            results.append(entry)
            print("topk:", json.dumps(entry, sort_keys=True), flush=True)
    topk_width_check(lib, stream)
    print("topk-summary:", json.dumps(results, sort_keys=True), flush=True)


def poison_(tensor):
    """Fill an output buffer in-place with NaN (floats) or 0xA5 bytes (ints)."""
    if tensor.dtype.is_floating_point:
        return tensor.fill_(float("nan"))
    tensor.reshape(-1).view(torch.uint8).fill_(0xA5)
    return tensor


def poisoned_empty(shape, *, dtype=torch.float32, device="cuda"):
    return poison_(torch.empty(shape, device=device, dtype=dtype))


def poisoned_like(tensor, *, dtype=None):
    return poison_(torch.empty_like(tensor, dtype=tensor.dtype if dtype is None else dtype))


def launch_topk(lib, logits, rows, vocab, stream):
    values = poisoned_empty((rows, 16), dtype=torch.float32)
    ids = poisoned_empty((rows, 16), dtype=torch.int32)
    workspace = torch.empty(lib.cuteafd_glm_dflash_topk_workspace(rows), device="cuda", dtype=torch.uint8)

    def launch():
        assert lib.cuteafd_glm_dflash_topk(logits.data_ptr(), values.data_ptr(), ids.data_ptr(),
            workspace.data_ptr(), rows, 2, 1, vocab, stream) == 0

    launch()
    return values, ids, launch

def topk_width_check(lib, stream):
    """Both widths, exact scratch, native block5 tails and greedy path oracle."""
    workspace_fn = lib.cuteafd_dflash_topk_workspace_width
    workspace_fn.argtypes, workspace_fn.restype = [C.c_int32, C.c_int32], C.c_uint64
    topk_fn = lib.cuteafd_dflash_topk_width
    topk_fn.argtypes, topk_fn.restype = [P, P, P, P] + [C.c_int32] * 5 + [P], C.c_int32
    select_fn = lib.cuteafd_dflash_select_width
    select_fn.argtypes, select_fn.restype = [P] * 8 + [C.c_int32] * 5 + [P], C.c_int32
    topk_packed_fn = lib.cuteafd_dflash_topk_packed
    topk_packed_fn.argtypes, topk_packed_fn.restype = [P, P, P, P] + [C.c_int32] * 4 + [P], C.c_int32
    select_packed_fn = lib.cuteafd_dflash_select_packed
    select_packed_fn.argtypes, select_packed_fn.restype = [P] * 9 + [C.c_int32] * 3 + [C.c_float, P], C.c_int32
    legacy_select = lib.cuteafd_glm_dflash_select
    legacy_select.argtypes, legacy_select.restype = [P] * 8 + [C.c_int32] * 4 + [P], C.c_int32
    assert workspace_fn(0, 32) == workspace_fn(1, 17) == 0
    torch.manual_seed(326)
    for top_k in (16, 32):
        for vocab in ((16, 17, 32, 33, 128000, 131072, 131073, 154880, 163840, 196608, 196609, 202048, 262144, 262145, 1000000) if top_k == 16
                      else (32, 33, 128000, 131072, 131073, 154880, 163840, 196608, 196609, 202048, 262144, 262145, 1000000)):
            sequences, block, drafts = 2, 5, 4
            logits = torch.randint(-128, 129, (sequences, block, vocab), device="cuda").float() / 16
            logits[..., -1] = 32
            logits[..., torch.arange(33, device="cuda") * 256 % vocab] = 40
            wanted = torch.argsort(logits[:, 1:].bfloat16().float(), dim=-1, descending=True, stable=True)[..., :top_k]
            values = poisoned_empty((sequences, drafts, top_k))
            ids = poisoned_like(values, dtype=torch.int32)
            bytes_ = workspace_fn(sequences * drafts, top_k)
            assert bytes_ == sequences * drafts * 64 * top_k * 8
            storage = torch.full((bytes_ + 256,), 173, device="cuda", dtype=torch.uint8)
            assert topk_fn(logits.data_ptr(), values.data_ptr(), ids.data_ptr(), storage.data_ptr(),
                           sequences, block, drafts, vocab, top_k, stream) == 0
            assert torch.equal(ids.long(), wanted), (top_k, vocab)
            assert torch.equal(values, logits[:, 1:].gather(-1, ids.long()).bfloat16().float())
            assert (storage[bytes_:] == 173).all()
            if top_k == 16:
                old_values, old_ids = poisoned_like(values), poisoned_like(ids)
                assert lib.cuteafd_glm_dflash_topk(logits.data_ptr(), old_values.data_ptr(), old_ids.data_ptr(),
                    storage.data_ptr(), sequences, block, drafts, vocab, stream) == 0
                assert torch.equal(ids, old_ids) and torch.equal(values.view(torch.int32), old_values.view(torch.int32))
            # Packed ragged check (depths [3, 1] out of 4): exact bit-for-bit match against strided top-k.
            ragged_depths = [3, 1]
            packed_logits = torch.cat([logits[s, 1:1 + d] for s, d in enumerate(ragged_depths)], dim=0).contiguous()
            packed_rows = packed_logits.shape[0]
            p_values = poisoned_empty((packed_rows, top_k))
            p_ids = poisoned_empty((packed_rows, top_k), dtype=torch.int32)
            assert topk_packed_fn(packed_logits.data_ptr(), p_values.data_ptr(), p_ids.data_ptr(),
                                  storage.data_ptr(), packed_rows, vocab, vocab, top_k, stream) == 0
            expected_p_ids = torch.cat([ids[s, :d] for s, d in enumerate(ragged_depths)], dim=0)
            expected_p_vals = torch.cat([values[s, :d] for s, d in enumerate(ragged_depths)], dim=0)
            assert torch.equal(p_ids, expected_p_ids) and torch.equal(p_values.view(torch.int32), expected_p_vals.view(torch.int32))
        # Integer-valued BF16 operands make the expanded selector oracle exact.
        pred = torch.randint(-1, 2, (vocab, 256), device="cuda").bfloat16()
        succ = torch.randint(-1, 2, (vocab, 256), device="cuda").bfloat16()
        projected = torch.randint(-1, 2, (sequences, block, 256), device="cuda").bfloat16()
        anchors = torch.tensor([0, 3], device="cuda", dtype=torch.uint32)
        tokens = poisoned_empty((sequences, drafts), dtype=torch.uint32)
        features = poisoned_empty((sequences, drafts, 4))
        assert select_fn(pred.data_ptr(), succ.data_ptr(), projected.data_ptr(), ids.data_ptr(), values.data_ptr(),
            anchors.data_ptr(), tokens.data_ptr(), features.data_ptr(), sequences, block, drafts, 256, top_k, stream) == 0
        previous = anchors.long()
        wanted_tokens = []
        for position in range(drafts):
            conditioned = (pred[previous] * projected[:, position + 1]).bfloat16()
            edge = torch.einsum("sr,skr->sk", conditioned.float(), succ[ids[:, position].long()].float()).bfloat16()
            scores = (values[:, position] + edge.float()).bfloat16()
            previous = ids[:, position].gather(-1, scores.float().argmax(-1, keepdim=True)).squeeze(-1).long()
            wanted_tokens.append(previous)
        assert torch.equal(tokens.long(), torch.stack(wanted_tokens, dim=1))
        if top_k == 16:
            old_tokens, old_features = poisoned_like(tokens), poisoned_like(features)
            assert legacy_select(pred.data_ptr(), succ.data_ptr(), projected.data_ptr(), ids.data_ptr(), values.data_ptr(),
                anchors.data_ptr(), old_tokens.data_ptr(), old_features.data_ptr(), sequences, block, drafts, 256, stream) == 0
            assert torch.equal(tokens, old_tokens) and torch.equal(features.view(torch.int32), old_features.view(torch.int32))
        # Packed ragged select oracle (depths [3, 1]) matches full strided prefixes bit-for-bit.
        packed_proj = torch.cat([projected[s, 1:1 + d] for s, d in enumerate(ragged_depths)], dim=0).contiguous()
        seq_offsets = torch.tensor([0, 3, 4], device="cuda", dtype=torch.uint32)
        p_tokens = poisoned_empty((packed_rows,), dtype=torch.uint32)
        p_features = poisoned_empty((packed_rows, 4))
        assert select_packed_fn(pred.data_ptr(), succ.data_ptr(), packed_proj.data_ptr(), p_ids.data_ptr(),
            p_values.data_ptr(), anchors.data_ptr(), seq_offsets.data_ptr(), p_tokens.data_ptr(), p_features.data_ptr(),
            sequences, 256, top_k, 0.0, stream) == 0
        expected_p_toks = torch.cat([tokens[s, :d] for s, d in enumerate(ragged_depths)], dim=0)
        expected_p_feats = torch.cat([features[s, :d] for s, d in enumerate(ragged_depths)], dim=0)
        assert torch.equal(p_tokens, expected_p_toks)
        assert torch.equal(p_features.view(torch.int32), expected_p_feats.view(torch.int32))
        # All-equal and heavily tied logits deterministically force total_cand > 256
        # fallback across 8-slot, 12-slot, and 16-slot tiers for both top-16 and top-32.
        for tied_vocab in (128000, 131072, 131073, 196608, 262144):
            t_seq, t_block, t_drafts = 2, 5, 4
            tied = torch.full((t_seq, t_block, tied_vocab), -10.0, device="cuda", dtype=torch.float32)
            per = (tied_vocab + 63) // 64
            tied[0, 1].fill_(1.5)
            tied[0, 2].fill_(-3.25)
            tied[0, 3, tied_vocab - 1024:].fill_(2.5)
            tied[0, 4, tied_vocab // 2:tied_vocab // 2 + 600].fill_(4.0)
            tied[0, 4, torch.arange(7, device="cuda") * (per + 17)] = torch.tensor(
                [8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0], device="cuda")
            tied[1, 1] = 1.0 + torch.linspace(-1e-4, 1e-4, tied_vocab, device="cuda")
            tied[1, 2].zero_()
            tied[1, 3, 32 * per + 128:32 * per + 640].fill_(3.0)
            tied[1, 4].fill_(64.0)
            t_wanted = torch.argsort(tied[:, 1:].bfloat16().float(), dim=-1, descending=True, stable=True)[..., :top_k]
            t_vals = poisoned_empty((t_seq, t_drafts, top_k))
            t_ids = poisoned_like(t_vals, dtype=torch.int32)
            t_bytes = workspace_fn(t_seq * t_drafts, top_k)
            t_storage = torch.full((t_bytes + 256,), 173, device="cuda", dtype=torch.uint8)
            assert topk_fn(tied.data_ptr(), t_vals.data_ptr(), t_ids.data_ptr(), t_storage.data_ptr(),
                           t_seq, t_block, t_drafts, tied_vocab, top_k, stream) == 0
            assert torch.equal(t_ids.long(), t_wanted), ("tied top-k oracle", top_k, tied_vocab)
            assert torch.equal(t_ids[0, 0].long(), torch.arange(top_k, device="cuda")), (
                "all-equal lowest-index tie-break", top_k, tied_vocab)
            assert torch.equal(t_ids[1, 0].long(), torch.arange(top_k, device="cuda")), (
                "bf16-rounded all-equal tie-break", top_k, tied_vocab)
            assert torch.equal(t_vals, tied[:, 1:].gather(-1, t_ids.long()).bfloat16().float())
            assert (t_storage[t_bytes:] == 173).all()
            if top_k == 16:
                t_old_vals, t_old_ids = poisoned_like(t_vals), poisoned_like(t_ids)
                assert lib.cuteafd_glm_dflash_topk(tied.data_ptr(), t_old_vals.data_ptr(), t_old_ids.data_ptr(),
                    t_storage.data_ptr(), t_seq, t_block, t_drafts, tied_vocab, stream) == 0
                assert torch.equal(t_ids, t_old_ids) and torch.equal(
                    t_vals.view(torch.int32), t_old_vals.view(torch.int32))
            t_packed = torch.cat([tied[s, 1:1 + d] for s, d in enumerate(ragged_depths)], dim=0).contiguous()
            tp_vals = poisoned_empty((t_packed.shape[0], top_k))
            tp_ids = poisoned_empty((t_packed.shape[0], top_k), dtype=torch.int32)
            assert topk_packed_fn(t_packed.data_ptr(), tp_vals.data_ptr(), tp_ids.data_ptr(),
                                  t_storage.data_ptr(), t_packed.shape[0], tied_vocab, tied_vocab, top_k, stream) == 0
            assert torch.equal(tp_ids, torch.cat([t_ids[s, :d] for s, d in enumerate(ragged_depths)], dim=0))
            assert torch.equal(tp_vals.view(torch.int32),
                               torch.cat([t_vals[s, :d] for s, d in enumerate(ragged_depths)], dim=0).view(torch.int32))
        print(f"topk-width: width={top_k} exact topk/tied/path/legacy/packed oracle and scratch guards PASS", flush=True)


def row_quant_repeat_check(lib, snapshot, baseline_path=None):
    """Real absorbed UK/UV, unchanged row128 quantization and repeated row64 scales."""
    from safetensors import safe_open
    with safe_open(str(Path(snapshot) / "model.safetensors"), framework="pt", device="cpu") as source:
        kv = source.get_tensor("layers.0.self_attn.kv_b_proj.weight")[:256].cuda()
    matrices = {"uk": kv[:128].T.contiguous(), "uv": kv[128:].contiguous()}
    repeat = lib.cuteafd_fp8_row_quant_repeat
    repeat.argtypes, repeat.restype = [P, P, P] + [C.c_int32] * 4 + [P], C.c_int32
    legacy = lib.cuteafd_fp8_row_quant_rule
    legacy.argtypes, legacy.restype = [P, P, P] + [C.c_int32] * 3 + [P], C.c_int32
    baseline = C.CDLL(baseline_path) if baseline_path else None
    old = baseline.cuteafd_fp8_row_quant_rule if baseline else legacy
    old.argtypes, old.restype = legacy.argtypes, legacy.restype
    stream = torch.cuda.current_stream().cuda_stream
    for name, weight in matrices.items():
        rows, cols = weight.shape
        for rule in range(3):
            q = poisoned_like(weight, dtype=torch.uint8)
            q_once, q_legacy = poisoned_like(q), poisoned_like(q)
            compact = poisoned_empty((rows, cols // 128))
            once = poisoned_like(compact)
            expanded = poisoned_empty((rows, cols // 64))
            assert old(weight.data_ptr(), q_legacy.data_ptr(), compact.data_ptr(), rows, cols, rule, stream) == 0
            assert repeat(weight.data_ptr(), q_once.data_ptr(), once.data_ptr(), rows, cols, rule, 1, stream) == 0
            assert repeat(weight.data_ptr(), q.data_ptr(), expanded.data_ptr(), rows, cols, rule, 2, stream) == 0
            assert torch.equal(q_once, q_legacy) and torch.equal(once.view(torch.int32), compact.view(torch.int32))
            assert torch.equal(q, q_legacy)
            assert torch.equal(expanded.view(torch.int32), compact.repeat_interleave(2, -1).view(torch.int32))
            values = q.view(torch.float8_e4m3fn).float()
            d128 = (values.unflatten(-1, (-1, 128)) * compact[..., None]).flatten(-2).bfloat16()
            d64 = (values.unflatten(-1, (-1, 64)) * expanded[..., None]).flatten(-2).bfloat16()
            assert torch.equal(d128.view(torch.int16), d64.view(torch.int16))
        print(f"row-quant-repeat: real {name} {rows}x{cols} once/legacy and row128/row64 dequant bytes exact", flush=True)


def head_bf16_interval(value, epsilon):
    """Possible selector values at a BF16 midpoint within the FP64 error bound."""
    def rounded(x):
        bits = struct.unpack('<I', struct.pack('<f', x))[0]
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        return struct.unpack('<f', struct.pack('<I', bits))[0]
    return rounded(value - epsilon), rounded(value + epsilon)


def head_rank_mismatches(expected, candidate, oracle, epsilon, selector_bf16=False):
    """Adjacent ties in raw FP64, or in the precision the selector consumes."""
    union = sorted(set(expected) | set(candidate), key=lambda i: (-oracle[i], i))
    intervals = {i: head_bf16_interval(oracle[i], epsilon) for i in union} if selector_bf16 else None
    groups = {}
    group = 0
    previous = None
    for token in union:
        if previous is not None:
            separated = (intervals[previous][0] > intervals[token][1] if intervals is not None
                         else abs(oracle[token] - oracle[previous]) > epsilon)
            if separated:
                group += 1
        groups[token] = group
        previous = token
    def overlap(a, b):
        return max(intervals[a][0], intervals[b][0]) <= min(intervals[a][1], intervals[b][1])

    bad_order = any(groups[a] != groups[b] or (intervals is not None and not overlap(a, b))
                    for a, b in zip(expected, candidate))
    bad_set = sorted(groups[i] for i in expected) != sorted(groups[i] for i in candidate)
    if intervals is not None:
        removed = sorted(set(expected) - set(candidate), key=lambda i: -oracle[i])
        added = sorted(set(candidate) - set(expected), key=lambda i: -oracle[i])
        bad_set |= any(not overlap(a, b) for a, b in zip(removed, added))
    first_differs = expected[0] != candidate[0]
    top_gap = abs(oracle[expected[0]] - oracle[expected[1]])
    bad_first = first_differs and (
        not overlap(expected[0], candidate[0]) if intervals is not None
        else groups[expected[0]] != groups[candidate[0]] or top_gap > epsilon)
    return {
        "top1": int(first_differs),
        "set": int(set(expected) != set(candidate)),
        "order": int(expected != candidate),
        "bad_top1": int(bad_first),
        "bad_set": int(bad_set),
        "bad_order": int(bad_order),
    }


def head_rank_selftest():
    def check(expected, candidate, scores):
        return head_rank_mismatches(expected, candidate, dict(enumerate(scores)), 1e-5)

    assert not any(check([0, 1, 2], [0, 1, 2], [3., 2., 1.]).values())
    assert check([0, 1, 2], [1, 0, 2], [3., 3. - 1e-6, 1.])["bad_order"] == 0
    assert check([0, 1, 2], [1, 0, 2], [3., 2., 1.])["bad_top1"] == 1
    assert check([0, 1, 2], [1, 0, 2], [3., 2.999, 1.])["bad_top1"] == 1
    assert check([0, 1, 2], [0, 1, 3], [3., 2., 1., 1. - 1e-6])["bad_set"] == 0
    assert check([0, 1, 2], [0, 1, 3], [3., 2., 1., .5])["bad_set"] == 1
    assert check([0, 1, 2], [0, 2, 1], [3., 2., 1.])["bad_order"] == 1

    def bf16(expected, candidate, scores, epsilon=1e-4):
        return head_rank_mismatches(expected, candidate, dict(enumerate(scores)), epsilon,
                                    selector_bf16=True)

    # The same bounded midpoint ambiguity applies to every route, at either sign.
    assert head_bf16_interval(17.9375316, 1e-4) == (17.875, 18.)
    assert head_bf16_interval(-17.9375316, 1e-4) == (-18., -17.875)
    assert bf16([0, 1, 2], [1, 2, 0], [17.9375316, 17.8539804, 17.8374155])["bad_order"] == 0
    assert bf16([0, 1], [1, 0], [-17.93748, -17.96])["bad_top1"] == 0
    assert bf16([0, 1, 2], [0, 1, 3], [20., 19., 14.4687726, 14.4160921])["bad_set"] == 0
    assert bf16([0, 1], [1, 0], [18.1, 17.8])["bad_top1"] == 1
    assert bf16([0, 1, 2], [0, 2, 1], [20., 19., 18.])["bad_order"] == 1
    assert bf16([0, 1, 2], [0, 1, 3], [20., 19., 18., 17.])["bad_set"] == 1
    # Adjacent ambiguous bins cannot chain into permission to swap distinct endpoints.
    assert bf16([0, 1, 2], [2, 1, 0], [18.06249, 17.93751, 17.875])["bad_order"] == 1
    assert bf16([0, 1, 2], [0, 1, 3], [20., 18.06249, 17.93751, 17.875])["bad_set"] == 0
    assert bf16([0, 1, 2], [0, 2, 3], [20., 18.06249, 17.93751, 17.875])["bad_set"] == 1


def head_check(lib, args):
    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(53)
    vocab, width = args.head_shape
    rows_all = max(24, max(args.head_rows))
    head_rank_selftest()
    batches = []
    if args.head_input:
        inputs = []
        offset = 0
        for path in args.head_input:
            data = bytearray(Path(path).read_bytes())
            assert len(data) > 0 and len(data) % (width * 2) == 0, (path, len(data), width)
            tensor = torch.frombuffer(data, dtype=torch.bfloat16).view(-1, width)
            rows = tensor.shape[0]
            assert rows in args.head_rows and rows % 8 == 0, (path, rows, args.head_rows)
            inputs.append(tensor)
            batches.append((Path(path).name, offset, rows))
            offset += rows
        x = torch.cat(inputs).cuda()
        rows_all = x.shape[0]
        assert 8 <= rows_all <= 1024 and rows_all >= max(args.head_rows), rows_all
    else:
        x = (torch.randn(rows_all, width, device="cuda") * torch.linspace(
            0.5, 2.0, rows_all, device="cuda")[:, None]).bfloat16()
        batches.append(("synthetic", 0, rows_all))
    weight = read_head(args.head, vocab, width) if args.head else (
        torch.randn(vocab, width, device="cuda") * 0.02).bfloat16()
    weight_bytes = weight.numel() * weight.element_size()
    workspace = torch.empty(4 << 20, device="cuda", dtype=torch.uint8)
    handle = P()
    assert lib.cuteafd_vocabulary_head_create_vocab(workspace.data_ptr(), workspace.numel(), width, rows_all, vocab,
                                                    0, C.byref(handle)) == 0
    out = {name: poisoned_empty((rows_all, vocab)) for name in ("pedantic", "tensor", "few")}

    def launch(name, rows, offset=0):
        input_ptr = x[offset:].data_ptr()
        output_ptr = out[name][offset:].data_ptr()
        if name == "pedantic":
            status = lib.cuteafd_vocabulary_head_launch_width(handle, input_ptr, weight.data_ptr(),
                                                              output_ptr, rows, stream)
        elif name == "tensor":
            status = lib.cuteafd_vocabulary_head_launch_tensor_op(handle, input_ptr, weight.data_ptr(),
                                                                  output_ptr, rows, stream)
        else:
            status = lib.cuteafd_vocab_head_rows(input_ptr, weight.data_ptr(), output_ptr, rows, width,
                                                 vocab, stream)
        assert status == 0, (name, rows, status)

    try:
        for _, offset, rows in batches:
            for name in out:
                launch(name, rows, offset)
        torch.cuda.synchronize()
        # Real inputs qualify every row; synthetic smoke retains its eight-row FP64 gate.
        reference_rows = rows_all if args.head_input else 8
        ref = torch.cat([x[:reference_rows].double() @ weight[v:v + 16384].double().T
                         for v in range(0, vocab, 16384)], dim=1)
        scale = ref.abs().amax().item()
        reference_top = top16(ref)
        expected_rows = reference_top.cpu().tolist()
        epsilons = (ref.abs().amax(dim=1) * 1e-5).cpu().tolist()
        failures = []
        rank_counts = {}
        rank_results = {}
        for name in out:
            err = (out[name][:reference_rows].double() - ref).abs().amax().item() / scale
            print(f"head: {name} max |error| / max |logit| over {reference_rows} rows: {err:.2e}")
            if err >= (1e-3 if name == "tensor" else 1e-5):
                failures.append((name, "logit error", err))
            row_errors = (out[name][:reference_rows].double() - ref).abs().amax(dim=1).cpu().tolist()
            unbounded = [row for row, (error, epsilon) in enumerate(zip(row_errors, epsilons))
                         if error > epsilon]
            print(f"head: {name} rows outside BF16 selector ambiguity bound: {len(unbounded)}")
            if unbounded:
                failures.append((name, "selector ambiguity error bound", unbounded[:16]))
            candidate = top16(out[name][:reference_rows])
            candidate_rows = candidate.cpu().tolist()
            indices = torch.cat((reference_top, candidate), dim=1)
            oracle_rows = ref.gather(1, indices).cpu().tolist()
            counts = {key: 0 for key in ("top1", "set", "order", "bad_top1", "bad_set", "bad_order")}
            details = []
            results = []
            for row, (expected, actual, scores) in enumerate(zip(
                    expected_rows, candidate_rows, oracle_rows)):
                ids = expected + actual
                oracle = dict(zip(ids, scores))
                result = head_rank_mismatches(expected, actual, oracle, epsilons[row],
                                              selector_bf16=True)
                results.append(result)
                for key, value in result.items():
                    counts[key] += value
                if result["order"] and len(details) < 8:
                    source, offset, _ = next(batch for batch in batches if batch[1] <= row < batch[1] + batch[2])
                    changed = [(a, b, rank + 1, oracle[a], oracle[b],
                                abs(oracle[a] - oracle[b]) / epsilons[row],
                                out[name][row, a].item(), out[name][row, b].item(),
                                ref[row, a].to(torch.bfloat16).item(),
                                ref[row, b].to(torch.bfloat16).item(),
                                out[name][row, a].to(torch.bfloat16).item(),
                                out[name][row, b].to(torch.bfloat16).item())
                               for rank, (a, b) in enumerate(zip(expected, actual)) if a != b]
                    max_absolute = row_errors[row]
                    details.append((source, row - offset, max_absolute, changed, result))
            rank_counts[name] = counts
            rank_results[name] = results
            print(f"head: {name} FP64 rank mismatches over {reference_rows} rows: {counts}; "
                  "BF16 selector intervals at epsilon=1e-5 * row max |FP64 logit|")
            for detail in details:
                print(f"head: {name} mismatch source,row,max_absolute,"
                      f"(expected,actual,rank,FP64a,FP64b,gap/epsilon,rawa,rawb,"
                      f"BF16refa,BF16refb,BF16a,BF16b),counts: {detail}")
        for name, results in rank_results.items():
            worse = [row for row, (actual, baseline) in enumerate(zip(results, rank_results["pedantic"]))
                     if any(actual[key] > baseline[key] for key in ("bad_top1", "bad_set", "bad_order"))]
            print(f"head: {name} rows worse than pedantic under BF16 selector tie rule: {len(worse)}")
            if worse:
                failures.append((name, "rows worse than pedantic", worse[:16]))
        baseline = top16(out["pedantic"])
        for name in ("tensor", "few"):
            candidate = top16(out[name])
            same_first = (baseline[:, 0] == candidate[:, 0]).float().mean().item()
            same_top = (baseline == candidate).all(dim=1).float().mean().item()
            same_set = sum(set(baseline[r].tolist()) == set(candidate[r].tolist())
                           for r in range(rows_all)) / rows_all
            print(f"head: {name} against pedantic over {rows_all} rows: top-1 {100 * same_first:.2f}%, "
                  f"top-16 set {100 * same_set:.2f}%, top-16 in order {100 * same_top:.2f}%")
            if not args.head_input and name == "tensor":
                assert same_first >= 0.95

        # Exercise the serving selector on 8-row blocks, excluding each anchor.
        drafted = rows_all // 8 * 7
        unary = poisoned_empty((drafted, 16))
        candidates = poisoned_empty((drafted, 16), dtype=torch.int32)
        top_workspace = torch.empty(lib.cuteafd_glm_dflash_topk_workspace(drafted), device="cuda", dtype=torch.uint8)

        def select(name, rows):
            assert lib.cuteafd_glm_dflash_topk(out[name].data_ptr(), unary.data_ptr(), candidates.data_ptr(),
                top_workspace.data_ptr(), rows // 8, 8, 7, vocab, stream) == 0

        for name in out:
            poison_(unary)
            poison_(candidates)
            select(name, rows_all // 8 * 8)
            torch.cuda.synchronize()
            expected = top16(out[name][:rows_all // 8 * 8].view(-1, 8, vocab)[:, 1:].reshape(-1, vocab))
            assert torch.equal(candidates.long(), expected), ("native selector", name)

        runs = 5 if args.quick else 20
        print(f"head [{vocab},{width}]: {weight_bytes} BF16 bytes; bandwidth assumes one useful weight read "
              "per launch, not hardware-measured traffic")
        for rows in args.head_rows:
            for name in out:
                elapsed = timed(lambda: launch(name, rows), runs)
                print(f"head rows={rows} route={name} median_ms={elapsed:.6f} "
                      f"useful_weight_GB_s={weight_bytes / elapsed / 1e6:.1f}")
                if rows % 8 == 0:
                    elapsed = timed(lambda: select(name, rows), runs)
                    print(f"topk rows={rows} route={name} median_ms={elapsed:.6f}")

        if args.profile_head:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                for rows in args.head_rows:
                    for name in out:
                        with torch.cuda.nvtx.range(f"head/{name}/rows{rows}"):
                            launch(name, rows)
                        if rows % 8 == 0:
                            with torch.cuda.nvtx.range(f"topk/{name}/rows{rows}"):
                                select(name, rows)
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
        assert not failures, ("head qualification", failures)
    finally:
        torch.cuda.synchronize()
        assert lib.cuteafd_v41_markov_destroy(handle) == 0


def e4m3_exact_rows(rows, k, generator):
    """BF16 activations that E4M3 holds exactly at the W8A8 scale: E4M3 values times 2^j per row and
    128-wide block, each block with one entry of magnitude 448 * 2^j (so amax / 448 = 2^j)."""
    codes = torch.randint(0, 256, (rows, k), generator=generator, dtype=torch.int32)
    codes = codes[(codes & 0x7F) != 0x7F]  # no NaN codes
    codes = torch.cat([codes, torch.zeros(rows * k, dtype=torch.int32)])[:rows * k].view(rows, k)
    values = codes.to(torch.uint8).view(torch.float8_e4m3fn).float()
    values[:, ::128] = 448.0 * torch.where(torch.rand(rows, k // 128, generator=generator) < 0.5, -1.0, 1.0)
    exponents = torch.randint(-12, -2, (rows, k // 128), generator=generator).float()
    values = values * torch.repeat_interleave(torch.exp2(exponents), 128, dim=1)
    assert torch.equal(values.bfloat16().float(), values)
    return values.bfloat16().cuda()


def ternary(rows, k, scale, generator):
    """{-1, 0, 1} * scale per row and 128-wide block (2^j for activations), the first entry of
    each block 1, so every block's amax is its scale."""
    values = torch.randint(-1, 2, (rows, k), generator=generator).float()
    values[:, ::128] = 1.0
    return (values * scale).bfloat16().cuda()


def fp8_plane_bytes(heads, dim):
    return (heads * (dim + 4) + 15) // 16 * 16


def pack_fp8_ring(x):
    """CPU round-to-nearest E4M3 plane matching `draft_kv::store<dim>`."""
    x = x.cpu().float()
    rows, heads, dim = x.shape
    amax = x.abs().amax(-1)
    scales = torch.where(amax > 0, amax / 448.0, 1.0)
    codes = (x * (1.0 / scales)[..., None]).to(torch.float8_e4m3fn)
    out = torch.zeros(rows, fp8_plane_bytes(heads, dim), dtype=torch.uint8)
    out[:, :heads * dim] = codes.view(torch.uint8).reshape(rows, -1)
    out[:, heads * dim:heads * (dim + 4)] = scales.contiguous().view(torch.uint8).reshape(rows, -1)
    return out.cuda()


def unpack_fp8_ring(x, heads, dim):
    codes = x[:, :heads * dim].contiguous().view(torch.float8_e4m3fn).float().reshape(-1, heads, dim)
    scales = x[:, heads * dim:heads * (dim + 4)].contiguous().view(torch.float32)
    return (codes * scales[..., None]).bfloat16()


def i8_plane_bytes(heads, dim):
    """K1 i8 record: u8 codes, FP16 group64 scales, u8 zero points, 16-byte aligned."""
    groups = dim // 64
    return (heads * dim + heads * groups * 3 + 15) // 16 * 16


def float_to_half_ru(v):
    """Exact round-toward-+inf from non-negative finite FP32 (<= 65504) to FP16."""
    h = v.to(torch.float16)
    bits = h.view(torch.uint16).to(torch.int32)
    bits = torch.where(h.float() < v, bits + 1, bits)
    return bits.to(torch.uint16).view(torch.float16)


def pack_i8_ring(x):
    """CPU K1 group64 asymmetric I8 plane matching `draft_kv::store_int<dim, 8>`."""
    x = x.cpu().float()
    rows, heads, dim = x.shape
    groups = dim // 64
    xg = x.reshape(rows, heads, groups, 64)
    xg = torch.where(torch.isnan(xg) | (xg == 0.0), torch.zeros_like(xg), xg.clamp(-2.0 ** 126, 2.0 ** 126))
    lo = xg.amin(-1).clamp_max(0.0)
    hi = xg.amax(-1).clamp_min(0.0)
    raw_scale = ((hi - lo) / 255.0).clamp(2.0 ** -24, 65504.0)
    rounded_scale = torch.where(hi == lo, torch.zeros_like(raw_scale, dtype=torch.float16),
                                float_to_half_ru(raw_scale))
    scale = rounded_scale.float()
    nz = scale != 0.0
    safe_scale = torch.where(nz, scale, torch.ones_like(scale))
    zp = torch.where(nz, torch.round(((0.0 - lo) / safe_scale).clamp(0.0, 255.0)),
                     torch.zeros_like(scale)).to(torch.int32)
    rounded = torch.round((xg / safe_scale[..., None]).clamp(-255.0, 255.0)).to(torch.int32)
    codes = torch.where(nz[..., None], (rounded + zp[..., None]).clamp(0, 255),
                        torch.zeros_like(rounded)).to(torch.uint8)
    out = torch.zeros(rows, i8_plane_bytes(heads, dim), dtype=torch.uint8)
    scales_off = heads * dim
    zps_off = scales_off + heads * groups * 2
    out[:, :scales_off] = codes.reshape(rows, -1)
    out[:, scales_off:zps_off] = rounded_scale.contiguous().view(torch.uint8).reshape(rows, -1)
    out[:, zps_off:zps_off + heads * groups] = zp.to(torch.uint8).reshape(rows, -1)
    return out.cuda()


def unpack_i8_ring(x, heads, dim):
    """K1 i8 records -> BF16, matching `draft_kv::load8_int<dim, 8>`."""
    groups = dim // 64
    rows = x.shape[0]
    scales_off = heads * dim
    zps_off = scales_off + heads * groups * 2
    codes = x[:, :scales_off].reshape(rows, heads, groups, 64).int()
    scales = x[:, scales_off:zps_off].contiguous().view(torch.float16)
    zps = x[:, zps_off:zps_off + heads * groups].int()
    values = (codes - zps.reshape(rows, heads, groups, 1)).float() * scales.float().reshape(rows, heads, groups, 1)
    return values.bfloat16().reshape(rows, heads, dim)


def raw_bits(tensor):
    return tensor.view(torch.int32 if tensor.dtype == torch.float32 else torch.int16)


def assert_fp8_baseline_close(candidate, reference, label, k, n, rows, mode, dtype):
    """Per-row numerical tolerance against a sealed baseline library.

    K-split order and W8A16 activation scaling (FP16-rescaled vs direct BF16 MMA) can differ
    across revisions, so exact bit equality fails on healthy drafter builds; require exact zeros
    and tight scale-normalized per-row FP32/BF16 agreement instead.
    """
    assert torch.isfinite(candidate).all() and torch.isfinite(reference).all(), (
        "baseline non-finite", label, k, n, rows, mode, dtype)
    cand_f = candidate.double()
    ref_f = reference.double()
    diff = (cand_f - ref_f).abs()
    row_max = ref_f.abs().amax(dim=1)
    zero_rows = row_max == 0.0
    if zero_rows.any():
        assert diff[zero_rows].max().item() == 0.0, (
            "baseline zero-row drift", label, k, n, rows, mode, dtype, diff[zero_rows].max().item())
    nz = ~zero_rows
    if not nz.any():
        return 0.0, 0.0
    row_rms = ref_f[nz].pow(2).mean(dim=1).sqrt()
    diff_rms = diff[nz].pow(2).mean(dim=1).sqrt()
    max_rel_rms = (diff_rms / row_rms).max().item()
    max_rel_abs = (diff[nz].amax(dim=1) / row_max[nz]).max().item()
    if dtype == torch.float32:
        assert max_rel_rms <= 1e-6 and max_rel_abs <= 5e-6, (
            "baseline fp32 tolerance", label, k, n, rows, mode, max_rel_rms, max_rel_abs)
    else:
        # BF16 ULP is 2^-7; FP32 reassociation can move a boundary element by at most 1-2 ULPs.
        elem_bound = torch.maximum(ref_f[nz].abs() * (2.0 ** -6), row_max[nz][:, None] * 1e-3)
        exceeded = (diff[nz] > elem_bound).any().item()
        assert max_rel_rms <= 2e-3 and not exceeded, (
            "baseline bf16 tolerance", label, k, n, rows, mode, max_rel_rms, max_rel_abs)
    return max_rel_rms, max_rel_abs


def assert_attention_close(actual, ref, tag, max_abs_limit=0.025, rel_rms_limit=0.01):
    """Bound attention error per sequence and per block row (over heads x dim)."""
    assert torch.isfinite(actual).all() and torch.isfinite(ref).all(), (tag, "non-finite")
    af, rf = actual.double(), ref.double()
    delta = (af - rf).abs()
    maximum = delta.amax().item()
    row_err_sq = delta.square().mean(dim=(-2, -1))
    row_ref_sq = rf.square().mean(dim=(-2, -1)).clamp_min(1e-20)
    max_row_rel_rms = (row_err_sq / row_ref_sq).sqrt().max().item()
    assert maximum < max_abs_limit and max_row_rel_rms < rel_rms_limit, (
        tag, "per-seq/row attention tolerance", maximum, max_row_rel_rms)
    return maximum, max_row_rel_rms


def fp8_check(lib, args):
    stream = torch.cuda.current_stream().cuda_stream
    generator = torch.Generator().manual_seed(8)
    shapes = args.fp8_shapes or (QUICK_SHAPES if args.quick else SHAPES)
    profile_buffers = []
    baseline = bind(args.fp8_baseline) if args.fp8_baseline else None
    # 136 and 200 exercise a full pass followed by the skinny or wide remainder;
    # 256, 320, 512, and 600 cover >256 rows, exact-workspace W8A16 chunking,
    # and mode 2 W8A8's gran=32 -> gran=64 transition past 512 rows.
    row_counts = sorted(set((
        1, 8, 9, 16, 17, 32, 33, 64, 65, 96, 127, 128, 136, 200, 256, 320, 512, 600,
    )) | set(args.fp8_rows))
    for k, n in shapes:
        weight = (torch.randn(n, k, generator=generator) * 0.02).bfloat16().cuda()
        packed = poisoned_empty((n * k,), dtype=torch.uint8)
        scale = poisoned_empty((n * k // 128,), dtype=torch.float32)
        assert lib.cuteafd_fp8_w8a16_pack(weight.data_ptr(), packed.data_ptr(), scale.data_ptr(), n, k, 1, stream) == 0
        rows_max = max(row_counts)
        sizes = [lib.cuteafd_fp8_linear_workspace(rows_max, k, n, mode) for mode in (0, 1, 2)]
        assert sizes[0] == lib.cuteafd_fp8_w8a16_workspace(rows_max, k, n), sizes
        assert sizes[0] <= sizes[1] <= sizes[2], sizes
        workspace = torch.empty(sizes[2], device="cuda", dtype=torch.uint8)

        def run(mode, x, rows, out, ws=None, ws_bytes=None):
            # FP32 output for an FP32 `out`, BF16 for a BF16 one.
            out_f32 = int(out.dtype == torch.float32)
            buf = workspace if ws is None else ws
            nbytes = buf.numel() if ws_bytes is None else ws_bytes
            status = lib.cuteafd_fp8_linear(x.data_ptr(), packed.data_ptr(), scale.data_ptr(), out.data_ptr(), out_f32,
                                            rows, k, n, mode, buf.data_ptr(), nbytes, stream)
            assert status == 0, (k, n, mode, rows, out_f32, status)

        if baseline:
            baseline_bytes = max(baseline.cuteafd_fp8_linear_workspace(rows_max, k, n, mode) for mode in (0, 1, 2))
            baseline_workspace = torch.empty(baseline_bytes, device="cuda", dtype=torch.uint8)

            def run_baseline(mode, x, rows, out):
                status = baseline.cuteafd_fp8_linear(x.data_ptr(), packed.data_ptr(), scale.data_ptr(), out.data_ptr(),
                    int(out.dtype == torch.float32), rows, k, n, mode, baseline_workspace.data_ptr(),
                    baseline_workspace.numel(), stream)
                assert status == 0, ("baseline", k, n, mode, rows, status)

            # Include power-of-two boundaries, padding rows, and wide-pass tails.
            edge = torch.empty(rows_max, k, dtype=torch.bfloat16)
            for row in range(rows_max):
                if row % 7 == 0:
                    edge[row].zero_()
                else:
                    exponent = (row % 41) - 20
                    value = 2.0 ** exponent
                    edge[row].fill_(value * (1.0 + (row % 3) / 128.0))
                    edge[row, 1::2].neg_()
            worst = {torch.float32: (0.0, 0.0), torch.bfloat16: (0.0, 0.0)}
            for label, source in (("random", None), ("pow2", edge.cuda())):
                if source is None:
                    source = (torch.randn(rows_max, k, generator=generator) * 3.0).bfloat16().cuda()
                for rows in row_counts:
                    for mode in (0, 1, 2):
                        for dtype in (torch.float32, torch.bfloat16):
                            candidate = poisoned_empty((rows, n), dtype=dtype)
                            reference = poisoned_like(candidate)
                            run(mode, source, rows, candidate)
                            run_baseline(mode, source, rows, reference)
                            torch.cuda.synchronize()
                            if mode == 2 and 9 <= rows <= 64:
                                # Mode 2 at 9..64 rows keeps the pre-Wave-163 kernel and K-split unchanged.
                                assert torch.equal(raw_bits(candidate), raw_bits(reference)), (
                                    "baseline mode 2 (9..64 rows) bit drift", label, k, n, rows, dtype)
                            else:
                                rel_rms, rel_abs = assert_fp8_baseline_close(
                                    candidate, reference, label, k, n, rows, mode, dtype)
                                worst[dtype] = (max(worst[dtype][0], rel_rms), max(worst[dtype][1], rel_abs))
            print(f"fp8 [{k}, {n}]: baseline passed at {row_counts} (mode2 9..64 exact bit-identical; "
                  f"fp32 max rel_rms={worst[torch.float32][0]:.2e} rel_abs={worst[torch.float32][1]:.2e}; "
                  f"bf16 max rel_rms={worst[torch.bfloat16][0]:.2e} rel_abs={worst[torch.bfloat16][1]:.2e})")

        x = (torch.randn(rows_max, k, generator=generator) * torch.linspace(0.1, 3.0, rows_max)[:, None]).bfloat16()
        x = x.cuda()
        exact = e4m3_exact_rows(rows_max, k, generator)
        # Ternary operands: weights {-1, 0, 1} / 64 (E4M3 256 at the pow2 scale 2^-14), activations
        # {-1, 0, 1} * 448 * 2^j per block; every product and partial sum is exact.
        weight3 = ternary(n, k, 2.0 ** -6, generator)
        packed3 = poisoned_empty((n * k,), dtype=torch.uint8)
        scale3 = poisoned_empty((n * k // 128,), dtype=torch.float32)
        assert lib.cuteafd_fp8_w8a16_pack(weight3.data_ptr(), packed3.data_ptr(), scale3.data_ptr(), n, k, 1,
                                          stream) == 0
        x3 = ternary(rows_max, k, torch.repeat_interleave(
            448.0 * torch.exp2(torch.randint(-12, -2, (rows_max, k // 128), generator=generator).float()), 128, dim=1),
            generator)

        # Reference large-batch outputs for real `first-m-of-large-batch == batch-of-m`
        # bitwise row-invariance checks (modes 0/1 across 1..rows_max; mode 2 within 9..64 and >64),
        # plus exact-workspace boundary sentinel guards on every mode.
        large_f32, large_bf16 = {}, {}
        for mode in (0, 1, 2):
            large_f32[mode] = torch.full((rows_max, n), float("nan"), device="cuda")
            large_bf16[mode] = torch.full((rows_max, n), float("nan"), device="cuda", dtype=torch.bfloat16)
            run(mode, x, rows_max, large_f32[mode])
            run(mode, x, rows_max, large_bf16[mode])
            exact_ws = torch.full((sizes[mode] + 256,), 173, device="cuda", dtype=torch.uint8)
            exact_out = torch.full((rows_max, n), float("nan"), device="cuda")
            run(mode, x, rows_max, exact_out, ws=exact_ws, ws_bytes=sizes[mode])
            torch.cuda.synchronize()
            assert torch.all(exact_ws[sizes[mode]:] == 173), ("workspace overrun", k, n, mode, rows_max)
            assert torch.equal(raw_bits(exact_out), raw_bits(large_f32[mode])), (
                "exact-workspace chunking changed bits", k, n, mode, rows_max)
        large_legacy_f32 = torch.full((rows_max, n), float("nan"), device="cuda")
        large_legacy_bf16 = torch.full((rows_max, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        assert lib.cuteafd_fp8_w8a16_linear(x.data_ptr(), packed.data_ptr(), scale.data_ptr(),
                                            large_legacy_f32.data_ptr(), 1, rows_max, k, n,
                                            workspace.data_ptr(), sizes[0], stream) == 0
        assert lib.cuteafd_fp8_w8a16_linear(x.data_ptr(), packed.data_ptr(), scale.data_ptr(),
                                            large_legacy_bf16.data_ptr(), 0, rows_max, k, n,
                                            workspace.data_ptr(), sizes[0], stream) == 0
        mode2_64_f32 = torch.full((64, n), float("nan"), device="cuda")
        mode2_64_bf16 = torch.full((64, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        run(2, x, 64, mode2_64_f32)
        run(2, x, 64, mode2_64_bf16)
        torch.cuda.synchronize()

        for rows in row_counts:
            outs = {}
            for mode in (0, 1, 2):
                outs[mode] = torch.full((rows, n), float("nan"), device="cuda")
                run(mode, x, rows, outs[mode])
            # The plain entry point is mode 0.
            legacy = poisoned_empty((rows, n))
            assert lib.cuteafd_fp8_w8a16_linear(x.data_ptr(), packed.data_ptr(), scale.data_ptr(), legacy.data_ptr(), 1,
                                                rows, k, n, workspace.data_ptr(), workspace.numel(), stream) == 0
            # BF16 outputs (the drafters' dtype): the FP32 ones rounded, in every mode.
            outs16 = {}
            for mode in (0, 1, 2):
                outs16[mode] = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16)
                run(mode, x, rows, outs16[mode])
            legacy16 = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16)
            assert lib.cuteafd_fp8_w8a16_linear(x.data_ptr(), packed.data_ptr(), scale.data_ptr(), legacy16.data_ptr(),
                                                0, rows, k, n, workspace.data_ptr(), workspace.numel(), stream) == 0
            torch.cuda.synchronize()
            assert torch.isfinite(legacy).all() and torch.isfinite(legacy16).all(), (k, n, rows)
            assert torch.equal(raw_bits(legacy), raw_bits(outs[0])), (k, n, rows)
            assert torch.equal(raw_bits(legacy16), raw_bits(outs[0].bfloat16())), (
                "BF16 output of the W8A16 entry point", k, n, rows)
            assert torch.equal(raw_bits(legacy), raw_bits(large_legacy_f32[:rows])), (
                "w8a16_linear row invariance f32", k, n, rows, rows_max)
            assert torch.equal(raw_bits(legacy16), raw_bits(large_legacy_bf16[:rows])), (
                "w8a16_linear row invariance bf16", k, n, rows, rows_max)
            for mode in (0, 1, 2):
                assert torch.isfinite(outs[mode]).all() and torch.isfinite(outs16[mode]).all(), (k, n, mode, rows)
                assert torch.equal(raw_bits(outs16[mode]), raw_bits(outs[mode].bfloat16())), (
                    "BF16 output is not the FP32 one rounded", k, n, mode, rows)
            assert torch.equal(raw_bits(outs[1]), raw_bits(outs[0])), ("wide is not bit-identical", k, n, rows)
            # Real bitwise row invariance: first m rows of large batch == batch of m.
            for mode in (0, 1):
                assert torch.equal(raw_bits(outs[mode]), raw_bits(large_f32[mode][:rows])), (
                    "row invariance f32", k, n, mode, rows, rows_max)
                assert torch.equal(raw_bits(outs16[mode]), raw_bits(large_bf16[mode][:rows])), (
                    "row invariance bf16", k, n, mode, rows, rows_max)
            if rows <= 8:
                assert torch.equal(raw_bits(outs[2]), raw_bits(large_f32[0][:rows])), (
                    "w8a8 changed one draft block f32", k, n, rows)
                assert torch.equal(raw_bits(outs16[2]), raw_bits(large_bf16[0][:rows])), (
                    "w8a8 changed one draft block bf16", k, n, rows)
            else:
                ref2_f32 = mode2_64_f32[:rows] if rows <= 64 else large_f32[2][:rows]
                ref2_bf16 = mode2_64_bf16[:rows] if rows <= 64 else large_bf16[2][:rows]
                assert torch.equal(raw_bits(outs[2]), raw_bits(ref2_f32)), (
                    "w8a8 row invariance f32", k, n, rows, 64 if rows <= 64 else rows_max)
                assert torch.equal(raw_bits(outs16[2]), raw_bits(ref2_bf16)), (
                    "w8a8 row invariance bf16", k, n, rows, 64 if rows <= 64 else rows_max)
                rms = outs[0].pow(2).mean().sqrt().item()
                drift = (outs[2] - outs[0]).pow(2).mean().sqrt().item() / rms
                exact0, exact2 = poisoned_empty((rows, n)), poisoned_empty((rows, n))
                run(0, exact, rows, exact0)
                run(2, exact, rows, exact2)
                torch.cuda.synchronize()
                # Both sum exact products in FP32; FP8 tensor cores may hold fewer bits while
                # they sum within an MMA. A wrong fragment layout misses by O(1).
                bound = exact0.abs().amax().item() * 2e-3
                gap = (exact2 - exact0).abs().amax().item()
                assert gap <= bound, ("w8a8 differs on exact activations", k, n, rows, gap, bound)
                tern = [poisoned_empty((rows, n)) for _ in range(2)]
                for mode, out in zip((0, 2), tern):
                    assert lib.cuteafd_fp8_linear(x3.data_ptr(), packed3.data_ptr(), scale3.data_ptr(), out.data_ptr(),
                                                  1, rows, k, n, mode, workspace.data_ptr(), workspace.numel(),
                                                  stream) == 0
                torch.cuda.synchronize()
                assert torch.equal(tern[0], tern[1]), ("w8a8 differs on ternary operands", k, n, rows)
                if rows == 16:
                    # Independent FP64 oracle on exact ternary operands (zero quantization error).
                    ref3 = x3[:rows].double() @ weight3.double().T
                    err3 = (tern[0].double() - ref3).abs().amax().item() / ref3.abs().amax().clamp_min(1e-20).item()
                    assert err3 < 1e-5, ("ternary FP64 oracle", k, n, rows, err3)
                if rows in (16, 128, 512):
                    print(f"fp8 [{k}, {n}] {rows} rows: w8a8 relative RMS drift {drift:.2e} (E4M3 activations); "
                          f"on exact activations max |gap| {gap:.2e} (bound {bound:.2e})")
        print(f"fp8 [{k}, {n}]: bitwise row invariance (first-m-of-{rows_max} == batch-of-m) passed "
              f"for modes 0/1 (1..{rows_max}) and mode 2 (<=8, 9..64, >64)")

        # Exercise the 2048-row context-update ceiling on representative shapes across all modes.
        if (k, n) in CONTEXT_2048_SHAPES and rows_max < 2048:
            x2k = (torch.randn(2048, k, generator=generator) * torch.linspace(0.1, 3.0, 2048)[:, None]).bfloat16().cuda()
            x2k[:rows_max].copy_(x)
            sizes_2k = [lib.cuteafd_fp8_linear_workspace(2048, k, n, mode) for mode in (0, 1, 2)]
            for mode in (0, 1, 2):
                ws_2k = torch.full((sizes_2k[mode] + 256,), 173, device="cuda", dtype=torch.uint8)
                out2k_f32 = torch.full((2048, n), float("nan"), device="cuda")
                out2k_bf16 = torch.full((2048, n), float("nan"), device="cuda", dtype=torch.bfloat16)
                run(mode, x2k, 2048, out2k_f32, ws=ws_2k, ws_bytes=sizes_2k[mode])
                run(mode, x2k, 2048, out2k_bf16, ws=ws_2k, ws_bytes=sizes_2k[mode])
                torch.cuda.synchronize()
                assert torch.all(ws_2k[sizes_2k[mode]:] == 173), ("2048 workspace overrun", k, n, mode)
                assert torch.isfinite(out2k_f32).all() and torch.isfinite(out2k_bf16).all(), (k, n, mode, 2048)
                assert torch.equal(raw_bits(out2k_bf16), raw_bits(out2k_f32.bfloat16())), (k, n, mode, 2048)
                assert torch.equal(raw_bits(out2k_f32[:rows_max]), raw_bits(large_f32[mode])), (
                    "2048 row invariance f32", k, n, mode, rows_max)
                assert torch.equal(raw_bits(out2k_bf16[:rows_max]), raw_bits(large_bf16[mode])), (
                    "2048 row invariance bf16", k, n, mode, rows_max)
            print(f"fp8 [{k}, {n}]: 2048-row context-update invariance & workspace guards passed (modes 0/1/2)")

        runs = 5 if args.quick else 20
        weight_bytes = packed.numel() + scale.numel() * scale.element_size()
        for rows in args.fp8_rows:
            out = torch.empty(rows, n, device="cuda", dtype=torch.bfloat16)
            for mode in (0, 1, 2):
                elapsed = timed(lambda: run(mode, x, rows, out), runs)
                print(f"fp8 k={k} n={n} rows={rows} mode={mode} median_ms={elapsed:.6f} "
                      f"useful_weight_GB_s={weight_bytes / elapsed / 1e6:.1f}")
                if baseline:
                    base_ms = timed(lambda: run_baseline(mode, x, rows, out), runs)
                    print(f"fp8 baseline k={k} n={n} rows={rows} mode={mode} median_ms={base_ms:.6f} "
                          f"speedup={base_ms / elapsed:.4f}")
        if args.profile_fp8:
            profile_buffers.append((k, n, x, packed, scale, workspace,
                                    torch.empty(max(args.fp8_rows), n, device="cuda", dtype=torch.bfloat16)))
    if args.profile_fp8:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for k, n, x, packed, scale, workspace, out in profile_buffers:
                for rows in args.fp8_rows:
                    for mode in (0, 1, 2):
                        with torch.cuda.nvtx.range(f"fp8/k{k}/n{n}/rows{rows}/mode{mode}"):
                            assert lib.cuteafd_fp8_linear(x.data_ptr(), packed.data_ptr(), scale.data_ptr(),
                                out.data_ptr(), 0, rows, k, n, mode, workspace.data_ptr(), workspace.numel(), stream) == 0
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()


def dflash_body_check(lib, args):
    """DFlash2 elementwise & QK-RoPE kernels across hidden dims {2304,4096,6144,7168,8192},
    rows >256 up to 2048, in-place residual aliasing, d64/d128 BF16/FP8/I8 rings, and
    real `first-m-of-large-batch == batch-of-m` bitwise row invariance."""
    sig = {
        "cuteafd_glm_dflash_rmsnorm": ([P, P, P, C.c_int32, C.c_int32, C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_conv": ([P, P, P, P, C.c_int32, C.c_int32, C.c_int32, C.c_int32, P], C.c_int32),
        "cuteafd_glm_dflash_conv_residual_norm": (
            [P, P, P, P, P, P, P, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_silu_mul": ([P, P, C.c_int32, C.c_int32, P], C.c_int32),
        "cuteafd_glm_dflash_qk_rope": ([P] * 8 + [C.c_int32] * 3 + [C.c_float] * 2 + [P], C.c_int32),
        "cuteafd_glm_dflash_qk_rope_fp8": ([P] * 8 + [C.c_int32] * 3 + [C.c_float] * 2 + [P], C.c_int32),
        "cuteafd_glm_dflash_qk_rope_i8": ([P] * 8 + [C.c_int32] * 3 + [C.c_float] * 2 + [P], C.c_int32),
        "cuteafd_glm_dflash_qk_rope_d64": ([P] * 8 + [C.c_int32] * 3 + [C.c_float] * 2 + [P], C.c_int32),
        "cuteafd_glm_dflash_qk_rope_d64_fp8": ([P] * 8 + [C.c_int32] * 3 + [C.c_float] * 2 + [P], C.c_int32),
        "cuteafd_glm_dflash_qk_rope_d64_i8": ([P] * 8 + [C.c_int32] * 3 + [C.c_float] * 2 + [P], C.c_int32),
    }
    baseline = C.CDLL(args.fp8_baseline) if args.fp8_baseline else None
    for native in [lib] + ([baseline] if baseline is not None else []):
        for name, (types, ret) in sig.items():
            fn = getattr(native, name)
            fn.argtypes, fn.restype = types, ret

    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(1547)
    rows_max = 2048
    hidden_dims = (2304, 4096, 8192) if args.quick else BODY_HIDDEN_DIMS
    row_counts = (1, 8, 64, 320, 2048) if args.quick else (1, 8, 9, 16, 64, 128, 256, 320, 512, 2048)
    block_rows, eps = 8, 1e-5

    def bf16_r(t):
        return t.bfloat16().float()

    def qk_rope_ref(t, weight, pos, theta, eps_val):
        """Independent pure-PyTorch per-head Qwen3 RMSNorm + rotate-half RoPE reference."""
        tf = t.float()
        inv = torch.rsqrt(tf.double().pow(2).mean(dim=-1, keepdim=True) + eps_val).float()
        normed = bf16_r(bf16_r(tf * inv) * weight.float())
        d = t.shape[-1]
        half = d // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=t.device, dtype=torch.int64).float() / d))
        angle = pos.float()[:, None] * inv_freq[None, :]
        cos = bf16_r(angle.cos())[:, None, :]
        sin = bf16_r(angle.sin())[:, None, :]
        x0, x1 = normed[..., :half], normed[..., half:]
        y0 = bf16_r(bf16_r(x0 * cos) - bf16_r(x1 * sin))
        y1 = bf16_r(bf16_r(x1 * cos) + bf16_r(x0 * sin))
        return torch.cat([y0, y1], dim=-1).bfloat16()

    def assert_bf16_oracle(actual, expected, tag, exact_ratio_min=0.999, atol_abs=0.0):
        assert torch.isfinite(actual).all(), (tag, "non-finite")
        af, ef = actual.double(), expected.double()
        diff = (af - ef).abs()
        scale = ef.abs().amax().clamp_min(1e-12).item()
        rel_rms = (diff.square().mean() / ef.square().mean().clamp_min(1e-20)).sqrt().item()
        # Allow at most 1-2 BF16 ULPs from FMA / reduction-order midpoint flips.
        bound = torch.maximum(ef.abs() * (2.0 ** -6), torch.full_like(ef, max(1e-3 * scale, atol_abs)))
        assert not (diff > bound).any().item() and rel_rms <= 2e-3, (
            tag, "oracle mismatch", diff.max().item(), rel_rms)
        same = (raw_bits(actual) == raw_bits(expected)).float().mean().item()
        assert same >= exact_ratio_min, (tag, "too many BF16 ULP flips", same)
        return rel_rms, same

    for hidden in hidden_dims:
        group = 128
        groups = hidden // group
        x = (torch.randn(rows_max, hidden, device="cuda") * torch.linspace(
            0.25, 2.0, rows_max, device="cuda")[:, None]).bfloat16()
        w = (torch.randn(hidden, device="cuda") * 0.25 + 1.0).bfloat16()
        source = (torch.randn(rows_max, hidden, device="cuda") * 0.5).bfloat16()
        dynamic = (torch.randn(rows_max, 4 * groups, device="cuda") * 0.25).bfloat16()
        base = (torch.randn(4, hidden, device="cuda") * 0.5).bfloat16()
        residual = (torch.randn(rows_max, hidden, device="cuda") * 0.5).bfloat16()
        gate_up = (torch.randn(rows_max, 2 * hidden, device="cuda") * 0.75).bfloat16()

        # 1) rmsnorm: vec8 (<=4096) and scalar (>4096) paths, oracle + row invariance.
        rms_large = torch.full((rows_max, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
        assert lib.cuteafd_glm_dflash_rmsnorm(
            x.data_ptr(), w.data_ptr(), rms_large.data_ptr(), rows_max, hidden, eps, stream) == 0
        # 2) conv (side 0): vec8 across all widths, oracle + row invariance.
        conv_large = torch.full((rows_max, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
        assert lib.cuteafd_glm_dflash_conv(
            source.data_ptr(), dynamic.data_ptr(), base.data_ptr(), conv_large.data_ptr(),
            rows_max, block_rows, hidden, group, stream) == 0
        # 3) conv_residual_norm (side 1): separate AND in-place aliased residual_out == residual.
        res_large = torch.full((rows_max, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
        norm_large = torch.full((rows_max, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
        assert lib.cuteafd_glm_dflash_conv_residual_norm(
            source.data_ptr(), dynamic.data_ptr(), base.data_ptr(), residual.data_ptr(), w.data_ptr(),
            res_large.data_ptr(), norm_large.data_ptr(), rows_max, block_rows, hidden, group, eps, stream) == 0
        res_alias = residual.clone()
        norm_alias = torch.full((rows_max, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
        assert lib.cuteafd_glm_dflash_conv_residual_norm(
            source.data_ptr(), dynamic.data_ptr(), base.data_ptr(), res_alias.data_ptr(), w.data_ptr(),
            res_alias.data_ptr(), norm_alias.data_ptr(), rows_max, block_rows, hidden, group, eps, stream) == 0
        # 4) silu_mul: vec8 across all widths, oracle + row invariance.
        silu_large = torch.full((rows_max, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
        assert lib.cuteafd_glm_dflash_silu_mul(
            gate_up.data_ptr(), silu_large.data_ptr(), rows_max, hidden, stream) == 0
        torch.cuda.synchronize()

        for name, out in (("rmsnorm", rms_large), ("conv", conv_large), ("conv_residual_norm res", res_large),
                          ("conv_residual_norm norm", norm_large), ("silu_mul", silu_large)):
            assert torch.isfinite(out).all(), (name, "non-finite", hidden)

        assert torch.equal(raw_bits(res_alias), raw_bits(res_large)), ("conv_residual_norm alias res", hidden)
        assert torch.equal(raw_bits(norm_alias), raw_bits(norm_large)), ("conv_residual_norm alias norm", hidden)

        # Independent PyTorch BF16-boundary oracles on the first 64 rows plus the tail 64 rows.
        for sl in (slice(0, 64), slice(rows_max - 64, rows_max)):
            xf = x[sl].float()
            wf = w.float()
            inv = torch.rsqrt(xf.double().pow(2).mean(dim=-1, keepdim=True) + eps).float()
            ref_rms = (bf16_r(xf * inv) * wf).bfloat16()
            assert_bf16_oracle(rms_large[sl], ref_rms, ("rmsnorm", hidden, sl))

            def conv_ref(side):
                cur = source[sl].float()
                lead = source[sl.start - 1:sl.start].float() if sl.start > 0 else torch.zeros_like(cur[:1])
                prev = torch.cat([lead, cur[:-1]], dim=0)
                row_idx = torch.arange(sl.start, sl.stop, device="cuda")
                has_prev = ((row_idx % block_rows) > 0)[:, None]
                dyn_s = dynamic[sl, side * 2 * groups:(side + 1) * 2 * groups].float()
                d0 = dyn_s[:, :groups].repeat_interleave(group, dim=1)
                d1 = dyn_s[:, groups:].repeat_interleave(group, dim=1)
                b0 = base[2 * side].float()[None, :]
                b1 = base[2 * side + 1].float()[None, :]
                v = bf16_r(bf16_r(cur * b0) + cur * d0)
                v_prev = bf16_r(bf16_r(v + bf16_r(prev * b1)) + prev * d1)
                return torch.where(has_prev, v_prev, v)

            ref_conv0 = conv_ref(0).bfloat16()
            assert_bf16_oracle(conv_large[sl], ref_conv0, ("conv", hidden, sl))
            ref_res_f = bf16_r(residual[sl].float() + conv_ref(1))
            ref_res = ref_res_f.bfloat16()
            inv_r = torch.rsqrt(ref_res_f.double().pow(2).mean(dim=-1, keepdim=True) + eps).float()
            ref_norm = (bf16_r(ref_res_f * inv_r) * wf).bfloat16()
            assert_bf16_oracle(res_large[sl], ref_res, ("conv_residual_norm res", hidden, sl))
            assert_bf16_oracle(norm_large[sl], ref_norm, ("conv_residual_norm norm", hidden, sl))

            g_f = gate_up[sl, :hidden].float()
            u_f = gate_up[sl, hidden:].float()
            ref_silu = (bf16_r(g_f / (1.0 + torch.exp(-g_f))) * u_f).bfloat16()
            assert_bf16_oracle(silu_large[sl], ref_silu, ("silu_mul", hidden, sl))

        # Real `first-m-of-2048 == batch-of-m` bitwise row invariance across all row counts.
        for rows in row_counts:
            out_rms = torch.full((rows, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
            out_conv = torch.full((rows, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
            out_res = residual[:rows].clone()
            out_norm = torch.full((rows, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
            out_silu = torch.full((rows, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
            assert lib.cuteafd_glm_dflash_rmsnorm(
                x.data_ptr(), w.data_ptr(), out_rms.data_ptr(), rows, hidden, eps, stream) == 0
            assert lib.cuteafd_glm_dflash_conv(
                source.data_ptr(), dynamic.data_ptr(), base.data_ptr(), out_conv.data_ptr(),
                rows, block_rows, hidden, group, stream) == 0
            assert lib.cuteafd_glm_dflash_conv_residual_norm(
                source.data_ptr(), dynamic.data_ptr(), base.data_ptr(), out_res.data_ptr(), w.data_ptr(),
                out_res.data_ptr(), out_norm.data_ptr(), rows, block_rows, hidden, group, eps, stream) == 0
            assert lib.cuteafd_glm_dflash_silu_mul(
                gate_up.data_ptr(), out_silu.data_ptr(), rows, hidden, stream) == 0
            torch.cuda.synchronize()
            assert torch.equal(raw_bits(out_rms), raw_bits(rms_large[:rows])), ("rmsnorm row invariance", hidden, rows)
            assert torch.equal(raw_bits(out_conv), raw_bits(conv_large[:rows])), ("conv row invariance", hidden, rows)
            assert torch.equal(raw_bits(out_res), raw_bits(res_large[:rows])), (
                "conv_residual_norm res row invariance", hidden, rows)
            assert torch.equal(raw_bits(out_norm), raw_bits(norm_large[:rows])), (
                "conv_residual_norm norm row invariance", hidden, rows)
            assert torch.equal(raw_bits(out_silu), raw_bits(silu_large[:rows])), ("silu_mul row invariance", hidden, rows)

        if baseline is not None:
            b_rms = poisoned_like(rms_large)
            b_conv = poisoned_like(conv_large)
            b_res = poisoned_like(res_large)
            b_norm = poisoned_like(norm_large)
            b_silu = poisoned_like(silu_large)
            assert baseline.cuteafd_glm_dflash_rmsnorm(
                x.data_ptr(), w.data_ptr(), b_rms.data_ptr(), rows_max, hidden, eps, stream) == 0
            assert baseline.cuteafd_glm_dflash_conv(
                source.data_ptr(), dynamic.data_ptr(), base.data_ptr(), b_conv.data_ptr(),
                rows_max, block_rows, hidden, group, stream) == 0
            assert baseline.cuteafd_glm_dflash_conv_residual_norm(
                source.data_ptr(), dynamic.data_ptr(), base.data_ptr(), residual.data_ptr(), w.data_ptr(),
                b_res.data_ptr(), b_norm.data_ptr(), rows_max, block_rows, hidden, group, eps, stream) == 0
            assert baseline.cuteafd_glm_dflash_silu_mul(
                gate_up.data_ptr(), b_silu.data_ptr(), rows_max, hidden, stream) == 0
            torch.cuda.synchronize()
            assert torch.equal(raw_bits(conv_large), raw_bits(b_conv)), ("conv baseline bits", hidden)
            assert torch.equal(raw_bits(res_large), raw_bits(b_res)), ("conv_residual_norm res baseline bits", hidden)
            assert torch.equal(raw_bits(silu_large), raw_bits(b_silu)), ("silu_mul baseline bits", hidden)
            if hidden > 4096:
                assert torch.equal(raw_bits(rms_large), raw_bits(b_rms)), ("rmsnorm >4096 baseline bits", hidden)
                assert torch.equal(raw_bits(norm_large), raw_bits(b_norm)), (
                    "conv_residual_norm >4096 baseline bits", hidden)
            else:
                # Vectorized <=4096 RMSNorm changes FP32 reduction order; bound occasional BF16 midpoint flips.
                assert_bf16_oracle(rms_large, b_rms, ("rmsnorm baseline", hidden), exact_ratio_min=0.999)
                assert_bf16_oracle(norm_large, b_norm, ("conv_residual_norm baseline", hidden), exact_ratio_min=0.999)
        path_note = "vec8" if hidden <= 4096 else "scalar-norm/vec8-conv-silu"
        print(f"body hidden={hidden} ({path_note}) rows=1..{rows_max}: "
              "rmsnorm/conv/conv_residual_norm(alias)/silu_mul oracle & row invariance PASS")

    # 5) qk_rope for head_dim=64 and head_dim=128 across BF16, FP8, and I8 rings, up to 512/2048 rows,
    # verified against an independent pure-PyTorch RMSNorm + rotate-half RoPE oracle and exact V copy.
    qk_configs = (((64, 128, 16, 512), (128, 32, 8, 512)) if args.quick
                  else ((64, 128, 16, 2048), (64, 16, 4, 512), (128, 32, 8, 512)))
    for dim, heads, kvh, qk_rows_max in qk_configs:
        suffix = "_d64" if dim == 64 else ""
        qkv = (torch.randn(qk_rows_max, heads + 2 * kvh, dim, device="cuda") * 0.5).bfloat16()
        qkv[0].zero_()
        q_norm = (torch.randn(dim, device="cuda") * 0.1 + 1.0).bfloat16()
        k_norm = (torch.randn(dim, device="cuda") * 0.1 + 1.0).bfloat16()
        positions = torch.arange(qk_rows_max, device="cuda", dtype=torch.int64) * 3
        positions[2] = 0
        slots = torch.arange(qk_rows_max, device="cuda", dtype=torch.int32).flip(0).contiguous()
        slots[1] = -1
        q_bf16 = poisoned_empty((qk_rows_max, heads, dim), dtype=torch.bfloat16)
        k_bf16 = poisoned_empty((qk_rows_max, kvh, dim), dtype=torch.bfloat16)
        v_bf16 = poisoned_like(k_bf16)
        fn_bf16 = getattr(lib, "cuteafd_glm_dflash_qk_rope" + suffix)
        assert fn_bf16(
            qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), slots.data_ptr(),
            q_bf16.data_ptr(), k_bf16.data_ptr(), v_bf16.data_ptr(), qk_rows_max, heads, kvh,
            10000.0, eps, stream) == 0
        torch.cuda.synchronize()

        valid_rows = (slots >= 0).nonzero(as_tuple=True)[0]
        written = slots[valid_rows].long()
        untouched_slot = qk_rows_max - 2
        # Independent PyTorch RMSNorm + RoPE oracle for Q and K, exact V copy, zero row, and negative-slot guard.
        assert torch.isnan(k_bf16[untouched_slot]).all() and torch.isnan(v_bf16[untouched_slot]).all(), (
            "qk_rope bf16 negative slot overwritten", dim)
        assert (q_bf16[0] == 0).all() and (k_bf16[slots[0]] == 0).all() and (v_bf16[slots[0]] == 0).all(), (
            "qk_rope zero row non-zero", dim)
        assert torch.equal(raw_bits(v_bf16[written]), raw_bits(qkv[valid_rows, heads + kvh:])), (
            "qk_rope bf16 V != source", dim)
        q_ref = qk_rope_ref(qkv[:, :heads], q_norm, positions, 10000.0, eps)
        k_ref = qk_rope_ref(qkv[valid_rows, heads:heads + kvh], k_norm, positions[valid_rows], 10000.0, eps)
        q_rel, q_same = assert_bf16_oracle(
            q_bf16, q_ref, ("qk_rope q oracle", dim, heads, kvh), exact_ratio_min=0.999, atol_abs=0.03125)
        k_rel, k_same = assert_bf16_oracle(
            k_bf16[written], k_ref, ("qk_rope k oracle", dim, heads, kvh), exact_ratio_min=0.999, atol_abs=0.03125)

        # BF16 first-m-of-large-batch == batch-of-m with identity slots (slots=None) + baseline exact bits.
        q_bf16_id = poisoned_like(q_bf16)
        k_bf16_id = poisoned_like(k_bf16)
        v_bf16_id = poisoned_like(v_bf16)
        assert fn_bf16(
            qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), None,
            q_bf16_id.data_ptr(), k_bf16_id.data_ptr(), v_bf16_id.data_ptr(), qk_rows_max, heads, kvh,
            10000.0, eps, stream) == 0
        torch.cuda.synchronize()
        assert (torch.isfinite(q_bf16_id).all() and torch.isfinite(k_bf16_id).all()
                and torch.isfinite(v_bf16_id).all()), ("qk_rope bf16 slots=None non-finite", dim)
        assert torch.equal(raw_bits(q_bf16_id), raw_bits(q_bf16)), ("qk_rope bf16 slots=None q", dim)
        assert torch.equal(raw_bits(k_bf16_id[valid_rows]), raw_bits(k_bf16[written])), (
            "qk_rope bf16 slots=None k", dim)
        assert torch.equal(raw_bits(v_bf16_id[valid_rows]), raw_bits(v_bf16[written])), (
            "qk_rope bf16 slots=None v", dim)
        for m in (1, 8, 64, 320):
            q_m = poisoned_empty((m, heads, dim), dtype=torch.bfloat16)
            k_m = poisoned_empty((m, kvh, dim), dtype=torch.bfloat16)
            v_m = poisoned_like(k_m)
            assert fn_bf16(
                qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), None,
                q_m.data_ptr(), k_m.data_ptr(), v_m.data_ptr(), m, heads, kvh,
                10000.0, eps, stream) == 0
            torch.cuda.synchronize()
            assert torch.equal(raw_bits(q_m), raw_bits(q_bf16_id[:m])), ("qk_rope bf16 q invariance", dim, m)
            assert torch.equal(raw_bits(k_m), raw_bits(k_bf16_id[:m])) and torch.equal(
                raw_bits(v_m), raw_bits(v_bf16_id[:m])), ("qk_rope bf16 kv invariance", dim, m)
        if baseline is not None:
            b_q = poisoned_like(q_bf16)
            b_k = poisoned_like(k_bf16)
            b_v = poisoned_like(v_bf16)
            bfn_bf16 = getattr(baseline, "cuteafd_glm_dflash_qk_rope" + suffix)
            assert bfn_bf16(
                qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), slots.data_ptr(),
                b_q.data_ptr(), b_k.data_ptr(), b_v.data_ptr(), qk_rows_max, heads, kvh,
                10000.0, eps, stream) == 0
            torch.cuda.synchronize()
            assert torch.equal(raw_bits(q_bf16), raw_bits(b_q)), ("qk_rope baseline bf16 q", dim)
            assert torch.equal(raw_bits(k_bf16), raw_bits(b_k)) and torch.equal(
                raw_bits(v_bf16), raw_bits(b_v)), ("qk_rope baseline bf16 kv", dim)

        k_bf16_written = k_bf16[written]
        v_bf16_written = v_bf16[written]
        for fmt, pbytes, packer in (
            ("fp8", fp8_plane_bytes(kvh, dim), pack_fp8_ring),
            ("i8", i8_plane_bytes(kvh, dim), pack_i8_ring),
        ):
            q_c = poisoned_like(q_bf16)
            k_c = poisoned_empty((qk_rows_max, pbytes), dtype=torch.uint8)
            v_c = poisoned_like(k_c)
            fn = getattr(lib, f"cuteafd_glm_dflash_qk_rope{suffix}_{fmt}")
            assert fn(qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), slots.data_ptr(),
                      q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), qk_rows_max, heads, kvh,
                      10000.0, eps, stream) == 0
            torch.cuda.synchronize()
            assert torch.equal(raw_bits(q_c), raw_bits(q_bf16)), ("qk_rope q bits", dim, fmt)
            assert torch.equal(k_c[written], packer(k_bf16_written)), ("qk_rope k bytes", dim, fmt)
            assert torch.equal(v_c[written], packer(v_bf16_written)), ("qk_rope v bytes", dim, fmt)
            assert torch.all(k_c[untouched_slot] == 0xA5) and torch.all(v_c[untouched_slot] == 0xA5), (
                "qk_rope negative slot overwritten", dim, fmt)
            # First-m-of-large-batch == batch-of-m with identity slots (slots=None).
            q_id_full = poisoned_like(q_bf16)
            k_id_full = poisoned_empty((qk_rows_max, pbytes), dtype=torch.uint8)
            v_id_full = poisoned_like(k_id_full)
            assert fn(qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), None,
                      q_id_full.data_ptr(), k_id_full.data_ptr(), v_id_full.data_ptr(), qk_rows_max, heads, kvh,
                      10000.0, eps, stream) == 0
            torch.cuda.synchronize()
            assert torch.isfinite(q_id_full).all(), ("qk_rope slots=None q non-finite", dim, fmt)
            assert torch.equal(raw_bits(q_id_full), raw_bits(q_c)), ("qk_rope slots=None q", dim, fmt)
            assert torch.equal(k_id_full[valid_rows], k_c[written]), ("qk_rope slots=None k", dim, fmt)
            assert torch.equal(v_id_full[valid_rows], v_c[written]), ("qk_rope slots=None v", dim, fmt)
            assert (torch.equal(k_id_full[1:2], packer(k_bf16_id[1:2]))
                    and torch.equal(v_id_full[1:2], packer(v_bf16_id[1:2]))), (
                "qk_rope slots=None row1 kv", dim, fmt)
            for m in (1, 8, 64, 320):
                q_m = poisoned_empty((m, heads, dim), dtype=torch.bfloat16)
                k_m = poisoned_empty((m, pbytes), dtype=torch.uint8)
                v_m = poisoned_like(k_m)
                assert fn(qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), None,
                          q_m.data_ptr(), k_m.data_ptr(), v_m.data_ptr(), m, heads, kvh,
                          10000.0, eps, stream) == 0
                torch.cuda.synchronize()
                assert torch.equal(raw_bits(q_m), raw_bits(q_id_full[:m])), ("qk_rope q invariance", dim, fmt, m)
                assert torch.equal(k_m, k_id_full[:m]) and torch.equal(v_m, v_id_full[:m]), (
                    "qk_rope kv invariance", dim, fmt, m)
            if baseline is not None:
                b_q = poisoned_like(q_bf16)
                b_k = poisoned_like(k_c)
                b_v = poisoned_like(v_c)
                bfn = getattr(baseline, f"cuteafd_glm_dflash_qk_rope{suffix}_{fmt}")
                assert bfn(qkv.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), slots.data_ptr(),
                           b_q.data_ptr(), b_k.data_ptr(), b_v.data_ptr(), qk_rows_max, heads, kvh,
                           10000.0, eps, stream) == 0
                torch.cuda.synchronize()
                assert torch.equal(raw_bits(q_c), raw_bits(b_q)), ("qk_rope baseline q", dim, fmt)
                assert torch.equal(k_c, b_k) and torch.equal(v_c, b_v), ("qk_rope baseline kv", dim, fmt)
        print(f"body qk_rope dim={dim} heads={heads}/{kvh} rows=1..{qk_rows_max}: "
              f"PyTorch RMSNorm+RoPE oracle (q_rel={q_rel:.2e} q_exact={100 * q_same:.2f}% "
              f"k_rel={k_rel:.2e} k_exact={100 * k_same:.2f}%) & exact-V, BF16/FP8/I8 writer, "
              "negative-slot guard & row invariance PASS")


def mimo_forward_check(lib, args):
    """Checkpoint-weight forward census; fixed synthetic embeddings/KV, not a serving acceptance test."""
    from safetensors import safe_open

    sig = {
        "cuteafd_glm_dflash_rmsnorm": ([P, P, P, C.c_int32, C.c_int32, C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_silu_mul": ([P, P, C.c_int32, C.c_int32, P], C.c_int32),
        "cuteafd_mimo_dflash_qk_rope": ([P] * 8 + [C.c_int32] * 4 + [C.c_float] * 3 + [P], C.c_int32),
        "cuteafd_mimo_dflash_attention_workspace": ([C.c_int32] * 5, C.c_uint64),
        "cuteafd_mimo_dflash_attention": ([P] * 11 + [C.c_int32] * 7 + [C.c_float, P], C.c_int32),
        "cuteafd_mimo_dflash_add_norm": ([P] * 4 + [C.c_int32] * 2 + [C.c_float, P], C.c_int32),
    }
    baseline = bind(args.fp8_baseline) if args.fp8_baseline else None
    for native in (lib, baseline):
        if native is not None:
            for name, (types, ret) in sig.items():
                getattr(native, name).argtypes, getattr(native, name).restype = types, ret
    directory = Path(args.mimo_forward)
    cfg = json.loads((directory / "config.json").read_text())
    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    heads, kv_heads, dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    block, ring = cfg["block_size"], cfg["sliding_window"]
    eps, theta = cfg["rms_norm_eps"], cfg["rope_theta"]
    rope_dim = int(dim * cfg.get("partial_rotary_factor", 1.0))
    v_scale = cfg["dflash_config"].get("attention_value_scale", 1.0)
    assert dim == 128 and ring == 1024 and not cfg.get("is_causal", False), cfg
    assert all(rows % block == 0 for rows in args.fp8_rows), (args.fp8_rows, block)
    assert 0 <= args.mimo_context <= ring, args.mimo_context
    max_rows = max(args.fp8_rows)
    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(26)
    shapes = [(h, (heads + 2 * kv_heads) * dim), (heads * dim, h), (h, 2 * inter), (inter, h)]

    def pack(weight, k, n):
        assert weight.dtype == torch.bfloat16 and list(weight.shape) == [n, k], weight.shape
        packed = poisoned_empty((n * k,), dtype=torch.uint8)
        scale = poisoned_empty((n * k // 128,))
        assert lib.cuteafd_fp8_w8a16_pack(weight.data_ptr(), packed.data_ptr(), scale.data_ptr(),
                                        n, k, args.mimo_scale_rule, stream) == 0
        torch.cuda.synchronize()
        return packed, scale

    layers = []
    with safe_open(directory / "dflash_draft_model.safetensors", framework="pt", device="cpu") as checkpoint:
        def tensor(name):
            result = checkpoint.get_tensor(name)
            assert result.dtype == torch.bfloat16, (name, result.dtype)
            return result.cuda()

        final_norm = tensor("norm.weight")
        for index in range(cfg["num_hidden_layers"]):
            p = f"layers.{index}"
            a = f"{p}.self_attn"
            matrices = [torch.cat([tensor(f"{a}.{name}_proj.weight") for name in ("q", "k", "v")]),
                        tensor(f"{a}.o_proj.weight"),
                        torch.cat([tensor(f"{p}.mlp.{name}_proj.weight") for name in ("gate", "up")]),
                        tensor(f"{p}.mlp.down_proj.weight")]
            weights = [pack(weight, k, n) for weight, (k, n) in zip(matrices, shapes)]
            del matrices
            layers.append(dict(weights=weights, input_norm=tensor(f"{p}.input_layernorm.weight"),
                post_norm=tensor(f"{p}.post_attention_layernorm.weight"), q_norm=tensor(f"{a}.q_norm.weight"),
                k_norm=tensor(f"{a}.k_norm.weight"),
                sinks=tensor(f"{a}.attention_sink_bias") if cfg["dflash_config"].get("attention_sink_bias") else None,
                k_ring=(torch.randn(max_rows // block, ring, kv_heads, dim, device="cuda") * 0.1).bfloat16(),
                v_ring=(torch.randn(max_rows // block, ring, kv_heads, dim, device="cuda") * 0.1).bfloat16()))
    seed = (torch.randn(max_rows, h, device="cuda") * 0.2).bfloat16()

    def bank(native):
        buffers = {name: poisoned_empty((max_rows, width), dtype=torch.bfloat16)
                   for name, width in (("h", h), ("n", h), ("qkv", shapes[0][1]), ("q", heads * dim),
                                       ("k", kv_heads * dim), ("v", kv_heads * dim), ("attn", heads * dim),
                                       ("delta", h), ("gate_up", 2 * inter), ("act", inter))}
        buffers["scratch"] = torch.empty(max(native.cuteafd_fp8_linear_workspace(max_rows, k, n, 0)
                                               for k, n in shapes), device="cuda", dtype=torch.uint8)
        buffers["attention"] = torch.empty(native.cuteafd_mimo_dflash_attention_workspace(
            max_rows // block, heads, kv_heads, block, ring + block), device="cuda", dtype=torch.uint8)
        return buffers

    def poison_bank(buffers):
        for name in ("h", "n", "qkv", "q", "k", "v", "attn", "delta", "gate_up", "act"):
            poison_(buffers[name])

    candidate = bank(lib)
    reference = bank(baseline) if baseline else None

    tables = {rows: {
        "slots": torch.arange(rows // block, device="cuda", dtype=torch.int32),
        "lengths": torch.full((rows // block,), args.mimo_context, device="cuda", dtype=torch.int32),
        "ends": torch.full((rows // block,), args.mimo_context, device="cuda", dtype=torch.int32),
        "positions": torch.arange(args.mimo_context, args.mimo_context + block,
                                  device="cuda", dtype=torch.int64).repeat(rows // block),
    } for rows in args.fp8_rows}

    def run(native, buffers, rows, labels=False):
        table = tables[rows]
        ptr = lambda name: buffers[name].data_ptr()
        buffers["h"][:rows].copy_(seed[:rows])
        assert native.cuteafd_glm_dflash_rmsnorm(ptr("h"), layers[0]["input_norm"].data_ptr(), ptr("n"),
                                                rows, h, eps, stream) == 0
        for index, layer in enumerate(layers):
            with torch.cuda.nvtx.range(f"mimo/layer{index}/rows{rows}") if labels else nullcontext():
                def linear(which, source, target):
                    k, n = shapes[which]
                    packed, scale = layer["weights"][which]
                    assert native.cuteafd_fp8_linear(ptr(source), packed.data_ptr(), scale.data_ptr(), ptr(target),
                        0, rows, k, n, 0, ptr("scratch"), buffers["scratch"].numel(), stream) == 0

                linear(0, "n", "qkv")
                assert native.cuteafd_mimo_dflash_qk_rope(ptr("qkv"), layer["q_norm"].data_ptr(),
                    layer["k_norm"].data_ptr(), table["positions"].data_ptr(), None, ptr("q"), ptr("k"), ptr("v"),
                    rows, heads, kv_heads, rope_dim, theta, eps, v_scale, stream) == 0
                assert native.cuteafd_mimo_dflash_attention(ptr("q"), ptr("k"), ptr("v"),
                    layer["k_ring"].data_ptr(), layer["v_ring"].data_ptr(), table["slots"].data_ptr(),
                    table["lengths"].data_ptr(), table["ends"].data_ptr(),
                    layer["sinks"].data_ptr() if layer["sinks"] is not None else None, ptr("attn"), ptr("attention"),
                    rows // block, block, heads, kv_heads, ring, ring + block, ring, dim ** -0.5, stream) == 0
                linear(1, "attn", "delta")
                assert native.cuteafd_mimo_dflash_add_norm(ptr("h"), ptr("delta"), layer["post_norm"].data_ptr(),
                                                          ptr("n"), rows, h, eps, stream) == 0
                linear(2, "n", "gate_up")
                assert native.cuteafd_glm_dflash_silu_mul(ptr("gate_up"), ptr("act"), rows, inter, stream) == 0
                linear(3, "act", "delta")
                next_norm = layers[index + 1]["input_norm"] if index + 1 < len(layers) else final_norm
                assert native.cuteafd_mimo_dflash_add_norm(ptr("h"), ptr("delta"), next_norm.data_ptr(), ptr("n"),
                                                          rows, h, eps, stream) == 0

    head_weight = read_head(args.head, cfg["vocab_size"], h) if args.head else None
    if head_weight is not None:
        head_workspace = torch.empty(4 << 20, device="cuda", dtype=torch.uint8)
        head_handle = P()
        assert lib.cuteafd_vocabulary_head_create_vocab(head_workspace.data_ptr(), head_workspace.numel(),
            h, max_rows, cfg["vocab_size"], 0, C.byref(head_handle)) == 0
        head_logits = poisoned_empty((max_rows, cfg["vocab_size"]))
        head_unary = poisoned_empty((max_rows // block * (block - 1), 16))
        head_candidates = poisoned_like(head_unary, dtype=torch.int32)
        top_workspace = torch.empty(lib.cuteafd_glm_dflash_topk_workspace(head_unary.shape[0]),
                                    device="cuda", dtype=torch.uint8)

        def tokens(buffers, rows):
            poison_(head_logits)
            poison_(head_unary)
            poison_(head_candidates)
            assert lib.cuteafd_vocabulary_head_launch_width(head_handle, buffers["n"].data_ptr(),
                head_weight.data_ptr(), head_logits.data_ptr(), rows, stream) == 0
            assert lib.cuteafd_glm_dflash_topk(head_logits.data_ptr(), head_unary.data_ptr(),
                head_candidates.data_ptr(), top_workspace.data_ptr(), rows // block, block, block - 1,
                cfg["vocab_size"], stream) == 0
            return head_candidates[:rows // block * (block - 1)].clone()

    try:
        for rows in args.fp8_rows:
            poison_bank(candidate)
            run(lib, candidate, rows)
            if baseline:
                poison_bank(reference)
                run(baseline, reference, rows)
                torch.cuda.synchronize()
                row_rms_summary = {}
                row_abs_summary = {}
                for name in ("h", "n", "qkv", "attn", "gate_up", "act"):
                    cand_t, ref_t = candidate[name][:rows].double(), reference[name][:rows].double()
                    assert torch.isfinite(cand_t).all() and torch.isfinite(ref_t).all(), ("forward non-finite", rows, name)
                    diff = (cand_t - ref_t).abs()
                    row_max = ref_t.abs().amax(dim=1)
                    zero_rows = row_max == 0.0
                    if zero_rows.any():
                        assert diff[zero_rows].max().item() == 0.0, ("forward zero-row drift", rows, name)
                    nz = ~zero_rows
                    if nz.any():
                        row_rms = ref_t[nz].square().mean(dim=1).sqrt()
                        diff_rms = diff[nz].square().mean(dim=1).sqrt()
                        max_row_rel_rms = (diff_rms / row_rms).max().item()
                        max_row_rel_abs = (diff[nz].amax(dim=1) / row_max[nz]).max().item()
                    else:
                        max_row_rel_rms, max_row_rel_abs = 0.0, 0.0
                    assert max_row_rel_rms <= 3e-2 and max_row_rel_abs <= 5e-2, (
                        "forward per-row baseline tolerance", rows, name, max_row_rel_rms, max_row_rel_abs)
                    row_rms_summary[name] = round(max_row_rel_rms, 6)
                    row_abs_summary[name] = round(max_row_rel_abs, 6)
                print(f"mimo forward rows={rows}: checkpoint-weight fixed synthetic-input per-row baseline tolerance passed "
                      f"(max_row_rel_rms={row_rms_summary} max_row_rel_abs={row_abs_summary})")
                if head_weight is not None:
                    actual = tokens(candidate, rows)
                    expected = tokens(reference, rows)
                    torch.cuda.synchronize()
                    vocab = cfg["vocab_size"]
                    drafted_ref_logits = head_logits[:rows].view(-1, block, vocab)[:, 1:].reshape(-1, vocab)
                    assert torch.isfinite(drafted_ref_logits).all(), ("forward head logits non-finite", rows)
                    assert ((actual[:, 0] >= 0) & (actual[:, 0] < vocab)
                            & (expected[:, 0] >= 0) & (expected[:, 0] < vocab)).all(), (
                        "forward draft top-1 token out of range", rows)
                    flipped = (actual[:, 0] != expected[:, 0]).nonzero(as_tuple=True)[0]
                    same_top1 = 1.0 - flipped.numel() / actual.shape[0]
                    max_flip_gap = 0.0
                    max_flip_rel_gap = 0.0
                    for r in flipped.tolist():
                        ref_exp = drafted_ref_logits[r, expected[r, 0].item()].item()
                        ref_act = drafted_ref_logits[r, actual[r, 0].item()].item()
                        gap = abs(ref_exp - ref_act)
                        row_scale = drafted_ref_logits[r].abs().amax().clamp_min(1e-12).item()
                        max_flip_gap = max(max_flip_gap, gap)
                        max_flip_rel_gap = max(max_flip_rel_gap, gap / row_scale)
                    print(f"mimo forward rows={rows}: fixed synthetic-input draft top-1 agreement "
                          f"{100 * same_top1:.2f}% (flips={flipped.numel()}/{actual.shape[0]} "
                          f"max_ref_gap={max_flip_gap:.4f} max_ref_rel_gap={max_flip_rel_gap:.2e})")
                    if rows >= 64:
                        assert same_top1 >= 0.95, ("forward draft top-1 agreement", rows, same_top1)
                    assert max_flip_rel_gap <= 1e-2, (
                        "forward draft top-1 non-near-tie flip", rows, flipped.tolist(),
                        max_flip_gap, max_flip_rel_gap)
            elapsed = timed(lambda: run(lib, candidate, rows), 5 if args.quick else 20)
            print(f"mimo forward rows={rows} context={args.mimo_context} median_ms={elapsed:.6f}")
            if baseline:
                base_ms = timed(lambda: run(baseline, reference, rows), 5 if args.quick else 20)
                print(f"mimo forward baseline rows={rows} median_ms={base_ms:.6f} speedup={base_ms / elapsed:.4f}")
        if args.profile_mimo:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                for rows in args.fp8_rows:
                    with torch.cuda.nvtx.range(f"mimo/forward/rows{rows}"):
                        run(lib, candidate, rows, labels=True)
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()

    finally:
        torch.cuda.synchronize()
        if head_weight is not None:
            assert lib.cuteafd_v41_markov_destroy(head_handle) == 0


def attention_check(lib, args):
    """Shared attention masks/tails, d128+d64 BF16/FP8/I8 rings, max-capacity arena,
    and real `first-m-of-large-batch == batch-of-m` bitwise batch invariance versus an FP64 oracle."""
    signatures = {
        "cuteafd_mimo_dflash_attention_workspace": ([C.c_int32] * 5, C.c_uint64),
        "cuteafd_mimo_dflash_attention": ([P] * 11 + [C.c_int32] * 7 + [C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_attention_workspace": ([C.c_int32] * 3, C.c_uint64),
        "cuteafd_glm_dflash_attention": ([P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_attention_fp8": ([P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_attention_i8": ([P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_attention_workspace_d64": ([C.c_int32] * 3, C.c_uint64),
        "cuteafd_glm_dflash_attention_d64": ([P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_attention_d64_fp8": ([P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32),
        "cuteafd_glm_dflash_attention_d64_i8": ([P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32),
        "cuteafd_glmf_dspark_attention_workspace": ([C.c_int32] * 3, C.c_uint64),
        "cuteafd_glmf_dspark_attention": ([P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32),
    }
    baseline = C.CDLL(args.fp8_baseline) if args.fp8_baseline else None
    for native in [lib] + ([baseline] if baseline else []):
        for name, (types, result) in signatures.items():
            getattr(native, name).argtypes = types
            getattr(native, name).restype = result
    torch.manual_seed(197)
    stream = torch.cuda.current_stream().cuda_stream
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    def fp64_attention_ref(q, k, v, kr, vr, slots, lengths, ends, sinks, block, heads, kvh, dim, ring, window, causal):
        sequences = q.shape[0]
        ref = torch.empty(q.shape, dtype=torch.float64, device="cuda")
        for s in range(sequences):
            ctx, end, slot = lengths[s].item(), ends[s].item(), slots[s].item()
            indices = torch.arange(end - ctx, end, device="cuda")
            keys = torch.cat((kr[slot, indices % ring], k[s])).double()
            values = torch.cat((vr[slot, indices % ring], v[s])).double()
            for h in range(heads):
                kvhead = h // (heads // kvh)
                score = q[s, :, h].double() @ keys[:, kvhead].T * dim ** -0.5
                mask = torch.ones((block, ctx + block), device="cuda", dtype=torch.bool)
                if window:
                    mask[:, :ctx] = indices[None, :] >= end + torch.arange(block, device="cuda")[:, None] - window + 1
                if causal:
                    mask[:, ctx:] = torch.arange(block, device="cuda")[None, :] <= torch.arange(block, device="cuda")[:, None]
                score.masked_fill_(~mask, -torch.inf)
                if sinks is not None:
                    score = torch.cat((score, sinks[h].double().expand(block, 1)), dim=1)
                probability = score.softmax(-1)[:, :ctx + block]
                ref[s, :, h] = probability @ values[:, kvhead]
        return ref

    cases = [
        ("mimo", 128, 8, 4, 8, 0, 0, False, True, ("bf16",)),
        ("mimo", 128, 16, 4, 8, 0, 0, False, True, ("bf16",)),
        ("mimo", 128, 12, 4, 3, 17, 1, False, False, ("bf16",)),
        ("mimo", 128, 16, 4, 8, 33, 17, False, True, ("bf16",)),
        ("mimo", 128, 64, 4, 8, 129, 31, False, False, ("bf16",)),
        ("glm", 128, 8, 4, 8, 24, 0, False, False, ("bf16", "fp8", "i8")),
        ("glm", 128, 8, 4, 8, 31, 0, False, False, ("bf16",)),
        ("glm", 128, 32, 4, 8, 33, 5, False, False, ("bf16", "fp8", "i8")),
        # Causal DFlash2 block (RadixArk/Qwen4-35B-A3B-Dflash2: 16 heads over 2, block 8).
        ("glm", 128, 16, 2, 8, 0, 0, True, False, ("bf16",)),
        ("glm", 128, 16, 2, 8, 33, 0, True, False, ("bf16",)),
        ("glm", 128, 8, 4, 8, 31, 5, True, False, ("bf16", "fp8", "i8")),
        ("glmf", 64, 8, 4, 8, 1, 0, True, False, ("bf16",)),
        ("glmf", 64, 64, 64, 8, 1, 0, True, False, ("bf16",)),
        ("glmf", 64, 64, 64, 8, 24, 0, True, False, ("bf16",)),
        ("glmf", 64, 64, 64, 8, 25, 0, True, False, ("bf16",)),
        ("glmf", 64, 16, 4, 8, 129, 0, False, False, ("bf16",)),
        ("mimo", 128, 64, 8, 8, 1024, 1024, False, True, ("bf16",)),
        ("glm", 128, 32, 8, 8, 1024, 1024, False, False, ("bf16", "fp8", "i8")),
        ("glm", 128, 16, 2, 8, 1024, 0, True, False, ("bf16",)),
        ("glmf", 64, 64, 64, 8, 1024, 0, True, False, ("bf16",)),
        # head_dim = 64 DFlash2 across scalar, direct-out (ctx<=248, 8 tiles) vs multi-partition
        # (ctx>=249, 9+ tiles), windowed/causal, and all three ring formats (BF16, FP8, I8).
        ("glm_d64", 64, 8, 4, 8, 0, 0, False, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 8, 4, 8, 33, 17, True, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 8, 4, 8, 1024, 0, False, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 8, 4, 8, 1025, 0, False, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 32, 4, 8, 33, 0, False, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 128, 16, 8, 248, 2048, False, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 128, 16, 8, 249, 2048, False, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 128, 16, 8, 1024, 2048, False, False, ("bf16", "fp8", "i8")),
        ("glm_d64", 64, 128, 16, 8, 2048, 2048, True, False, ("bf16", "fp8", "i8")),
    ]
    if args.quick:
        cases = [
            ("mimo", 128, 16, 4, 8, 33, 17, False, True, ("bf16",)),
            ("glm", 128, 8, 4, 8, 24, 0, False, False, ("bf16", "fp8", "i8")),
            ("glm", 128, 8, 4, 8, 31, 5, True, False, ("bf16", "fp8", "i8")),
            ("glm", 128, 32, 8, 8, 1024, 1024, False, False, ("bf16", "fp8", "i8")),
            ("glmf", 64, 64, 64, 8, 25, 0, True, False, ("bf16",)),
            ("glm_d64", 64, 8, 4, 8, 33, 17, True, False, ("bf16", "fp8", "i8")),
            ("glm_d64", 64, 128, 16, 8, 248, 2048, False, False, ("bf16", "fp8", "i8")),
            ("glm_d64", 64, 128, 16, 8, 249, 2048, False, False, ("bf16", "fp8", "i8")),
            ("glm_d64", 64, 128, 16, 8, 2048, 2048, True, False, ("bf16", "fp8", "i8")),
        ]
    # Verify the real direct-out vs multi-partition boundary (block=8, tile_keys=32, min_tiles=8).
    assert (248 + 8 + 31) // 32 == 8 and (249 + 8 + 31) // 32 == 9
    timing_runs = 3 if args.quick else 5
    for family, dim, heads, kvh, block, context, window, causal, sink, formats in cases:
        ws_symbol = {
            "mimo": "cuteafd_mimo_dflash_attention_workspace",
            "glm": "cuteafd_glm_dflash_attention_workspace",
            "glm_d64": "cuteafd_glm_dflash_attention_workspace_d64",
            "glmf": "cuteafd_glmf_dspark_attention_workspace",
        }[family]
        attn_base = {
            "mimo": "cuteafd_mimo_dflash_attention",
            "glm": "cuteafd_glm_dflash_attention",
            "glm_d64": "cuteafd_glm_dflash_attention_d64",
            "glmf": "cuteafd_glmf_dspark_attention",
        }[family]
        slices = ((heads // kvh * block + 31) // 32 if family == "mimo"
                  else 2 if family in ("glm", "glm_d64") else 1)
        ring = max(257, context + 17)
        max_keys = context + block
        partitions = min((max_keys + 31) // 32, (2 * sms + kvh * slices - 1) // (kvh * slices))
        sequences_max = 16 if (family in ("glm", "glm_d64") and context in (248, 1024)) else 8
        q = torch.randn(sequences_max, block, heads, dim, device="cuda").bfloat16()
        k = torch.randn(sequences_max, block, kvh, dim, device="cuda").bfloat16()
        v = torch.randn_like(k)
        kr_raw = torch.randn(sequences_max, ring, kvh, dim, device="cuda").bfloat16()
        vr_raw = torch.randn_like(kr_raw)
        slots = torch.arange(sequences_max, device="cuda", dtype=torch.int32).flip(0).contiguous()
        lengths = torch.tensor([max(0, context - i % 3) for i in range(sequences_max)],
                               device="cuda", dtype=torch.int32)
        # Even sequences wrap across ring boundary 0 (including d128 scalar FP8/I8); odd stay contiguous.
        end_list = [
            (2 * ring + 1 + ((i * 7 + 5) % (l - 1))) if (l >= 2 and i % 2 == 0)
            else (2 * ring + l + 13 + i)
            for i, l in enumerate(lengths.tolist())
        ]
        ends = torch.tensor(end_list, device="cuda", dtype=torch.int32)
        if lengths.max().item() >= 2:
            assert any(
                ((e - l) % ring) > ((e - 1) % ring)
                for l, e in zip(lengths.tolist(), end_list) if l >= 2
            ), ("expected ring wrap", family, context, ring)
        sinks = torch.linspace(-3., 2., heads, device="cuda").bfloat16() if sink else None
        workspace_fn = getattr(lib, ws_symbol)
        arena = (workspace_fn(16, heads, kvh, block, max_keys) if family == "mimo"
                 else workspace_fn(16, kvh, max_keys))
        scalar_chunks = (min(max_keys, 1024 + 16) + 127) // 128
        scalar_stride = 32 if dim == 64 else 16
        arena_rows = max(slices * partitions * 32, scalar_chunks * scalar_stride)
        assert arena == 16 * kvh * arena_rows * (dim + 2) * 4
        # Smaller launches reuse the capacity arena; guard its exact admitted boundary.
        scratch = torch.full((arena + 256,), 173, device="cuda", dtype=torch.uint8)

        ring_inputs = {"bf16": (kr_raw, vr_raw, kr_raw, vr_raw)}
        if "fp8" in formats:
            ck = pack_fp8_ring(kr_raw.reshape(-1, kvh, dim))
            cv = pack_fp8_ring(vr_raw.reshape(-1, kvh, dim))
            ring_inputs["fp8"] = (ck, cv, unpack_fp8_ring(ck, kvh, dim).reshape(sequences_max, ring, kvh, dim),
                                  unpack_fp8_ring(cv, kvh, dim).reshape(sequences_max, ring, kvh, dim))
        if "i8" in formats:
            ik = pack_i8_ring(kr_raw.reshape(-1, kvh, dim))
            iv = pack_i8_ring(vr_raw.reshape(-1, kvh, dim))
            ring_inputs["i8"] = (ik, iv, unpack_i8_ring(ik, kvh, dim).reshape(sequences_max, ring, kvh, dim),
                                 unpack_i8_ring(iv, kvh, dim).reshape(sequences_max, ring, kvh, dim))

        for fmt in formats:
            kr_in, vr_in, kr_deq, vr_deq = ring_inputs[fmt]
            attn_sym = attn_base if fmt == "bf16" else f"{attn_base}_{fmt}"

            def launch_seq(native, sym, kr_buf, vr_buf, seq_count, output, workspace, mk=max_keys):
                pointers = [q[:seq_count].data_ptr(), k[:seq_count].data_ptr(), v[:seq_count].data_ptr(),
                            kr_buf.data_ptr(), vr_buf.data_ptr(),
                            slots[:seq_count].data_ptr(), lengths[:seq_count].data_ptr(), ends[:seq_count].data_ptr()]
                if family == "mimo":
                    pointers.append(sinks.data_ptr() if sinks is not None else None)
                return getattr(native, sym)(*pointers, output.data_ptr(),
                    workspace.data_ptr(), seq_count, block, heads, kvh, ring, mk,
                    *([window, int(causal)] if family in ("glm", "glm_d64", "glmf") else [window]),
                    dim ** -0.5, stream)

            out_large = torch.full_like(q, float("nan"))
            assert launch_seq(lib, attn_sym, kr_in, vr_in, sequences_max, out_large, scratch) == 0
            torch.cuda.synchronize()
            assert torch.all(scratch[arena:] == 173), (family, fmt, "workspace overrun")

            # Compact FP8/I8 readers must match the BF16 reader over dequantized rings bit-for-bit.
            # Note: I8 with queries<=16 routes per sequence across scalar_context=1024, so when a
            # batch straddles 1024 each sequence matches a singleton BF16 launch at its own max_keys.
            if fmt != "bf16":
                straddles_i8_threshold = (
                    fmt == "i8" and heads // kvh * block <= 16
                    and lengths.min().item() <= 1024 < lengths.max().item()
                )
                if straddles_i8_threshold:
                    for s in range(sequences_max):
                        own_mk = lengths[s].item() + block
                        out_s = torch.full((1, block, heads, dim), float("nan"), device="cuda", dtype=torch.bfloat16)
                        pointers = [q[s:s + 1].data_ptr(), k[s:s + 1].data_ptr(), v[s:s + 1].data_ptr(),
                                    kr_deq.data_ptr(), vr_deq.data_ptr(),
                                    slots[s:s + 1].data_ptr(), lengths[s:s + 1].data_ptr(), ends[s:s + 1].data_ptr()]
                        if family == "mimo":
                            pointers.append(sinks.data_ptr() if sinks is not None else None)
                        assert getattr(lib, attn_base)(*pointers, out_s.data_ptr(), scratch.data_ptr(),
                            1, block, heads, kvh, ring, own_mk,
                            *([window, int(causal)] if family in ("glm", "glm_d64", "glmf") else [window]),
                            dim ** -0.5, stream) == 0
                        torch.cuda.synchronize()
                        assert torch.equal(raw_bits(out_large[s]), raw_bits(out_s[0])), (
                            "compact i8 straddling scalar_context != singleton dequantized BF16",
                            family, fmt, dim, s, lengths[s].item(), window, causal)
                else:
                    out_deq = torch.full_like(q, float("nan"))
                    assert launch_seq(lib, attn_base, kr_deq, vr_deq, sequences_max, out_deq, scratch) == 0
                    torch.cuda.synchronize()
                    assert torch.equal(raw_bits(out_large), raw_bits(out_deq)), (
                        "compact ring != dequantized BF16", family, fmt, dim, context, window, causal)

            # Real `first-m-of-large-batch == batch-of-m` bitwise batch invariance.
            sub_batches = (1, 4, 8) if sequences_max == 16 else (1, 4)
            for m in sub_batches:
                out_m = torch.full((m, block, heads, dim), float("nan"), device="cuda", dtype=torch.bfloat16)
                assert launch_seq(lib, attn_sym, kr_in, vr_in, m, out_m, scratch) == 0
                torch.cuda.synchronize()
                assert torch.all(scratch[arena:] == 173), (family, fmt, m, "workspace overrun")
                assert torch.equal(raw_bits(out_m), raw_bits(out_large[:m])), (
                    "attention batch row invariance", family, fmt, dim, m, sequences_max, context)

            ref = fp64_attention_ref(q, k, v, kr_deq, vr_deq, slots, lengths, ends, sinks,
                                     block, heads, kvh, dim, ring, window, causal)
            maximum, max_row_rel_rms = assert_attention_close(
                out_large, ref, (family, fmt, sequences_max, context))

            def checked_launch(native, sym, output, workspace):
                status = launch_seq(native, sym, kr_in, vr_in, sequences_max, output, workspace)
                assert status == 0, (family, fmt, sequences_max, context, status)

            old_median = None
            if baseline is not None:
                old_fn = getattr(baseline, ws_symbol)
                old_bytes = (old_fn(sequences_max, heads, kvh, block, max_keys) if family == "mimo"
                             else old_fn(sequences_max, kvh, max_keys))
                old_workspace = torch.empty(old_bytes, device="cuda", dtype=torch.uint8)
                old_out = poisoned_like(q)
                checked_launch(baseline, attn_sym, old_out, old_workspace)
                torch.cuda.synchronize()
                if family == "glmf" and heads // kvh * block <= 16 and context <= 1024:
                    assert torch.equal(raw_bits(out_large), raw_bits(old_out)), (
                        family, sequences_max, context, "scalar arithmetic changed")
                else:
                    assert_attention_close(
                        out_large, old_out, ("attention baseline", family, fmt, dim, context))
                old_median = timed(lambda: checked_launch(baseline, attn_sym, old_out, old_workspace), timing_runs)
            median = timed(lambda: checked_launch(lib, attn_sym, out_large, scratch), timing_runs)
            route = "scalar" if heads // kvh * block <= 16 and context <= 1024 else "wmma"
            print(f"attention {family} fmt={fmt} route={route} dim={dim} heads={heads}/{kvh} "
                  f"sequences={sequences_max} context={context} window={window} causal={causal} sink={sink} "
                  f"max_abs={maximum:.3e} max_row_rel_rms={max_row_rel_rms:.3e} "
                  f"median_ms={median:.6f} baseline_ms={old_median} arena_bytes={arena}")

    # Cross-max_keys & mixed-length invariance with ring wrap:
    # - Contexts 248 (8 tiles -> partitions=1 direct_out) and 249 (9 tiles -> partitions=2 merge_kernel)
    #   straddle the real split-K partition boundary for block=8.
    # - For queries<=16 (8/4 heads), I8 routes per-sequence across scalar_context=1024 and stays
    #   bit-invariant across max_keys. BF16 and FP8 pick scalar vs WMMA from batch-wide max_keys
    #   (`draft_attention.cu:580-581`), so cross-max_keys bit-invariance across 1024 is excluded for
    #   BF16/FP8 (draft-only arithmetic choice); those formats are still checked against the FP64
    #   per-seq/per-row oracle, compact-vs-dequantized bit identity, and same-route bit invariance.
    mixed_lengths = [33, 1025, 0, 248, 249, 1024, 512, 1500]
    mixed_ring = 1600
    mixed_block = 8
    mixed_max_keys = max(mixed_lengths) + mixed_block
    mixed_families = (
        ("glm_d64", 64, 32, 4, ("bf16", "fp8", "i8"), False),
        ("glm_d64", 64, 8, 4, ("bf16", "fp8", "i8"), False),
        ("glm", 128, 32, 4, ("bf16", "fp8", "i8"), False),
        ("glm", 128, 8, 4, ("bf16", "fp8", "i8"), False),
        ("mimo", 128, 32, 4, ("bf16",), True),
    )
    if args.quick:
        mixed_families = mixed_families[:4]
    for family, dim, heads, kvh, formats, sink in mixed_families:
        ws_symbol = {
            "mimo": "cuteafd_mimo_dflash_attention_workspace",
            "glm": "cuteafd_glm_dflash_attention_workspace",
            "glm_d64": "cuteafd_glm_dflash_attention_workspace_d64",
        }[family]
        attn_base = {
            "mimo": "cuteafd_mimo_dflash_attention",
            "glm": "cuteafd_glm_dflash_attention",
            "glm_d64": "cuteafd_glm_dflash_attention_d64",
        }[family]
        seqs = len(mixed_lengths)
        q = torch.randn(seqs, mixed_block, heads, dim, device="cuda").bfloat16()
        k = torch.randn(seqs, mixed_block, kvh, dim, device="cuda").bfloat16()
        v = torch.randn_like(k)
        kr_raw = torch.randn(seqs, mixed_ring, kvh, dim, device="cuda").bfloat16()
        vr_raw = torch.randn_like(kr_raw)
        slots = torch.arange(seqs, device="cuda", dtype=torch.int32).flip(0).contiguous()
        lengths = torch.tensor(mixed_lengths, device="cuda", dtype=torch.int32)
        # Wrap most mixed sequences (33, 1025, 248, 249, 1024, 1500) across ring boundary 0; keep 512 contiguous.
        mixed_end_list = [
            (2 * mixed_ring + 1 + ((i * 37 + 11) % (l - 1))) if (l >= 2 and i != 6)
            else (2 * mixed_ring + l + 19 + i)
            for i, l in enumerate(mixed_lengths)
        ]
        ends = torch.tensor(mixed_end_list, device="cuda", dtype=torch.int32)
        assert any(
            ((e - l) % mixed_ring) > ((e - 1) % mixed_ring)
            for l, e in zip(mixed_lengths, mixed_end_list) if l >= 2
        ), ("expected mixed ring wrap", mixed_lengths, mixed_ring)
        sinks = torch.linspace(-3., 2., heads, device="cuda").bfloat16() if sink else None
        ws_fn = getattr(lib, ws_symbol)
        arena = (ws_fn(seqs, heads, kvh, mixed_block, mixed_max_keys) if family == "mimo"
                 else ws_fn(seqs, kvh, mixed_max_keys))
        scratch = torch.full((arena + 256,), 173, device="cuda", dtype=torch.uint8)

        for fmt in formats:
            if fmt == "bf16":
                kr_in, vr_in, kr_deq, vr_deq = kr_raw, vr_raw, kr_raw, vr_raw
            elif fmt == "fp8":
                kr_in = pack_fp8_ring(kr_raw.reshape(-1, kvh, dim))
                vr_in = pack_fp8_ring(vr_raw.reshape(-1, kvh, dim))
                kr_deq = unpack_fp8_ring(kr_in, kvh, dim).reshape(seqs, mixed_ring, kvh, dim)
                vr_deq = unpack_fp8_ring(vr_in, kvh, dim).reshape(seqs, mixed_ring, kvh, dim)
            else:
                kr_in = pack_i8_ring(kr_raw.reshape(-1, kvh, dim))
                vr_in = pack_i8_ring(vr_raw.reshape(-1, kvh, dim))
                kr_deq = unpack_i8_ring(kr_in, kvh, dim).reshape(seqs, mixed_ring, kvh, dim)
                vr_deq = unpack_i8_ring(vr_in, kvh, dim).reshape(seqs, mixed_ring, kvh, dim)
            attn_sym = attn_base if fmt == "bf16" else f"{attn_base}_{fmt}"

            def call_slice(sym, kr_buf, vr_buf, begin, end_idx, mk, out_buf):
                sl = slice(begin, end_idx)
                pointers = [q[sl].data_ptr(), k[sl].data_ptr(), v[sl].data_ptr(),
                            kr_buf.data_ptr(), vr_buf.data_ptr(),
                            slots[sl].data_ptr(), lengths[sl].data_ptr(), ends[sl].data_ptr()]
                if family == "mimo":
                    pointers.append(sinks.data_ptr() if sinks is not None else None)
                return getattr(lib, sym)(*pointers, out_buf.data_ptr(), scratch.data_ptr(),
                    end_idx - begin, mixed_block, heads, kvh, mixed_ring, mk,
                    *([0, 0] if family != "mimo" else [0]), dim ** -0.5, stream)

            out_all = poisoned_like(q)
            assert call_slice(attn_sym, kr_in, vr_in, 0, seqs, mixed_max_keys, out_all) == 0
            torch.cuda.synchronize()
            assert torch.all(scratch[arena:] == 173), ("mixed workspace overrun", family, fmt)
            ref = fp64_attention_ref(q, k, v, kr_deq, vr_deq, slots, lengths, ends, sinks,
                                     mixed_block, heads, kvh, dim, mixed_ring, 0, False)
            m_abs, m_rel = assert_attention_close(
                out_all, ref, ("mixed fp64", family, fmt, dim, heads, kvh))

            batch_route_switch = (heads // kvh * mixed_block <= 16 and fmt in ("bf16", "fp8"))
            if batch_route_switch and fmt != "bf16":
                out_all_bf16 = poisoned_like(q)
                assert call_slice(attn_base, kr_deq, vr_deq, 0, seqs, mixed_max_keys, out_all_bf16) == 0
                torch.cuda.synchronize()
                assert torch.equal(raw_bits(out_all), raw_bits(out_all_bf16)), (
                    "mixed batch compact != dequantized BF16", family, fmt, dim, heads, kvh)

            singletons = []
            for s in range(seqs):
                own_mk = mixed_lengths[s] + mixed_block
                out_one = poisoned_empty((1, mixed_block, heads, dim), dtype=torch.bfloat16)
                assert call_slice(attn_sym, kr_in, vr_in, s, s + 1, own_mk, out_one) == 0
                out_one_bf16 = poisoned_like(out_one)
                assert call_slice(attn_base, kr_deq, vr_deq, s, s + 1, own_mk, out_one_bf16) == 0
                torch.cuda.synchronize()
                singletons.append(out_one)
                assert torch.equal(raw_bits(out_one[0]), raw_bits(out_one_bf16[0])), (
                    "mixed singleton dequantized oracle", family, fmt, dim, heads, kvh, s, mixed_lengths[s])
                if batch_route_switch:
                    assert_attention_close(
                        out_one, ref[s:s + 1],
                        ("mixed singleton fp64", family, fmt, dim, heads, kvh, s, mixed_lengths[s]))
                    if mixed_lengths[s] > 1024:
                        assert torch.equal(raw_bits(out_one[0]), raw_bits(out_all[s])), (
                            "mixed wmma singleton invariance", family, fmt, dim, heads, kvh, s, mixed_lengths[s])
                    else:
                        # Same-route check: singleton forced to batch max_keys (WMMA) matches out_all[s] bit-for-bit.
                        out_wmma = poisoned_like(out_one)
                        assert call_slice(attn_sym, kr_in, vr_in, s, s + 1, mixed_max_keys, out_wmma) == 0
                        torch.cuda.synchronize()
                        assert torch.equal(raw_bits(out_wmma[0]), raw_bits(out_all[s])), (
                            "mixed same-route wmma invariance", family, fmt, dim, heads, kvh, s, mixed_lengths[s])
                else:
                    assert torch.equal(raw_bits(out_one[0]), raw_bits(out_all[s])), (
                        "cross-max_keys invariance", family, fmt, dim, heads, kvh, s, mixed_lengths[s])
            for m in (1, 3, 5):
                sub_mk = max(mixed_lengths[:m]) + mixed_block
                out_m = poisoned_empty((m, mixed_block, heads, dim), dtype=torch.bfloat16)
                assert call_slice(attn_sym, kr_in, vr_in, 0, m, sub_mk, out_m) == 0
                torch.cuda.synchronize()
                if batch_route_switch and max(mixed_lengths[:m]) <= 1024:
                    assert_attention_close(out_m, ref[:m], ("mixed scalar sub-batch fp64", family, fmt, dim, m))
                    assert torch.equal(raw_bits(out_m), raw_bits(torch.cat(singletons[:m], dim=0))), (
                        "mixed same-route scalar first-m invariance", family, fmt, dim, heads, kvh, m)
                else:
                    assert torch.equal(raw_bits(out_m), raw_bits(out_all[:m])), (
                        "mixed first-m invariance", family, fmt, dim, heads, kvh, m)
            if batch_route_switch:
                print(f"attention-mixed {family} fmt={fmt} dim={dim} heads={heads}/{kvh} "
                      f"lengths={mixed_lengths} (ring-wrapped): FP64 per-seq/row oracle "
                      f"(max_abs={m_abs:.3e} max_row_rel_rms={m_rel:.3e}) & same-route invariance PASS "
                      "[cross-max_keys bit-invariance across 1024 excluded: BF16/FP8 queries<=16 "
                      "selects scalar vs WMMA from batch max_keys]")
            else:
                print(f"attention-mixed {family} fmt={fmt} dim={dim} heads={heads}/{kvh} "
                      f"lengths={mixed_lengths} (ring-wrapped): FP64 per-seq/row oracle "
                      f"(max_abs={m_abs:.3e} max_row_rel_rms={m_rel:.3e}), cross-max_keys & "
                      "first-m bitwise invariance PASS")


def partition_profile(args):
    """Opt-in bounded CUDA-event timing; production partition policy is not modified."""
    from draft_kv_selftest import pack
    arms = [("baseline", args.library)] + [item.split("=", 1) for item in args.attention_partition_arm]
    libraries = []
    for label, path in arms:
        lib = C.CDLL(path)
        for dim in (64, 128):
            suffix = "_d64" if dim == 64 else ""
            fn = getattr(lib, "cuteafd_glm_dflash_attention" + suffix + "_fp8")
            fn.argtypes, fn.restype = [P] * 10 + [C.c_int32] * 8 + [C.c_float, P], C.c_int32
            ws = getattr(lib, "cuteafd_glm_dflash_attention_workspace" + suffix)
            ws.argtypes, ws.restype = [C.c_int32] * 3, C.c_uint64
        libraries.append((label, lib))
    torch.manual_seed(945)
    print("dim,heads,kv_heads,sequences,context,window,arm,median_us,cost_pct", flush=True)
    for dim, heads, kvh in ((128, 64, 8), (64, 128, 16)):
        suffix = "_d64" if dim == 64 else ""
        for sequences in (1, 4, 16):
            for context in (0, 32, 128, 512, 1024, 2048):
                block, ring = 8, max(64, context + 17)
                q = torch.randn(sequences, block, heads, dim, device="cuda").bfloat16()
                k = torch.randn(sequences, block, kvh, dim, device="cuda").bfloat16()
                v = torch.randn_like(k)
                kr = pack(torch.randn(sequences * ring, kvh, dim, device="cuda").bfloat16())
                vr = pack(torch.randn(sequences * ring, kvh, dim, device="cuda").bfloat16())
                slots = torch.arange(sequences, device="cuda", dtype=torch.int32)
                lengths = torch.full_like(slots, context)
                ends = torch.full_like(slots, 2 * ring + context + 13)
                launches, storage = [], []
                native_stream = torch.cuda.current_stream().cuda_stream
                for label, lib in libraries:
                    fn = getattr(lib, "cuteafd_glm_dflash_attention" + suffix + "_fp8")
                    size = getattr(lib, "cuteafd_glm_dflash_attention_workspace" + suffix)(sequences, kvh, context + block)
                    scratch = torch.empty(size, device="cuda", dtype=torch.uint8)
                    out = poisoned_like(q)
                    def launch(fn=fn, out=out, scratch=scratch, label=label):
                        status = fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), kr.data_ptr(), vr.data_ptr(),
                            slots.data_ptr(), lengths.data_ptr(), ends.data_ptr(), out.data_ptr(), scratch.data_ptr(),
                            sequences, block, heads, kvh, ring, context + block, 2048, 0, dim ** -.5,
                            native_stream)
                        assert status == 0, (label, status)
                    launch()
                    torch.cuda.synchronize()
                    launches.append((label, launch))
                    storage.append((scratch, out))
                # Interleave event-timed native launches within one session.
                samples = {label: [] for label, _ in launches}
                for repeat in range(7):
                    for label, launch in (launches if repeat % 2 == 0 else launches[::-1]):
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                        for _ in range(32):
                            launch()
                        b.record()
                        b.synchronize()
                        samples[label].append(a.elapsed_time(b) * 1000 / 32)
                baseline = sorted(samples["baseline"])[3]
                for label, _ in launches:
                    median = sorted(samples[label])[3]
                    print(f"{dim},{heads},{kvh},{sequences},{context},2048,{label},{median:.6f},{100*(median/baseline-1):.3f}", flush=True)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit_sha():
    try:
        return subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("--topk-baseline", help="sealed old library for exact top-k byte comparison")
    parser.add_argument("--head", help="checkpoint shard holding lm_head.weight (default: a synthetic head)")
    parser.add_argument("--head-input", action="append", help="actual BF16 final-norm row dump; may repeat")
    parser.add_argument("--head-shape", nargs=2, type=int, metavar=("VOCAB", "WIDTH"),
                        default=DEFAULT_HEAD_SHAPE, help="expected BF16 head dimensions")
    parser.add_argument("--head-rows", default="8,16,24,32,64,96,128", help="comma-separated row counts, at most 128")
    parser.add_argument("--profile-head", action="store_true",
                        help="one NVTX-labelled head/top-k shot inside cudaProfilerStart/Stop after checks")
    parser.add_argument("--fp8-shapes", help="comma-separated KxN shapes; overrides --quick's shape subset")
    parser.add_argument("--fp8-baseline",
                        help="sealed baseline library for FP8 numerical-tolerance and timing comparison "
                             "(exact in --row-quant-snapshot and scalar glmf attention)")
    parser.add_argument("--row-quant-snapshot", help="MLA drafter snapshot for exact real UK/UV repeated-scale oracle")
    parser.add_argument("--fp8-rows", default="8,16,32,64,128", help="comma-separated profiling row counts")
    parser.add_argument("--profile-fp8", action="store_true",
                        help="one NVTX-labelled projection shot after checks; use with --skip-head")
    parser.add_argument("--mimo-forward", help="MiMo dflash directory; run its forward instead of separate head/FP8 checks")
    parser.add_argument("--mimo-context", type=int, default=1024, help="fixed synthetic ring context length")
    parser.add_argument("--mimo-scale-rule", type=int, choices=(0, 1, 2), default=0,
                        help="FP8 weight scale rule: 0 amax (MiMo default), 1 pow2, 2 best")
    parser.add_argument("--profile-mimo", action="store_true", help="NVTX-labelled native forward after checks")
    parser.add_argument("--quick", action="store_true",
                        help="compact head/GEMM/body/attention subset, fewer timing runs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--topk-only", action="store_true", help="shared selector oracle, old-library bytes and timing")
    group.add_argument("--skip-head", action="store_true")
    group.add_argument("--head-only", action="store_true", help="skip unrelated FP8 checks")
    group.add_argument("--body-only", action="store_true",
                       help="DFlash2 body kernels (rmsnorm/conv/silu/qk_rope) across hidden 2304..8192 & rows..2048")
    group.add_argument("--attention-only", action="store_true",
                       help="shared attention d128+d64 BF16/FP8/I8 FP64 masks/tails, invariance and capacity gate")
    parser.add_argument("--attention-partition-arm", action="append", default=[], metavar="LABEL=LIB",
                        help="opt-in bounded partition timing; repeat for at most three candidate libraries")
    args = parser.parse_args()
    if args.attention_partition_arm:
        if not args.attention_only or len(args.attention_partition_arm) > 3 or any(
                "=" not in item or not all(item.split("=", 1)) for item in args.attention_partition_arm):
            parser.error("partition timing requires --attention-only and one to three LABEL=LIB arms")
        labels = [item.split("=", 1)[0] for item in args.attention_partition_arm]
        if "baseline" in labels or len(set(labels)) != len(labels):
            parser.error("partition arm labels must be distinct and not baseline")
        partition_profile(args)
        return
    try:
        args.head_rows = [int(value) for value in args.head_rows.split(",")]
    except ValueError:
        parser.error("--head-rows requires comma-separated integers")
    if not args.head_rows or any(rows < 1 or rows > 128 for rows in args.head_rows):
        parser.error("--head-rows must be in [1,128]")
    vocab, width = args.head_shape
    if vocab < 16 or vocab > 2147483647 or width < 256 or width > 6336 or width % 256:
        parser.error("head shape requires a supported vocabulary and width: multiple of 256, at most 6336")
    if (args.attention_only or args.body_only) and (
            args.profile_head or args.profile_fp8 or args.profile_mimo or args.mimo_forward):
        parser.error("--attention-only/--body-only cannot combine with another profile or forward gate")
    if args.profile_head and args.skip_head:
        parser.error("--profile-head requires head checks")
    if args.profile_fp8 and (args.head_only or args.profile_head or not args.skip_head):
        parser.error("--profile-fp8 requires --skip-head and one capture range")
    try:
        args.fp8_rows = [int(value) for value in args.fp8_rows.split(",")]
        args.fp8_shapes = [tuple(int(value) for value in shape.lower().split("x"))
                           for shape in args.fp8_shapes.split(",")] if args.fp8_shapes else None
    except ValueError:
        parser.error("invalid FP8 row counts or KxN shapes")
    if not args.fp8_rows or any(rows < 1 or rows > 2048 for rows in args.fp8_rows):
        parser.error("--fp8-rows must be in [1,2048]")
    if args.fp8_shapes and any(len(shape) != 2 or shape[0] < 128 or shape[0] % 128 or
                              shape[1] < 16 or shape[1] % 16 for shape in args.fp8_shapes):
        parser.error("--fp8-shapes requires K multiples of 128 and N multiples of 16")
    if args.profile_mimo and not args.mimo_forward:
        parser.error("--profile-mimo requires --mimo-forward")
    if args.mimo_forward and (args.profile_fp8 or args.profile_head or args.head_only):
        parser.error("--mimo-forward has its own profile range and cannot run separate head/FP8 checks")
    lib = bind(args.library)
    print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, "SMs")
    provenance = [f"commit={git_commit_sha()}", f"lib={Path(args.library).name}",
                  f"lib_sha256={file_sha256(args.library)}"]
    if args.fp8_baseline:
        provenance.append(f"fp8_baseline_sha256={file_sha256(args.fp8_baseline)}")
    if args.topk_baseline:
        provenance.append(f"topk_baseline_sha256={file_sha256(args.topk_baseline)}")
    print("selftest:", " ".join(provenance), flush=True)
    quick_skipped = []
    if args.quick:
        if not (args.row_quant_snapshot or args.topk_only or args.mimo_forward):
            if not (args.body_only or args.attention_only or args.head_only or args.fp8_shapes):
                quick_skipped.append(f"{len(SHAPES) - len(QUICK_SHAPES)} GEMM shapes")
            if not (args.attention_only or args.head_only or args.profile_fp8 or args.fp8_shapes):
                quick_skipped.append("hidden 6144/7168 (plus intermediate body rows and qk_rope d64 16/4 & 2048-row)")
            if not (args.body_only or args.head_only or args.profile_fp8 or args.fp8_shapes or args.profile_head):
                quick_skipped.append("20 of 29 attention cases, mixed MiMo")
        quick_skipped.append("fewer timing runs")
        print(f"selftest --quick: skips {', '.join(quick_skipped)}", flush=True)
    ran = []
    if args.row_quant_snapshot:
        row_quant_repeat_check(lib, args.row_quant_snapshot, args.fp8_baseline)
        ran.append("row-quant-repeat")
    elif args.topk_only:
        topk_check(lib, args)
        ran.append("topk")
    elif args.body_only:
        dflash_body_check(lib, args)
        ran.append("body(quick)" if args.quick else "body")
    elif args.attention_only:
        attention_check(lib, args)
        ran.append("attention(quick)" if args.quick else "attention")
    elif args.mimo_forward:
        mimo_forward_check(lib, args)
        ran.append("mimo-forward")
    else:
        if not args.skip_head:
            head_check(lib, args)
            ran.append("head(quick)" if args.quick else "head")
        if not args.head_only:
            fp8_check(lib, args)
            if args.fp8_shapes:
                ran.append("fp8(custom-shapes)")
            elif args.quick:
                ran.append("fp8(quick)")
            else:
                ran.append("fp8")
            if not args.profile_fp8 and not args.fp8_shapes:
                dflash_body_check(lib, args)
                ran.append("body(quick)" if args.quick else "body")
                if not args.profile_head:
                    attention_check(lib, args)
                    ran.append("attention(quick)" if args.quick else "attention")
    if ran == ["head", "fp8", "body", "attention"]:
        print("glm draft kernels: all checks passed (head, fp8, body, attention)")
    elif quick_skipped:
        print(f"glm draft kernels: passed subset [{', '.join(ran)}] (skipped: {', '.join(quick_skipped)})")
    else:
        print(f"glm draft kernels: passed subset [{', '.join(ran)}]")


if __name__ == "__main__":
    sys.exit(main())
