"""Target vocabulary heads on a checkpoint's real BF16 head: error and time of each route.

Usage: python native/tests/target_head_selftest.py /path/to/libcuteafd_native.so SNAPSHOT [SNAPSHOT ...]
           [--rows 1,4,8,16,64] [--runs 50] [--invariant]
           [--row-sweep | --row-sweep-128] [--strict-pedantic]

Run with Python containing CUDA PyTorch, on one GPU. For each snapshot, reads the BF16 head
(`lm_head.weight` or DeepSeek's `head.weight`) and the final norm weight, builds final-norm-like
rows (unit-RMS Gaussian rows times the norm weight, BF16) and compares three routes against an FP64
product of the same BF16 operands:

- pedantic: `cuteafd_vocabulary_head_launch_width`, cuBLAS with CUBLAS_COMPUTE_32F_PEDANTIC (FP32
  products and sums on CUDA cores) at every admitted vocabulary width;
- few: `cuteafd_vocab_head_rows`, FP32 products and sums, one read of the head per 8 rows (up to
  24 rows, widths it admits);
- tensor: `cuteafd_vocabulary_head_launch_tensor_op`, BF16 tensor cores with FP32 accumulation.

Per route: max |error| / max |logit|, top-1 agreement with FP64, and the mean and max KL(FP64 ||
route) of the softmax. Times: the median of single launches and the mean over a back-to-back burst
(as decode runs them, so a power-capped GPU shows its throttled clock).
"""
import argparse
import ctypes as C
import json
import os
import struct
import sys

import torch

P = C.c_void_p


def bind(path, invariant=False):
    lib = C.CDLL(path)
    if invariant:
        lib.cuteafd_vocabulary_head_launch_tensor_op = lib.cuteafd_vocabulary_head_launch_tensor_invariant
    sig = {
        "cuteafd_vocab_head_rows": ([P, P, P, C.c_int32, C.c_int32, C.c_int32, P], C.c_int32),
        "cuteafd_vocabulary_head_create_vocab": ([P, C.c_uint64, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.POINTER(P)],
                                                 C.c_int32),
        "cuteafd_vocabulary_head_launch_width": ([P, P, P, P, C.c_int32, P], C.c_int32),
        "cuteafd_vocabulary_head_launch_tensor_op": ([P, P, P, P, C.c_int32, P], C.c_int32),
        "cuteafd_v41_markov_destroy": ([P], C.c_int32),
    }
    for name, (args, ret) in sig.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, ret
    return lib


def tensor(snapshot, names):
    """The first of `names` in the snapshot as a GPU BF16 tensor, and its name."""
    weight_map = json.load(open(os.path.join(snapshot, "model.safetensors.index.json")))["weight_map"]
    name = next(n for n in names if n in weight_map)
    with open(os.path.join(snapshot, weight_map[name]), "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(size))[name]
        assert meta["dtype"] == "BF16", (name, meta)
        start, end = meta["data_offsets"]
        f.seek(8 + size + start)
        data = bytearray(f.read(end - start))
    return torch.frombuffer(data, dtype=torch.bfloat16).view(*meta["shape"]).cuda(), name


def timed(fn, runs):
    fn()
    torch.cuda.synchronize()
    single = []
    for _ in range(runs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        single.append(a.elapsed_time(b))
    single.sort()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(runs * 4):
        fn()
    b.record()
    b.synchronize()
    return single[len(single) // 2], a.elapsed_time(b) / (runs * 4)


def check_batch(name, route, got, alone, strict):
    rows = got.shape[0]
    expected = alone[:rows]
    diff = (got - expected).abs().max().item()
    byte_equal = torch.equal(got.view(torch.int32), expected.view(torch.int32))
    print(f"  row-sweep {route:8s} k={rows:2d} byte_equal={byte_equal} max_diff={diff:.9g}", flush=True)
    if strict and not byte_equal:
        raise AssertionError((name, route, rows, diff))
    return diff


def check_graphs(name, route, launch, handle, x, weight, out, expected):
    sweep_rows = expected.shape[0]
    # Capture several shapes before replaying any: later layout mutations must
    # not alter an earlier graph's launch or overwrite its workspace contract.
    graphs = []
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    for k in (1, 2, 16, 64, 65, 128):
        if k > sweep_rows:
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            assert launch(
                handle, x.data_ptr(), weight.data_ptr(), out.data_ptr(), k,
                capture_stream.cuda_stream) == 0
        graphs.append((k, graph))
    for k, graph in graphs:
        out[:k].fill_(float("nan"))  # A skipped replay must not reuse the sweep output.
        graph.replay()
        torch.cuda.synchronize()
        equal = torch.equal(out[:k].view(torch.int32), expected[:k].view(torch.int32))
        print(f"  {route} graph rows={k} byte_equal={equal}", flush=True)
        assert equal, (name, route, "graph", k)


def check(lib, snapshot, rows_list, runs, sweep_rows=0, invariant=False, part=0, parts=1, strict_pedantic=False):
    weight, head_name = tensor(snapshot, ["lm_head.weight", "head.weight", "language_model.lm_head.weight"])
    norm, norm_name = tensor(snapshot, ["model.norm.weight", "norm.weight", "model.language_model.norm.weight"])
    norm = norm.float()
    if norm.abs().mean() < 0.5:  # zero-centred RMSNorm (Qwen 3.x: 1 + w)
        norm = 1 + norm
    first, last = weight.shape[0] * part // parts, weight.shape[0] * (part + 1) // parts
    weight = weight[first:last]
    vocab, width = weight.shape
    max_rows = max(max(rows_list), sweep_rows, 1)
    torch.manual_seed(53)
    x = torch.randn(max_rows, width, device="cuda")
    x = (x / x.pow(2).mean(1, keepdim=True).sqrt() * norm).bfloat16()
    workspace = torch.empty(4 << 20, device="cuda", dtype=torch.uint8)
    handle = P()
    assert lib.cuteafd_vocabulary_head_create_vocab(workspace.data_ptr(), workspace.numel(), width, max_rows, vocab,
                                                    0, C.byref(handle)) == 0
    tensor_workspace = torch.empty_like(workspace)
    tensor_handle = P()
    assert lib.cuteafd_vocabulary_head_create_vocab(
        tensor_workspace.data_ptr(), tensor_workspace.numel(), width, max_rows, vocab,
        int(invariant), C.byref(tensor_handle)) == 0
    out = torch.empty(max_rows, vocab, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    few_ok = width % 256 == 0 and 8 * width * 2 <= 99 * 1024

    def launch(route, rows):
        if route == "pedantic":
            status = lib.cuteafd_vocabulary_head_launch_width(handle, x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                                                              rows, stream)
        elif route == "tensor":
            status = lib.cuteafd_vocabulary_head_launch_tensor_op(tensor_handle, x.data_ptr(), weight.data_ptr(),
                                                                  out.data_ptr(), rows, stream)
        else:
            status = lib.cuteafd_vocab_head_rows(x.data_ptr(), weight.data_ptr(), out.data_ptr(), rows, width, vocab,
                                                 stream)
        assert status == 0, (route, rows, status)

    routes = ["pedantic", "tensor"] + (["few"] if few_ok else [])
    snapshot_path = snapshot.rstrip("/")
    parent = os.path.dirname(snapshot_path)
    name = os.path.basename(os.path.dirname(parent) if os.path.basename(parent) == "snapshots" else snapshot_path)
    if parts > 1:
        name += f" shard {part + 1}/{parts} tokens {first}..{last}"
    print(f"{name}: {head_name} [{vocab}, {width}]")
    # Errors over 16 rows (or fewer) against FP64 of the same BF16 operands.
    n = min(16, max_rows)
    ref = torch.cat([x[:n].double() @ weight[v:v + 16384].double().T for v in range(0, vocab, 16384)], dim=1)
    ref_log = torch.log_softmax(ref, dim=1)
    scale = ref.abs().amax().item()
    for route in routes:
        launch(route, n)
        torch.cuda.synchronize()
        got = out[:n].double()
        err = (got - ref).abs().amax().item() / scale
        top1 = (got.argmax(1) == ref.argmax(1)).float().mean().item()
        kl = (ref_log.exp() * (ref_log - torch.log_softmax(got, dim=1))).sum(1)
        print(f"  {route:8s} max|err|/max|logit| {err:.2e}  top-1 {100 * top1:.1f}%  KL mean {kl.mean().item():.2e} "
              f"max {kl.max().item():.2e}  max|dlogit| {(got - ref).abs().amax().item():.2e}")
    # Row-count invariance: each row computed in a batch of k rows against the same row alone, and
    # against FP64, for every requested width (speculative verify batches vs single-row decode).
    if sweep_rows:
        ref_all = torch.cat([x[:sweep_rows].double() @ weight[v:v + 16384].double().T for v in range(0, vocab, 16384)], dim=1)
        ref_lp = torch.log_softmax(ref_all, dim=1)
        for route in ("pedantic", "tensor"):
            alone = torch.empty_like(out[:sweep_rows])
            for r in range(sweep_rows):
                xr = x[r:r + 1]
                status = (lib.cuteafd_vocabulary_head_launch_width if route == "pedantic"
                          else lib.cuteafd_vocabulary_head_launch_tensor_op)(handle if route == "pedantic" else tensor_handle, xr.data_ptr(), weight.data_ptr(),
                                                                              alone[r:r + 1].data_ptr(), 1, stream)
                assert status == 0
            worst_lp, worst_inv, worst_k = 0.0, 0.0, 0
            for k in range(1, sweep_rows + 1):
                launch(route, k)
                torch.cuda.synchronize()
                got = out[:k]
                lp = torch.log_softmax(got.double(), dim=1)
                d_ref = (lp.gather(1, ref_all[:k].argmax(1, keepdim=True)) - ref_lp[:k].gather(1, ref_all[:k].argmax(1, keepdim=True))).abs().max().item()
                d_inv = check_batch(name, route, got, alone, invariant if route == "tensor" else strict_pedantic)
                if d_ref > worst_lp:
                    worst_lp, worst_k = d_ref, k
                worst_inv = max(worst_inv, d_inv)
            print(f"  {route:8s} rows 1..{sweep_rows}: max |top-1 log-prob - FP64| {worst_lp:.2e} nats (at {worst_k} rows), "
                  f"max |logit(batch of k) - logit(alone)| {worst_inv:.2e}")
            if route == "pedantic" and strict_pedantic:
                check_graphs(name, route, lib.cuteafd_vocabulary_head_launch_width,
                             handle, x, weight, out, alone)
    if invariant and sweep_rows:
        # Distinct capacities must choose the same reduction, not just one handle.
        expected = alone
        for capacity in (1, 16, 64, 128, 4096, 65536):
            other = P()
            assert lib.cuteafd_vocabulary_head_create_vocab(
                workspace.data_ptr(), workspace.numel(), width, capacity, vocab, 1, C.byref(other)) == 0
            try:
                k = min(capacity, sweep_rows)
                assert lib.cuteafd_vocabulary_head_launch_tensor_op(
                    other, x.data_ptr(), weight.data_ptr(), out.data_ptr(), k, stream) == 0
                torch.cuda.synchronize()
                equal = torch.equal(out[:k].view(torch.int32), expected[:k].view(torch.int32))
                print(f"  capacity={capacity} rows={k} byte_equal={equal}", flush=True)
                assert equal, (name, capacity)
            finally:
                assert lib.cuteafd_v41_markov_destroy(other) == 0
        check_graphs(name, "tensor", lib.cuteafd_vocabulary_head_launch_tensor_op,
                     tensor_handle, x, weight, out, expected)
    print(f"  ms (median single / burst mean of {runs * 4}): rows " + "  ".join(f"{r:>17s}" for r in routes))
    for rows in rows_list:
        cells = []
        for route in routes:
            if route == "few" and rows > 24:
                cells.append(f"{'-':>17s}")
                continue
            single, burst = timed(lambda: launch(route, rows), runs)
            cells.append(f"{single:8.3f} / {burst:6.3f}")
        print(f"  {rows:4d} " + "  ".join(cells))
    assert lib.cuteafd_v41_markov_destroy(tensor_handle) == 0
    assert lib.cuteafd_v41_markov_destroy(handle) == 0
    del weight, out, ref, ref_log
    torch.cuda.empty_cache()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("snapshots", nargs="+")
    parser.add_argument("--rows", default="1,4,8,16,64")
    parser.add_argument("--runs", type=int, default=50)
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--row-sweep", dest="sweep_rows", action="store_const", const=64, default=0,
                       help="compare batch sizes 1..64 against singleton launches and FP64")
    sweep.add_argument("--row-sweep-128", dest="sweep_rows", action="store_const", const=128,
                       help="extend the sweep through 128 rows independently of --rows timings")
    parser.add_argument("--strict-pedantic", action="store_true",
                        help="fail the sweep on any bit difference in the diagnostic pedantic route")
    parser.add_argument("--vocab-parts", default="1", help="comma-separated vocabulary partition counts")
    parser.add_argument("--invariant", action="store_true", help="test the fixed target-only tensor configuration")
    args = parser.parse_args(argv)
    if args.strict_pedantic and not args.sweep_rows:
        parser.error("--strict-pedantic requires --row-sweep or --row-sweep-128")
    return args


def main():
    args = parse_args()
    lib = bind(args.library, args.invariant)
    print(f"tensor route: {'fixed' if args.invariant else 'heuristic'}")
    print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, "SMs")
    rows = [int(r) for r in args.rows.split(",")]
    for snapshot in args.snapshots:
        for parts in map(int, args.vocab_parts.split(",")):
            assert parts > 0
            for part in range(parts):
                check(lib, snapshot, rows, args.runs, args.sweep_rows, args.invariant, part, parts,
                      strict_pedantic=args.strict_pedantic)
    print("target heads: done")


if __name__ == "__main__":
    sys.exit(main())
