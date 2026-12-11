"""Compact GQA ring writer bytes and direct-reader dequantized-oracle gate.

Run inside a matching CUDA container: python native/tests/draft_kv_selftest.py LIBRARY
"""
import argparse
import ctypes as C

import torch

P, I, F = C.c_void_p, C.c_int32, C.c_float


def bind(path):
    lib = C.CDLL(path)
    signatures = {
        "glm_dflash_qk_rope": ([P] * 8 + [I] * 3 + [F] * 2 + [P], I),
        "mimo_dflash_qk_rope": ([P] * 8 + [I] * 4 + [F] * 3 + [P], I),
        "block_dspark_qk_rope": ([P] * 9 + [I] * 4 + [F] * 3 + [P], I),
        "glm_dflash_attention": ([P] * 10 + [I] * 8 + [F, P], I),
        "mimo_dflash_attention": ([P] * 11 + [I] * 7 + [F, P], I),
        "block_dspark_attention": ([P] * 10 + [I] * 9 + [F, P], I),
        "block_dspark_attention_paged": ([P] * 11 + [I] * 10 + [F, P], I),
    }
    for name, (args, result) in signatures.items():
        for suffix in ("", "_fp8"):
            function = getattr(lib, "cuteafd_" + name + suffix)
            function.argtypes, function.restype = args, result
    for name, count in (("block_dspark", 6), ("glm_dflash", 3), ("mimo_dflash", 5)):
        function = getattr(lib, "cuteafd_" + name + "_attention_workspace")
        function.argtypes, function.restype = [I] * count, C.c_uint64
    pack_fn = lib.cuteafd_block_dspark_kv_pack_fp8
    pack_fn.argtypes, pack_fn.restype = [P] * 5 + [I] * 3 + [P], I
    return lib


def plane_bytes(heads, dim):
    return (heads * (dim + 4) + 15) // 16 * 16


def pack(x):
    """CPU round-to-nearest division matches the shared Qwen/Step-5 writer."""
    x = x.cpu().float()
    rows, heads, dim = x.shape
    amax = x.abs().amax(-1)
    scales = torch.where(amax > 0, amax / 448.0, 1.0)
    inverse = 1.0 / scales
    codes = (x * inverse[..., None]).to(torch.float8_e4m3fn)
    out = torch.zeros(rows, plane_bytes(heads, dim), dtype=torch.uint8)
    out[:, :heads * dim] = codes.view(torch.uint8).reshape(rows, -1)
    out[:, heads * dim:heads * (dim + 4)] = scales.contiguous().view(torch.uint8).reshape(rows, -1)
    return out.cuda()


def unpack(x, heads, dim):
    codes = x[:, :heads * dim].contiguous().view(torch.float8_e4m3fn).float().reshape(-1, heads, dim)
    scales = x[:, heads * dim:heads * (dim + 4)].contiguous().view(torch.float32)
    return (codes * scales[..., None]).bfloat16()


def i8_plane_bytes(heads, dim):
    """K1 i8 record: codes, FP16 group64 scales, u8 zero points, 16-byte aligned."""
    groups = dim // 64
    return (heads * dim + heads * groups * 3 + 15) // 16 * 16


def unpack_i8(x, heads, dim):
    """K1 i8 records -> BF16, as draft_kv.cuh load8_int: RN((q - zp) * scale) in FP32."""
    groups = dim // 64
    rows = x.shape[0]
    codes = x[:, :heads * dim].reshape(rows, heads, groups, 64).int()
    scales = x[:, heads * dim:heads * dim + heads * groups * 2].contiguous().view(torch.float16)
    zps = x[:, heads * dim + heads * groups * 2:heads * dim + heads * groups * 3].int()
    values = (codes - zps.reshape(rows, heads, groups, 1)).float() * scales.float().reshape(rows, heads, groups, 1)
    return values.bfloat16().reshape(rows, heads, dim)


def window_table_width(window):
    """Rebased page-table entries per sequence for Paged { window: Some(W) } (PLAN 2.3)."""
    return (window - 1 + 63) // 64 + 1


def window_rebase(table, frontier, window):
    """One sequence's bounded scan over its absolute page table: (keys, end, row).

    Context keys scanned: min(frontier, W - 1). The upload starts at the page holding
    the oldest scanned key, so the kernel's end - keys + j indexes the rebased row."""
    keys = min(frontier, window - 1)
    first = (frontier - keys) // 64
    width = window_table_width(window)
    row = list(table[first:(frontier + 63) // 64])
    assert len(row) <= width, (frontier, window, len(row), width)
    return keys, frontier - 64 * first, row + [0] * (width - len(row))


def pinned_window_reference(q, k_block, v_block, k_context, v_context, frontier, window):
    """FP64 non-causal attention of one block at absolute `frontier` over decoded context
    keys 0 .. frontier - 1 and its block, under the pinned FlashAttention rule
    (third_party/transformers@62d7ebd7de modeling_flash_attention_utils.py:650-655):
    window_size=(W - 1, W - 1), applied only when the key length is above W.

    q [block, heads, dim]; k_block/v_block [block, kv_heads, dim];
    k_context/v_context [frontier, kv_heads, dim]."""
    block, heads, dim = q.shape
    kv_heads = k_block.shape[1]
    keys = torch.cat((k_context[:frontier], k_block)).double()
    values = torch.cat((v_context[:frontier], v_block)).double()
    key_positions = torch.arange(frontier + block, device=q.device)
    query_positions = torch.arange(frontier, frontier + block, device=q.device)
    if frontier + block > window:
        distance = key_positions[None] - query_positions[:, None]
        mask = (distance >= -(window - 1)) & (distance <= window - 1)
    else:
        mask = torch.ones(block, frontier + block, dtype=torch.bool, device=q.device)
    grouped = q.double().reshape(block, kv_heads, heads // kv_heads, dim)
    scores = torch.einsum("rkgd,nkd->kgrn", grouped, keys) * dim ** -0.5
    probabilities = scores.masked_fill(~mask[None, None], -torch.inf).softmax(-1)
    out = torch.einsum("kgrn,nkd->rkgd", probabilities, values)
    return out.reshape(block, heads, dim), mask


def windowed_paged_reader_check(lib):
    """Compact FP8 windowed paged reader vs the BF16 reader over dequantized pages, and
    both against the pinned-mask FP64 oracle (absolute pages rebased per PLAN 2.3)."""
    dim, heads, kvh = 128, 16, 2
    for window in (96, 130, 32768):
        for block in (1, 8):
            frontiers = (window - 1, window, window + 1, 2 * window + 37)
            longest = max(frontiers)
            pages = (longest + 63) // 64
            page_ids = torch.randperm(pages, device="cuda", dtype=torch.int32)
            physical = (page_ids.long()[torch.arange(longest, device="cuda") // 64] * 64
                        + torch.arange(longest, device="cuda") % 64)
            original_k = torch.randn(longest, kvh, dim, device="cuda").bfloat16()
            original_v = torch.randn_like(original_k)
            ck = torch.zeros(pages * 64, plane_bytes(kvh, dim), device="cuda", dtype=torch.uint8)
            cv = torch.zeros_like(ck)
            ck[physical], cv[physical] = pack(original_k), pack(original_v)
            k, v = unpack(ck, kvh, dim), unpack(cv, kvh, dim)
            width = window_table_width(window)
            size = lib.cuteafd_block_dspark_attention_workspace(len(frontiers), heads, kvh, block,
                                                                 window - 1 + block, dim)
            assert size > 0
            scratch = torch.full((size + 256,), 173, device="cuda", dtype=torch.uint8)
            tables, lengths, ends = [], [], []
            for frontier in frontiers:
                keys, end, row = window_rebase(page_ids.tolist(), frontier, window)
                tables.append(row)
                lengths.append(keys)
                ends.append(end)
            tables = torch.tensor(tables, device="cuda", dtype=torch.int32)
            lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
            ends = torch.tensor(ends, device="cuda", dtype=torch.int32)
            slots = torch.zeros(len(frontiers), device="cuda", dtype=torch.int32)
            q = (torch.randn(len(frontiers), block, heads, dim, device="cuda") * 4).bfloat16()
            kb = torch.randn(len(frontiers), block, kvh, dim, device="cuda").bfloat16()
            vb = torch.randn_like(kb)
            output, compact = torch.empty_like(q), torch.empty_like(q)
            geometry = [len(frontiers), block, heads, kvh, pages * 64, int(lengths.max()) + block,
                        window, 0, dim, width]

            def launch(suffix, kr, vr, out):
                assert getattr(lib, "cuteafd_block_dspark_attention_paged" + suffix)(
                    q.data_ptr(), kb.data_ptr(), vb.data_ptr(), kr.data_ptr(), vr.data_ptr(),
                    slots.data_ptr(), lengths.data_ptr(), ends.data_ptr(), tables.data_ptr(),
                    out.data_ptr(), scratch.data_ptr(), *geometry, dim ** -.5,
                    torch.cuda.current_stream().cuda_stream) == 0
            launch("", k, v, output)
            launch("_fp8", ck, cv, compact)
            torch.cuda.synchronize()
            assert torch.equal(output, compact), (window, block, "windowed paged FP8 reader")
            assert torch.all(scratch[size:] == 173), (window, block, "workspace overrun")
            context_k, context_v = k[physical], v[physical]
            for i, frontier in enumerate(frontiers):
                expected, _ = pinned_window_reference(q[i], kb[i], vb[i], context_k, context_v, frontier, window)
                delta = (output[i].double() - expected).abs().max().item()
                assert delta < 0.025, (window, block, frontier, delta)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch("_fp8", ck, cv, compact)
            compact.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(output, compact), "graph replay changed the windowed paged reader"
            print(f"windowed paged reader W{window} block{block}: FP8 == dequantized BF16, pinned mask oracle")


def writer_check(lib):
    stream = torch.cuda.current_stream().cuda_stream
    positions = torch.tensor([0, 63, 64, 2047, 2048, 262143], device="cuda", dtype=torch.int64)
    slots = torch.tensor([3, -1, 0, 5, 2, 4], device="cuda", dtype=torch.int32)
    for family, dim, heads, kvh in (("glm", 128, 8, 2), ("mimo", 128, 8, 2),
                                    ("dspark", 64, 8, 1), ("dspark", 128, 8, 2)):
        for queries in (0, heads):
            rows = len(positions)
            source = torch.randn(rows, queries + 2 * kvh, dim, device="cuda").bfloat16()
            source[0].zero_()
            qnorm = (torch.randn(dim, device="cuda") * .1 + 1).bfloat16()
            knorm = (torch.randn(dim, device="cuda") * .1 + 1).bfloat16()
            q = torch.empty(rows, queries, dim, device="cuda", dtype=torch.bfloat16)
            k = torch.zeros(rows, kvh, dim, device="cuda", dtype=torch.bfloat16)
            v = torch.zeros_like(k)
            cq = torch.empty_like(q)
            ck = torch.full((rows, plane_bytes(kvh, dim)), 0xA5, device="cuda", dtype=torch.uint8)
            cv = torch.full_like(ck, 0xA5)
            inv = torch.pow(10000., -torch.arange(dim // 2, device="cuda", dtype=torch.float32) * 2 / dim)
            name = {"glm": "glm_dflash", "mimo": "mimo_dflash", "dspark": "block_dspark"}[family]
            prefix = [source.data_ptr(), qnorm.data_ptr(), knorm.data_ptr(), positions.data_ptr(), slots.data_ptr()]
            tail = [rows, queries, kvh]
            if family == "dspark":
                prefix += [inv.data_ptr() if dim == 128 else None]
                tail += [dim, 10000., 1., 1e-6]
            elif family == "mimo":
                tail += [64, 10000., 1e-6, 0.75]
            else:
                tail += [10000., 1e-6]
            for suffix, outputs in (("", (q, k, v)), ("_fp8", (cq, ck, cv))):
                assert getattr(lib, "cuteafd_" + name + "_qk_rope" + suffix)(
                    *prefix, *[a.data_ptr() for a in outputs], *tail, stream) == 0
            torch.cuda.synchronize()
            assert torch.equal(q, cq), (family, dim, "query bytes")
            for expected, actual in ((pack(k), ck), (pack(v), cv)):
                written = torch.tensor([0, 2, 3, 4, 5], device="cuda")
                assert torch.equal(expected[written], actual[written]), (family, dim, "record bytes")
                assert torch.all(actual[1] == 0xA5), (family, dim, "negative slot wrote")
            print(f"writer {family} D{dim} Q{queries} H{kvh}: exact codes/scales/padding/query; negative slot intact")


def kv_pack_fp8_check(lib):
    stream = torch.cuda.current_stream().cuda_stream
    slots = torch.tensor([3, -1, 0, 5, 2, 4], device="cuda", dtype=torch.int32)
    for dim, kvh in ((64, 1), (128, 2), (128, 4)):
        rows = len(slots)
        k = torch.randn(rows, kvh, dim, device="cuda").bfloat16()
        v = torch.randn(rows, kvh, dim, device="cuda").bfloat16()
        k[0].zero_()
        v[0].zero_()
        ck = torch.full((rows, plane_bytes(kvh, dim)), 0xA5, device="cuda", dtype=torch.uint8)
        cv = torch.full_like(ck, 0xA5)
        assert lib.cuteafd_block_dspark_kv_pack_fp8(
            k.data_ptr(), v.data_ptr(), slots.data_ptr(), ck.data_ptr(), cv.data_ptr(),
            rows, kvh, dim, stream) == 0
        torch.cuda.synchronize()
        ek, ev = pack(k), pack(v)
        for src_row, dst_slot in enumerate(slots.tolist()):
            if dst_slot >= 0:
                assert torch.equal(ek[src_row], ck[dst_slot]), (dim, kvh, src_row, dst_slot, "k bytes")
                assert torch.equal(ev[src_row], cv[dst_slot]), (dim, kvh, src_row, dst_slot, "v bytes")
        assert torch.all(ck[1] == 0xA5) and torch.all(cv[1] == 0xA5), (dim, kvh, "untouched slot overwritten")
        # Identity slots (slots == nullptr) write row i -> row i.
        ck_id = torch.full_like(ck, 0x5A)
        cv_id = torch.full_like(cv, 0x5A)
        assert lib.cuteafd_block_dspark_kv_pack_fp8(
            k.data_ptr(), v.data_ptr(), None, ck_id.data_ptr(), cv_id.data_ptr(),
            rows, kvh, dim, stream) == 0
        torch.cuda.synchronize()
        assert torch.equal(ek, ck_id) and torch.equal(ev, cv_id), (dim, kvh, "identity pack bytes")
        print(f"kv_pack_fp8 D{dim} H{kvh}: exact scattered & identity codes/scales/padding; negative slot intact")


def attention_check(lib):
    stream = torch.cuda.current_stream().cuda_stream
    for family, dim, heads, kvh, block in (("glm", 128, 8, 2, 8), ("mimo", 128, 16, 2, 8),
                                           ("dspark", 64, 2, 1, 8), ("dspark", 128, 4, 2, 7)):
        for sequences in (1, 3):
            for context in (0, 33, 1024, 1031):
                ring = 1088
                slots = torch.arange(sequences - 1, -1, -1, device="cuda", dtype=torch.int32)
                lengths = torch.tensor([max(0, context - 7 * i) for i in range(sequences)], device="cuda", dtype=torch.int32)
                ends = torch.tensor([2 * ring + context + 17 + i for i in range(sequences)], device="cuda", dtype=torch.int32)
                original_k = torch.randn(sequences * ring, kvh, dim, device="cuda").bfloat16()
                original_v = torch.randn_like(original_k)
                ck, cv = pack(original_k), pack(original_v)
                k, v = unpack(ck, kvh, dim), unpack(cv, kvh, dim)
                kb = torch.randn(sequences * block, kvh, dim, device="cuda").bfloat16()
                vb = torch.randn_like(kb)
                q = torch.empty(sequences * block, heads, dim, device="cuda", dtype=torch.bfloat16)
                output, compact = torch.empty_like(q), torch.empty_like(q)
                if family == "glm":
                    size = lib.cuteafd_glm_dflash_attention_workspace(sequences, kvh, context + block)
                elif family == "mimo":
                    size = lib.cuteafd_mimo_dflash_attention_workspace(sequences, heads, kvh, block, context + block)
                else:
                    size = lib.cuteafd_block_dspark_attention_workspace(sequences, heads, kvh, block, context + block, dim)
                assert size > 0
                scratch = torch.empty(size, device="cuda", dtype=torch.uint8)
                sinks = torch.randn(heads, device="cuda").bfloat16()
                name = {"glm": "glm_dflash", "mimo": "mimo_dflash", "dspark": "block_dspark"}[family]
                for amplitude in (.2, 4.):  # Flat AND peaked score regimes.
                    q.normal_().mul_(amplitude)
                    for masking in (0, 1):
                        common = [q.data_ptr(), kb.data_ptr(), vb.data_ptr()]
                        tables = [slots.data_ptr(), lengths.data_ptr(), ends.data_ptr()]
                        dims = [sequences, block, heads, kvh, ring, context + block]
                        dims += ([0, masking, dim] if family == "dspark"
                                 else [128 * masking, masking] if family == "glm" else [128 * masking])
                        def launch(suffix, kr, vr, out):
                            pointers = common + [kr.data_ptr(), vr.data_ptr()] + tables
                            if family == "mimo":
                                pointers += [sinks.data_ptr()]
                            assert getattr(lib, "cuteafd_" + name + "_attention" + suffix)(
                                *pointers, out.data_ptr(), scratch.data_ptr(), *dims, dim ** -.5,
                                torch.cuda.current_stream().cuda_stream) == 0
                        launch("", k, v, output)
                        launch("_fp8", ck, cv, compact)
                        torch.cuda.synchronize()
                        assert torch.equal(output, compact), (family, dim, sequences, context, amplitude, masking,
                            (output.float() - compact.float()).abs().max().item())
                        if context == 33 and amplitude == 4. and masking == 1:
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                launch("_fp8", ck, cv, compact)
                            compact.zero_()
                            graph.replay()
                            torch.cuda.synchronize()
                            assert torch.equal(output, compact), "graph replay changed compact reader"
                print(f"reader {family} D{dim} C{sequences} context={context}: byte-exact dequantized oracle, flat/peaked, masks/wrap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    args = parser.parse_args()
    torch.manual_seed(595)
    lib = bind(args.library)
    writer_check(lib)
    kv_pack_fp8_check(lib)
    attention_check(lib)
    windowed_paged_reader_check(lib)
    print("compact GQA ring kernel gate passed")


if __name__ == "__main__":
    main()
