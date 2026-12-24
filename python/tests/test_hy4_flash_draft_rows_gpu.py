"""Opt-in GPU check for Hy4.1-flash's drafter (#1237): the draft attention exported for Hy4-flash's six rows a request
runs seven, and neither it nor the logit correction's programs touch anything behind their operands."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
REQUESTS, BLOCK, RECALL = 64, 7, 2048
ROWS, WIDTH = REQUESTS * BLOCK, RECALL + BLOCK
EXPORTED_ROWS = 6 * REQUESTS
# As in the drafter's workspace (`attention_scratch_bytes`): 16 partials of 1,028 bytes a row and head.
PARTIAL_BYTES = 16 * 1028
FORMATS = {"bf16": "bf16", "fp8": "fp8", "i8": "i8:bf16", "i8_i8": "i8:i8", "i4": "i4:bf16", "i4_i8": "i4:i8",
           "i4m": "i4m:bf16", "i4m_i8": "i4m:i8"}


def modules():
    import torch
    for path in ("python/tools/lib", "python/tools/aot"):
        sys.path.insert(0, str(ROOT / path))
    import _pinned_sparkinfer  # noqa: F401
    import export_b12x_dsv4_aot as exporter
    import export_b12x_hy4_aot as hy4
    return torch, exporter, hy4


@pytest.fixture(scope="module", autouse=True)
def card():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("needs an SM120 card")


def attention_case(torch, exporter, hy4, tag, tp):
    """The exported program and the inputs of 64 requests with seven rows each, laid out as the engine does."""
    from b12x.attention._shared.kv_int_quant import mla_record_layout, pack_mla_record_torch, parse_mla_kv_cache
    records = [(kv, name) for name, kv in FORMATS.items() if name.startswith(("i8", "i4")) and "i4m" not in name]
    build = {name: build for name, _, _, build in hy4.programs(tp, 64, 4096, 262144, records)}
    program = build[f"draft_attention_{tag}"]()
    heads, generator = 32 // tp, torch.Generator(device="cuda").manual_seed(1237)
    assert program.geometry["max_rows"] == EXPORTED_ROWS
    assert program.scratch_bytes(ROWS) == {"scratch": ROWS * heads * PARTIAL_BYTES}

    def random(*shape):
        return (torch.randn(shape, generator=generator, device="cuda") * .2).bfloat16()

    latent, rope = random(REQUESTS * WIDTH, 512), random(REQUESTS * WIDTH, 64)
    if tag == "bf16":
        kv = torch.cat((latent, rope), dim=-1)
    elif tag == "fp8":
        # Any finite E4M3 codes will do, with four F32 scales and the BF16 RoPE key.
        at, n = mla_record_layout("fp8", "bf16"), REQUESTS * WIDTH
        kv = torch.randint(0, 0x70, (n, at.record_bytes), generator=generator, device="cuda", dtype=torch.uint8)
        kv |= torch.randint(0, 2, kv.shape, generator=generator, device="cuda", dtype=torch.uint8) << 7
        kv[:, at.latent_scales_offset:][:, :16] = torch.full((n, 4), .002, device="cuda").view(torch.uint8)
        kv[:, at.rope_payload_offset:][:, :128] = rope.view(torch.uint8).reshape(n, 128)
    else:
        kv = pack_mla_record_torch(latent, rope, parse_mla_kv_cache(FORMATS[tag], latent_dim=512, rope_dim=64))
    slots = torch.arange(WIDTH, device="cuda", dtype=torch.int32)
    table = torch.full((ROWS, WIDTH), -1, device="cuda", dtype=torch.int32)
    lengths = torch.empty(ROWS, device="cuda", dtype=torch.int32)
    for row in range(ROWS):
        request, offset = divmod(row, BLOCK)
        recall = (7, 2048, 2045, 1000)[request % 4]
        # The recalled records, then the block's own up to this row.
        seen = torch.cat((slots[:recall], slots[RECALL:RECALL + offset + 1])) + request * WIDTH
        table[row, :len(seen)], lengths[row] = seen, len(seen)
    return SimpleNamespace(program=program, heads=heads, kv=kv, query=random(ROWS, heads, 576), table=table, lengths=lengths)


def attention_operands(torch, case, first, rows):
    """Inputs and exactly sized, NaN-filled outputs for `rows` rows from `first`."""
    cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    return ([case.query[first:first + rows], case.kv, case.table[first:first + rows], case.lengths[first:first + rows], cu],
            [torch.full((rows, case.heads, 512), float("nan"), device="cuda", dtype=torch.bfloat16),
             torch.full((rows, case.heads), float("nan"), device="cuda")],
            [torch.zeros(rows * case.heads * PARTIAL_BYTES, device="cuda", dtype=torch.uint8)])


def run(torch, program, operands, scalars):
    inputs, outputs, scratch = operands
    program.launch(*(t.contiguous() for t in inputs), *outputs, *scratch, scalars=scalars)
    torch.cuda.synchronize()
    return outputs


def guarded(torch, size):
    """`size` device bytes that end at an unmapped page, up to 15 bytes before it: operands are 16-byte aligned."""
    import cuda.bindings.driver as d

    def ok(result):
        assert result[0] == d.CUresult.CUDA_SUCCESS, result
        return result[1] if len(result) == 2 else None

    prop = d.CUmemAllocationProp()
    prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = torch.cuda.current_device()
    page = ok(d.cuMemGetAllocationGranularity(prop, d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
    held = -(-size // page) * page
    base = ok(d.cuMemAddressReserve(held + page, 0, 0, 0))
    ok(d.cuMemMap(base, held, 0, ok(d.cuMemCreate(held, prop, 0)), 0))
    access = d.CUmemAccessDesc()
    access.location = prop.location
    access.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    ok(d.cuMemSetAccess(base, held, [access], 1))
    address = int(base) + held - -(-size // 16) * 16
    return SimpleNamespace(data_ptr=lambda: address, size=size)


def copy(target, source, size):
    import cuda.bindings.driver as d
    result = d.cuMemcpyDtoD(target.data_ptr(), source.data_ptr(), size)
    assert result[0] == d.CUresult.CUDA_SUCCESS, result


def run_guarded(torch, launch, operands, scalars, want, short):
    """The same launch with an unmapped page behind each operand. If operand `short` lacks its last row, the launch itself
    must fault: that is decided before anything is read back."""
    import cuda.bindings.driver as d
    tensors = [t.contiguous() for group in operands for t in group]
    inputs, outputs = len(operands[0]), len(operands[1])
    held = [guarded(torch, t.nbytes - (t.nbytes // scalars[0] if index == short else 0)) for index, t in enumerate(tensors)]
    for target, tensor in list(zip(held, tensors))[:inputs]:
        copy(target, tensor, target.size)
    before = d.cuCtxSynchronize()[0]
    assert before == d.CUresult.CUDA_SUCCESS, f"before the launch: {before!r}"
    failed = None
    try:
        launch(*held, scalars=scalars)
    except Exception as error:  # a later kernel of the program can meet the fault of an earlier one
        failed = error
    after = d.cuCtxSynchronize()[0]
    if short >= 0:
        assert after == d.CUresult.CUDA_ERROR_ILLEGAL_ADDRESS, f"no access fault in the launch: {after!r}, {failed!r}"
        print("launch faulted", flush=True)
        os._exit(0)  # the CUDA context is gone
    assert failed is None and after == d.CUresult.CUDA_SUCCESS, f"{after!r}, {failed!r}"
    for target, expected in zip(held[inputs:inputs + outputs], want):
        got = torch.empty_like(expected)
        copy(got, target, expected.nbytes)
        torch.cuda.synchronize()
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))


def check(kind, tag, tp, splits, short):
    """One case in a process of its own: a fault ends the CUDA context."""
    torch, exporter, hy4 = modules()
    if kind in ("attention", "no-op"):
        case = attention_case(torch, exporter, hy4, tag, tp)

        def launch(first, rows):
            return run(torch, case.program, attention_operands(torch, case, first, rows), (rows, rows, WIDTH, splits))

        want = launch(0, ROWS)
        assert all(torch.isfinite(out).all() for out in want)
        # Two launches within the exported row count give the same bits.
        parts = [launch(0, EXPORTED_ROWS), launch(EXPORTED_ROWS, ROWS - EXPORTED_ROWS)]
        for index, whole in enumerate(want):
            joined = torch.cat([part[index] for part in parts])
            assert torch.equal(whole.view(torch.uint8), joined.view(torch.uint8)), ("attn", "lse")[index]
        guarded_launch = case.program.launch if kind == "attention" else lambda *operands, scalars: None
        run_guarded(torch, guarded_launch, attention_operands(torch, case, 0, ROWS), (ROWS, ROWS, WIDTH, splits), want, short)
    else:
        from b12x.integration.cuteafd.pointwise import compile_gated_residual_bf16_aot
        generator = torch.Generator(device="cuda").manual_seed(1237)

        def random(*shape):
            return torch.randn(shape, generator=generator, device="cuda").bfloat16()

        for rows in (1, 7, 9, 16, 17, 64):
            if kind == "slot_scale":
                program, delta, scale = compile_gated_residual_bf16_aot(width=128), random(rows, 128), random(1).expand(128)
                inputs = [torch.zeros_like(delta), delta, scale.contiguous()]
                out = torch.empty(rows, 128, device="cuda", dtype=torch.bfloat16)
                exact = (delta.float() * scale.float()).bfloat16()
            else:
                program, x, w = exporter.compile_draft_bf16_projection(128, 120832, "f32"), random(rows, 128), random(120832, 128)
                inputs, out = [x, w], torch.empty(rows, 120832, device="cuda")
                exact = x.double() @ w.double().T
            want = [t.clone() for t in run(torch, program, (inputs, [out], []), (rows,))]
            if kind == "slot_scale":
                assert torch.equal(want[0], exact), rows
            else:
                assert (want[0] - exact).abs().max() < 1e-3, rows
            run_guarded(torch, program.launch, (inputs, [out], []), (rows,), want, short)
    print("guarded ok", flush=True)


def in_process(*arguments):
    return subprocess.run([sys.executable, __file__, *map(str, arguments)], capture_output=True, text=True, timeout=900)


@pytest.mark.parametrize("splits", [1, 16])  # the engine's, and the layout's most
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("tag", FORMATS)
def test_seven_rows_run_on_the_six_row_attention(tag, tp, splits):
    done = in_process("attention", tag, tp, splits, -1)
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@pytest.mark.parametrize("kind", ["slot_scale", "logit_out"])
def test_the_logit_correction_stays_within_its_rows(kind):
    done = in_process(kind, "-", 1, 1, -1)
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


# The output one row short, and with 16 splits the scratch.
SHORT = [("bf16", 1, 5), ("i8", 1, 5), ("bf16", 16, 7), ("i8", 16, 7)]


@pytest.mark.parametrize("tag, splits, short", SHORT)
def test_one_missing_row_faults(tag, splits, short):
    done = in_process("attention", tag, 1, splits, short)
    assert done.returncode == 0 and "launch faulted" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@pytest.mark.parametrize("tag, splits, short", SHORT)
def test_a_launch_that_writes_nothing_is_no_fault(tag, splits, short):
    done = in_process("no-op", tag, 1, splits, short)
    assert done.returncode != 0 and "launch faulted" not in done.stdout, done.stdout
    assert "no access fault in the launch" in done.stderr and "CUDA_SUCCESS" in done.stderr, done.stderr[-2500:]


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
