#!/usr/bin/env python3
"""#1505 SM121 GPU numeric verification of FITQ 2.0 short EP groups (Method C) and empty waves.

Proves on real SM121 (GB10 Spark) hardware across all 5 FITQ 2.0 slot paths
(``a16_decode``, ``a8_decode``, ``a8_decode_live``, ``a16_prefill``, ``a8_prefill``):

1. **Short-group Method C bit-for-bit equality (DESIGN.md §6 (h)):**
   A program compiled for ``compiled_experts = 52`` and bound with ``real_experts = 51``
   (CuteAFD's exact Method C contract: ``total_experts = route_num_experts = weight_num_experts = 51``,
   ``descriptor_map`` length ``3 * 51``, ``rotations`` height ``51``, ``global_to_combined`` length ``52``
   with trailing ``-1`` for ``route_pack``, plus poison sentinels placed immediately behind expert 50 in
   every per-expert table) produces **BIT-FOR-BIT IDENTICAL** (0-bit diff, finite, non-zero) BF16 outputs
   to a program compiled for ``51`` experts over the exact same 51 seeded non-zero mixed-code experts
   (``fq2 + fq3 + fq4 + fq6``, slot class X), activations, unrenormalized gate weights, and routes touching
   expert ``50`` (last valid local expert) alongside foreign ``-1`` routes (and masked id ``51``).

2. **Foreign-route invariance (DESIGN.md §6 (i)):**
   A token with 3 local routes and 5 foreign ``-1`` routes (unrenormalized coordinator weights) produces
   bit-for-bit identical output to the same 3 local routes with zero-weighted dummy routes in the 5
   foreign positions.

3. **Empty wave in a short group (DESIGN.md §6 (g)):**
   A wave whose routes are ALL ``-1`` (0 local routes on this rank, both ``m = 1`` and ``m = cap``)
   with output pre-filled with non-zero poison (``12.5`` BF16 = ``0x4148``) finishes cleanly with zero
   illegal memory access and zero hang, overwrites EVERY active output element to exact ``0x0000`` bits,
   and leaves guard rows before/after the output untouched.

Run on an SM121 Spark inside the Spark dev container with ``third_party/sparkinfer`` on ``PYTHONPATH``:

    PYTHONPATH=third_party/sparkinfer python3 -m pytest -v -s python/tests/test_fitq2_short_group_sm121_gpu.py
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPARKINFER = ROOT / "third_party" / "sparkinfer"
if SPARKINFER.is_dir() and str(SPARKINFER) not in sys.path:
    sys.path.insert(0, str(SPARKINFER))


def _sm121_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) == (12, 1)


pytestmark = pytest.mark.skipif(
    not _sm121_available(),
    reason="requires an SM121 (GB10 Spark) GPU with PyTorch and third_party/sparkinfer",
)

# Real Qwen4 MoE EP5xTP1 Spark geometry (256 experts across EP5 -> groups 52, 51, 51, 51, 51).
# Supports all 5 SM121 FITQ 2.0 slot paths: a16_decode, a8_decode, a8_decode_live, a16_prefill, a8_prefill.
HIDDEN = 2048
INTERMEDIATE = 512
TOP_K = 8
COMPILED_EXPERTS = 52
REAL_EXPERTS = 51
SLOT_CLASS = "X"
MIXED_CODES = ("fq2", "fq3", "fq4", "fq6")
MARGIN_ROWS = 4
POISON_BF16 = 12.5  # exact BF16 0x4148 (non-zero, non-NaN sentinel for output/guard checks)

SM121_PATHS = (
    ("a16_decode", 1, (1,)),
    ("a16_decode", 16, (1, 7, 16)),
    ("a8_decode", 1, (1,)),
    ("a8_decode", 16, (1, 7, 16)),
    ("a8_decode_live", 16, (1, 7, 16)),
    ("a16_prefill", 256, (1, 65, 256)),
    ("a8_prefill", 256, (1, 65, 256)),
)


def _compile_sm121(path: str, cap: int, compiled_experts: int):
    import torch
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe.fused_moe._impl import _projection_mixed_tile_config

    props = torch.cuda.get_device_properties(0)
    sms = int(props.multi_processor_count)
    max_smem = int(props.shared_memory_per_block_optin)
    prefill = path.endswith("prefill")
    a8 = path.startswith("a8")
    block = 64 if prefill else 8
    slots = route_pack_capacity(cap * TOP_K, block, compiled_experts, topk=TOP_K)[1]
    tile_n = 256 if INTERMEDIATE % 256 == 0 else 128
    tile = _projection_mixed_tile_config(
        None if prefill else (64, tile_n, 64, tile_n),
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        token_count=cap,
        direct_topk_routes=False,
    )
    form = dict(
        activations="a8" if a8 else "a16",
        a8_decode=path.startswith("a8_decode"),
        live_rows=(path == "a8_decode_live"),
        slot_class=SLOT_CLASS,
    )
    if prefill:
        form.update(warp_specialized=True, ws_dynamic_tiles=a8)
        if a8:
            # Exact SM121 Spark production export config (export_b12x_exl3_aot.py:935).
            form.update(a8_schedule="fused", broadcast_suh=True, ws_shared_fc1_rotation=True)
    elif not a8:
        form.update(slot_kernel="generic")
    return fs.compile_fitq2_slots(
        size_m=cap,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        top_k=TOP_K,
        route_num_experts=compiled_experts,
        max_m_blocks=(slots + block - 1) // block,
        sms=sms,
        workspace_sms=sms,
        max_shared_mem=max_smem,
        force_tile_config=tile,
        trellis_codebook="fitq",
        tile_order="input_major",
        swiglu_limit=None,
        activation="silu",
        moe_block_size=block,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        route_ids_dtype=torch.int32,
        **form,
    )


def _poison_tail_1d(tensor, poison_value):
    """Allocate `tensor` followed immediately by an extra poisoned tail element, returning the leading view."""
    import torch

    backing = torch.empty(tensor.numel() + 16, dtype=tensor.dtype, device=tensor.device)
    backing[: tensor.numel()].copy_(tensor.reshape(-1))
    backing[tensor.numel() :].fill_(poison_value)
    return backing[: tensor.numel()].view_as(tensor), backing


def _poison_tail_rows(tensor, poison_value):
    """Allocate `[E, cols]` followed immediately by a poisoned extra row `E`, returning the `[E, cols]` view."""
    import torch

    rows, cols = tensor.shape
    backing = torch.empty((rows + 1, cols), dtype=tensor.dtype, device=tensor.device)
    backing[:rows].copy_(tensor)
    backing[rows:].fill_(poison_value)
    return backing[:rows], backing


def _build_51_expert_layer():
    """Build 51 real seeded non-zero mixed-code FITQ 2.0 experts (slot class X, 4 codes)."""
    import torch
    from tests.moe import test_fitq2_slots_a8_decode as a8t

    # Deterministic 4-slot assignment over 51 experts (ensuring expert 50 is distinct from expert 0).
    fc1 = tuple((e * 3 + 1) % len(MIXED_CODES) for e in range(REAL_EXPERTS))
    fc2 = tuple((e * 5 + 2) % len(MIXED_CODES) for e in range(REAL_EXPERTS))
    shape = (HIDDEN, INTERMEDIATE, (64, 256, 64, 256))
    layer, _ = a8t.build_layer(shape, MIXED_CODES, fc1, fc2, gated=True, order="input_major")

    # Also build a poisoned-tail copy of every per-expert table (descriptor_map + all rotations)
    # so any out-of-bounds read at expert index 51 immediately sees invalid/NaN sentinel bits.
    desc_view, desc_back = _poison_tail_1d(layer.descriptor, 0x7FFF_FFFF)
    inter_view, inter_back = _poison_tail_rows(layer.rotations.intermediate, float("nan"))
    gsuh_view, gsuh_back = _poison_tail_rows(layer.rotations.gate_suh, float("nan"))
    usuh_view, usuh_back = _poison_tail_rows(layer.rotations.up_suh, float("nan"))
    dsvh_view, dsvh_back = _poison_tail_rows(layer.rotations.down_svh, float("nan"))

    # Keep broadcast SUH row (1-row shared input rotation for SM121 WS A8 prefill) with poisoned row 1.
    bcast_suh_view, bcast_suh_back = _poison_tail_rows(layer.rotations.gate_suh[:1].contiguous(), float("nan"))

    poisoned_rot = replace(
        layer.rotations,
        intermediate=inter_view,
        gate_suh=gsuh_view,
        up_suh=usuh_view,
        down_svh=dsvh_view,
    )
    poisoned_bcast_rot = replace(
        poisoned_rot,
        gate_suh=bcast_suh_view,
        up_suh=bcast_suh_view,
    )
    g2c_51 = torch.arange(REAL_EXPERTS, dtype=torch.int32, device=layer.descriptor.device)
    g2c_52 = torch.cat(
        [g2c_51, torch.tensor([-1], dtype=torch.int32, device=layer.descriptor.device)]
    ).contiguous()
    # Keep backing buffers alive for the duration of the test so poisoned tails stay mapped and intact.
    keepalive = (desc_back, inter_back, gsuh_back, usuh_back, dsvh_back, bcast_suh_back)
    return SimpleNamespace(
        base=layer,
        desc_poisoned=desc_view,
        rot_poisoned=poisoned_rot,
        rot_bcast_poisoned=poisoned_bcast_rot,
        g2c_51=g2c_51,
        g2c_52=g2c_52,
        keepalive=keepalive,
    )


def _make_method_c_binding(launch, fx, *, compiled_experts: int, real_experts: int):
    """Bind `real_experts` (51) onto a `launch` compiled for `compiled_experts` (51 or 52).

    Mirrors CuteAFD's exact Method C runtime contract in `exl3/execution.rs`:
    - `validate_slot_layer` runs strictly on `real_experts` (3 x 51 descriptor, 51 rotations, every expert resident).
    - `global_to_combined` has length `compiled_experts` (`[0..50, -1]` when compiled=52, `[0..50]` when 51).
    - Runtime scalars `total_experts`, `route_num_experts`, and `weight_num_experts` all receive `real_experts = 51`.
    """
    import cutlass
    import cutlass.cute as cute
    from b12x._lib.utils import make_ptr
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as ws8

    is_a8_prefill = (launch.path == "a8_prefill")
    rot = fx.rot_bcast_poisoned if is_a8_prefill else fx.rot_poisoned
    # Validate and construct the exact 51-expert binding using a 51-expert view of `launch`.
    ref_launch = replace(launch, total_experts=real_experts, route_num_experts=real_experts)
    if is_a8_prefill:
        bound = ws8.bind_fitq2_slots_ws_a8(
            fx.base.tiers,
            fx.base.codes,
            fx.g2c_51,
            fx.desc_poisoned,
            rot,
            ref_launch,
            counts=fx.base.counts,
        )
    else:
        bound = fs.bind_mixed_trellis_slots(
            fx.base.tiers,
            fx.base.codes,
            fx.g2c_51,
            fx.desc_poisoned,
            rot,
            ref_launch,
            counts=fx.base.counts,
        )
    g2c = fx.g2c_52 if compiled_experts == COMPILED_EXPERTS else fx.g2c_51
    assert int(g2c.numel()) == compiled_experts
    return replace(
        bound,
        launch=launch,
        global_to_combined=g2c,
        global_to_combined_ptr=make_ptr(
            cutlass.Int32, g2c.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        total_experts=real_experts,
        route_num_experts=real_experts,
    )


def _run_method_c(x, topk_weights, topk_ids, binding, buffers, *, compiled_experts: int, live_rows_ptr=None):
    """Execute the real compiled SM121 kernels with CuteAFD's exact Method C pointer/scalar contract."""
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass.cutlass_dsl import Int32
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.moe._shared.kernels.w4a16.kernel import _cutlass_element_dtype, pack_topk_routes_by_expert
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _validate_fitq_ws_a8_runtime_contract

    launch = binding.launch
    m = int(x.shape[0])
    stream = current_cuda_stream()
    live = live_rows_ptr if launch.live_rows else None

    # 1. Route pack compiled for `compiled_experts` (52 or 51) reading `global_to_combined[compiled_experts]`.
    packed, block_experts, packed_count = pack_topk_routes_by_expert(
        topk_ids,
        launch.moe_block_size,
        compiled_experts,
        expert_map=binding.global_to_combined,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        live_rows_ptr=live,
    )

    codes = binding.codes
    gate = tuple(c[0] for c in binding.counts)
    up = tuple(c[1] for c in binding.counts)
    down = tuple(c[2] for c in binding.counts)
    real_e = Int32(binding.total_experts)  # 51 (Method C: real expert count!)
    out_ptr = make_ptr(cutlass.BFloat16, buffers.output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    if launch.path == "a8_prefill":
        # Validate runtime contract using compiled capacity and compute exact accum_shift.
        check_binding = replace(binding, route_num_experts=compiled_experts)
        accum_shift = _validate_fitq_ws_a8_runtime_contract(x, topk_weights, topk_ids, check_binding, buffers)
        launch.compiled(
            make_ptr(_cutlass_element_dtype(launch.rotation_input_dtype), x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            buffers.rotation_gate.view(-1),
            buffers.rotation_up.view(-1),
            *(p for ptrs in binding.tier_pointers for p in ptrs),
            buffers.fc1.view(-1),
            buffers.activated.view(-1),
            buffers.fc2.view(-1),
            packed,
            topk_ids.reshape(-1),
            block_experts,
            packed_count,
            binding.descriptor_map_ptr,
            binding.global_to_combined_ptr,
            make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            buffers.fc1_scratch,
            buffers.fc2_scratch,
            buffers.workspace,
            binding.intermediate_rotations_ptr,
            binding.gate_suh_ptr,
            binding.up_suh_ptr,
            make_ptr(cutlass.Uint8, launch.trellis_lut.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            real_e,
            m,
            max(int(launch.blocks_per_sm) * int(launch.sms), 1),
            stream,
            tier0_code=Int32(codes[0]), tier1_code=Int32(codes[1]),
            tier2_code=Int32(codes[2]), tier3_code=Int32(codes[3]),
            tier0_gate_experts=Int32(gate[0]), tier1_gate_experts=Int32(gate[1]),
            tier2_gate_experts=Int32(gate[2]), tier3_gate_experts=Int32(gate[3]),
            tier0_up_experts=Int32(up[0]), tier1_up_experts=Int32(up[1]),
            tier2_up_experts=Int32(up[2]), tier3_up_experts=Int32(up[3]),
            tier0_fc2_experts=Int32(down[0]), tier1_fc2_experts=Int32(down[1]),
            tier2_fc2_experts=Int32(down[2]), tier3_fc2_experts=Int32(down[3]),
            route_num_experts=real_e,
            down_svh_ptr=binding.down_svh_ptr,
            output_ptr=out_ptr,
            accum_shift=Int32(accum_shift),
        )
        fc2_src = (
            buffers.fc2.data_ptr()
            if launch.fitq_ws_a8_in_kernel_finalize
            else buffers.workspace.data_ptr() + launch.kernel.WS_ACCUM_BASE_OFF
        )
        launch.topk_sum.compiled(
            make_ptr(cutlass.Float16, fc2_src, cute.AddressSpace.gmem, assumed_align=16),
            out_ptr,
            make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            binding.global_to_combined_ptr,
            binding.down_svh_ptr,
            real_e,  # weight_num_experts = 51
            real_e,  # route_num_experts = 51
            m,
            stream,
            Int32(accum_shift),
        )
        return buffers.output[:m]

    grid_x = max(int(launch.blocks_per_sm) * int(launch.sms), 1) if launch.path in ("a16_decode", "a16_prefill") else 1
    extra = {}
    live_cute = None
    if launch.live_rows:
        live_cute = make_ptr(
            cutlass.Int32,
            0 if live_rows_ptr is None else live_rows_ptr.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        extra["live_rows_ptr"] = live_cute
    launch.compiled(
        make_ptr(_cutlass_element_dtype(launch.rotation_input_dtype), x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        buffers.rotation_gate.view(-1),
        buffers.rotation_up.view(-1),
        *(p for ptrs in binding.tier_pointers for p in ptrs),
        buffers.fc1.view(-1),
        buffers.activated.view(-1),
        buffers.fc2.view(-1),
        packed,
        topk_ids.reshape(-1),
        block_experts,
        packed_count,
        binding.descriptor_map_ptr,
        binding.global_to_combined_ptr,
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        buffers.fc1_scratch,
        buffers.fc2_scratch,
        buffers.workspace,
        binding.intermediate_rotations_ptr,
        binding.gate_suh_ptr,
        binding.up_suh_ptr,
        make_ptr(cutlass.Uint8, launch.trellis_lut.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        real_e,
        m,
        grid_x,
        stream,
        tier0_code=Int32(codes[0]), tier1_code=Int32(codes[1]),
        tier2_code=Int32(codes[2]), tier3_code=Int32(codes[3]),
        tier0_gate_experts=Int32(gate[0]), tier1_gate_experts=Int32(gate[1]),
        tier2_gate_experts=Int32(gate[2]), tier3_gate_experts=Int32(gate[3]),
        tier0_up_experts=Int32(up[0]), tier1_up_experts=Int32(up[1]),
        tier2_up_experts=Int32(up[2]), tier3_up_experts=Int32(up[3]),
        tier0_fc2_experts=Int32(down[0]), tier1_fc2_experts=Int32(down[1]),
        tier2_fc2_experts=Int32(down[2]), tier3_fc2_experts=Int32(down[3]),
        route_num_experts=real_e,
        **extra,
    )
    topk_extra = (live_cute,) if live_cute is not None and bool(getattr(launch.topk_sum, "live_rows", False)) else ()
    launch.topk_sum.compiled(
        make_ptr(cutlass.Float16, buffers.fc2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        out_ptr,
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        binding.global_to_combined_ptr,
        binding.down_svh_ptr,
        real_e,  # weight_num_experts = 51
        real_e,  # route_num_experts = 51
        m,
        stream,
        *topk_extra,
    )
    return buffers.output[:m]


def _make_buffers_framed(launch, device, sms):
    import torch
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as ws8

    if launch.path == "a8_prefill":
        bufs = ws8.make_fitq2_slots_ws_a8_buffers(launch, device=device, sms=sms)
    else:
        bufs = fs.make_slot_buffers(launch, device=device, sms=sms)
    rows, hidden = bufs.output.shape
    frame = torch.full((rows + 2 * MARGIN_ROWS, hidden), POISON_BF16, dtype=torch.bfloat16, device=device)
    framed = replace(bufs, output=frame[MARGIN_ROWS : MARGIN_ROWS + rows])
    return framed, frame


def _make_short_group_inputs(max_rows: int, device):
    """Build seeded non-zero activations, unrenormalized gate weights, and short-group routes.

    Routes exercise:
    - row 0: last valid local expert `50`, first local expert `0`, plus foreign `-1` routes
    - row 1 (when present): 1 local route (`50`) + 7 foreign (`-1`) routes
    - row 2 (when present): ALL foreign (`-1`) routes inside a mixed wave
    - row 3 (when present): ALL 8 local routes across all 4 slots including expert `50`
    - remaining rows: realistic EP5 short-group routes (global experts in `0..256` translated via
      `e % 5 == 4 -> e // 5`, else `-1`, so ~20% local in `0..50` and ~80% foreign `-1`).
    """
    import torch

    g = torch.Generator(device="cpu").manual_seed(1505)
    # Match `test_fitq2_slots_a8_decode.inputs()` scale (0.05) so SwiGLU (quadratic in x) stays well within FP16 FC2.
    x = (torch.randn(max_rows, HIDDEN, generator=g) * 0.05).to(torch.bfloat16).to(device).contiguous()
    # Unrenormalized top-8 softmax weights (as sent by coordinator over all 8 global experts).
    weights = torch.softmax(torch.randn(max_rows, TOP_K, generator=g), dim=-1).to(torch.float32).to(device).contiguous()
    global_ids = torch.rand(max_rows, 256, generator=g).argsort(dim=1)[:, :TOP_K]
    # Translate for EP5 short group 4 (experts with e % 5 == 4 -> local e // 5 in 0..50, else -1).
    local_ids = torch.where((global_ids % 5) == 4, global_ids // 5, torch.full_like(global_ids, -1)).to(torch.int32)
    # Deterministic boundary rows (all distinct local experts, touching expert 50 and foreign -1):
    local_ids[0] = torch.tensor([50, -1, 0, -1, 17, -1, 33, 49], dtype=torch.int32)
    if max_rows > 1:
        local_ids[1] = torch.tensor([-1, -1, -1, 50, -1, -1, -1, -1], dtype=torch.int32)
    if max_rows > 2:
        local_ids[2] = torch.full((TOP_K,), -1, dtype=torch.int32)
    if max_rows > 3:
        local_ids[3] = torch.tensor([0, 1, 2, 3, 47, 48, 49, 50], dtype=torch.int32)
    return x, weights, local_ids.to(device).contiguous()


def _assert_zero_bit_diff(got, ref, label: str) -> None:
    import torch

    assert got.shape == ref.shape and got.dtype == ref.dtype, f"{label}: shape/dtype mismatch"
    assert torch.isfinite(got).all(), f"{label}: non-finite output"
    assert float(got.abs().max().item()) > 0.0, f"{label}: unexpectedly all-zero output"
    got_bits = got.contiguous().view(torch.uint16)
    ref_bits = ref.contiguous().view(torch.uint16)
    diffs = int((got_bits != ref_bits).sum().item())
    assert diffs == 0, f"{label}: {diffs} elements differ in raw BF16 bits"


def _assert_all_zero_bits(got, label: str) -> None:
    import torch

    bits = got.contiguous().view(torch.uint16)
    nonzero = int((bits != 0).sum().item())
    assert nonzero == 0, f"{label}: {nonzero} elements have non-zero raw BF16 bits after empty wave"


def _assert_guard_untouched(frame, live_rows: int, label: str) -> None:
    import torch

    poison_bits = torch.tensor(POISON_BF16, dtype=torch.bfloat16, device=frame.device).view(torch.uint16)
    head_ok = bool((frame[:MARGIN_ROWS].view(torch.uint16) == poison_bits).all().item())
    tail_ok = bool((frame[MARGIN_ROWS + live_rows :].view(torch.uint16) == poison_bits).all().item())
    assert head_ok and tail_ok, f"{label}: wrote outside active rows 0..{live_rows}"


@pytest.fixture(scope="module")
def short_group_fixture():
    return _build_51_expert_layer()


@pytest.mark.parametrize("path,cap,row_counts", SM121_PATHS, ids=lambda v: str(v))
def test_sm121_compiled_52_bound_51_matches_compiled_51_bitwise_and_empty_wave(
    short_group_fixture, path: str, cap: int, row_counts: tuple[int, ...]
):
    import torch

    device = torch.device("cuda", 0)
    sms = int(torch.cuda.get_device_properties(0).multi_processor_count)
    launch_52 = _compile_sm121(path, cap, COMPILED_EXPERTS)
    launch_51 = _compile_sm121(path, cap, REAL_EXPERTS)
    bind_52 = _make_method_c_binding(launch_52, short_group_fixture, compiled_experts=COMPILED_EXPERTS, real_experts=REAL_EXPERTS)
    bind_51 = _make_method_c_binding(launch_51, short_group_fixture, compiled_experts=REAL_EXPERTS, real_experts=REAL_EXPERTS)
    buf_52, frame_52 = _make_buffers_framed(launch_52, device, sms)
    buf_51, frame_51 = _make_buffers_framed(launch_51, device, sms)
    x_all, w_all, ids_all = _make_short_group_inputs(cap, device)
    is_live = (path == "a8_decode_live")

    for live_m in row_counts:
        run_m = cap if is_live else live_m
        live_ptr = torch.tensor([live_m, 0, 0, 0], dtype=torch.int32, device=device) if is_live else None
        x = x_all[:run_m]
        w = w_all[:run_m]
        ids = ids_all[:run_m]

        # 1. Bit-for-bit 52-compiled bound with 51 == 51-compiled bound with 51 (routes touch expert 50 & -1).
        frame_52.fill_(POISON_BF16)
        frame_51.fill_(POISON_BF16)
        out_52 = _run_method_c(x, w, ids, bind_52, buf_52, compiled_experts=COMPILED_EXPERTS, live_rows_ptr=live_ptr)
        out_51 = _run_method_c(x, w, ids, bind_51, buf_51, compiled_experts=REAL_EXPERTS, live_rows_ptr=live_ptr)
        torch.cuda.synchronize()
        tag = f"{path} cap={cap} live_m={live_m}"
        _assert_zero_bit_diff(out_52[:live_m], out_51[:live_m], f"52-vs-51 {tag}")
        max_abs = float(out_52[:live_m].abs().max().item())
        ref_51_clone = out_51[:live_m].clone()
        _assert_guard_untouched(frame_52, live_m, f"52-guard {tag}")
        _assert_guard_untouched(frame_51, live_m, f"51-guard {tag}")
        # Verify row 2 (all-foreign row inside mixed wave) is exact 0x0000 in both arms.
        if live_m > 2:
            _assert_all_zero_bits(out_52[2:3], f"52-mixed-foreign-row {tag}")
            _assert_all_zero_bits(ref_51_clone[2:3], f"51-mixed-foreign-row {tag}")

        # 2. Trailing -1 masking check: replacing foreign `-1` with stale id `51` on launch_52
        #    must still match launch_51 bit-for-bit (because g2c_52[51] == -1 and route_num_experts == 51).
        ids_with_51 = torch.where(ids == -1, torch.full_like(ids, REAL_EXPERTS), ids)
        frame_52.fill_(POISON_BF16)
        out_52_masked = _run_method_c(
            x, w, ids_with_51, bind_52, buf_52, compiled_experts=COMPILED_EXPERTS, live_rows_ptr=live_ptr
        )
        torch.cuda.synchronize()
        _assert_zero_bit_diff(out_52_masked[:live_m], ref_51_clone, f"52-masked-id51 {tag}")

        # 3. Empty wave in short group: ALL tokens route to `-1` (0 local routes on this rank).
        empty_ids = torch.full((run_m, TOP_K), -1, dtype=torch.int32, device=device)
        frame_52.fill_(POISON_BF16)
        out_empty = _run_method_c(
            x, w, empty_ids, bind_52, buf_52, compiled_experts=COMPILED_EXPERTS, live_rows_ptr=live_ptr
        )
        torch.cuda.synchronize()
        _assert_all_zero_bits(out_empty[:live_m], f"52-empty-wave {tag}")
        _assert_guard_untouched(frame_52, live_m, f"52-empty-guard {tag}")

        print(
            f"PASS {tag:34s} | 52-vs-51 diff=0 bits | max|y|={max_abs:.3e} "
            f"| id51-mask diff=0 bits | empty-wave=exact-0x0000"
        )


def test_sm121_short_group_foreign_routes_invariance(short_group_fixture):
    """DESIGN.md §6 (i): 3 local + 5 foreign (-1) routes == same 3 local routes with zero-weighted dummy routes."""
    import torch

    device = torch.device("cuda", 0)
    sms = int(torch.cuda.get_device_properties(0).multi_processor_count)
    x_all, w_all, _ = _make_short_group_inputs(1, device)
    ids_foreign = torch.tensor([[50, -1, 7, -1, -1, 29, -1, -1]], dtype=torch.int32, device=device)
    ids_dummy = torch.tensor([[50, 0, 7, 1, 2, 29, 3, 4]], dtype=torch.int32, device=device)
    w_zeroed = w_all.clone()
    for slot in (1, 3, 4, 6, 7):
        w_zeroed[0, slot] = 0.0

    for path in ("a16_decode", "a8_decode"):
        launch_52 = _compile_sm121(path, 1, COMPILED_EXPERTS)
        bind_52 = _make_method_c_binding(
            launch_52, short_group_fixture, compiled_experts=COMPILED_EXPERTS, real_experts=REAL_EXPERTS
        )
        buf_a, frame_a = _make_buffers_framed(launch_52, device, sms)
        buf_b, frame_b = _make_buffers_framed(launch_52, device, sms)
        frame_a.fill_(POISON_BF16)
        frame_b.fill_(POISON_BF16)
        out_foreign = _run_method_c(x_all, w_all, ids_foreign, bind_52, buf_a, compiled_experts=COMPILED_EXPERTS)
        out_zeroed = _run_method_c(x_all, w_zeroed, ids_dummy, bind_52, buf_b, compiled_experts=COMPILED_EXPERTS)
        torch.cuda.synchronize()
        _assert_zero_bit_diff(out_foreign, out_zeroed, f"foreign-invariance {path}")
        print(f"PASS foreign-route invariance {path:12s} | 3 local + 5 (-1) == 3 local + 5 zero-w | diff=0 bits")


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", "-s", __file__]))
