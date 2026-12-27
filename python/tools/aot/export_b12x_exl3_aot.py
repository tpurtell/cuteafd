#!/usr/bin/env python3
"""Export mixed EXL3 compute/epilogue objects and exact native buffer metadata.

Packed exports include native route preparation. This export does not claim
that an end-to-end native serving backend is available.

For production INT8 decode use package_exl3_aot.build, which binds the role
to the target before dispatch and checks each result. Standalone paired and
slot exports have no role parameter and validate the target and reply ABI.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",)]  # sibling tool dirs

import argparse
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import re

import _pinned_sparkinfer
from _fitq_aot import (
    FITQ_A8_DECODE_CAPACITIES, FITQ_A8_DECODE_PAIRS, FITQ_A8_DECODE_TARGETS, FITQ_CLAMPED_PAIR_A8_GEOMETRIES,
    FITQ_K4_PAIR, FITQ_Q_BITS,
    FITQ_Q_CODES,
    FITQ_SLOT_A8_DECODE_CLASSES, FITQ_SLOT_CLASSES, fitq_slot_arguments, fitq_slot_bits,
)

# MUL1 half-rate K=2.5 (#887): width key 25 (10 x 2.5 bpw, KA=2, MASK=0xAAAA), decoded beside K=3
# in the tier order [25, 3]: the cooperative A16 kernel, and over ordinary weights the warp-specialized prefill
# kernel in A16 and A8 (#898). No wire or row-address form.
MUL1_K2P5 = 25
MUL1_K2P5_BITS = [MUL1_K2P5, 3]

# FITQ 2.0 slot ABI (#1053): native info word 11 of a slot-class binary (cuteafd-loader-io
# `fitq2::slots::SlotClass::id`). A slot export's `bits` name its package (the class menu of the routed INT8
# decode, for class X of the 16-bit one); its `fitq2_slots.menu` is the compiled program's own, which differs by path and kernel.
FITQ2_SLOT_CLASS_IDS = {"L": 1, "M": 2, "H": 3, "X": 4}
# Native info v4 words 11..12. EXL3 classes each have one immutable full
# menu, so the FITQ ladder mask is always zero. 25 is the MUL1 K2.5 key.
EXL3_SLOT_MENUS = {"mul1": (2, 25, 3, 4, 5, 6), "mcg": (2, 3, 4, 5, 6)}
SLOT_CLASS_IDS = {**FITQ2_SLOT_CLASS_IDS, "mul1": 5, "mcg": 6}
FITQ2_SLOT_TILE_ORDERS = ("input_major", "n64_major")
FITQ2_SLOT_PATHS = ("a8_decode", "a16_decode", "a8_prefill", "a16_prefill")


def _check_export_target(props, output_dtype, a8_decode):
    compute = props.major, props.minor
    if compute not in ((12, 0), (12, 1)):
        raise ValueError("V4.1 export requires native SM120 or SM121")
    if a8_decode and (compute, output_dtype) not in FITQ_A8_DECODE_TARGETS.values():
        raise ValueError("EXL3 INT8 decode requires SM120 FP32 or SM121 BF16 output")


def mul1_a8_form(launch, buffers, layouts: dict, objects: list[dict]) -> str:
    """The form of a compiled MUL1 int8 prefill program, read from the program (#898).

    `fc2_rows`: the core leaves one rotated F16 FC2 row per route and the separate top-k sum adds them into the
    output, so the program has the buffers and arguments of its A16 sibling. The engine runs no other form: a
    core that sums by itself needs an overflow bound for MUL1's scales, which nothing certifies.
    """
    from _sparkinfer_capabilities import MUL1_A8_FORM

    names = {re.fullmatch(r'.+?(\w+)', parameter)[1] for parameter in objects[0]["parameters"]}
    summing = sorted(names & {"output_ptr", "down_svh_ptr", "accum_shift"})
    fc2 = layouts.get("fc2") or {}
    if ([entry["label"] for entry in objects] != ["v41_exl3_core", "v41_exl3_sum"] or summing
            or getattr(launch, "fitq_ws_a8_fused_reduce", False)
            or getattr(buffers, "ws_a8_contract", None) is not None or fc2.get("dtype") != "torch.float16"):
        raise ValueError(f"the MUL1 A8 program is not of the {MUL1_A8_FORM} form: its core must leave F16 FC2 rows "
                         f"for the separate top-k sum (summing arguments of the core: {summing})")
    return MUL1_A8_FORM


def _hy4_flash_sum_options(capacity):
    # The mixed launch uses two 512-slot weight banks and one 512-entry
    # route alphabet. Both TP shards reduce to the full 1536-channel output.
    if capacity not in (16, 80, 128):
        raise ValueError("unsupported Hy4-Flash sum capacity")
    return dict(m=capacity, topk=16, hidden_size=1536, element_dtype="fp16",
                full_rotation=True, full_rotation_output_dtype="fp32",
                num_experts=1024, route_num_experts=512, use_expert_map=True,
                live_rows=True, vectorized_bf16_store=capacity <= 80)


def _check_header_sum(manifest, entry):
    _hy4_flash_sum_options(manifest['capacity'])
    if (manifest['compute'] != [12, 0] or manifest['hidden'] != 1536
            or manifest['intermediate'] not in (768, 1536) or manifest['top_k'] != 16
            or manifest['experts'] != 512 or manifest['bits'] != [4, 5]
            or manifest.get('codebook') != 'mul1' or manifest['output_dtype'] != 'fp32'
            or manifest.get('fc2_dtype', 'fp16') != 'fp16' or manifest['direct']
            or manifest.get('route_block', 8) != 8 or manifest.get('activations', 'a16') != 'a16'
            or not manifest.get('decode_capacity') or manifest.get('fitq_ws_a16_fused_sum')
            or manifest.get('row_addresses') or manifest.get('warp_specialized')):
        raise ValueError("header sum requires a packed Hy4-Flash SM120 decode export")
    # CuTe preserves __call__ order. The count pointer follows the stream,
    # unlike the Triton route kernels. Do not infer compatibility by arity.
    params = ['void *' + name + '_ptr' for name in
              ('fc2', 'output', 'topk_weights', 'route_expert_ids', 'expert_map', 'svh')]
    params += ['int32_t weight_num_experts', 'int32_t route_num_experts',
               'int32_t active_m', 'cudaStream_t stream']
    if (entry['label'] != 'v41_exl3_headersum'
            or entry['wrapper'] != 'cute_dsl_cuteafd_v41_exl3_headersum_wrapper'
            or entry['parameters'] != ['cuteafd_v41_exl3_headersum_Kernel_Module_t *module',
                                        *params, 'void *live_rows_ptr']
            or manifest['objects'][1]['parameters'][1:] != params):
        raise ValueError("incompatible Hy4-Flash header sum ABI")


def _hy4_flash_header_core(exact, options):
    """Compile a twin of the canonical packed m80 decode program only."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

    if (exact.size_m != 80 or exact.max_m_blocks != 704 or exact.hidden_size != 1536
            or exact.intermediate_size not in (768, 1536) or exact.top_k != 16
            or exact.trellis_codebook != 'mul1' or (exact.tier0_bits, exact.tier1_bits) != (4, 5)
            or exact.compact_weights or exact.row_addresses or exact.warp_specialized
            or exact.live_rows or exact.direct_topk_routes or exact.broadcast_suh
            or exact.input_format != 'bf16' or exact.activation != 'silu'
            or options['swiglu_limit'] != 10.0 or options['route_num_experts'] != 512
            or tuple(options['force_tile_config']) != (64, 256, 64, 256)):
        raise ValueError('header core requires canonical Hy4-Flash m80')
    twin = compile_mixed_trellis(**options, live_rows=True)
    if (not twin.live_rows or not twin.topk_sum.live_rows or twin.compiled is exact.compiled
            or any(getattr(exact, f.name) != getattr(twin, f.name) for f in fields(exact)
                   if f.name not in ('compiled', 'topk_sum', 'live_rows', 'trellis_lut'))):
        raise ValueError('incompatible Hy4-Flash core twin')
    return twin


def _check_header_core(manifest, entry):
    if ('header_sum' not in manifest or manifest['capacity'] != 80
            or manifest['tile'] != [64, 256, 64, 256] or manifest['route_blocks'] != 704
            or manifest['swiglu_limit'] != 10.0 or manifest['blocks_per_sm'] != 1
            or manifest.get('input_format', 'bf16') != 'bf16'):
        raise ValueError('header core requires canonical m80 and header sum')
    exact = manifest['objects'][0]['parameters']
    params = [p.replace('cuteafd_v41_exl3_core_', 'cuteafd_v41_exl3_headercore_') for p in exact]
    # Rust reuses exact pointer/scalar tables. Pin the route and scalar
    # positions used for cross-checks before any route work is submitted.
    names = [p.split('*')[-1] for p in exact[1:33]]
    scalars = ['tier0_num_experts', 'tier1_num_experts', 'tier0_fc2_experts',
               'tier1_fc2_experts', 'active_m', 'grid_x', 'tier0_gate_experts',
               'tier1_gate_experts', 'tier0_up_experts', 'tier1_up_experts', 'route_num_experts']
    tail = ['int32_t '+name for name in scalars]
    tail.insert(6, 'cudaStream_t stream')
    if (entry['label'] != 'v41_exl3_headercore'
            or entry['wrapper'] != 'cute_dsl_cuteafd_v41_exl3_headercore_wrapper'
            or entry['parameters'] != [*params, 'void *live_rows_ptr']
            or exact[33:] != tail or len(names) != 32
            or [names[i] for i in (19, 23, 18, 20, 21)] != ['raw_topk_ids', 'global_to_combined_ptr',
                'packed_route_indices', 'block_expert_ids', 'packed_route_count']):
        raise ValueError('incompatible Hy4-Flash header core ABI')


def write_bridge(output: Path, manifest: dict) -> None:
    """Generate a small owned-device C bridge; reject unfamiliar exported types."""
    slots = manifest.get('fitq2_slots')
    if slots is not None and (not fitq_slot_bits(slots['path'], slots['slot_class'], manifest['bits'])
                              or slots['tile_order'] not in FITQ2_SLOT_TILE_ORDERS
                              or manifest.get('native_info_version') != 4):
        raise ValueError('a FITQ 2.0 slot export declares its class menu as bits, a known class and tile order, '
                         'and native info version 4')
    if 'exl3_slots' in manifest:
        native = manifest['exl3_slots']
        cls = native['slot_class']
        if (slots is not None or cls not in EXL3_SLOT_MENUS or manifest.get('codebook') != cls
                or tuple(manifest['bits']) != EXL3_SLOT_MENUS[cls] or native['menu'] != manifest['bits']
                or native['tile_order'] != 'input_major' or manifest.get('native_info_version') != 4
                or (native['path'], native.get('kernel')) not in (('a16_decode', 'generic'), ('a16_prefill', None))
                or (native['slot_count'], native['abi_version']) != (4, 1)):
            raise ValueError('EXL3 slots require the full native A16 menu and four-slot ABI')
        slots = native
    if slots is None and len(manifest['bits']) != 2:
        raise ValueError('EXL3 export requires two decoder tiers')
    if (manifest['blocks_per_sm'] not in (1, 2)
            or not 1 <= manifest['sms'] <= (2**31 - 1) // manifest['blocks_per_sm']):
        raise ValueError('invalid EXL3 cooperative grid capacity')
    # Mixed Trellis owns a complete K reduction per MN tile; a smaller grid
    # changes CTA assignment, not reduction order. Barriers count actual grid_x.
    # Barrier offsets and scratch use the declared workspace capacity, not the
    # export card. A smaller SM120 build can therefore use every PRO 6000 SM.
    # CuTe AOT stores kernel handles in globals inside each loaded DSO. Every
    # context must retain the same CUDA libraries; recreating them per lane or
    # device replaces those globals and loses another device's launch attributes.
    # A core that finalizes the top-k sum itself (FITQ WS A16 on SM121) ships alone:
    # no sum object, no cuteafd_exl3_sum entry, and zero sum slots in the info words.
    labels = [entry['label'] for entry in manifest['objects']]
    if labels not in (['v41_exl3_core', 'v41_exl3_sum'], ['v41_exl3_core']):
        raise ValueError(f'EXL3 bridge objects must be core and sum, or a fused-sum core: {labels}')
    if (labels == ['v41_exl3_core']) != bool(manifest.get('fitq_ws_a16_fused_sum')):
        raise ValueError('EXL3 bridge has no sum object only for a fused-sum core')
    entries = list(manifest['objects'])
    if 'header_sum' in manifest:
        _check_header_sum(manifest, manifest['header_sum'])
        entries.append(manifest['header_sum'])
        labels.append(entries[-1]['label'])
    if 'header_core' in manifest:
        _check_header_core(manifest, manifest['header_core'])
        entries.append(manifest['header_core'])
        labels.append(entries[-1]['label'])
    roles = [label.rsplit('_', 1)[1] for label in labels]
    lines = ['#include <new>', '#include <mutex>', *[f'#include "{label}.h"' for label in labels],
        'struct Context { int device; int32_t grid_cap; };',
        'struct Modules { std::mutex mutex; unsigned users = 0; '
        + ' '.join(f'cuteafd_v41_exl3_{role}_Kernel_Module_t {role}{{}};' for role in roles) + ' };',
        'static Modules modules;',
        'static void unload_modules() { '
        + ' '.join(f'if (modules.{role}.module) cudaLibraryUnload(modules.{role}.module);' for role in reversed(roles))
        + ' ' + ' '.join(f'modules.{role}.module = nullptr;' for role in reversed(roles)) + ' }']
    for entry in entries:
        label = entry['label']; role = label.rsplit('_', 1)[1]
        lines += [f'static int load_{role}(int device) {{',
            f'cudaLibrary_t* library = &modules.{role}.module; cudaError_t status = cudaSuccess;',
            'if (!*library) {',
            'struct { cudaLibrary_t** library; cudaError_t* status; } init{&library, &status};',
            f'_mlir_cuteafd_{label}_cuda_init(reinterpret_cast<void**>(&init));',
            'if (status != cudaSuccess) return int(status); }',
            'struct { cudaLibrary_t** library; int32_t* device; cudaError_t* status; } load{&library, &device, &status};',
            f'_mlir_cuteafd_{label}_cuda_load_to_device(reinterpret_cast<void**>(&load));',
            'return int(status); }']
    lines += ['extern "C" int cuteafd_exl3_create(void** out) {',
        'if (!out) return int(cudaErrorInvalidValue); *out = nullptr;',
        'Context* ctx = new(std::nothrow) Context; if (!ctx) return int(cudaErrorMemoryAllocation);',
        'cudaError_t status = cudaGetDevice(&ctx->device); int major = 0, minor = 0, sms = 0;',
        'if (status == cudaSuccess) status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ctx->device);',
        'if (status == cudaSuccess) status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, ctx->device);',
        'if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ctx->device);',
        'if (status != cudaSuccess) { delete ctx; return int(status); }',
        f'if (major != {manifest["compute"][0]} || minor != {manifest["compute"][1]} || sms < 1 || sms > {manifest["sms"]}) {{ delete ctx; return int(cudaErrorInvalidDevice); }}',
        f'ctx->grid_cap = sms * {manifest["blocks_per_sm"]};',
        'std::lock_guard<std::mutex> lock(modules.mutex);',
        'int error = load_core(ctx->device);' + (' if (!error) error = load_sum(ctx->device);' if 'sum' in roles else '')
        + (' if (!error) error = load_headersum(ctx->device);' if 'headersum' in roles else '')
        + (' if (!error) error = load_headercore(ctx->device);' if 'headercore' in roles else ''),
        'if (error) { if (!modules.users) unload_modules(); delete ctx; return error; }',
        '++modules.users; *out = ctx; return 0; }',
        'extern "C" void cuteafd_exl3_destroy(void* opaque) { auto* ctx = static_cast<Context*>(opaque); if (!ctx) return; std::lock_guard<std::mutex> lock(modules.mutex); if (--modules.users == 0) unload_modules(); delete ctx; }']
    for entry in entries:
        role = entry['label'].rsplit('_', 1)[1]
        args = [f'&modules.{role}']; declarations = []; checks = []; pointers = []; scalars = []
        for parameter in entry['parameters'][1:]:
            match = re.fullmatch(r'(.+?)(\w+)', parameter)
            if match is None: raise ValueError(f'unrecognized parameter: {parameter}')
            type_name, name = match[1].strip(), match[2]
            if type_name == 'cudaStream_t':
                args.append('static_cast<cudaStream_t>(stream)')
            elif role == 'headercore' and name == 'live_rows_ptr':
                args.append('header')
                # 704 packed blocks use two per state word plus four header
                # words. The pin allocates four words per runtime SM.
                checks += ['if (!header || reinterpret_cast<uintptr_t>(header) % 16 || ordinal != device || s[0] != 512 || s[1] != 512 || s[10] != 512 || s[4] < 2 || s[5] < 89 || ctx->grid_cap < 89) return int(cudaErrorInvalidValue);']
            elif role == 'headersum' and name == 'live_rows_ptr':
                args.append('header')
                checks += ['if (!header || reinterpret_cast<uintptr_t>(header) % 16 || s[0] != 1024 || s[1] != 512) return int(cudaErrorInvalidValue);']
            elif type_name == 'int32_t':
                index = len(scalars); scalars.append(name); args.append(f's[{index}]')
                if name == 'active_m': checks.append(f'if (s[{index}] < 1 || s[{index}] > {manifest["capacity"]}) return int(cudaErrorInvalidValue);')
                if name == 'grid_x':
                    checks.append(f'if (s[{index}] < 1) return int(cudaErrorInvalidValue);')
                    # Clamp a local argument, never mutate caller-owned launch tables.
                    args[-1] = f'(s[{index}] < ctx->grid_cap ? s[{index}] : ctx->grid_cap)'
            elif type_name == 'void *' or re.fullmatch(r'cuteafd_v41_exl3_\w+_Tensor_\w+_t \*', type_name):
                index = len(pointers); pointers.append(name)
                checks.append(f'if (!p[{index}]) return int(cudaErrorInvalidValue);')
                if type_name == 'void *': args.append(f'p[{index}]')
                else:
                    tensor_type = type_name[:-1].strip()
                    header = (output / (entry['label'] + '.h')).read_text()
                    if not re.search(r'typedef struct\s*\{\s*void\s*\*data;\s*\}\s*' + re.escape(tensor_type) + r';', header):
                        raise ValueError(f'unsupported tensor descriptor {tensor_type}')
                    declarations.append(f'{tensor_type} {name}{{p[{index}]}};'); args.append('&' + name)
            else: raise ValueError(f'unsupported native parameter {parameter}')
        entry['pointer_slots'] = pointers; entry['scalar_slots'] = scalars
        symbol = 'sum_header_cap' if role == 'headersum' else role
        extra = 'void* header, ' if role == 'headersum' else ''
        if role == 'headercore':
            symbol, extra = 'core_header_cap', 'void* header, int32_t ordinal, '
        lines += [f'extern "C" int cuteafd_exl3_{symbol}(void* opaque, void* const* p, const int32_t* s, {extra}void* stream) {{',
            'if (!opaque || !p || !s) return int(cudaErrorInvalidValue); auto* ctx = static_cast<Context*>(opaque);',
            'int device = -1; if (cudaGetDevice(&device) != cudaSuccess || device != ctx->device) return int(cudaErrorInvalidDevice);',
            *checks, *declarations, f'return {entry["wrapper"]}({", ".join(args)});', '}']
    core, *epilogue = manifest['objects']
    # Slot-class binaries (native info version 4) carry their slot count, class, code menu mask,
    # tile order and slot ABI version where the paired programs carry their tier count and bits.
    tiers = ([len(manifest['bits']), *([0] * 4)] if slots is None
             else [slots['slot_count'], SLOT_CLASS_IDS[slots['slot_class']],
                   slots['fitq_code_menu'] if 'fitq2_slots' in manifest else 0,
                   FITQ2_SLOT_TILE_ORDERS.index(slots['tile_order']), slots['abi_version']])
    info = [manifest.get('native_info_version', 2), manifest['hidden'], manifest['intermediate'], manifest['experts'],
        manifest['capacity'], manifest['top_k'], tiers[0],
        len(core['pointer_slots']), len(core['scalar_slots']),
        *([len(epilogue[0]['pointer_slots']), len(epilogue[0]['scalar_slots'])] if epilogue else [0, 0]),
        *(tiers[1:] if slots is not None else [*manifest['bits'], *([0] * (4 - len(manifest['bits'])))]),
        2 if manifest['output_dtype'] == 'bf16' else 4]
    lines += ['extern "C" int cuteafd_exl3_info(uint32_t* out, uint32_t words) {',
        'if (!out || words != 16) return int(cudaErrorInvalidValue);',
        'const uint32_t info[16] = {' + ','.join(map(str, info)) + '};',
        'for (int i = 0; i < 16; ++i) out[i] = info[i]; return 0; }']
    if 'ling_class' in manifest:
        from ling3_decode_package import LingDecodeIdentity, validate_export_descriptor
        descriptor = manifest['ling_class']
        identity = LingDecodeIdentity(**{k: descriptor[k] for k in
            ('format', 'role', 'world', 'width', 'activation_class')},
            prefill=descriptor['policy'] == 'ling-prefill-v1')
        validate_export_descriptor(identity, manifest)
        words = identity.native_words()
        if identity.format != 'exl3-k45-mul1':
            raise ValueError('not a Ling EXL3 bridge class')
        lines += ['extern "C" int cuteafd_exl3_class_info_v1(uint32_t* out, uint32_t words) {',
            'if (!out || words != 8) return int(cudaErrorInvalidValue);',
            'const uint32_t info[8] = {' + ','.join(map(str, words)) + '};',
            'for (int i = 0; i < 8; ++i) out[i] = info[i]; return 0; }']
    (output / 'v41_exl3_bridge.cc').write_text('\n'.join(lines) + '\n')


# Byte offset of the FC2 fixed-point finalize input inside the zeroed workspace
# when the core does not finalize in-kernel (run_bound_mixed_trellis: the
# top-k sum reads workspace + 1536).
FITQ_WS_A8_SUM_INPUT_OFFSET = 1536


def fitq_ws_a8_record(launch, buffers, layouts: dict) -> dict:
    """The FITQ WS A8 fused direct-reduce scratch contract the native bind upholds.

    The persistent ``workspace`` (FC2 fixed-point accumulators and token/expert
    words) is zero on creation and returns to zero after every launch; it is
    exclusive to one execution (never a shared arena). The runtime computes the
    per-layer ``accum_shift`` scalar from the bound weights before capture.
    """
    if not getattr(launch, "fitq_ws_a8_fused_reduce", False):
        raise ValueError("EXL3 A8 export did not compile the FITQ WS A8 fused direct-reduce")
    contract = buffers.ws_a8_contract
    if contract is None or not (contract.zero_initialized and contract.exclusive_owner):
        raise ValueError("FITQ WS A8 export lacks its zeroed exclusive scratch contract")
    workspace = layouts["workspace"]
    if (workspace["allocation"] != "workspace" or workspace["dtype"] != "torch.int32"
            or not workspace["zero_on_create"] or workspace["bytes"] != contract.workspace_words * 4):
        raise ValueError("FITQ WS A8 workspace layout differs from its contract")
    finalize = bool(launch.fitq_ws_a8_in_kernel_finalize)
    sum_input = ({"buffer": "fc2", "offset_bytes": 0} if finalize
                 else {"buffer": "workspace", "offset_bytes": FITQ_WS_A8_SUM_INPUT_OFFSET})
    if sum_input["offset_bytes"] >= workspace["bytes"]:
        raise ValueError("FITQ WS A8 finalize input lies outside the workspace")
    record = {"abi_version": int(contract.abi_version), "schedule": contract.schedule,
              "accum_bits": int(contract.accum_bits), "workspace_words": int(contract.workspace_words),
              "tok_exp_off": int(contract.tok_exp_off), "prerotate": bool(launch.fitq_ws_a8_prerotate),
              "in_kernel_finalize": finalize, "activated_stride_bytes": int(contract.activated_stride_bytes),
              "sum_input": sum_input, "zero_initialized": True, "exclusive_owner": True,
              "prefill_only": True}
    # Recorded only when set, so every other A8 export stays byte-identical.
    if getattr(launch, "fitq_ws_a8_shared_rotation", False):
        record["shared_fc1_rotation"] = True
    elif getattr(launch, "broadcast_suh", False):
        record["broadcast_suh"] = True
    if launch.row_addresses:
        # Merged waves (#659): above this many rows FC2 needs per-half route tables
        # (two token-range passes); 0 means one FC2 pass at every row count.
        record["fc2_split_rows"] = int(launch.fitq_ws_a8_fc2_split_rows)
    return record


def fitq_ws_a16_fused_sum_record(launch, layouts: dict, objects: list[dict]) -> dict:
    """The FITQ WS A16 arrive-finalize FC2 contract (#647) the native bind upholds.

    The core stores the FP16 FC2 rows, then the tile completing a token sums its
    routes in the top-k sum's exact order straight into ``output_ptr``, reading
    ``down_svh_ptr``. Its claim and arrival counters live in the zero-on-create
    ``workspace`` and are re-armed by every launch (FC1 sets them), so the FC2
    rows are dead after the launch: no partial or compressed epilogue may read them.
    """
    words = int(getattr(launch, "fitq_ws_a16_af_workspace_words", 0))
    if (launch.trellis_codebook != "fitq" or not launch.warp_specialized or launch.activations != "a16"
            or launch.row_addresses or launch.fc2_dtype != "fp16" or words <= 0):
        raise ValueError("EXL3 fused top-k sum is the SM121 FITQ WS A16 packed-route program only")
    workspace = layouts["workspace"]
    if (workspace["allocation"] != "workspace" or workspace["dtype"] != "torch.int32"
            or not workspace["zero_on_create"] or workspace["bytes"] < words * 4):
        raise ValueError("FITQ WS A16 fused-sum workspace is smaller than its arrive counters")
    if [entry["label"] for entry in objects] != ["v41_exl3_core"]:
        raise ValueError("FITQ WS A16 fused-sum export carries a top-k sum object")
    names = {re.fullmatch(r"(.+?)(\w+)", parameter)[2] for parameter in objects[0]["parameters"][1:]}
    if not {"down_svh_ptr", "output_ptr"} <= names:
        raise ValueError("FITQ WS A16 fused-sum core lacks its down_svh_ptr/output_ptr slots")
    return {"workspace_words": words}


def segment_buffer_layouts(geometry: dict, launch=None) -> tuple[dict, list[dict], int]:
    """Describe the live arena using the fork's authoritative region formula.

    A FITQ WS A8 program (``launch`` given) takes the fork's A8 regions: INT8
    rotation rows and their metadata, packed INT8 activations, the fixed-point
    accumulator workspace, and its own ``fc2`` region (the FC2 token-range route
    tables), in that same arena order with ``fc2`` last.
    """
    from b12x.moe._shared.kernels.w4a16.host import exl3_ws_segment_scratch_regions

    rows, routes = geometry['rows'], geometry['rows'] * geometry['topk']
    shapes = {'rotation_gate': [routes, geometry['hidden']],
              'fc1': [routes, 2 * geometry['intermediate']],
              'activated': [routes, geometry['intermediate']], 'output': [rows]}
    if launch is None:
        sizes = exl3_ws_segment_scratch_regions(**geometry)
    else:
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import mixed_trellis_segment_scratch_regions

        sizes = mixed_trellis_segment_scratch_regions(launch, rows=rows, sms=geometry['sms'])
        stride = (geometry['intermediate'] + geometry['intermediate'] // 16 + 15) & ~15
        shapes = {'rotation_gate': [sizes['rotation_gate'] // 2], 'fc1': [sizes['fc1'] // 2],
                  'fc2': [sizes['fc2'] // 2], 'activated': [routes, stride // 2], 'output': [rows]}
    layouts, regions, offset = {}, [], 0
    for name, size in sizes.items():
        dtype, element = (('torch.float16', 2) if name in ('rotation_gate', 'fc1', 'activated', 'fc2')
                          else ('torch.int64', 8) if name == 'output'
                          else ('torch.float32', 4) if name.endswith('scratch')
                          else ('torch.int32', 4))
        aligned = (size + 255) & ~255
        regions.append(dict(name=name, bytes=size, offset=offset, aligned_bytes=aligned))
        layouts[name] = dict(shape=shapes.get(name, [size // element]), dtype=dtype,
                             bytes=size, allocation=name, arena=True, arena_offset=offset,
                             zero_on_create=name == 'workspace')
        offset += aligned
    for name in ('rotation_up', 'fc2'):
        if name not in sizes:
            layouts[name] = dict(layouts['rotation_gate'], allocation='rotation_gate')
    layouts['input'] = dict(shape=[rows], dtype='torch.int64', bytes=8 * rows,
                            allocation='input', arena=False, external=True, zero_on_create=False)
    return layouts, regions, offset


def collect_buffer_layouts(buffers, *, fc2_dtype: str = "fp16") -> dict:
    """Serialize MixedTrellisBuffers fields and validate explicit allocation_owners aliases.

    Consumes the optional ``allocation_owners`` property (used when a view such as
    BF16 ``fc2`` shares a differently typed direct owner such as FP16
    ``rotation_gate``) while preserving object-id aliasing for same-object views.
    """
    explicit_owners = getattr(buffers, "allocation_owners", None)
    if explicit_owners is None:
        explicit_owners = {}
    elif not isinstance(explicit_owners, dict):
        raise ValueError("MixedTrellisBuffers.allocation_owners must be a dict or None")
    raw_fields = [field for field in fields(buffers) if field.name != "ws_a8_contract"]
    field_names = {field.name for field in raw_fields}
    unknown = sorted(set(explicit_owners) - field_names)
    if unknown:
        raise ValueError(f"allocation_owners names unknown buffer field(s): {unknown}")
    layouts = {}
    owners = {}
    for field in raw_fields:
        value = getattr(buffers, field.name)
        byte_size = value.numel() * value.element_size()
        if field.name in explicit_owners:
            owner = explicit_owners[field.name]
            if not isinstance(owner, str) or owner not in layouts:
                raise ValueError(
                    f"allocation_owners[{field.name!r}]={owner!r} must reference an already-registered owner"
                )
            owner_spec = layouts[owner]
            if owner_spec["allocation"] != owner:
                raise ValueError(
                    f"allocation_owners[{field.name!r}]={owner!r} must name a direct allocation owner"
                )
            if owner_spec["zero_on_create"]:
                raise ValueError(
                    f"allocation_owners[{field.name!r}]={owner!r} cannot alias a zero_on_create owner"
                )
            if byte_size > owner_spec["bytes"]:
                raise ValueError(
                    f"aliased buffer {field.name!r} ({byte_size} B) exceeds owner {owner!r} ({owner_spec['bytes']} B)"
                )
        else:
            owner = owners.setdefault(id(value), field.name)
        layouts[field.name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "bytes": byte_size,
            "allocation": owner,
            "zero_on_create": field.name == "workspace",
        }
    if fc2_dtype == "bf16":
        rot = layouts.get("rotation_gate")
        fc2 = layouts.get("fc2")
        if rot is None or fc2 is None:
            raise ValueError("fc2_dtype='bf16' requires rotation_gate and fc2 buffers")
        if rot["allocation"] != "rotation_gate" or rot["dtype"] != "torch.float16":
            raise ValueError(
                f"fc2_dtype='bf16' requires FP16 direct owner rotation_gate, got {rot!r}"
            )
        if fc2["dtype"] != "torch.bfloat16" or fc2["allocation"] != "rotation_gate":
            raise ValueError(
                f"fc2_dtype='bf16' requires BF16 fc2 aliased to rotation_gate, got {fc2!r}"
            )
        if fc2["bytes"] > rot["bytes"]:
            raise ValueError(
                f"fc2_dtype='bf16' fc2 ({fc2['bytes']} B) exceeds rotation_gate ({rot['bytes']} B)"
            )
    elif fc2_dtype != "fp16":
        raise ValueError(f"unsupported EXL3 fc2_dtype: {fc2_dtype!r}")
    return layouts


def export_objects(output: Path, programs) -> list[dict]:
    """Export each ``(label, compiled)`` program as a C object and record its native wrapper."""
    objects = []
    for label, compiled in programs:
        compiled.export_to_c(str(output), label, "cuteafd_" + label)
        header = (output / (label + ".h")).read_text()
        wrapper = re.search(r"static inline int32_t (cute_dsl_\w+_wrapper)\((.*?)\) \{", header, re.S)
        if wrapper is None:
            raise ValueError(f"missing native wrapper for {label}")
        objects.append({"label": label, "wrapper": wrapper[1],
            "parameters": [p.strip() for p in wrapper[2].split(',')],
            "object_sha256": hashlib.sha256((output / (label + '.o')).read_bytes()).hexdigest(),
            "header_sha256": hashlib.sha256(header.encode()).hexdigest()})
    return objects


def canonical_route_metadata(layouts: dict, route_slots: int, route_blocks: int) -> None:
    """Publish the canonical route packer's metadata extents (its bucket, padding included)."""
    for name, count in (("packed_route_indices", route_slots), ("block_expert_ids", route_blocks)):
        spec = layouts[name]
        if spec['allocation'] != name or spec['dtype'] != 'torch.int32' or len(spec['shape']) != 1:
            raise ValueError(f'unexpected route metadata layout: {name}')
        if spec['bytes'] > count * 4:
            raise ValueError(f'route metadata exceeds canonical capacity: {name}')
        spec.update(shape=[count], bytes=count * 4)


def attach_route_preparation(output: Path, manifest: dict, layouts: dict, block_m: int, *,
                             live_core: bool = False) -> None:
    """Export the native route preparation and record it in the manifest."""
    from export_b12x_exl3_routes_aot import export as export_routes
    route_manifest = export_routes(output / 'routes', manifest['capacity'], manifest['experts'], manifest['top_k'],
                                   block_m, **({'live_rows': True} if live_core else {}))
    if live_core and route_manifest.get('live_route_abi') != 'header_cap_rows':
        raise ValueError('header core requires device-count route preparation')
    for name in ('packed_route_indices', 'block_expert_ids', 'packed_route_count', 'expert_offsets', 'expert_counts'):
        if route_manifest['buffers'][name]['bytes'] > layouts[name]['bytes']:
            raise ValueError(f'mixed execution buffer {name} cannot hold route preparation')
    manifest['route_preparation'] = {
        'manifest': 'routes/v41_exl3_routes.json',
        'sha256': hashlib.sha256((output / 'routes/v41_exl3_routes.json').read_bytes()).hexdigest(),
    }


def fitq2_routed_layout(codebook: str, bits, *,
                        row_addresses: bool = False, wire_input: bool = False,
                        compact_weights: bool = False) -> str | None:
    """Return the C6 FITQ 2.0 Option-C routed layout marker, or None when unmarked.

    On SparkInfer C6 (``fitq2_routed.py`` present), every resident (non-row-addressed)
    FITQ 2.0 routed export (all native ``FITQ_Q_BITS`` and ``FITQ_K4_PAIR`` pairs with
    FP32 row scales, gated or ungated ``clamped_relu2``, A16 or WS A8, SM120 or SM121)
    compiles through ``b12x/moe/_shared/kernels/w4a16/fitq2_routed.py`` with Option-C
    input-major layout. Row-addressed/segments exports,
    non-FITQ codebooks, and pre-C6 pins stay unmarked.
    """
    pair = tuple(bits)
    source = getattr(_pinned_sparkinfer, "SOURCE", None)
    if (codebook == "fitq" and (pair in FITQ_Q_BITS or pair == FITQ_K4_PAIR)
            and not row_addresses and not wire_input and not compact_weights
            and source is not None
            and (Path(source) / "b12x/moe/_shared/kernels/w4a16/fitq2_routed.py").is_file()):
        return "option_c_input_major"
    return None


def mul1_decode_override(compute, *, sm120: bool, sm121: bool, compiler) -> dict:
    """The two persistent kernels have distinct, mutually exclusive overrides."""
    if not (sm120 or sm121):
        return {}
    if sm120:
        if compute != (12, 0):
            raise ValueError("SM120 persistent MUL1 routed decode requires SM120")
        return {"_mul1_routed_decode_override": True}
    if compute != (12, 1):
        raise ValueError("SM121 MUL1 decode qualification requires SM121")
    import inspect
    key = "_sm121_mul1_routed_decode_override"
    if key not in inspect.signature(compiler).parameters:
        raise ValueError(f"SM121 MUL1 decode qualification requires a SparkInfer pin with {key}")
    return {key: True}


def export(output: Path, intermediate: int, experts: int, capacity: int,
           bits: tuple[int, ...], routing: str, topk: int = 6, output_dtype: str = "bf16",
           blocks_per_sm: int | None = None,
           tile: tuple[int, ...] | None = None, hidden: int = 5120, route_block: int = 8,
           token_major_rotation: bool = False, swiglu_limit: float | None = 10.0,
           warp_specialized: bool = False,
           wire_input: bool = False, ws_input_stages: int | None = None,
           ws_dynamic_tiles: bool = False, decode_schedule: str | None = None,
           compile_only: bool = False, activation: str = "silu",
           compact_weights: bool = False, row_addresses: bool = False,
           codebook: str = "mcg", activations: str = "a16",
           ling_identity=None, fc2_dtype: str = "fp16",
           shared_fc1_rotation: bool = False, broadcast_suh: bool = False,
           mul1_routed_decode: bool = False, live_sum: bool = False, live_core: bool = False,
           fitq_q_geometry: str | None = None, qualify_sm121_mul1_routed_decode: bool = False,
           a8_decode: bool = False) -> dict:
    if mul1_routed_decode and qualify_sm121_mul1_routed_decode:
        raise ValueError("choose only one persistent MUL1 routed decode target")
    persistent = mul1_routed_decode or qualify_sm121_mul1_routed_decode
    if qualify_sm121_mul1_routed_decode and (
            routing != "packed" or any(bit not in (2, 25, 3, 4, 5) for bit in bits)
            or blocks_per_sm is not None or live_core or live_sum):
        raise ValueError("SM121 MUL1 decode qualification requires packed K2..5 routes and native residency")
    if ling_identity is not None:
        from ling3_decode_package import LingDecodeIdentity
        if not isinstance(ling_identity, LingDecodeIdentity):
            raise ValueError("Ling EXL3 requires a typed decode identity")
        actual = dict(hidden=hidden, intermediate=intermediate, experts=experts, topk=topk,
                      bits=bits, capacity=capacity, routing=routing, route_block=route_block,
                      output_dtype=output_dtype, tile=tile, activation=activation,
                      swiglu_limit=swiglu_limit, codebook=codebook,
                      warp_specialized=warp_specialized, ws_dynamic_tiles=ws_dynamic_tiles)
        if (actual != ling_identity.exl3_options() or activations != "a16" or fc2_dtype != "fp16" or any((token_major_rotation,
                wire_input, compact_weights, row_addresses, shared_fc1_rotation, broadcast_suh, persistent))
                or ws_input_stages is not None or decode_schedule is not None
                or blocks_per_sm is not None):
            raise ValueError("Ling EXL3 options differ from explicit class")
    if codebook not in ("mcg", "mul1", "fitq"):
        raise ValueError("EXL3 codebook must be mcg, mul1 or fitq")
    # INT8 activations of packed-route prefill exports. FITQ WS A8 (#490) feeds the fused direct-reduce FC2;
    # MUL1 leaves its FC2 rows to the separate top-k sum (#898). `a8_decode` is the cooperative decode's own form
    # (#1057): the A16 decode's buffers, FC2 rows and top-k sum around INT8 products.
    if activations not in ("a16", "a8"):
        raise ValueError("EXL3 activations must be a16 or a8")
    caps = None
    if (activations == "a8" or shared_fc1_rotation or persistent
            or codebook in ("mul1", "fitq") or activation == "clamped_relu2"):
        import _sparkinfer_capabilities as caps
    if a8_decode:
        if (activations != "a8" or codebook != "fitq" or tuple(bits) not in FITQ_A8_DECODE_PAIRS
                or capacity not in FITQ_A8_DECODE_CAPACITIES or routing != "packed" or route_block != 8
                or any((warp_specialized, token_major_rotation, wire_input, compact_weights, row_addresses,
                        shared_fc1_rotation, broadcast_suh, live_sum, live_core))
                or blocks_per_sm is not None or decode_schedule is not None):
            raise ValueError("EXL3 INT8 decode requires a FITQ pair without fq5, "
                             f"capacities {FITQ_A8_DECODE_CAPACITIES} and packed cooperative "
                             f"routes of 8 rows, got tiers {tuple(bits)} at capacity {capacity} "
                             f"and {output_dtype} output")
        caps.require_routed_fitq_a8_decode()
    elif activations == "a8":
        if codebook not in ("fitq", "mul1") or not warp_specialized or routing == "direct" or wire_input:
            raise ValueError("EXL3 A8 activations require a FITQ or MUL1 warp-specialized packed-route "
                             "BF16-input export")
        if codebook == "fitq":
            caps.require_routed_fitq_ws_a8()
        elif capacity <= 128 or row_addresses or compact_weights:
            raise ValueError("MUL1 A8 exports are prefill capacities above 128 rows, with no row-address or "
                             "compact form")
    # Shared FC1 rotation (#622): one SUH for every expert and both FC1 projections
    # (as MC-FITQ checkpoints ship it), so each token is quantized once into one INT8
    # row, bit-identical to the in-tile producer. The worker binds it only over a
    # layer whose resident SUH tables are uniform.
    if shared_fc1_rotation:
        if activations != "a8":
            raise ValueError("the shared FC1 rotation is a FITQ WS A8 export option")
        if activation in ("relu2", "clamped_relu2"):
            raise ValueError("ungated EXL3 exports do not support shared_fc1_rotation")
        caps.require_routed_fitq_ws_a8_shared_rotation()
    # Broadcast SUH (#750): the same checkpoint contract, but each projection keeps
    # its own INT8 row per token (the SM120 producer), rotated with row 0 of its table.
    if broadcast_suh and activations != "a8":
        raise ValueError("the broadcast SUH is a FITQ WS A8 export option")
    if persistent:
        if (codebook != "mul1" or activations != "a16" or warp_specialized or compact_weights
                or row_addresses or token_major_rotation or wire_input or shared_fc1_rotation
                or broadcast_suh or activation not in ("silu", "silu_post_clamp", "situ")
                or fc2_dtype != "fp16" or route_block != 8 or not 1 <= capacity <= 128):
            raise ValueError(
                "persistent MUL1 routed decode requires non-compact gated A16 BF16-input "
                "MUL1 decode (capacity 1..128, route_block 8, fp16 fc2)"
            )
        if mul1_routed_decode:
            caps.require_routed_mul1_sm120_decode()
    if codebook == "mul1" and hasattr(caps, "require_routed_mul1"):
        caps.require_routed_mul1()
    mul1_k2p5 = codebook == "mul1" and list(bits) == MUL1_K2P5_BITS
    if mul1_k2p5:
        caps.require_routed_mul1_k2p5()
        if (warp_specialized and (capacity <= 128 or compact_weights)) or row_addresses or wire_input:
            raise ValueError("MUL1 K=2.5 routed experts have no wire-input or row-address form, and warp-specialized "
                             "prefill above 128 rows over ordinary weights only")
    fitq_q = codebook == "fitq" and tuple(bits) in FITQ_Q_BITS
    fitq_k4 = codebook == "fitq" and tuple(bits) == FITQ_K4_PAIR
    if codebook == "fitq":
        caps.require_routed_fitq()
        if not (fitq_q or fitq_k4) or compact_weights or wire_input:
            raise ValueError("FITQ routed experts require native marker pairs over resident BF16-input weights")
        if fitq_q:
            caps.require_routed_fitq_q()
            if row_addresses:
                raise ValueError("FITQ Q tiers have no row-address (merged-wave) form")
            if activations == "a8" and shared_fc1_rotation:
                caps.require_routed_fitq_q_spark_a8()
                if fitq_q_geometry in FITQ_CLAMPED_PAIR_A8_GEOMETRIES:
                    valid_act = activation == "silu" and swiglu_limit == 10.0
                else:
                    valid_act = activation == "silu" and swiglu_limit is None
                if capacity <= 128 or output_dtype != "bf16" or route_block != 64 or not valid_act:
                    raise ValueError("FITQ Q WS A8 with one shared FC1 row requires BF16 SiLU Spark prefill "
                                     "with route block 64")
            elif activations == "a8" and not a8_decode:
                caps.require_routed_fitq_q_a8()
                if activation == "clamped_relu2":
                    caps.require_routed_ungated_clamped_relu2_fitq()
                if not broadcast_suh:
                    raise ValueError("FITQ Q WS A8 requires one SUH for every expert (no PerExpertGU)")
                # GLM Flash and Hy4-flash use the same gated WS kernel as Qwen4,
                # with the gate/up input clamp enabled before SiLU (#828).
                # Dimensions alone do not identify a model’s activation policy.
                if fitq_q_geometry in FITQ_CLAMPED_PAIR_A8_GEOMETRIES:
                    valid_act = activation == "silu" and swiglu_limit == 10.0
                else:
                    valid_act = (
                        (activation == "silu" and swiglu_limit is None)
                        or (activation == "clamped_relu2" and swiglu_limit is not None)
                    )
                if capacity <= 128 or output_dtype != "fp32" or route_block != 64 or not valid_act:
                    raise ValueError(
                        "FITQ Q WS A8 requires FP32 SiLU or clamped_relu2 coordinator prefill with route block 64"
                    )
        # Merged waves (#659): the worker decodes each member's FP8 K32 rows to BF16
        # with its singleton decoder, so the row-address program reads BF16 rows.
        if row_addresses:
            caps.require_routed_fitq_segments()
    # Row-addressed replies: BF16 sums, or native FP32 sums (ERNIE) from BF16
    # ingress; the top-k sum writes either precision through the row addresses.
    if row_addresses and (not warp_specialized or capacity != 8192 or routing == 'direct'
                          or output_dtype not in ('bf16', 'fp32')
                          or (output_dtype == 'fp32' and (wire_input or compact_weights or codebook == 'fitq'))):
        raise ValueError('row addresses require warp-specialized packed capacity 8192 with BF16 output, '
                         'or FP32 output from BF16 input rows')
    if compact_weights and row_addresses and not wire_input:
        raise ValueError('compact row addresses require FP8 K32 wire input')
    if len(bits) != 2 or len(set(bits)) != len(bits) or (not (fitq_q or fitq_k4 or mul1_k2p5)
                                                         and any(b not in range(2, 7) for b in bits)):
        raise ValueError("export requires two distinct K2..K6 decoder tiers")
    # The (fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n) tuple is b12x's own
    # geometry vocabulary: _projection_mixed_tile_config()/the compile path reject a
    # thread-count mismatch or a tile that does not fit the problem, so the pinned
    # planner stays the single authority on what a legal tile is.
    # Packed routes are grouped into M blocks of route_block rows per expert; each
    # block decodes its expert's Trellis tiles once, so larger blocks amortize the
    # decode over more rows once many rows share an expert (large prefill).
    if compact_weights and len(bits) != 2:
        raise ValueError("compact weights require a disjoint two-tier export")
    if activation not in ("silu", "situ", "silu_post_clamp", "relu2", "clamped_relu2"):
        raise ValueError("EXL3 activation must be silu, situ, silu_post_clamp, relu2 or clamped_relu2")
    if activation == "situ" and swiglu_limit is not None:
        raise ValueError("Situ does not use a SwiGLU clamp")
    if activation == "silu_post_clamp" and swiglu_limit is None:
        raise ValueError("silu_post_clamp bounds SiLU at a positive SwiGLU limit")
    if activation == "clamped_relu2":
        caps.require_routed_ungated_clamped_relu2_fitq()
        if swiglu_limit is None:
            raise ValueError("clamped_relu2 requires a positive clamp limit (swiglu_limit)")
        if row_addresses or wire_input or routing == "direct" or token_major_rotation or shared_fc1_rotation:
            raise ValueError(
                "clamped_relu2 EXL3 exports require packed BF16-input routing without "
                "row_addresses, wire_input, token_major_rotation or shared_fc1_rotation"
            )
        if activations == "a8" and codebook != "fitq":
            raise ValueError("clamped_relu2 EXL3 A8 exports require fitq codebook")
    if activation == "relu2":
        if swiglu_limit is not None:
            raise ValueError("relu2 does not use a SwiGLU clamp")
        if codebook not in ("mcg", "mul1"):
            raise ValueError("relu2 EXL3 exports require mcg or mul1 codebook")
        if activations != "a16" or row_addresses or wire_input or routing == "direct" or token_major_rotation:
            raise ValueError("relu2 EXL3 exports require packed A16 BF16-input routing without row_addresses, wire_input or token_major_rotation")
    if fc2_dtype not in ("fp16", "bf16"):
        raise ValueError("EXL3 fc2_dtype must be fp16 or bf16")
    if fc2_dtype == "bf16":
        if (activation != "relu2" or activations != "a16" or row_addresses or wire_input
                or routing == "direct" or codebook not in ("mcg", "mul1")):
            raise ValueError("EXL3 fc2_dtype='bf16' requires packed A16 BF16-input relu2 exports with mcg or mul1 codebook")
    if route_block not in (8, 16, 32, 64):
        raise ValueError("EXL3 route block must be 8, 16, 32 or 64 rows")
    # Token-major input rotation reads each token's input block once for all of
    # its routes (bit-identical); it applies to two-tier packed-route exports.
    if token_major_rotation and (len(bits) != 2):
        raise ValueError("token-major rotation requires a disjoint two-tier export")
    # Warp-specialized prefill: producer warps stream weights and input rows and
    # rotate FC1 inputs; consumer warps decode and multiply (bit-identical to the
    # cooperative kernel). FC1, SwiGLU and FC2 become three launches of the core.
    if warp_specialized and (len(bits) != 2 or route_block < 16
                             or token_major_rotation):
        raise ValueError("warp-specialized prefill requires a disjoint two-tier export with 16+ "
                         "row blocks and brings its own input rotation")
    # Wire input: the warp-specialized FC1 producers read the E4M3 + UE8M0 K32
    # wire rows ([H] E4M3 then [H/32] UE8M0 bytes per row) and widen them in
    # shared memory to the FP16 values the BF16 path gets from the decoded rows
    # (bit-identical), so the worker skips its BF16 decode pass.
    if wire_input and (not warp_specialized or hidden % 512):
        raise ValueError("wire input requires the warp-specialized kernel and hidden % 512 == 0")
    # Warp-specialized input-row ring depth (bit-identical; latency hiding only).
    if ws_input_stages is not None and (not warp_specialized or ws_input_stages not in range(2, 7)):
        raise ValueError("input stages (2..6) apply to the warp-specialized kernel only")
    # Dynamic tile claims (bit-identical): CTAs take tiles from a counter in the
    # zero-on-create workspace, so an expert's route blocks start together and
    # share its weight stream through L2.
    if ws_dynamic_tiles and not warp_specialized:
        raise ValueError("dynamic tile claims apply to the warp-specialized kernel only")
    if output_dtype not in ("bf16", "fp32"):
        raise ValueError("EXL3 output must be bf16 or fp32")
    # Decode schedule (b12x parse_decode_schedule: a preset such as gb10, or
    # l2/pf1/pf2/pdl options): when and with which L2 policy the cooperative
    # kernel fetches weight words. Bit-identical to the default schedule; the
    # manifest records the canonical options, and only when one is set.
    if decode_schedule is not None and warp_specialized:
        raise ValueError("a decode schedule applies to cooperative exports only")
    # Disk-loaded B12x executors omit the compiler IR required by export_to_c.
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    if ling_identity is not None:
        from b12x._lib.aot_target import describe_target
        props = describe_target(tuple(ling_identity.compute))
    import torch
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        EXL3_AOT_MAX_SMS, compile_mixed_trellis, make_mixed_trellis_buffers,
    )
    from b12x.moe.fused_moe._impl import (
        _projection_mixed_direct_topk_routes, _projection_mixed_tile_config,
    )

    # swiglu_limit None is b12x's unclamped SwiGLU (GLM); DeepSeek clamps at 10.
    if swiglu_limit is not None and not (math.isfinite(swiglu_limit) and swiglu_limit > 0):
        raise ValueError("SwiGLU limit must be positive or None (no clamp)")
    # 8256 rows is the widest compiled prefill extent: Kimi K3 merges three
    # 2752-row wave units into one expert unit. Which extents a family ships is
    # its packager policy (`package_exl3_aot.package_capacities`).
    if not 1 <= capacity <= 8256 or not 1 <= topk <= 16 or experts < topk or experts > 1024:
        raise ValueError("invalid EXL3 capacity, top-k or expert count")
    # Whole H128 rotation blocks on both projection axes.
    if hidden < 128 or hidden % 128 or intermediate < 128 or intermediate % 128:
        raise ValueError("EXL3 hidden and intermediate must be positive multiples of 128")
    if ling_identity is None:
        props = torch.cuda.get_device_properties(0)
    elif torch.cuda.is_initialized():
        # The opt-in target is already configured before native imports.
        raise RuntimeError("Ling EXL3 offline target has initialized CUDA")
    _check_export_target(props, output_dtype, a8_decode)
    if fitq_q and activations == "a8" and not a8_decode and not shared_fc1_rotation and (props.major, props.minor) != (12, 0):
        raise ValueError("FITQ Q WS A8 with separate FC1 rows requires SM120")
    override = mul1_decode_override((props.major, props.minor), sm120=mul1_routed_decode,
                                    sm121=qualify_sm121_mul1_routed_decode, compiler=compile_mixed_trellis)
    if ling_identity is not None and [props.major, props.minor] != ling_identity.compute:
        raise ValueError("Ling EXL3 target does not match package role")
    workspace_sms = EXL3_AOT_MAX_SMS[(props.major, props.minor)]
    if props.multi_processor_count > workspace_sms:
        raise ValueError("EXL3 device exceeds the declared AOT workspace SM capacity")
    direct = _projection_mixed_direct_topk_routes(capacity, topk, direct_exl3=True)
    if routing != "auto":
        direct = routing == "direct"
    if row_addresses:
        direct = False
    if activation in ("relu2", "clamped_relu2") and direct:
        raise ValueError(f"{activation} EXL3 exports forbid direct top-k routing; use packed routing")
    if persistent and direct:
        raise ValueError("persistent MUL1 routed decode requires packed routing")
    block_m = 8 if direct else route_block
    route_slots = capacity * topk if direct else route_pack_capacity(capacity * topk, block_m, experts, topk=topk)[1]
    route_blocks = route_slots if direct else (route_slots + block_m - 1) // block_m
    options = dict(size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=experts, tier1_num_experts=experts, top_k=topk,
        route_num_experts=experts, max_m_blocks=route_blocks,
        sms=workspace_sms, workspace_sms=workspace_sms,
        max_shared_mem=props.shared_memory_per_block_optin,
        force_tile_config=_projection_mixed_tile_config(tile, hidden_size=hidden,
            intermediate_size=intermediate, token_count=capacity, direct_topk_routes=direct),
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook=codebook, swiglu_limit=swiglu_limit,
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype=output_dtype,
        route_ids_dtype=torch.int32)
    if activation != "silu":
        options["activation"] = activation
    if ling_identity is not None and not ling_identity.prefill:
        options["ling_fixed64"] = True
    if fc2_dtype != "fp16":
        options["fc2_dtype"] = fc2_dtype
    rotation = {"token_major_rotation": True} if token_major_rotation and not direct else {}
    if warp_specialized and not direct:
        rotation = {"warp_specialized": True}
        if wire_input:
            rotation["input_format"] = "e4m3_k32"
        if ws_input_stages is not None:
            rotation["ws_input_stages"] = ws_input_stages
        if ws_dynamic_tiles:
            rotation["ws_dynamic_tiles"] = True
    if row_addresses:
        rotation['row_addresses'] = True
    if compact_weights:
        rotation["compact_weights"] = True
    if activations == "a8":
        if direct:
            raise ValueError("EXL3 A8 activations require packed routes")
        rotation.update(activations="a8")
        if a8_decode:
            rotation.update(a8_decode=True)
        elif codebook == "fitq":
            # The fused direct-reduce schedule or nothing: never the retrofit fallback.
            rotation.update(a8_schedule="fused")
        if shared_fc1_rotation:
            rotation.update(broadcast_suh=True, ws_shared_fc1_rotation=True)
        elif broadcast_suh:
            rotation.update(broadcast_suh=True)
    schedule = {} if decode_schedule is None else {"decode_schedule": decode_schedule}
    schedule.update(override)
    launch = compile_mixed_trellis(**options, direct_topk_routes=direct,
                                  force_blocks_per_sm=blocks_per_sm, **rotation, **schedule)
    if persistent and not getattr(launch, "v41_mul1_inline_route_pack", False):
        target = "SM121" if qualify_sm121_mul1_routed_decode else "SM120"
        raise ValueError(
            f"{target} persistent MUL1 routed decode compiler did not bind W4A16MixedTrellisV41Mul1{target}Decode"
        )
    if codebook == "fitq" and hasattr(launch, "fitq_srow_bytes"):
        raise ValueError("legacy SparkInfer FITQ compiler")
    if fitq_k4 and getattr(launch, "tier_keys", None) != FITQ_K4_PAIR:
        raise ValueError("FITQ compiler did not bind the t4/q4k6 tiers")
    if fitq_q:
        expected = tuple(FITQ_Q_CODES[key] for key in bits)
        if getattr(launch, "fitq_q_codes", None) != expected:
            raise ValueError(f"FITQ Q compiler did not bind {expected}")
        if activations == "a8" and not a8_decode and (not launch.broadcast_suh
                                    or launch.fitq_ws_a8_shared_rotation != shared_fc1_rotation):
            raise ValueError(f"FITQ Q WS A8 compiler did not bind {expected} with broadcast SUH")
    if a8_decode and not launch.fitq_a8_decode:
        raise ValueError("FITQ compiler did not bind the routed INT8 decode")
    output.mkdir(parents=True, exist_ok=True)
    objects = []
    # SM121 FITQ WS A16 (#647): FC2 finalizes the exact top-k sum into the output
    # only when arrive-finalize is active (af_workspace_words > 0), where the
    # pinned top-k sum program is an empty host stub. When large M runs wide512
    # FC2 instead (af_workspace_words == 0), the separate top-k sum
    # kernel finalizes the output while the core keeps its ABI tail pointers unused.
    fused_sum = (
        bool(getattr(launch, "fitq_ws_a16_fused_out", False))
        and int(getattr(launch, "fitq_ws_a16_af_workspace_words", 0)) > 0
    )
    programs = [("v41_exl3_core", launch.compiled)]
    if not fused_sum:
        programs.append(("v41_exl3_sum", launch.topk_sum.compiled))
    if live_sum or live_core:
        from b12x.moe._shared.kernels.w4a16.kernel import compile_w4a16_topk_sum
        if (fused_sum or direct or row_addresses or warp_specialized or codebook != "mul1"
                or (props.major, props.minor) != (12, 0) or bits != (4, 5)
                or (experts, hidden, topk, route_block) != (512, 1536, 16, 8)
                or intermediate not in (768, 1536) or fc2_dtype != "fp16"
                or output_dtype != "fp32" or activations != "a16" or launch.broadcast_svh):
            raise ValueError("header sum requires a packed Hy4-Flash SM120 decode export")
        if live_core:
            core = _hy4_flash_header_core(launch, dict(options, direct_topk_routes=direct,
                force_blocks_per_sm=blocks_per_sm, **rotation, **schedule))
            programs.append(("v41_exl3_headercore", core.compiled))
            twin = core.topk_sum
        else:
            twin = compile_w4a16_topk_sum(**_hy4_flash_sum_options(capacity))
        programs.append(("v41_exl3_headersum", twin.compiled))
    objects += export_objects(output, programs)
    # Buffer shapes and storage aliasing are pure metadata; meta tensors avoid
    # allocating multi-GiB sizing arenas while producing identical buffer specs.
    buffers = None if row_addresses else make_mixed_trellis_buffers(
        launch, device=torch.device("meta"), sms=workspace_sms)
    lut_bytes = launch.trellis_lut.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    (output / 'trellis_lut.bin').write_bytes(lut_bytes)
    segment_geometry = dict(rows=capacity, maximum=capacity, hidden=hidden,
                            intermediate=intermediate, topk=topk, experts=experts,
                            block=block_m, max_m_blocks=route_blocks, sms=workspace_sms)
    fitq_a8_segments = row_addresses and activations == "a8"
    if row_addresses:
        layouts, segment_regions, segment_bytes = segment_buffer_layouts(
            segment_geometry, launch if fitq_a8_segments else None)
    else:
        layouts = collect_buffer_layouts(buffers, fc2_dtype=fc2_dtype)
    if fitq_a8_segments:
        # The scratch contract of the arena at its compiled maximum (meta tensors).
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import make_mixed_trellis_segment_buffers

        buffers = make_mixed_trellis_segment_buffers(
            launch, rows=capacity, device=torch.device("meta"), sms=workspace_sms)
    # The mixed executor's Python buffers cover exact live-capacity routes,
    # while the precompiled route packer rounds token capacity to its bucket.
    # Its initialization kernels write that entire bucket, including padding.
    # Publish the canonical packer's larger metadata allocations; compute data
    # buffers still cover only the actual token capacity.
    if not direct and not row_addresses:
        canonical_route_metadata(layouts, route_slots, route_blocks)
    manifest = {"schema": "cuteafd.v41-exl3-aot.v1", "sparkinfer_revision": _pinned_sparkinfer.REVISION,
        "gpu": _pinned_sparkinfer.export_target(props), "compute": [props.major, props.minor], "sms": workspace_sms,
        "physical_sms": props.multi_processor_count,
        "hidden": hidden, "intermediate": intermediate, "experts": experts, "top_k": topk,
        "capacity": capacity, "decode_capacity": capacity <= 128, "output_dtype": output_dtype, "bits": list(bits), "swiglu_limit": swiglu_limit,
        "direct": direct, "route_slots": route_slots, "route_blocks": route_blocks,
        "tile": list(options['force_tile_config']), "blocks_per_sm": launch.blocks_per_sm,
        "shared_memory_bytes": launch.shared_memory_bytes, "buffers": layouts, "objects": objects,
        "unique_execution_buffer_bytes": sum(v['bytes'] for k,v in layouts.items() if v['allocation'] == k),
        "requires_route_preparation": not direct,
        "required_link_libraries": ["cudart", "cute_dsl_runtime"],
        "trellis_lut": {"file": "trellis_lut.bin", "bytes": len(lut_bytes),
            "sha256": hashlib.sha256(lut_bytes).hexdigest()},
        "native_execution_verified": False}
    if fitq_a8_segments:
        # Live-row extents of the A8 regions (core Exl3SegmentGeometry::regions):
        # rotation rows are per token under the shared or broadcast SUH, else per
        # route; the metadata is 1/16 of the rotation bytes; workspace and fc2 fix.
        contract = buffers.ws_a8_contract
        rotation_rows = capacity if launch.broadcast_suh else capacity * topk
        if contract.fc1_rot_bytes % rotation_rows or contract.fc1_rot_bytes // 16 != contract.fc1_meta_bytes:
            raise ValueError("FITQ WS A8 segment rotation extents are not per-row")
        segment_geometry['fitq_a8'] = {
            'rotation_row_bytes': contract.fc1_rot_bytes // rotation_rows,
            'rotation_per_token': bool(launch.broadcast_suh),
            'activated_stride_bytes': int(contract.activated_stride_bytes),
            'workspace_words': int(contract.workspace_words),
            'fc2_bytes': next(r['bytes'] for r in segment_regions if r['name'] == 'fc2'),
        }
    if row_addresses:
        manifest.update(row_addresses=True, input_format='e4m3_k32' if wire_input else 'bf16',
                        segment_geometry={**segment_geometry, 'workspace_sms': workspace_sms},
                        segment_scratch_regions=segment_regions, segment_scratch_bytes=segment_bytes,
                        unique_execution_buffer_bytes=segment_bytes)
    if compact_weights:
        manifest.update(descriptor_rows=7, native_info_version=3)
    if codebook != "mcg":
        manifest["codebook"] = codebook
    if codebook == "fitq":
        manifest["fitq_abi"] = 1
    # Pre-C6 exports used the same tier IDs with incompatible lane and activation order.
    if (routed_layout := fitq2_routed_layout(
            codebook, bits,
            row_addresses=row_addresses, wire_input=wire_input, compact_weights=compact_weights)) is not None:
        manifest["fitq2_routed_layout"] = routed_layout
    if activations == "a8":
        manifest["activations"] = "a8"
        if a8_decode:
            manifest["a8_decode"] = True
        elif codebook == "mul1":
            manifest["a8_form"] = mul1_a8_form(launch, buffers, layouts, objects)
        else:
            manifest["fitq_ws_a8"] = fitq_ws_a8_record(launch, buffers, layouts)
    if fused_sum:
        # Recorded only when set, so every other export stays byte-identical.
        manifest["fitq_ws_a16_fused_sum"] = fitq_ws_a16_fused_sum_record(launch, layouts, objects)
    if activation != "silu":
        manifest["activation"] = activation
    if fc2_dtype != "fp16":
        manifest["fc2_dtype"] = fc2_dtype
    if experts > 512:
        manifest["descriptor_bits"] = 10
    if block_m != 8:
        # Recorded only when it differs, so 8-row manifests stay byte-identical.
        manifest["route_block"] = block_m
    if warp_specialized and not direct:
        manifest["warp_specialized"] = True
        if wire_input:
            manifest["input_format"] = "e4m3_k32"
        if ws_input_stages is not None:
            manifest["ws_input_stages"] = ws_input_stages
        if ws_dynamic_tiles:
            manifest["ws_dynamic_tiles"] = True
    elif token_major_rotation and not direct:
        manifest["token_major_rotation"] = True
    if getattr(launch, "decode_schedule", None) is not None:
        manifest["decode_schedule"] = launch.decode_schedule
    if persistent:
        # The release packager rejects this marker on SM121. Only raw exports qualify.
        manifest["mul1_routed_decode"] = True
    if ling_identity is not None:
        manifest["ling_class"] = ling_identity.identity()
    if live_sum or live_core:
        # Keep the exact object list and info words intact for existing owners.
        manifest['header_sum'] = objects.pop()
        if live_core:
            manifest['header_core'] = objects.pop()
    write_bridge(output, manifest)
    if row_addresses:
        bindings = {'rotation_input_ptr': 'input', 'output_ptr': 'output', 'fc2_ptr': 'fc2'}
        for obj in objects:
            obj['pointer_bindings'] = [bindings.get(name, name) for name in obj.get('pointer_slots', [])]
    if not direct:
        attach_route_preparation(output, manifest, layouts, block_m, live_core=live_core)
    (output / "v41_exl3.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ['capacity','intermediate','bits','direct','unique_execution_buffer_bytes']}), flush=True)
    return manifest


def export_slots(output: Path, intermediate: int, experts: int, capacity: int, slot_class: str, path: str, *,
                 topk: int = 6, hidden: int = 5120, output_dtype: str = "fp32", activation: str = "silu",
                 swiglu_limit: float | None = None, tile_order: str = "input_major",
                 tile: tuple[int, ...] | None = None, slot_kernel: str | None = None,
                 ws_dynamic_tiles: bool = False, shared_fc1_rotation: bool = False,
                 package_class: str | None = None) -> dict:
    """Export one FITQ 2.0 or EXL3 slot-class program (#1053) of one routed path, for layers of 1..4 runtime codes of the
    class menu, over ``total_experts = experts`` descriptor and rotation strides, with its top-k sum and native route
    preparation (native info version 4).

    ``slot_kernel`` names the A16 decode kernel: ``c6`` (SM120, up to 80 rows, fewer codes) or ``generic``. The INT8
    prefill reads one SUH row for every expert, as the paired INT8 prefill of these checkpoints does;
    ``shared_fc1_rotation`` is its Spark form."""
    if slot_class not in SLOT_CLASS_IDS:
        raise ValueError(f"trellis slot class must be one of {sorted(SLOT_CLASS_IDS)}")
    if path not in FITQ2_SLOT_PATHS:
        raise ValueError(f"FITQ 2.0 slot path must be one of {FITQ2_SLOT_PATHS}")
    if tile_order not in FITQ2_SLOT_TILE_ORDERS:
        raise ValueError(f"FITQ 2.0 slot tile order must be one of {FITQ2_SLOT_TILE_ORDERS}")
    if output_dtype not in ("bf16", "fp32"):
        raise ValueError("EXL3 output must be bf16 or fp32")
    prefill, a8 = path.endswith("_prefill"), path.startswith("a8_")
    # The class of the package that holds the program, whose menu every export of it records as `bits`.
    exl3 = slot_class in EXL3_SLOT_MENUS
    codebook = slot_class if exl3 else "fitq"
    if exl3:
        if (a8 or tile_order != "input_major" or slot_kernel not in (None, "generic")
                or package_class not in (None, slot_class)):
            raise ValueError("EXL3 slots require generic A16, input_major and a matching package class")
        bits = EXL3_SLOT_MENUS[slot_class]
    else:
        bits = FITQ_SLOT_CLASSES.get(package_class or slot_class, ())
        if not fitq_slot_bits(path, slot_class, bits):
            raise ValueError(f"FITQ 2.0 slot packages of class {package_class} hold no {path} program of class {slot_class}")
    if path == "a8_decode" and slot_class not in FITQ_SLOT_A8_DECODE_CLASSES:
        raise ValueError(f"FITQ 2.0 slot class {slot_class} has no INT8 decode program")
    # As the paired INT8 decode (#1057).
    if path == "a8_decode" and capacity not in FITQ_A8_DECODE_CAPACITIES:
        raise ValueError(f"FITQ 2.0 slot INT8 decode requires capacities {FITQ_A8_DECODE_CAPACITIES}")
    low, high = (129, 4096) if prefill else (1, 128)
    if not low <= capacity <= high or not 1 <= topk <= 16 or experts < topk or experts > 1024:
        raise ValueError(f"FITQ 2.0 slot {path} exports take {low}..{high} rows, top-k 1..16, up to 1024 experts")
    if hidden < 128 or hidden % 128 or intermediate < 128 or intermediate % 128:
        raise ValueError("EXL3 hidden and intermediate must be positive multiples of 128")
    if (slot_kernel is not None) != (path == "a16_decode"):
        raise ValueError("the FITQ 2.0 A16 decode slot export, and no other, names its kernel (c6 or generic)")
    if (ws_dynamic_tiles and not prefill) or (shared_fc1_rotation and path != "a8_prefill"):
        raise ValueError("dynamic tiles are a prefill option, the shared FC1 rotation an INT8 prefill option")
    import _sparkinfer_capabilities as caps
    caps.require_routed_fitq2_slots()
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    import torch
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import EXL3_AOT_MAX_SMS
    from b12x.moe._shared.kernels.w4a16.fitq2_slots import compile_fitq2_slots, make_slot_buffers
    from b12x.moe.fused_moe._impl import _projection_mixed_tile_config

    props = torch.cuda.get_device_properties(0)
    _check_export_target(props, output_dtype, path == "a8_decode")
    if slot_kernel == "c6" and (props.major, props.minor) != (12, 0):
        raise ValueError("FITQ 2.0 slot C6 decode exports are SM120 coordinator programs")
    workspace_sms = EXL3_AOT_MAX_SMS[(props.major, props.minor)]
    if props.multi_processor_count > workspace_sms:
        raise ValueError("EXL3 device exceeds the declared AOT workspace SM capacity")
    block_m = 64 if prefill else 8
    route_slots = route_pack_capacity(capacity * topk, block_m, experts, topk=topk)[1]
    route_blocks = (route_slots + block_m - 1) // block_m
    force_tile = _projection_mixed_tile_config(tile, hidden_size=hidden, intermediate_size=intermediate,
                                               token_count=capacity, direct_topk_routes=False)
    form = {"activations": "a8" if a8 else "a16", "a8_decode": path == "a8_decode"}
    if prefill:
        form.update(warp_specialized=True, ws_dynamic_tiles=ws_dynamic_tiles)
    else:
        form.update({"slot_kernel": slot_kernel} if slot_kernel else {})
    if path == "a8_prefill":
        form.update(a8_schedule="fused", broadcast_suh=True, ws_shared_fc1_rotation=shared_fc1_rotation)
    launch = compile_fitq2_slots(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate, top_k=topk, route_num_experts=experts,
        max_m_blocks=route_blocks, sms=workspace_sms, workspace_sms=workspace_sms,
        max_shared_mem=props.shared_memory_per_block_optin, force_tile_config=force_tile, slot_class=slot_class,
        trellis_codebook=codebook, tile_order=tile_order, swiglu_limit=swiglu_limit,
        activation=activation, moe_block_size=block_m, rotation_input_dtype="bf16",
        full_rotation_output_dtype=output_dtype, route_ids_dtype=torch.int32, **form)
    if hasattr(launch, "fitq_srow_bytes"):
        raise ValueError("legacy FITQ slot compiler has variable row-scale width")
    if exl3 and (launch.trellis_codebook != codebook or tuple(launch.code_menu) != bits
                 or launch.fitq_code_menu != 0 or launch.fitq2_routed_layout is not None):
        raise ValueError(f"slot compiler did not bind the full native {codebook} menu")
    bound = (launch.slot_class, launch.slot_count, launch.slot_abi_version, launch.path, launch.activations,
             launch.total_experts, launch.route_num_experts, launch.tile_order)
    if bound != (slot_class, 4, 1, path, form["activations"], experts, experts, tile_order):
        raise ValueError(f"FITQ 2.0 slot compiler did not bind {path} class {slot_class} over {experts} experts: {bound}")
    if slot_kernel is not None and launch.slot_kernel != slot_kernel:
        raise ValueError(f"FITQ 2.0 slot compiler bound the {launch.slot_kernel} A16 decode kernel, not {slot_kernel}")
    if path == "a8_prefill" and (not launch.broadcast_suh or launch.fitq_ws_a8_shared_rotation != shared_fc1_rotation):
        raise ValueError("FITQ 2.0 slot compiler did not bind the INT8 prefill's input rotation")
    output.mkdir(parents=True, exist_ok=True)
    objects = export_objects(output, [("v41_exl3_core", launch.compiled),
                                      ("v41_exl3_sum", launch.topk_sum.compiled)])
    buffers = make_slot_buffers(launch, device=torch.device("meta"), sms=workspace_sms)
    layouts = collect_buffer_layouts(buffers)
    canonical_route_metadata(layouts, route_slots, route_blocks)
    lut_bytes = launch.trellis_lut.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    (output / 'trellis_lut.bin').write_bytes(lut_bytes)
    manifest = {"schema": "cuteafd.v41-exl3-aot.v1", "sparkinfer_revision": _pinned_sparkinfer.REVISION,
        "gpu": _pinned_sparkinfer.export_target(props), "compute": [props.major, props.minor], "sms": workspace_sms,
        "physical_sms": props.multi_processor_count,
        "hidden": hidden, "intermediate": intermediate, "experts": experts, "top_k": topk,
        "capacity": capacity, "decode_capacity": not prefill, "output_dtype": output_dtype,
        "bits": list(bits),
        "swiglu_limit": swiglu_limit, "direct": False, "route_slots": route_slots, "route_blocks": route_blocks,
        "tile": list(force_tile), "blocks_per_sm": launch.blocks_per_sm,
        "shared_memory_bytes": launch.shared_memory_bytes, "buffers": layouts, "objects": objects,
        "unique_execution_buffer_bytes": sum(v['bytes'] for k, v in layouts.items() if v['allocation'] == k),
        "requires_route_preparation": True,
        "required_link_libraries": ["cudart", "cute_dsl_runtime"],
        "trellis_lut": {"file": "trellis_lut.bin", "bytes": len(lut_bytes),
            "sha256": hashlib.sha256(lut_bytes).hexdigest()},
        "native_execution_verified": False,
        "codebook": codebook}
    if not exl3:
        manifest.update(fitq_abi=1, fitq2_routed_layout=launch.fitq2_routed_layout)
    manifest["native_info_version"] = 4
    slots = {"abi_version": launch.slot_abi_version, "slot_count": launch.slot_count,
             "slot_class": slot_class, "menu": [int(marker) for marker in launch.code_menu]}
    if not exl3:
        slots["fitq_code_menu"] = launch.fitq_code_menu
    slots.update(tile_order=tile_order, path=launch.path)
    if slot_kernel is not None:
        slots["kernel"] = slot_kernel
    manifest["exl3_slots" if exl3 else "fitq2_slots"] = slots
    if a8:
        manifest["activations"] = "a8"
    if path == "a8_decode":
        manifest["a8_decode"] = True
    if path == "a8_prefill":
        manifest["fitq_ws_a8"] = fitq_ws_a8_record(launch, buffers, layouts)
    if prefill:
        manifest.update(route_block=block_m, warp_specialized=True)
        if ws_dynamic_tiles:
            manifest["ws_dynamic_tiles"] = True
    if activation != "silu":
        manifest["activation"] = activation
    if experts > 512:
        manifest["descriptor_bits"] = 10
    write_bridge(output, manifest)
    if [(entry["pointer_slots"], entry["scalar_slots"]) for entry in objects] != fitq_slot_arguments(path == "a8_prefill"):
        raise ValueError(f"the FITQ 2.0 slot {path} program of this SparkInfer pin takes other runtime arguments")
    attach_route_preparation(output, manifest, layouts, block_m)
    (output / "v41_exl3.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({'path': path, **{k: manifest[k] for k in (
        'capacity', 'intermediate', 'unique_execution_buffer_bytes')}}), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate", type=int, required=True)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--capacity", type=int, default=16)
    parser.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--routing", choices=("auto", "direct", "packed"), default="auto")
    parser.add_argument("--topk", type=int, choices=range(1, 17), metavar="1..16", default=6)
    parser.add_argument("--swiglu-limit", default="10",
                        help="SwiGLU clamp limit, or none for an unclamped SwiGLU (GLM)")
    parser.add_argument("--activation", choices=("silu", "situ", "silu_post_clamp", "relu2", "clamped_relu2"), default="silu")
    parser.add_argument("--fc2-dtype", choices=("fp16", "bf16"), default="fp16",
                        help="Rotated FC2 intermediate buffer dtype (default: fp16; bf16 for ungated relu2 partial-reply exports)")
    parser.add_argument("--output-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--blocks-per-sm", type=int, choices=(1, 2), help="Offline residency override; default uses B12x policy")
    parser.add_argument("--route-block", type=int, choices=(8, 16, 32, 64), default=8,
                        help="Packed-route M block (rows per expert block); direct routes ignore it")
    parser.add_argument("--warp-specialized", action="store_true",
                        help="Warp-specialized prefill kernels (packed 16+ row blocks)")
    parser.add_argument("--wire-input", action="store_true",
                        help="Warp-specialized FC1 reads E4M3 + UE8M0 K32 wire rows (no BF16 decode)")
    parser.add_argument("--row-addresses", action="store_true",
                        help="Row-addressed merged waves (WS, capacity 8192, BF16 output; native BF16 or wire ingress)")
    parser.add_argument("--ws-input-stages", type=int, choices=range(2, 7),
                        help="Warp-specialized input-row ring depth (default: kernel policy)")
    parser.add_argument("--ws-dynamic-tiles", action="store_true",
                        help="Warp-specialized CTAs claim tiles from a workspace counter")
    parser.add_argument("--compact-weights", action="store_true",
                        help="Seven-row per-expert compact weights (native info version 3)")
    parser.add_argument("--token-major-rotation", action="store_true",
                        help="Rotate each token's input once for all of its routes (packed routes)")
    parser.add_argument("--decode-schedule",
                        help="Cooperative-kernel decode schedule: a b12x preset (gb10) or "
                             "l2=,pf1=,pf2=,pdl= options; bit-identical to the default")
    parser.add_argument("--tile", help="Offline disjoint-layout tile override fc1_k,fc1_n,fc2_k,fc2_n "
                                       "(for example 64,256,64,256 or 128,128,128,128); default is the "
                                       "B12x per-capacity policy")
    parser.add_argument("--codebook", choices=("mcg", "mul1", "fitq"), default="mcg",
                        help="EXL3 routed-expert codebook (default: mcg)")
    parser.add_argument("--activations", choices=("a16", "a8"), default="a16",
                        help="FITQ WS prefill activations: a8 = #490 INT8 fused direct-reduce (default: a16)")
    parser.add_argument("--a8-decode", action="store_true",
                        help="A8: the routed FITQ INT8 decode (capacities 1, 16 and 64, packed routes)")
    parser.add_argument("--shared-fc1-rotation", action="store_true",
                        help="A8: one INT8 row per token for both FC1 projections (needs one SUH for every expert)")
    parser.add_argument("--fitq-q-geometry", help="FITQ Q A8 geometry (glmf and hy4f require the SiLU clamp at 10)")
    parser.add_argument("--broadcast-suh", action="store_true",
                        help="A8: one INT8 row per token and FC1 projection (needs one SUH for every expert)")
    decode = parser.add_mutually_exclusive_group()
    decode.add_argument("--mul1-routed-decode", action="store_true",
                        help="Opt in to SM120 persistent MUL1 routed decode (W4A16MixedTrellisV41Mul1SM120Decode)")
    decode.add_argument("--qualify-sm121-mul1-routed-decode", action="store_true",
                        help="Private SM121 persistent MUL1 decode export (--capability 121 --routing packed)")
    parser.add_argument("--capability", type=int, choices=(120, 121), default=120,
                        help="Target CUDA compute capability (default: 120)")
    parser.add_argument("--slot-class", choices=sorted(SLOT_CLASS_IDS),
                        help="FITQ 2.0 or native MUL1/MCG A16 slot binary; replaces --bits, --codebook, --activations and "
                             "the routing options")
    parser.add_argument("--slot-path", choices=FITQ2_SLOT_PATHS, default="a16_decode",
                        help="Routed path of a slot-class binary (default: a16_decode)")
    parser.add_argument("--slot-kernel", choices=("c6", "generic"),
                        help="A16 decode kernel of a slot-class binary (default: generic)")
    parser.add_argument("--tile-order", choices=FITQ2_SLOT_TILE_ORDERS, default="input_major",
                        help="FITQ 2.0 slot export expert tile order (default: input_major)")
    args = parser.parse_args()
    from b12x._lib.aot_target import describe_target
    import torch

    describe_target(args.capability)
    if args.slot_class is not None:
        export_slots(args.output, args.intermediate, args.experts, args.capacity, args.slot_class, args.slot_path,
                     slot_kernel=(args.slot_kernel or "generic") if args.slot_path == "a16_decode" else args.slot_kernel,
                     ws_dynamic_tiles=args.ws_dynamic_tiles, shared_fc1_rotation=args.shared_fc1_rotation, topk=args.topk,
                     hidden=args.hidden, output_dtype=args.output_dtype, activation=args.activation,
                     swiglu_limit=None if args.swiglu_limit.lower() == "none" else float(args.swiglu_limit),
                     tile_order=args.tile_order, tile=None if args.tile is None else tuple(args.tile.split(",")))
        if torch.cuda.is_initialized():
            raise RuntimeError("offline EXL3 export initialized CUDA")
        return
    export(args.output, args.intermediate, args.experts, args.capacity, tuple(args.bits), args.routing, args.topk, args.output_dtype, args.blocks_per_sm,
           tile=None if args.tile is None else tuple(args.tile.split(",")), hidden=args.hidden,
           route_block=args.route_block, token_major_rotation=args.token_major_rotation,
           warp_specialized=args.warp_specialized, wire_input=args.wire_input,
           ws_input_stages=args.ws_input_stages, ws_dynamic_tiles=args.ws_dynamic_tiles,
           swiglu_limit=None if args.swiglu_limit.lower() == "none" else float(args.swiglu_limit),
           activation=args.activation,
           decode_schedule=args.decode_schedule, compact_weights=args.compact_weights,
           row_addresses=args.row_addresses, codebook=args.codebook,
           activations=args.activations, fc2_dtype=args.fc2_dtype,
           shared_fc1_rotation=args.shared_fc1_rotation, broadcast_suh=args.broadcast_suh,
           mul1_routed_decode=args.mul1_routed_decode, fitq_q_geometry=args.fitq_q_geometry,
           qualify_sm121_mul1_routed_decode=args.qualify_sm121_mul1_routed_decode, a8_decode=args.a8_decode)
    if torch.cuda.is_initialized():
        raise RuntimeError("offline EXL3 export initialized CUDA")


if __name__ == "__main__":
    main()
