#!/usr/bin/env python3
"""Export native V4.1 K32 activation quantization and 32x32-scale projections."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",)]  # sibling tool dirs
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import _pinned_sparkinfer  # noqa: F401
from v41_capacities import PROJECTION_CAPACITIES


PROJECTIONS = (
    ('engram', 25600, 6144), ('ffn_up', 2304, 5120), ('ffn_down', 5120, 2304),
    ('main', 5120, 15360), ('q_a', 1280, 5120), ('q_b', 32768, 1280),
    ('kv', 512, 5120), ('o_b', 5120, 8192), ('o_a', 8192, 32768), ('index_q', 4096, 1280),
    # Output-channel shards preserve the full reduction dimension on each GPU.
    ('q_b_tp2', 16384, 1280), ('o_b_tp2', 2560, 8192),
    ('ffn_tp2_up', 1152, 5120), ('ffn_tp2_down', 5120, 1152),
)

def validate_abi(path: Path, label: str, kind: str) -> dict:
    header = path.read_text()
    pointers = ('source_ptr', 'positions_ptr', 'cos_sin_ptr', 'values_ptr', 'scale_rows_ptr', 'scale_mma_ptr') if kind == 'group_quant' else ('source_ptr', 'values_ptr', 'scale_rows_ptr', 'scale_mma_ptr') if kind == 'quant' else (
        'a_ptr', 'b_ptr', 'sfa_ptr', 'sfb_ptr', 'c_ptr', 'quant_c_values_ptr',
        'quant_c_scale_rows_ptr', 'quant_c_scale_mma_ptr', 'alpha_ptr')
    scalars = ('m', 'cos_sin_len', 'grid_x') if kind == 'group_quant' else ('m', 'grid_x') if kind == 'quant' else ('m',)
    stream = 'stream' if kind in ('quant', 'group_quant') else 'current_stream'
    if kind == 'hc_project':
        pointers, scalars, stream = ('r', 'w', 'p'), ('m',), 's'
    if kind == 'hc_lagged':
        pointers = ('residual','fn','scale','bias','incoming','norm','predicted','post','comb','normalized','scratch')
        scalars, stream = ('rows',), 'stream'
    expected = [f'cuteafd_{label}_Kernel_Module_t *module']
    expected += [f'void *{name}' for name in pointers]
    expected += [f'int32_t {name}' for name in scalars] + [f'cudaStream_t {stream}']
    signature = re.search(r'static inline int32_t cute_dsl_cuteafd_' + re.escape(label) + r'_wrapper\(([^)]*)\)', header)
    if not signature or re.sub(r'\s+', '', signature[1]) != re.sub(r'\s+', '', ','.join(expected)):
        raise ValueError(f'unexpected generated ABI: {path}')
    symbols = re.findall(r'void (_mlir_\w+)\(void \*\*args, int32_t num_args\);', header)
    count = len(pointers) + len(scalars) + 2
    if len(symbols) != 1 or f'{symbols[0]}(args, {count});' not in header:
        raise ValueError(f'unexpected generated dispatch ABI: {path}')
    arguments = re.search(r'void \*args\[' + str(count) + r'\] = \{([^}]*)\}', header)
    expected_args = ','.join('&' + name for name in (*pointers, *scalars, stream, 'ret'))
    if not arguments or re.sub(r'\s+', '', arguments[1]) != expected_args:
        raise ValueError(f'unexpected generated argument order: {path}')
    return {'symbol': symbols[0], 'pointers': pointers, 'i32': scalars, 'stream': stream, 'argument_count': count}


def dispatch_header(output: Path, manifest: dict) -> None:
    from b12x._lib.quant.mxfp8_rows import mxfp8_rows_quant_aot_grid
    lines = ['#pragma once', '#include <stdint.h>']
    lines.append('#include "v41_hc_project.h"')
    prefix = '_mlir_cuteafd_v41_hc_project'
    lines.append('#define CUTEAFD_V41_HC_PROJECT_MODULE {' + ','.join((
        prefix + '_cuda_init', prefix + '_cuda_load_to_device',
        manifest['hc_project']['abi']['symbol'])) + '}')
    if 'hc_lagged' in manifest:
        lines.append('#include "v41_hc_lagged.h"')
        prefix = '_mlir_cuteafd_v41_hc_lagged'
        lines.append('#define CUTEAFD_V41_HC_LAGGED_MODULE {' + ','.join((prefix + '_cuda_init', prefix + '_cuda_load_to_device', manifest['hc_lagged']['abi']['symbol'])) + '}')
    variants = []
    for variant in manifest['variants']:
        label, capacity = variant['label'], variant['capacity']
        n, k = variant['output_dim'], variant['input_dim']
        for kind in ('quant', 'gemm'):
            lines.append(f'#include "{label}_{kind}.h"')
        groups = variant.get('groups', 1)
        if groups > 1:
            lines.append(f'#include "{label}_quant_rope.h"')
        if groups > 1:
            grids = [rows * 32 for rows in range(1, capacity + 1)]
        else:
            # One CTA per K32 block already exceeds the work grid; native
            # dispatch applies the residency cap from the actual device.
            grids = [mxfp8_rows_quant_aot_grid(size_k=k, rows=rows, expected_m=variant['expected_m'],
                                             sm_count=rows * (k // 32)) for rows in range(1, capacity + 1)]
        lines.append('static const uint32_t ' + label + '_grids[] = {' + ','.join(map(str, grids)) + '};')
        info = [1, capacity, k, n, variant['scratch_bytes'],
                variant['activation_values_offset'], variant['activation_row_scales_offset'],
                variant['activation_mma_scales_offset'], n * k // groups // 32]
        modules = []
        for kind in ('quant', 'gemm', *(['quant_rope'] if groups > 1 else [])):
            prefix = '_mlir_cuteafd_' + label + '_' + kind
            modules.append('{' + ','.join((prefix + '_cuda_init', prefix + '_cuda_load_to_device',
                                           variant[kind + '_abi']['symbol'])) + '}')
        if groups == 1:
            modules.append('{nullptr,nullptr,nullptr}')
        variants.append('{{' + ','.join(map(str, info)) + '},' + ','.join(modules) + ',' + label + '_grids,' + str(variant['split_k_offset']) + ',' + str(variant['split_k_slices']) + ',' + str(groups) + ',' + str(variant.get('grouped_output_offset', 0)) + ',' + str(variant.get('plan_sms', 0)) + ',' + str(variant.get('expected_m', capacity)) + ',' + str(int(variant.get('all_rows', capacity == 1 or variant.get('split_k_all_m', False)))) + ',' + str(int(variant.get('decode_only', False))) + '}')
    lines.append('#define CUTEAFD_V41_FP8_VARIANTS ' + ','.join(variants))
    (output / 'v41_fp8_variants.h').write_text('\n'.join(lines) + '\n')


def _compile_v41_fp8_variant(output: Path, name: str, n: int, k: int, capacity: int,
                             groups: int, plan_sms: int, expected_m: int, all_m: bool,
                             decode_mode: bool, decode_only: bool, fixed_output: bool,
                             fixed_narrow: bool, label: str, device) -> dict:
    """Compile one V4.1 FP8 projection variant and build its manifest entry (tracked recipe)."""
    import torch
    from b12x._lib.dense_gemm import compile_dense_gemm_mxfp8_aot
    from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot
    from b12x.gemm.wo_projection._quant_cute import compile_wo_grouped_quant_aot
    from b12x.gemm._shared.block_fp8 import _block_fp8_linear_scratch_layout

    quant = (compile_wo_grouped_quant_aot(groups=groups, group_width=k // groups)
             if groups > 1 else compile_mxfp8_rows_quant_aot(
                 size_k=k, scale_block_size=32, expected_m=expected_m, amax_floor=1e-4))
    quant.export_to_c(str(output), label + '_quant', 'cuteafd_' + label + '_quant')
    if groups > 1:
        rope_quant = compile_wo_grouped_quant_aot(groups=groups, group_width=k // groups, row_frequencies=True)
        rope_quant.export_to_c(str(output), label + '_quant_rope', 'cuteafd_' + label + '_quant_rope')
    gemm, split_k = compile_dense_gemm_mxfp8_aot(size_m=capacity, size_n=n // groups, size_k=k // groups, num_groups=groups,
                                      expected_m=expected_m, sfb_k_replicated=False, device=device,
                                      return_split_k_metadata=True, sm_count=plan_sms,
                                      **({"split_k_all_m": True} if all_m else {}))
    if fixed_output and split_k != 1:
        raise ValueError('decode output projection requires the unsplit m16 recipe')
    if fixed_narrow and split_k != 4:
        raise ValueError('decode narrow q_a/kv projection requires the uniform 4-slice split-K recipe')
    if name in ("q_a", "kv") and not decode_mode and split_k != 1:
        raise ValueError('prefill narrow q_a/kv projection must retain the unsplit recipe')
    gemm.export_to_c(str(output), label + '_gemm', 'cuteafd_' + label + '_gemm')
    layout = _block_fp8_linear_scratch_layout(tokens=capacity, in_features=k,
                                            out_features=n, output_dtype=torch.bfloat16)
    split_offset = ((layout.nbytes + 255) // 256) * 256 if split_k > 1 else 0
    split_bytes = split_k * capacity * n * 4 if split_k > 1 else 0
    group_layout = {}
    if groups > 1:
        values_bytes = capacity * k
        row_scale_offset = (values_bytes + 255) // 256 * 256
        mma_offset = (row_scale_offset + capacity * k // 32 + 255) // 256 * 256
        mma_bytes = groups * ((capacity + 127) // 128) * 512 * (k // groups // 128)
        output_offset = (mma_offset + mma_bytes + 255) // 256 * 256
        group_layout = dict(groups=groups, activation_values_offset=0,
                            activation_row_scales_offset=row_scale_offset,
                            activation_mma_scales_offset=mma_offset,
                            grouped_output_offset=output_offset,
                            activation_scratch_bytes=output_offset,
                            scratch_bytes=output_offset + capacity * n * 2,
                            activation_mma_scale_shape=[32, 4, (capacity + 127) // 128, 4, k // groups // 128, groups])
    variant_entry = {'capacity': capacity, 'plan_sms': 0, 'expected_m': expected_m, 'split_k_all_m': all_m, 'all_rows': fixed_output or fixed_narrow or capacity == 1, 'decode_only': decode_only, 'label': label, 'input_dim': k, 'output_dim': n,
        'activation_scratch_bytes': layout.nbytes,
        'scratch_bytes': split_offset + split_bytes if split_k > 1 else layout.nbytes,
        'split_k_offset': split_offset, 'split_k_bytes': split_bytes,
        'activation_values_offset': layout.x_values_offset_bytes,
        'activation_row_scales_offset': layout.x_scale_rows_offset_bytes,
        'activation_mma_scales_offset': layout.x_scale_mma_offset_bytes,
        'activation_mma_scale_shape': list(layout.x_scale_mma_physical_shape),
        'split_k_slices': split_k, 'gemm_output_dtype': 'FP32' if split_k > 1 else 'BF16', 'output_dtype': 'BF16', 'output_bytes': capacity * n * 2,
        'quant_abi': validate_abi(output / (label + '_quant.h'), label + '_quant', 'group_quant' if groups > 1 else 'quant'),
        'gemm_abi': validate_abi(output / (label + '_gemm.h'), label + '_gemm', 'gemm'), **group_layout}
    if groups > 1:
        variant_entry['quant_rope_abi'] = validate_abi(output / (label + '_quant_rope.h'), label + '_quant_rope', 'group_quant')
    return variant_entry


def _compile_v41_hc_project(output: Path) -> dict:
    """Compile V4.1 hyper-connection projection kernel (tracked recipe for ProgramCache)."""
    from b12x.norm.mhc._v41_project import compile_v41_mhc_project_aot
    compile_v41_mhc_project_aot().export_to_c(str(output), 'v41_hc_project', 'cuteafd_v41_hc_project')
    return {'split_k': 8, 'scratch_bytes_per_row': 1536,
            'abi': validate_abi(output / 'v41_hc_project.h', 'v41_hc_project', 'hc_project')}


def _compile_v41_hc_lagged(output: Path) -> dict:
    """Compile V4.1 lagged hyper-connection kernel (tracked recipe for ProgramCache)."""
    from b12x.norm.mhc._v41_lagged_aot import compile_v41_lagged_aot
    compile_v41_lagged_aot().export_to_c(str(output), 'v41_hc_lagged', 'cuteafd_v41_hc_lagged')
    return {'scratch_bytes_per_row': 8000, 'max_rows': 256,
            'abi': validate_abi(output / 'v41_hc_lagged.h', 'v41_hc_lagged', 'hc_lagged')}


def export(output: Path, rows: tuple[int, ...], projections=PROJECTIONS) -> None:
    os.environ['B12X_COMPILE_DISK_CACHE'] = '0'
    os.environ['B12X_COMPILE_MEMORY_CACHE'] = '0'
    from b12x._lib.aot_target import describe_target, target_for

    describe_target('sm120')
    reference_sms = target_for('sm120').multi_processor_count
    import torch

    device = torch.device('cuda', torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (12, 0):
        raise ValueError('coordinator FP8 export requires native SM120')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'v41_fp8.json').unlink(missing_ok=True)
    manifest = {'schema': 2, 'role': 'coordinator', 'capability': [props.major, props.minor],
                'physical_sms': props.multi_processor_count, 'device': _pinned_sparkinfer.export_target(props),
                'projections': [{'name': name, 'n': n, 'k': k, 'weight_block': [32,32],
                                 'groups': 8 if name == 'o_a' else 1,
                                 'activation_block': 32, 'activation_amax_floor': 0.0 if name == 'o_a' else 1e-4} for name,n,k in projections],
                'sparkinfer_revision': _pinned_sparkinfer.REVISION,
                'variants': []}
    import contextlib
    _ec = _sys.modules.get('_export_cache')
    program_cache = _ec.standalone_program_cache(output) if _ec else None
    try:
      for name, n, k in projections:
        for capacity in rows:
            # One unified SM120 variant serves both 170-SM RTX 5090 and 188-SM
            # RTX PRO 6000. Common GEMMs query the persistent grid at launch.
            # Narrow q_a/kv decode/verify capacities up to the admitted ceiling
            # (256 rows) share one geometry-driven 4-way split-K all-M recipe
            # across every SM120 card, while prefill buckets (64, 256, 1024,
            # 4096) keep the untouched unsplit recipe via decode_only variants.
            plan_sms = reference_sms
            groups = 8 if name == 'o_a' else 1
            if name in ("q_a", "kv") and capacity in (64, 256):
                modes = (False, True)
            elif name in ("q_a", "kv") and capacity in (1, 16, 80):
                modes = (True,)
            else:
                modes = (False,)
            for decode_mode in modes:
                decode_only = decode_mode and len(modes) > 1
                label = f'v41_{name}_fp8_m{capacity}_decode' if decode_only else f'v41_{name}_fp8_m{capacity}'
                fixed_output = name in ("o_b", "o_b_tp2") and capacity <= 80
                fixed_narrow = name in ("q_a", "kv") and decode_mode
                expected_m = capacity
                if name in ("q_a", "kv") or os.environ.get('CUTEAFD_EXPORT_NARROW_AOT') == '1':
                    from b12x._lib.dense_gemm import v41_fp8_aot_expected_m
                    expected_m = v41_fp8_aot_expected_m(capacity=capacity, input_dim=k, output_dim=n,
                        sm_count=plan_sms, num_groups=groups, decode=decode_mode)
                if fixed_output:
                    # Decode and verify share the fast unsplit m16 arithmetic.
                    expected_m = 16
                if fixed_narrow and expected_m != 16:
                    raise ValueError(f'decode narrow {name} m{capacity} expected_m={expected_m}, expected 16')
                if name in ("q_a", "kv") and not decode_mode and expected_m != capacity:
                    raise ValueError(f'prefill narrow {name} m{capacity} expected_m={expected_m}, expected {capacity}')
                all_m = fixed_narrow
                prog_identity = {
                    'exporter': 'v41_fp8', 'label': label, 'name': name, 'n': n, 'k': k,
                    'capacity': capacity, 'groups': groups, 'plan_sms': plan_sms,
                    'expected_m': expected_m, 'all_m': all_m, 'decode_mode': decode_mode,
                    'decode_only': decode_only, 'fixed_output': fixed_output, 'fixed_narrow': fixed_narrow,
                    'capability': [props.major, props.minor],
                }
                cached = program_cache.lookup(prog_identity) if program_cache is not None else None
                if cached is not None:
                    manifest['variants'].append(cached)
                    print(f'exported {label}', flush=True)
                    continue
                with (program_cache.scope(recipe=_compile_v41_fp8_variant) if program_cache is not None else contextlib.nullcontext()) as scope:
                    variant_entry = _compile_v41_fp8_variant(
                        output, name, n, k, capacity, groups, plan_sms, expected_m, all_m,
                        decode_mode, decode_only, fixed_output, fixed_narrow, label, device,
                    )
                variant_entry = json.loads(json.dumps(variant_entry))
                if program_cache is not None:
                    prog_files = [label + '_quant.o', label + '_quant.h', label + '_gemm.o', label + '_gemm.h']
                    if groups > 1:
                        prog_files += [label + '_quant_rope.o', label + '_quant_rope.h']
                    program_cache.store_program(prog_identity, scope, prog_files, variant_entry)
                manifest['variants'].append(variant_entry)
                print(f'exported {label}', flush=True)
      hc_proj_id = {'exporter': 'v41_fp8', 'label': 'v41_hc_project', 'capability': [props.major, props.minor]}
      cached_hc_proj = program_cache.lookup(hc_proj_id) if program_cache is not None else None
      if cached_hc_proj is not None:
        manifest['hc_project'] = cached_hc_proj
      else:
        with (program_cache.scope(recipe=_compile_v41_hc_project) if program_cache is not None else contextlib.nullcontext()) as scope:
            hc_proj_meta = _compile_v41_hc_project(output)
        hc_proj_meta = json.loads(json.dumps(hc_proj_meta))
        if program_cache is not None:
            program_cache.store_program(hc_proj_id, scope, ['v41_hc_project.o', 'v41_hc_project.h'], hc_proj_meta)
        manifest['hc_project'] = hc_proj_meta
      if os.environ.get('CUTEAFD_EXPORT_HC_LAGGED') == '1':
        hc_lag_id = {'exporter': 'v41_fp8', 'label': 'v41_hc_lagged', 'capability': [props.major, props.minor]}
        cached_hc_lag = program_cache.lookup(hc_lag_id) if program_cache is not None else None
        if cached_hc_lag is not None:
            manifest['hc_lagged'] = cached_hc_lag
        else:
            with (program_cache.scope(recipe=_compile_v41_hc_lagged) if program_cache is not None else contextlib.nullcontext()) as scope:
                hc_lag_meta = _compile_v41_hc_lagged(output)
            hc_lag_meta = json.loads(json.dumps(hc_lag_meta))
            if program_cache is not None:
                program_cache.store_program(hc_lag_id, scope, ['v41_hc_lagged.o', 'v41_hc_lagged.h'], hc_lag_meta)
            manifest['hc_lagged'] = hc_lag_meta
    finally:
        if program_cache is not None:
            program_cache.report()
            program_cache.close()
    dispatch_header(output, manifest)
    artifacts = {"v41_fp8_variants.h": hashlib.sha256((output / "v41_fp8_variants.h").read_bytes()).hexdigest()}
    for variant in manifest['variants']:
        for kind in ('quant', 'gemm', *(['quant_rope'] if variant.get('groups', 1) > 1 else [])):
            for suffix in ('.h', '.o'):
                path = output / (variant['label'] + '_' + kind + suffix)
                artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for suffix in ('.h', '.o'):
        path = output / ('v41_hc_project' + suffix)
        artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if 'hc_lagged' in manifest:
        for suffix in ('.h', '.o'):
            path = output / ('v41_hc_lagged' + suffix)
            artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['artifacts'] = artifacts
    (output / 'v41_fp8.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if torch.cuda.is_initialized():
        raise RuntimeError('offline V4.1 FP8 export initialized CUDA')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows', default=','.join(map(str, PROJECTION_CAPACITIES)))
    parser.add_argument('--projections', help='Comma-separated projection names; default exports all')
    args = parser.parse_args()
    rows = tuple(int(value) for value in args.rows.split(','))
    if not rows or len(set(rows)) != len(rows) or any(value not in PROJECTION_CAPACITIES for value in rows):
        parser.error(f'rows must be distinct native capacities: {PROJECTION_CAPACITIES}')
    selected = args.projections.split(',') if args.projections else [p[0] for p in PROJECTIONS]
    if len(selected) != len(set(selected)) or set(selected) - {p[0] for p in PROJECTIONS}:
        parser.error('projections must be distinct supported names')
    export(args.output_dir, rows, tuple(p for p in PROJECTIONS if p[0] in selected))


if __name__ == '__main__':
    main()
