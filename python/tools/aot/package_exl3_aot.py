#!/usr/bin/env python3
"""Build relocatable native EXL3 packages; verify them without importing CUDA."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",)]  # sibling tool dirs

import argparse
import multiprocessing
import queue
import gc
import hashlib
import json
import os
import signal
import struct
from pathlib import Path
import shutil
import subprocess
import tempfile
import traceback

from _fitq_aot import (
    EXL3_SLOT_MENUS, FITQ_A8_DECODE_CAPACITIES, FITQ_A8_DECODE_TARGETS, FITQ_SLOT_A8_DECODE_GEOMETRIES, FITQ_SLOT_CLASSES,
    FITQ_SLOT_GEOMETRIES, FITQ_SLOT_ONLY_GEOMETRIES, FITQ_SLOT_TAGS, FITQ_SPARK_WORLDS, LING33_EXPERTS,
    fitq_ep_compiled_experts, fitq_slot_arguments, fitq_slot_class, fitq_spark_split,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_object_target(path, compute):
    """Check embedded CUDA ELF flags, not merely the exporter's target label."""
    data = path.read_bytes()
    target = compute[0] * 10 + compute[1]
    offset = 0
    found = False
    while (offset := data.find(b'\x7fELF', offset)) >= 0:
        start = offset
        offset += 4
        if len(data) - start < 64 or data[start:start + 6] != b'\x7fELF\x02\x01':
            continue
        if struct.unpack_from('<H', data, start + 18)[0] != 190:
            continue
        found = True
        if (struct.unpack_from('<I', data, start + 48)[0] >> 8) & 0xff != target:
            raise ValueError(f'EXL3 CUDA object target differs from package: {path}')
    if not found:
        raise ValueError(f'EXL3 object has no CUDA image: {path}')


def verify(package: Path, revision: str | None = None, runtime: Path | None = None,
           role: str | None = None, *, predictions: dict | None = None) -> dict:
    manifest = json.loads((package / 'manifest.json').read_text())
    if manifest['schema'] != 'cuteafd.exl3-package.v1':
        raise ValueError('unsupported EXL3 package schema')
    package_codebook = manifest.get('codebook', 'mcg')
    if package_codebook not in CODEBOOKS or manifest.get('codebook') == 'mcg':
        raise ValueError('unsupported EXL3 package codebook')
    abi = 1 if package_codebook == 'fitq' else None
    if manifest.get('fitq_abi') != abi:
        raise ValueError('EXL3 package FITQ ABI mismatch')
    if revision is not None and manifest['sparkinfer_revision'] != revision:
        raise ValueError('EXL3 package/source revision mismatch')
    if manifest.get('role') not in ('coordinator', 'spark'):
        raise ValueError('unsupported EXL3 package role')
    if role is not None and manifest['role'] != ('spark' if role == 'expert' else role):
        raise ValueError('EXL3 package/serving role mismatch')
    if predictions is not None and predictions.keys() != {v['directory'] for v in manifest['variants']}:
        raise ValueError('EXL3 metadata mismatch: expected exactly the requested variant directories')
    expected = manifest['files']
    expected_set = set(expected) | {'manifest.json'}
    actual = {str(p.relative_to(package)) for p in package.rglob('*') if p.is_file()}
    if actual != expected_set:
        def _fmt(items: list[str], limit: int = 20) -> str:
            shown = ', '.join(items[:limit])
            return f'{shown} (+{len(items) - limit} more)' if len(items) > limit else shown
        missing = sorted(expected_set - actual)
        unlisted = sorted(actual - expected_set)
        parts = []
        if missing:
            parts.append(f'missing ({len(missing)}): {_fmt(missing)}')
        if unlisted:
            parts.append(f'unlisted ({len(unlisted)}): {_fmt(unlisted)}')
        raise ValueError(f'EXL3 package contains missing or unlisted files: {"; ".join(parts)}')
    for name, spec in expected.items():
        path = package / name
        if Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink():
            raise ValueError(f'unsafe EXL3 package path: {name}')
        if path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']:
            raise ValueError(f'EXL3 package file mismatch: {name}')
        if path.suffix == '.so':
            verify_object_target(path, manifest['compute'])
    if runtime is not None and digest(runtime) != manifest['runtime']['sha256']:
        raise ValueError('EXL3 CuTe runtime mismatch')
    required = set()
    required_segments = set()
    mul1_twins = {}
    mul1_native_bits = None
    ernie_persistent = manifest.get('ernie_persistent_decode', False)
    if 'ernie_persistent_decode' in manifest and (
            ernie_persistent is not True or manifest['geometry'] != 'ernie55f' or 'mul1_a8_qualification' in manifest
            or manifest['role'] != 'coordinator' or package_codebook != 'mul1'
            or not manifest.get('requested_layouts') or not manifest.get('decode_capacities')
            or manifest['decode_capacities'] != [c for c in manifest.get('requested_capacities', ()) if c <= 128]):
        raise ValueError('ERNIE persistent decode requires a coordinator MUL1 package')
    mul1_decode = manifest.get('mul1_a8_decode', False)
    if 'mul1_a8_decode' in manifest and (mul1_decode is not True or package_codebook != 'mul1'
            or manifest.get('geometry') != 'v41' or 'mul1_a8_qualification' in manifest):
        raise ValueError('MUL1 INT8 decode requires a V4.1 MUL1 package')
    qualify = 'mul1_a8_qualification' in manifest
    if qualify:
        check_mul1_a8_qualification(manifest.get('geometry'), manifest['role'], package_codebook,
                                    manifest['mul1_a8_qualification'], manifest.get('requested_capacities'))
        if manifest['compute'] != [12, 0] or not manifest.get('requested_layouts'):
            raise ValueError('MUL1 A8 qualification requires explicit SM120 layouts')
    native = 'native_slot_menu' in manifest
    if native:
        if (package_codebook not in EXL3_SLOT_MENUS or mul1_decode or qualify
                or not manifest.get('requested_layouts') or not manifest.get('requested_capacities')
                or manifest['native_slot_menu'] != list(EXL3_SLOT_MENUS[package_codebook])):
            raise ValueError('EXL3 standalone slots require a complete native A16 menu and layout contract')
        check_codebook(manifest['geometry'], package_codebook, manifest['native_slot_menu'], manifest['role'])
    fitq_ragged = manifest.get('fitq_ragged', False)
    if 'fitq_ragged' in manifest and (fitq_ragged is not True or package_codebook != 'fitq'
            or native or qualify or mul1_decode):
        raise ValueError('FITQ ragged siblings require a FITQ 2.0 slot package')
    required_fp32, shipped_fp32 = set(), set()
    a8_decode_capacities: dict[str, set[int]] = {}
    ragged_a8_decode_capacities: dict[str, set[int]] = {}
    required_partial, shipped_partial = set(), set()
    slot_layouts: dict[str, list] = {}
    canonical_widths: dict[tuple[str, str, str], dict[str, int]] = {}
    compact_widths: dict[str, dict[str, int]] = {}
    seen = set()
    for variant in manifest['variants']:
        directory = variant['directory']
        if Path(directory).is_absolute() or '..' in Path(directory).parts:
            raise ValueError('unsafe EXL3 variant directory')
        if directory in seen:
            raise ValueError('duplicate EXL3 package variant')
        seen.add(directory)
        meta = json.loads((package / directory / 'v41_exl3.json').read_text())
        if predictions is not None:
            _verify_variant_prediction((directory, predictions[directory]), meta)
            lut = expected.get(f'{directory}/trellis_lut.bin')
            if not lut or meta.get('trellis_lut') != {
                    'file': 'trellis_lut.bin', 'bytes': lut['bytes'], 'sha256': lut['sha256']}:
                raise ValueError(f'EXL3 trellis LUT mismatch: {directory}')
            if manifest['sms'] != meta['sms']:
                raise ValueError(f'EXL3 package residency mismatch: {directory}')
        slot_class = fitq_slot_class(package_codebook, meta['bits'])
        if native and ('exl3_slots' not in meta or meta.get('activations', 'a16') != 'a16'
                       or meta.get('codebook') != package_codebook or variant.get('codebook') != package_codebook):
            raise ValueError(f'EXL3 standalone slots require native A16 programs: {directory}')
        if 'exl3_slots' in meta:
            if (not (native or mul1_decode) or 'fitq2_slots' in meta or 'fitq2_routed_layout' in meta
                    or (mul1_decode and variant.get('schedule') != A8_DECODE_SCHEDULE)):
                raise ValueError(f'EXL3 unexpected native slot program: {directory}')
            slot_class = package_codebook
        if len(meta['bits']) != 2 and slot_class is None:
            raise ValueError(f'EXL3 packages require two decoder tiers: {directory}')
        if meta.get('compute') != manifest['compute']:
            raise ValueError(f'EXL3 variant target differs from package target: {directory}')
        if manifest.get('geometry') not in GEOMETRIES:
            raise ValueError('unsupported EXL3 package geometry')
        if (manifest['geometry'] in MUL1_ONLY_GEOMETRIES and package_codebook != 'mul1'
                and not (package_codebook == 'fitq' and manifest['geometry'] in FITQ_GEOMETRIES)):
            raise ValueError(f"EXL3 geometry {manifest['geometry']} requires codebook 'mul1'")
        if manifest['geometry'] == 'v41_dspark' or (package_codebook == 'mul1' and slot_class is None):
            check_codebook(manifest['geometry'], package_codebook, meta['bits'], manifest['role'])
        if mul1_k2p5(package_codebook, meta['bits']) and (
                (meta.get('warp_specialized') and meta.get('activations', 'a16') != 'a8' and cooperative_only_export(
                    package_codebook, meta['bits'], width=meta['intermediate'], capacity=meta['capacity'],
                    compact=meta.get('descriptor_rows', 3) != 3))
                or meta.get('input_format', 'bf16') != 'bf16' or meta.get('row_addresses')):
            raise ValueError('EXL3 MUL1 K=2.5 exports are BF16-input, and warp-specialized A16 only for the prefill '
                             f'of the widths {MUL1_K2P5_WS_WIDTHS}: {directory}')
        if package_codebook == 'fitq':
            check_codebook(manifest['geometry'], 'fitq', meta['bits'], manifest['role'])
        if meta.get('hidden') != GEOMETRIES[manifest['geometry']][0]:
            raise ValueError(f'EXL3 variant hidden size does not match the package geometry: {directory}')
        if manifest['geometry'] == 'ernie55f' and (
                meta.get('activation') != 'situ' or meta.get('experts') != 512
                or meta.get('top_k') != 10 or 4 not in meta['bits'] or meta.get('output_dtype') != 'fp32'):
            raise ValueError(f'ERNIE target EXL3 variant must preserve K4 SiTU and routing geometry: {directory}')
        variant_fc2 = variant.get('fc2_dtype', 'fp16')
        meta_fc2 = meta.get('fc2_dtype', 'fp16')
        if (variant.get('fc2_dtype') == 'fp16' or meta.get('fc2_dtype') == 'fp16'
                or variant_fc2 != meta_fc2 or meta_fc2 not in ('fp16', 'bf16')):
            raise ValueError(f'EXL3 variant fc2_dtype mismatch: {directory}')
        if manifest['geometry'] == 'ergo':
            if (meta.get('activation') != 'relu2' or meta.get('codebook') != 'mul1'
                    or meta.get('swiglu_limit') is not None or meta.get('experts') != 256
                    or meta.get('top_k') != 8 or 4 not in meta['bits']
                    or meta_fc2 != 'bf16' or meta.get('direct') is not False
                    or meta.get('input_format', 'bf16') != 'bf16'
                    or meta.get('activations', 'a16') != 'a16'
                    or meta.get('row_addresses', False)):
                raise ValueError(f'Ergo EXL3 variant must preserve ungated packed K4 MUL1 ReLU^2 BF16-FC2 contract: {directory}')
            buffers = meta.get('buffers')
            if isinstance(buffers, dict) and buffers:
                rot = buffers.get('rotation_gate')
                fc2 = buffers.get('fc2')
                if (not isinstance(rot, dict) or not isinstance(fc2, dict)
                        or rot.get('allocation') != 'rotation_gate' or rot.get('dtype') != 'torch.float16'
                        or fc2.get('allocation') != 'rotation_gate' or fc2.get('dtype') != 'torch.bfloat16'
                        or fc2.get('bytes', 0) > rot.get('bytes', 0)):
                    raise ValueError(f'Ergo EXL3 variant must alias BF16 fc2 onto FP16 rotation_gate: {directory}')
        elif manifest['geometry'] in NEMOCHONK_GEOMETRIES:
            expected_experts, expected_topk = GEOMETRIES[manifest['geometry']][2:]
            if package_codebook == 'fitq' and manifest['role'] == 'spark':
                world = profile_world(directory.rsplit('/', 1)[0])
                if world in FITQ_SPARK_WORLDS:
                    ep, _, _ = fitq_spark_split(world, GEOMETRIES[manifest['geometry']][1])
                    expected_experts = fitq_ep_compiled_experts(expected_experts, ep)
            if (meta.get('activation') != 'clamped_relu2'
                    or meta.get('swiglu_limit') != swiglu_limit(manifest['geometry'])
                    or meta.get('experts') != expected_experts
                    or meta.get('top_k') != expected_topk
                    or meta_fc2 != 'fp16'
                    or meta.get('direct') is not False
                    or meta.get('input_format', 'bf16') != 'bf16'
                    or meta.get('row_addresses', False)
                    # Only the FITQ 2.0 slot programs run these experts in INT8 on a Spark (`check_slot_variant`).
                    or (manifest['role'] == 'spark' and meta.get('activations', 'a16') != 'a16'
                        and slot_class is None)):
                raise ValueError(
                    'NemoChonk EXL3 variant must preserve ungated packed clamped_relu2(16.0) BF16-input FP16-FC2 '
                    f'contract (INT8 on a Spark in FITQ 2.0 slot programs only): {directory}'
                )
        elif meta_fc2 != 'fp16' or meta.get('activation') == 'relu2':
            raise ValueError(f'non-Ergo EXL3 variant cannot carry Ergo relu2/bf16 fc2_dtype: {directory}')
        elif meta.get('activation') == 'clamped_relu2':
            raise ValueError(f'non-NemoChonk EXL3 variant cannot carry clamped_relu2 activation: {directory}')
        for key in ('capacity', 'intermediate', 'experts', 'top_k', 'output_dtype', 'bits'):
            if meta[key] != variant[key]:
                raise ValueError(f'EXL3 variant metadata mismatch: {directory}/{key}')
        if (variant.get('codebook', 'mcg') != package_codebook
                or meta.get('codebook', 'mcg') != package_codebook
                or (not native and 'mcg' in (variant.get('codebook'), meta.get('codebook')))):
            raise ValueError(f'EXL3 variant codebook mismatch: {directory}')
        for record in (variant, meta):
            if record.get('fitq_abi') != abi:
                raise ValueError(f'EXL3 variant FITQ ABI mismatch: {directory}')
        segments = meta.get('row_addresses', False)
        layout = directory.rsplit('/', 1)[0]
        compact = '-compact-' in layout
        contract = (7, 3) if compact else (3, 4 if slot_class else 2)
        if slot_class is not None:
            check_slot_variant(manifest, variant, meta, slot_class)
            if not mul1_decode:
                slot_layouts.setdefault(layout, []).append(variant)
        elif 'fitq2_slots' in meta:
            raise ValueError(f'EXL3 variant is a slot program in a two-tier package: {directory}')
        for record in (variant, meta):
            if (record.get('descriptor_rows', 3), record.get('native_info_version', 2)) != contract:
                raise ValueError(f'EXL3 variant descriptor contract mismatch: {directory}')
        if native and manifest['role'] == 'spark':
            world = profile_world(layout)
            if compact or world is None or world < 1 or not even_world(manifest['geometry'], world):
                raise ValueError(f'EXL3 native slot Spark packages require even non-compact worlds: {directory}')
        elif package_codebook == 'fitq' and manifest['role'] == 'spark':
            world = profile_world(layout)
            if compact or world not in FITQ_SPARK_WORLDS:
                raise ValueError(f'EXL3 FITQ Spark packages require non-compact worlds 1..8: {directory}')
        if compact:
            geometry = manifest['geometry']
            widths = compact_widths.get(geometry)
            if widths is None:
                companions = compact_profiles(geometry, profiles_for_role('spark', geometry))
                widths = {dest: width for _, width, _, _, _, destinations in companions
                          for dest in destinations}
                compact_widths[geometry] = widths
            ws = meta.get('warp_specialized', False)
            width, capacity = meta['intermediate'], meta['capacity']
            if (manifest['role'] != 'spark' or widths.get(layout) != width
                    or (ws and (meta.get('token_major_rotation', False)
                                or meta.get('fused_input_rotation', False)))):
                raise ValueError(f'EXL3 invalid compact geometry or execution contract: {directory}')
            world = int(layout.split('-')[0][2:])
            recipe = segment_export_options(geometry, 'spark', width, compact=True,
                                            world=world, codebook=package_codebook, bits=meta['bits'])
            if recipe:
                required_segments.add(f'{layout}/m{SEGMENT_MAX_ROWS}-segments')
            if segments:
                # Independent of the nearest BF16 singleton's tile and block.
                if (not recipe or not ws or meta.get('direct') is not False
                        or not meta.get('requires_route_preparation')
                        or meta.get('decode_schedule') is not None
                        or meta.get('activations', 'a16') != 'a16'
                        or meta.get('input_format') != 'e4m3_k32'
                        or meta.get('tile') != list(recipe['tile'])
                        or any(meta.get(k) != recipe[k] for k in
                               ('route_block', 'ws_dynamic_tiles', 'ws_input_stages'))):
                    raise ValueError(f'EXL3 invalid compact segments contract: {directory}')
            elif (meta.get('decode_schedule') not in (None, 'l2=2,pf1=0,pf2=0,pdl=1')
                    or meta.get('input_format', 'bf16') != 'bf16'
                    or (not ws and meta.get('tile') != [64, 128, 64, 128])
                    or (ws and (not compact_ws_export(geometry, 'spark', width, capacity, meta['bits'])
                                or meta.get('tile') != list(compact_ws_tile(geometry, 'spark', width, capacity))
                                or meta.get('route_block', 8) != compact_ws_route_block(
                                    geometry, 'spark', width, capacity)
                                or meta.get('ws_dynamic_tiles', False) != ws_dynamic_tiles(
                                    geometry, 'spark', width, capacity, compact=True)
                                or meta.get('ws_input_stages') is not None))):
                raise ValueError(f'EXL3 invalid compact geometry or execution contract: {directory}')
        else:
            # Validate meta['intermediate'] against the canonical rank-local width for this
            # layout, role and codebook, not merely against the package manifest's own copy.
            key = (manifest['role'], manifest['geometry'], package_codebook)
            canonical = canonical_widths.get(key)
            if canonical is None:
                canonical = {
                    dest: width
                    for _, width, *_, destinations in profiles_for_role(
                        manifest['role'], manifest['geometry'], codebook=package_codebook)
                    for dest in destinations
                }
                canonical_widths[key] = canonical
            if canonical.get(layout) != meta['intermediate']:
                role_label = 'Spark' if manifest['role'] == 'spark' else 'coordinator'
                raise ValueError(f'EXL3 layout width differs from its {role_label} profile: {directory}')
        if 'blocks_per_sm' in variant and variant['blocks_per_sm'] != meta.get('blocks_per_sm'):
            raise ValueError('EXL3 variant residency metadata mismatch')
        # A variant's tile is a claim about the geometry that was compiled, not a
        # build-argument echo, so it is checked against the export's own record.
        # Conditional on the variant carrying the key: v9 manifests predate it and
        # must keep verifying byte-for-byte unchanged.
        for field in ('tile', 'tile_requested'):
            value = variant.get(field)
            if field in variant and (not isinstance(value, list) or len(value) != 4
                    # bool is an int subclass; a True/False tile is a broken record.
                    or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0
                               for n in value)):
                raise ValueError(f'EXL3 variant {field} must be four positive integers: {directory}')
        if 'tile' in variant and variant['tile'] != meta.get('tile'):
            raise ValueError(f'EXL3 variant tile mismatch: {directory}')
        if 'tile_requested' in variant and variant['tile_requested'] != meta.get('tile'):
            raise ValueError(f'EXL3 tile override was not applied as requested: {directory}')
        # Absent means the original 8-row packed-route block.
        if variant.get('route_block', 8) != meta.get('route_block', 8):
            raise ValueError(f'EXL3 variant route block mismatch: {directory}')
        if variant.get('warp_specialized', False) != meta.get('warp_specialized', False):
            raise ValueError(f'EXL3 variant warp specialization mismatch: {directory}')
        if variant.get('ws_dynamic_tiles', False) != meta.get('ws_dynamic_tiles', False):
            raise ValueError(f'EXL3 variant dynamic tile claim mismatch: {directory}')
        if variant.get('ws_input_stages') != meta.get('ws_input_stages'):
            raise ValueError(f'EXL3 variant input stage mismatch: {directory}')
        if variant.get('input_format', 'bf16') != meta.get('input_format', 'bf16'):
            raise ValueError(f'EXL3 variant input format mismatch: {directory}')
        if variant.get('mul1_routed_decode', False) != meta.get('mul1_routed_decode', False):
            raise ValueError(f'EXL3 variant mul1_routed_decode mismatch: {directory}')
        if manifest['geometry'] == 'ernie55f' and (
                meta.get('mul1_routed_decode', False) is not (ernie_persistent and meta['capacity'] <= 128)
                or (ernie_persistent and meta['bits'] != [4, 5])):
            raise ValueError(f'ERNIE persistent decode requires uniform K4/K5 decode coverage: {directory}')
        if meta.get('mul1_routed_decode') and (
                manifest['role'] != 'coordinator' or meta['compute'] != [12, 0]
                or package_codebook != 'mul1' or compact or not 1 <= meta['capacity'] <= 128
                or meta.get('direct') is not False or not meta.get('requires_route_preparation')
                or meta.get('route_block', 8) != 8 or meta.get('warp_specialized')
                or meta.get('activations', 'a16') != 'a16' or meta.get('row_addresses')
                or meta.get('token_major_rotation') or meta.get('input_format', 'bf16') != 'bf16'
                or meta.get('activation', 'silu') not in ('silu', 'silu_post_clamp', 'situ')
                or meta.get('fc2_dtype', 'fp16') != 'fp16'):
            raise ValueError(f'EXL3 invalid mul1_routed_decode contract: {directory}')
        # The variant records its exact compiled schedule, including defaults.
        # Explicit schedule siblings must still carry a schedule and suffix.
        if variant.get('row_addresses', False) != segments:
            raise ValueError(f'EXL3 variant row-address mismatch: {directory}')
        fp32_reply = manifest['geometry'] in FP32_REPLY_GEOMETRIES
        if segments and (manifest['role'] != 'spark' or meta['capacity'] != SEGMENT_MAX_ROWS
                         or meta['output_dtype'] != ('fp32' if fp32_reply else 'bf16')
                         or not meta.get('warp_specialized')
                         or meta.get('input_format') not in (('bf16',) if fp32_reply else ('bf16', 'e4m3_k32'))
                         or variant.get('schedule') is not None):
            raise ValueError(f'EXL3 invalid segments contract: {directory}')
        if fp32_reply and manifest['role'] == 'spark' and not compact:
            # FP32-reply layouts merge only where qualified, and must then ship
            # the program: the worker refuses a package that disagrees with admission.
            # Qualification is keyed by the layout's canonical stored width, validated above.
            canonical = canonical_widths[(manifest['role'], manifest['geometry'], package_codebook)]
            recipe = segment_export_options(manifest['geometry'], 'spark', canonical[layout],
                                            world=profile_world(layout), codebook=package_codebook)
            if recipe is not None:
                required_fp32.add(f'{layout}/m{SEGMENT_MAX_ROWS}-segments')
            if segments and (recipe is None or meta.get('direct') is not False
                             or not meta.get('requires_route_preparation')
                             or meta.get('activations', 'a16') != 'a16' or meta.get('decode_schedule') is not None
                             or meta.get('tile') != list(recipe['tile'])
                             or meta.get('route_block') != recipe['route_block']
                             or meta.get('ws_input_stages') != recipe['ws_input_stages']
                             or meta.get('ws_dynamic_tiles', False)):
                raise ValueError(f'EXL3 invalid FP32-reply segments contract: {directory}')
            if segments:
                shipped_fp32.add(directory)
        if manifest['geometry'] in PARTIAL_REPLY_GEOMETRIES and manifest['role'] == 'spark' and not compact:
            # Partial-reply layouts merge only where qualified, and must then ship
            # the program: the worker refuses a package that disagrees with admission.
            # Qualification is keyed by the layout's canonical stored width, validated above.
            canonical = canonical_widths[(manifest['role'], manifest['geometry'], package_codebook)]
            recipe = segment_export_options(manifest['geometry'], 'spark', canonical[layout],
                                            world=profile_world(layout), codebook=package_codebook)
            if recipe is not None:
                required_partial.add(f'{layout}/m{SEGMENT_MAX_ROWS}-segments')
            if segments and (recipe is None or meta.get('input_format') != 'e4m3_k32'
                             or meta.get('direct') is not False or not meta.get('requires_route_preparation')
                             or meta.get('activations', 'a16') != 'a16' or meta.get('decode_schedule') is not None
                             or meta.get('tile') != list(recipe['tile'])
                             or meta.get('route_block') != recipe['route_block']
                             or meta.get('ws_input_stages') != recipe['ws_input_stages']
                             or meta.get('ws_dynamic_tiles', False)):
                raise ValueError(f'EXL3 invalid partial-reply segments contract: {directory}')
            if segments:
                shipped_partial.add(directory)
        schedule = variant.get('schedule')
        a8 = meta.get('activations', 'a16') == 'a8'
        if variant.get('activations', 'a16') != meta.get('activations', 'a16'):
            raise ValueError(f'EXL3 variant activations mismatch: {directory}')
        # The MUL1 `a8` sibling (#898) of a WS capacity has its own contract: the form, and no FITQ record.
        geometry = manifest['geometry']
        native_a8 = not segments and mul1_a8_export(
            geometry, package_codebook, meta['bits'], meta.get('descriptor_rows', 3) != 3,
            meta['intermediate'], meta['capacity'], role=manifest['role'])
        if ((geometry, manifest['role']) in MUL1_A8_PROFILES
                and package_codebook == 'mul1' and slot_class is None):
            # Decode and both prefill arms consume the same resident packed experts.
            if mul1_native_bits is None:
                mul1_native_bits = meta['bits']
            elif meta['bits'] != mul1_native_bits:
                raise ValueError(f'EXL3 inconsistent MUL1 decoder tiers: {directory}')
        if qualify and (layout not in ('rtx-tp1', 'rtx-tp2') or compact or segments
                        or layout not in manifest['requested_layouts']
                        or meta['capacity'] not in manifest['requested_capacities']
                        or meta['bits'] != manifest['mul1_a8_qualification']):
            raise ValueError(f'EXL3 invalid MUL1 A8 qualification profile: {directory}')
        if qualify or (native_a8 and (geometry, manifest['role']) in MUL1_A8_PROFILES):
            if ((meta['experts'], meta['top_k']) != GEOMETRIES[geometry][2:]
                    or meta.get('activation', 'silu') != activation(geometry)
                    or meta.get('swiglu_limit') != swiglu_limit(geometry)
                    or meta.get('input_format', 'bf16') != 'bf16'
                    or meta['output_dtype'] != ('bf16' if manifest['role'] == 'spark' else 'fp32')
                    or meta.get('activations', 'a16') not in ('a16', 'a8')
                    or (meta['capacity'] > 128 and (
                        meta.get('direct') is not False or meta.get('requires_route_preparation') is not True
                        or (qualify and meta.get('warp_specialized') is not True)
                        or meta.get('decode_schedule') is not None or not meta.get('objects')))):
                raise ValueError(f'EXL3 invalid MUL1 routing profile: {directory}')
            if meta['capacity'] > 128:
                check_mul1_fc2(meta, directory)
        if ('ragged' in meta and meta['ragged'] is not True) or ('ragged' in variant and variant['ragged'] is not True):
            raise ValueError(f'EXL3 invalid ragged flag (omit unless True): {directory}')
        meta_ragged = bool(meta.get('ragged', False))
        if variant.get('ragged', False) != meta_ragged:
            raise ValueError(f'EXL3 variant ragged mismatch: {directory}')
        if meta_ragged and (not fitq_ragged or slot_class is None or slot_class in EXL3_SLOT_MENUS):
            raise ValueError(f'EXL3 unexpected ragged variant outside FITQ ragged slot package: {directory}')
        a8_decode = 'a8_decode' in meta
        if (a8_decode or schedule in (A8_DECODE_SCHEDULE, A8_DECODE_RAGGED_SCHEDULE)) and not a8_decode_contract(
                manifest, variant, meta):
            raise ValueError(f'EXL3 invalid {package_codebook.upper()} INT8 decode contract: {directory}')
        if a8_decode:
            target_caps = ragged_a8_decode_capacities if meta_ragged else a8_decode_capacities
            target_caps.setdefault(directory.split('/', 1)[0], set()).add(meta['capacity'])
        mul1_a8 = a8 and not a8_decode and meta.get('codebook') == 'mul1'
        if (meta.get('a8_form') is not None) != mul1_a8 or (mul1_a8 and (
                meta['a8_form'] != MUL1_A8_FORM or 'fitq_ws_a8' in meta
                or (not qualify and not native_a8)
                or meta['output_dtype'] != ('bf16' if manifest['role'] == 'spark' else 'fp32')
                or not meta.get('warp_specialized')
                or meta['capacity'] <= 128 or meta.get('descriptor_rows', 3) != 3
                or meta.get('direct') is not False or meta.get('decode_schedule') is not None)):
            raise ValueError(f'EXL3 invalid MUL1 A8 contract: {directory}')
        a8_schedule = MUL1_A8_QUALIFICATION if qualify else (A8_RAGGED_SCHEDULE if meta_ragged else 'a8')
        # Every other INT8 prefill program is a slot program (`check_slot_variant`).
        if not a8_decode and ((not segments and a8 != (schedule == a8_schedule))
                              or (a8 and not mul1_a8 and slot_class is None)):
            raise ValueError(f'EXL3 invalid A8 prefill contract: {directory}')
        if (qualify and meta['capacity'] > 128) or native_a8:
            mul1_twins.setdefault('a8' if a8 else 'a16', set()).add((directory.split('/', 1)[0], meta['capacity']))
        objects = meta.get('objects')
        if objects is not None and tuple(entry.get('label') for entry in objects) != EXL3_OBJECTS:
            raise ValueError(f'EXL3 variant objects must be core and sum: {directory}')
        allowed_a16_slot_schedule = (RAGGED_SCHEDULE,) if meta_ragged else (SLOT_C6_SCHEDULE,)
        if (variant.get('decode_schedule') != meta.get('decode_schedule')
                or (schedule is not None and not a8 and meta.get('decode_schedule') is None
                    and (slot_class is None or schedule not in allowed_a16_slot_schedule))
                or directory.rsplit('/', 1)[-1] != f"m{meta['capacity']}"
                + ('-segments' if segments
                   else '' if schedule is None else f'-{schedule}')):
            raise ValueError(f'EXL3 variant decode schedule mismatch: {directory}')
        if variant.get('token_major_rotation', False) != meta.get('token_major_rotation', False):
            raise ValueError(f'EXL3 variant input rotation mismatch: {directory}')
        if meta['sparkinfer_revision'] != manifest['sparkinfer_revision']:
            raise ValueError('EXL3 variant/source revision mismatch')
        required.update(f'{directory}/{name}' for name in
                        ('v41_exl3.json', 'trellis_lut.bin', 'libcuteafd_exl3.so'))
        if meta['requires_route_preparation']:
            required.update(f'{directory}/routes/{name}' for name in
                            ('v41_exl3_routes.json', 'libv41_exl3_routes.so'))
            if digest(package / directory / meta['route_preparation']['manifest']) != meta['route_preparation']['sha256']:
                raise ValueError('EXL3 route manifest mismatch')
    # MUL1 int8 prefill (#898), over the widths that have it at all: every capacity has its A16 twin.
    if (qualify or 'a8' in mul1_twins) and (unmatched := mul1_twins.get('a8', set()) ^ mul1_twins.get('a16', set())):
        raise ValueError(f'EXL3 MUL1 A8 prefill requires matched A16 and A8 siblings: {sorted(unmatched)}')
    for layout, shipped in slot_layouts.items():
        # A slot package holds every program of its layouts: no launch falls back to another package.
        first = shipped[0]
        capacities = {v['capacity'] for v in shipped
                      if v.get('schedule') not in (A8_DECODE_SCHEDULE, A8_DECODE_RAGGED_SCHEDULE)}
        wanted = {(capacity, schedule) for capacity, schedule, _ in slot_exports(
            manifest['geometry'], manifest['role'], first['intermediate'],
            package_codebook if native else fitq_slot_class('fitq', first['bits']),
            manifest.get('requested_capacities') or sorted(capacities),
            a8_decode=layout in a8_decode_capacities,
            ragged=fitq_ragged)}
        if wanted != {(v['capacity'], v.get('schedule')) for v in shipped}:
            raise ValueError(f'EXL3 slot package does not hold the programs of its capacities: {layout}')
    if mul1_decode:
        # Compact Spark companions have seven descriptor rows. Native slots require three.
        layouts = {d.split('/')[0] for d in seen if '-compact-' not in d}
        exact = {v['directory'].split('/')[0] for v in manifest['variants']
                 if v.get('schedule') is None and v['capacity'] <= 128}
        if not layouts or layouts != a8_decode_capacities.keys() or not layouts <= exact:
            raise ValueError('V4.1 MUL1 requires both exact and INT8 decode for every ordinary layout')
    elif manifest['role'] == 'spark' and a8_decode_capacities:
        if missing := {directory.split('/', 1)[0] for directory in seen} - a8_decode_capacities.keys():
            raise ValueError(f'EXL3 Spark layouts missing FITQ INT8 decode programs: {sorted(missing)}')
    for layout, shipped in a8_decode_capacities.items():
        if shipped != set(FITQ_A8_DECODE_CAPACITIES):
            raise ValueError(f'EXL3 {package_codebook.upper()} INT8 decode requires capacities {FITQ_A8_DECODE_CAPACITIES}: {layout}')
    if fitq_ragged and a8_decode_capacities and ragged_a8_decode_capacities.keys() != a8_decode_capacities.keys():
        raise ValueError('EXL3 FITQ ragged package requires ragged INT8 decode for every INT8-decode layout')
    for layout, shipped in ragged_a8_decode_capacities.items():
        if shipped != set(FITQ_A8_DECODE_CAPACITIES):
            raise ValueError(f'EXL3 FITQ ragged INT8 decode requires capacities {FITQ_A8_DECODE_CAPACITIES}: {layout}')
    if missing := required_segments - seen:
        raise ValueError(f'EXL3 package is missing compact segments: {sorted(missing)}')
    # Only validated row-addressed programs count: a schedule sibling named
    # `-segments` is not the worker's merged-wave program.
    if missing := required_fp32 - shipped_fp32:
        raise ValueError(f'EXL3 package is missing FP32-reply segments: {sorted(missing)}')
    if missing := required_partial - shipped_partial:
        raise ValueError(f'EXL3 package is missing partial-reply segments: {sorted(missing)}')
    if not seen or not required.issubset(expected):
        raise ValueError('incomplete EXL3 package')
    # `requested_layouts` records what the build was asked to contain, so a partial
    # Spark export cannot be published as a full contract. Packages built before
    # this existed (v9 and earlier) carry no key and verify exactly as before. The
    # check is a minimum, not an exact set: a package may legitimately carry more
    # layouts than one consumer asked about.
    # The capacity set comes from the contract, not from the variants that happen to
    # exist: otherwise dropping one capacity for every rank would still verify.
    # Older packages record no capacities, so they keep the previous behaviour.
    requested_capacities = manifest.get('requested_capacities') or sorted(
        {v['capacity'] for v in manifest['variants']})
    names = [f'm{capacity}' for capacity in requested_capacities]
    if package_codebook == 'fitq' and manifest['geometry'] in FITQ_SLOT_ONLY_GEOMETRIES:
        names = [f'm{capacity}-a8' for capacity in requested_capacities if capacity > 128] + [
            f'm{capacity}-{A8_DECODE_SCHEDULE}' for capacity in FITQ_A8_DECODE_CAPACITIES]
    for layout in manifest.get('requested_layouts') or []:
        for name in names:
            if not any(v['directory'] == f'{layout}/{name}' for v in manifest['variants']):
                raise ValueError(f'EXL3 package is missing requested layout {layout}/{name}')
    return manifest


def verify_root(root: Path, revision: str | None = None, runtime: Path | None = None,
                role: str | None = None, *, verify_metadata: Path | None = None) -> list[dict]:
    """Verify an EXL3 root holding either one flat package or family packages.

    Release images keep a single well-known ``exl3/`` root. A multi-family build
    nests ``exl3-kXX`` packages beneath it; a direct ``manifest.json`` in the
    root is the legacy single-family layout. Both are accepted, and this is
    strict by design:

    * a family directory without ``manifest.json`` is an error, not a silently
      skipped entry, so one valid package can never mask a broken sibling;
    * a root carrying both a flat manifest and family packages is rejected as
      ambiguous rather than verifying only one of them;
    * every discovered package goes through the unchanged strict single-package
      ``verify``, and a root yielding no package at all is an error.
    """
    flat_manifest = root / 'manifest.json'
    children = sorted(child for child in root.iterdir() if child.is_dir()) if root.is_dir() else []
    families = [child for child in children if child.name.startswith('exl3-')]
    stray = [
        child for child in children
        if not child.name.startswith('exl3-') and (child / 'manifest.json').is_file()
    ]
    if flat_manifest.is_file() and families:
        raise ValueError(
            f'ambiguous EXL3 root has both a flat manifest and family packages: {root}'
        )
    if stray:
        raise ValueError(f'unexpected EXL3 package directory (expected exl3-<bits>): {stray[0]}')
    if verify_metadata is not None and len(families) > 1:
        raise ValueError('--verify-metadata requires a single EXL3 package')

    def release_package(path):
        if verify_metadata is None:
            manifest = verify(path, revision, runtime, role)
        else:
            manifest = verify(path, revision, runtime, role, predictions=_read_predictions(verify_metadata))
        if 'mul1_a8_qualification' in manifest:
            raise ValueError('MUL1 A8 qualification packages cannot be released')
        return manifest

    if flat_manifest.is_file():
        return [release_package(root)]
    if not families:
        raise ValueError(f'no EXL3 package or family manifest under {root}')
    missing = [family for family in families if not (family / 'manifest.json').is_file()]
    if missing:
        raise ValueError(f'EXL3 family is missing its manifest.json: {missing[0]}')
    results = []
    for family in families:
        manifest = release_package(family)
        expected_codebook = next((codebook for codebook in CODEBOOKS
                                  if codebook != 'mcg' and family.name.endswith(f'-{codebook}')), 'mcg')
        if manifest.get('codebook', 'mcg') != expected_codebook:
            raise ValueError(
                f'EXL3 package directory {family.name} disagrees with manifest codebook'
            )
        results.append(manifest)
    return results


def validate_destination(output: Path) -> None:
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError('EXL3 output must be a package directory')
    # Ninja creates the parent directories of declared BYPRODUCTS before the
    # command runs. An empty directory tree is still a fresh destination.
    # Symlinks are never treated as empty scaffolding, including dangling ones.
    if output.exists() and any(p.is_symlink() or not p.is_dir() for p in output.rglob('*')):
        marker = output / 'manifest.json'
        if not marker.is_file() or json.loads(marker.read_text()).get('schema') != 'cuteafd.exl3-package.v1':
            raise ValueError('refusing to replace a non-package directory')


def install_package(source: Path, output: Path, *, qualification: bool = False) -> None:
    validate_destination(output)
    src, dst = source.resolve(), output.resolve()
    if src == dst or src.is_relative_to(dst) or dst.is_relative_to(src):
        raise ValueError('EXL3 source and destination must not overlap')
    if 'mul1_a8_qualification' in verify(source) and not qualification:
        raise ValueError('MUL1 A8 qualification packages cannot be installed')
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if path.name == 'manifest.json':
            continue
        if path.is_dir():
            shutil.copytree(path, output / path.name)
        else:
            shutil.copy2(path, output / path.name)
    # Completion marker is installed only after all payload files.
    shutil.copy2(source / 'manifest.json', output / 'manifest.json')
    verify(output)


# Routed-expert geometries the EXL3 packages can target: (hidden, intermediate,
# experts, top-k). The names match cuteafd_core::ExpertGeometry::family.
GEOMETRIES = {
    'dsv4p': (7168, 3072, 384, 6),
    'glm': (6144, 2048, 256, 8),
    # GLM 5.3 Flash (glm5_next): 288 experts, SwiGLU clamped at 10.
    'glmf': (4096, 2048, 288, 8),
    # Qwen 3.8 Flash Next (qwen4_exp): 512 experts, softmax top-10, unclamped SiLU.
    'qwen4': (2560, 640, 512, 10),
    # Qwen4-35B-A3B MC (qwen4_moe): 256 experts, softmax top-8, unclamped SiLU.
    # Unmeasured WS cells take the default recipes (`coordinator_ws_cell`).
    'qwen4moe': (2048, 512, 256, 8),
    **{name: (4096, 1280, 512, 8) for name in LING33_EXPERTS},
    'kimik3': (3584, 3072, 896, 16),
    # Muse Spark: TP intermediate slices at the 4096-wide expert stream.
    'muse': (4096, 4096, 256, 8),
    # Mistral Large 4 (mistral_large4): 128 experts, softmax top-4, unclamped SiLU.
    'ml4': (6144, 6144, 128, 4),
    # Step-5: 352 experts, top-8, post-SiLU clamp at 7 (K4 experts, K6 tails 88-90).
    'step5': (4096, 1536, 352, 8),
    'inkling2': (4608, 2304, 384, 8),
    # Hy4-flash LatentMoE: 512 experts, top-16 on the 1536 latent, SwiGLU clamped at 10, K4 MUL1 or FITQ 2.0.
    'hy4f': (1536, 1536, 512, 16),
    # Hy4 direct MoE: 256 experts, top-8 on hidden 6144, I=2048, SwiGLU clamped at 10, K4 MUL1 only.
    'hy4': (6144, 2048, 256, 8),
    # ERNIE target latent MoE, K4 MUL1 and SiTU(4,25).
    'ernie55f': (2048, 2048, 512, 10),
    # Ergo ungated ReLU^2 MoE, K4 MUL1 (empty K5 tier) and BF16 rotated FC2.
    'ergo': (8192, 4096, 256, 8),
    # DeepSeek V4.1 Flash (Mia EXL3, #887): 384 experts, top-6, SwiGLU clamped at 10, MUL1 only.
    'v41': (5120, 2304, 384, 6),
    # DeepSeek V4.1 dSpark MTP drafter (#887): 128 experts, top-3, SwiGLU clamped at 10, MUL1 only (coordinator RTX).
    'v41_dspark': (5120, 2304, 128, 3),
    # NemoChonk ungated clamped_relu2(16.0) LatentMoE (#993):
    # Nano: 512 experts, top-10 on 768 latent, I=4096 (32 H128 blocks), rot=256.
    'nemochonk_nano': (768, 4096, 512, 10),
    # Flash: 512 experts, top-10 on 1536 latent, I=7168 (56 H128 blocks), rot=512.
    'nemochonk_flash': (1536, 7168, 512, 10),
}
NEMOCHONK_GEOMETRIES = frozenset({'nemochonk_nano', 'nemochonk_flash'})
UNGATED_ACTIVATIONS = frozenset({'relu2', 'clamped_relu2'})
# Geometries whose published EXL3 checkpoints ship MUL1 routed experts only (no MCG). Those that are also in
# FITQ_GEOMETRIES take native FITQ 2.0 packages besides.
MUL1_ONLY_GEOMETRIES = frozenset({'hy4f', 'hy4', 'ernie55f', 'ergo', 'v41', 'v41_dspark'})
CODEBOOKS = ('mcg', 'mul1', 'fitq')
# MC-FITQ routed experts (FITQ 2.0 slot packages): GLM 5.3 Flash, Qwen4 MoE, Hy4-flash, GLM-5.4, Ling-3.3
# and NemoChonk Nano/Flash coordinator and Spark layouts. The kernels run over resident
# per-expert BF16-input weights, so FITQ has no compact, wire-input or merged-wave export: Spark
# packages cover every world 1..8 via tp = gcd(N, U), ep = N // tp, compiled experts = ceil(E / ep).
FITQ_GEOMETRIES = frozenset(FITQ_SLOT_GEOMETRIES)
# MUL1 half-rate K=2.5 routed experts (#887): width key 25 (40-int16 tiles, KA=2, MASK=0xAAAA)
# beside K=3, in that tier order. DeepSeek V4.1 only: no wire input and no row-address segments.
MUL1_K2P5 = 25
MUL1_K2P5_BITS = [MUL1_K2P5, 3]
MUL1_K2P5_GEOMETRIES = frozenset({'v41'})
# The rank widths whose prefill SparkInfer compiles for its warp-specialized kernel (#898), in 16 bits and in
# int8: one and two GPUs, and the even worlds of two, three and six Sparks. Every other width, and compact
# storage (uneven Spark worlds), keeps the cooperative A16 kernel and has no int8 prefill.
MUL1_K2P5_WS_WIDTHS = (384, 768, 1152, 2304)
# The duel behind these kernels timed 2048 rows and more. 1024 rows follow it, as on every other family; 256 rows
# stay on the cooperative kernel, which beat the warp-specialized one on V4.1's earlier K3 / K4 experts.
MUL1_K2P5_WS_MIN_ROWS = 1024


def mul1_k2p5(codebook: str, bits) -> bool:
    """Whether a package decodes MUL1 half-rate K=2.5 beside K=3."""
    return codebook == 'mul1' and list(bits) == MUL1_K2P5_BITS


def cooperative_only_export(codebook: str, bits, *, width: int, capacity: int, compact: bool) -> bool:
    """Whether this capacity's A16 export runs the cooperative kernel whatever `warp_specialized` says: MUL1 K=2.5
    outside its warp-specialized cells."""
    return mul1_k2p5(codebook, bits) and (
        compact or width not in MUL1_K2P5_WS_WIDTHS or capacity < MUL1_K2P5_WS_MIN_ROWS)


def check_codebook(geometry: str, codebook: str, bits=None, role: str | None = None) -> None:
    """Reject a codebook the geometry's routed-expert packages do not ship."""
    if codebook not in CODEBOOKS:
        raise ValueError(f'unsupported EXL3 codebook: {codebook}')
    if geometry in LING33_EXPERTS and codebook != 'fitq':
        raise ValueError(f'EXL3 geometry {geometry} requires FITQ 2.0 slot packages')
    if geometry == 'v41_dspark' and role == 'spark':
        raise ValueError('EXL3 geometry v41_dspark is coordinator-only (MTP runs on RTX, never on Sparks)')
    if geometry in MUL1_ONLY_GEOMETRIES and codebook != 'mul1' and not (
            codebook == 'fitq' and geometry in FITQ_GEOMETRIES):
        raise ValueError(f"EXL3 geometry {geometry} requires --codebook mul1 (checkpoint ships no MCG)")
    if codebook in EXL3_SLOT_MENUS and bits is not None and len(bits) > 2:
        if tuple(bits) != EXL3_SLOT_MENUS[codebook]:
            raise ValueError(f'EXL3 {codebook} requires its complete slot menu {EXL3_SLOT_MENUS[codebook]}')
        if geometry == 'ergo' or (role == 'spark' and geometry in PARTIAL_REPLY_GEOMETRIES | FP32_REPLY_GEOMETRIES):
            raise ValueError('native slots lack BF16 FC2 and row-addressed reply programs')
        return
    if bits is not None and MUL1_K2P5 in bits and codebook != 'fitq':
        if not (codebook == 'mul1' and geometry in MUL1_K2P5_GEOMETRIES and list(bits) == MUL1_K2P5_BITS):
            raise ValueError('EXL3 MUL1 K=2.5 (bits 25 3) ships as v41 MUL1 only')
    slot_class = bits is not None and fitq_slot_class(codebook, bits) or None
    if slot_class and geometry not in FITQ_GEOMETRIES:
        raise ValueError(f'EXL3 geometry {geometry} has no loader for FITQ 2.0 slot packages')
    if codebook == 'fitq' and (geometry not in FITQ_GEOMETRIES
                               or (bits is not None and not slot_class)
                               or (role is not None and role not in ('coordinator', 'spark'))):
        raise ValueError(
            "EXL3 FITQ routed experts ship as FITQ 2.0 slot packages (bits: a slot class menu) of GLM Flash, "
            "Qwen4 MoE, NemoChonk, Hy4-flash, GLM-5.4, DeepSeek V4.1 and Ling-3.3 only"
        )


def even_world(geometry: str, world: int) -> bool:
    """Whether a Spark world splits the geometry's H128 blocks evenly (no compact storage)."""
    return GEOMETRIES[geometry][1] // 128 % world == 0


def fitq_world(geometry: str, world: int) -> bool:
    """V4.1 binds exact contiguous H128 widths, including smaller trailing ranks; other FITQ families use 1..8."""
    if geometry == 'v41':
        return 1 <= world <= min(8, GEOMETRIES[geometry][1] // 128)
    return world in FITQ_SPARK_WORLDS



# Geometries whose routed experts reply per-expert partials (per-expert output
# norm): partial replies never merge waves (`Exl3Worker::segments_directory`).
PARTIAL_REPLY_GEOMETRIES = frozenset({'muse', 'ergo'})
# Geometries whose Spark ranks reply native FP32 token sums from BF16 ingress:
# their row-addressed program reads BF16 rows and writes FP32 reply rows, and
# merges only on qualified layouts (`fp32_segment_layouts`).
FP32_REPLY_GEOMETRIES = frozenset({'ernie55f'})
# SwiGLU / activation clamp per geometry; None is unclamped (b12x const-expr
# elides the clamp). DeepSeek clamps at 10; NemoChonk clamped_relu2 clamps at 16.
SWIGLU_LIMITS = {
    'ling33_unclamped': None, 'ling33_clamp10': 10.0,
    'glm': None, 'qwen4': None, 'qwen4moe': None, 'kimik3': None, 'step5': 7.0,
    'muse': None, 'ml4': None, 'inkling2': None, 'ernie55f': None, 'ergo': None,
    'nemochonk_nano': 16.0, 'nemochonk_flash': 16.0,
}
# Activation per geometry, mirroring cuteafd_core::ExpertGeometry::activation.
ACTIVATIONS = {
    'ling33_clamp10': 'silu_post_clamp',
    'kimik3': 'situ', 'step5': 'silu_post_clamp', 'inkling2': 'situ', 'ernie55f': 'situ',
    'ergo': 'relu2', 'nemochonk_nano': 'clamped_relu2', 'nemochonk_flash': 'clamped_relu2',
}
# Rotated FC2 intermediate buffer dtype; omitted when default ('fp16') so
# non-Ergo manifests stay byte-identical.
FC2_DTYPES = {'ergo': 'bf16'}


def activation(geometry: str) -> str:
    return ACTIVATIONS.get(geometry, 'silu')


def fc2_dtype(geometry: str) -> str:
    return FC2_DTYPES.get(geometry, 'fp16')


def swiglu_limit(geometry: str) -> float | None:
    return SWIGLU_LIMITS.get(geometry, 10.0)


def route_block(geometry: str, capacity: int, role: str) -> int:
    """Cooperative decode and the remaining V4 Pro/Kimi prefill recipes."""
    override = dict(item.split('=') for item in os.environ.get('CUTEAFD_EXL3_ROUTE_BLOCKS', '').split(',') if item)
    if str(capacity) in override:
        return int(override[str(capacity)])
    if role == 'coordinator':
        if geometry == 'dsv4p' and capacity == 2048:
            return 64
    return 8


def cooperative_route_block(geometry: str, capacity: int, role: str) -> int:
    """Cooperative packed-route M block of cooperative-only exports (MUL1 K=2.5). Decode capacities (<=128) and
    small prefill (256) keep 8 rows; large prefill (>=1024) amortizes trellis tile decoding with 64-row blocks."""
    override = dict(item.split('=') for item in os.environ.get('CUTEAFD_EXL3_ROUTE_BLOCKS', '').split(',') if item)
    if str(capacity) not in override and geometry == "v41" and capacity >= 1024:
        return 64
    return route_block(geometry, capacity, role)


def token_major_rotation(geometry: str, capacity: int, role: str) -> bool:
    """Token rotation only for surviving cooperative coordinator prefill."""
    return role == 'coordinator' and geometry == 'dsv4p' and capacity == 2048


# Warp-specialized tile with 128-wide FC1 N tiles and a 256-wide FC2: every
# coordinator rank width and hidden size is a whole 128 tiles, so FC1 never
# straddles a live edge while FC2 halves the FC2 N tile count.
TILE_RTX_MIXED = (64, 128, 64, 256)

# The S1/S4 arm as it exports on SM120: 128-wide FC1/256-wide FC2 tiles with
# dynamic tile claims, 32-row route blocks at m256 and 64 rows above it.
_WS_S14_M256 = dict(route_block=32, dynamic=True, tile=TILE_RTX_MIXED)
_WS_S14 = dict(route_block=64, dynamic=True, tile=TILE_RTX_MIXED)
# Prerotated 256-wide FC1 arm: the WS kernel hoists the token-major rotation
# ahead of the block loop and keeps dynamic claims with 64-row route blocks.
# The hoist is the SparkInfer default on SM120 only; SM121 (GB10) exports rotate
# in tile, which measures 1.05-1.53x faster on every Spark WS cell (#912).
_WS_K3_PREROTATE = dict(route_block=64, dynamic=True, tile=(64, 256, 64, 256))

# Coordinator (RTX SM120) warp-specialized prefill cells, keyed by
# (geometry, width, capacity): the measured options each cell carries, against
# the export the coordinator shipped before it. See `warp_specialized`.
COORDINATOR_WS_CELLS: dict[tuple[str, int, int], dict] = {
    ('glm', 1024, 256): dict(route_block=64, wire=True, stages=3, dynamic=True),
    ('glm', 1024, 1024): dict(route_block=64, dynamic=True),
    ('glm', 1024, 2752): dict(route_block=64),
    ('glm', 1024, 2048): dict(route_block=64),
    ('glm', 1024, 4096): dict(route_block=64, dynamic=True),
    ('glm', 2048, 256): dict(route_block=64, dynamic=True),
    ('glm', 2048, 4096): dict(route_block=64, dynamic=True),
    ('glmf', 1024, 256): dict(route_block=64, dynamic=True),
    ('glmf', 1024, 1024): dict(route_block=64, dynamic=True),
    ('glmf', 1024, 2752): dict(route_block=64, dynamic=True),
    ('glmf', 1024, 4096): dict(route_block=64, dynamic=True),
    ('glmf', 1024, 2048): dict(route_block=64),
    ('glmf', 2048, 256): dict(route_block=64),
    ('dsv4p', 1536, 4096): dict(route_block=64, dynamic=True),
    # Qwen 3.8 Flash Next wins at every served capacity, both RTX splits.
    ('qwen4', 640, 256): _WS_S14_M256,
    ('qwen4', 384, 256): _WS_S14_M256,
    ('qwen4', 256, 256): _WS_S14_M256,
    ('qwen4', 640, 1024): _WS_S14,
    ('qwen4', 384, 1024): _WS_S14,
    ('qwen4', 256, 1024): _WS_S14,
    ('qwen4', 640, 2752): _WS_S14,
    ('qwen4', 640, 2048): _WS_S14,
    # TP2 rank0: N192 wins both exact prefill units on random and recorded routes.
    ('qwen4', 384, 2752): dict(route_block=64, dynamic=True, tile=(64, 192, 64, 256)),
    ('qwen4', 384, 2048): dict(route_block=64, dynamic=True, tile=(64, 192, 64, 256)),
    ('qwen4', 256, 2752): dict(route_block=64, dynamic=True, tile=(64, 256, 64, 256)),
    ('qwen4', 256, 2048): dict(route_block=64, dynamic=True, tile=(64, 256, 64, 256)),
    ('qwen4', 640, 4096): _WS_S14,
    ('qwen4', 384, 4096): _WS_S14,
    ('qwen4', 256, 4096): _WS_S14,
    # V4.1 MUL1 K2.5 / K3 (#898, duel A): timed at 2048 rows and more, 16 bits and int8; the widths' other
    # capacities take the same cell. SparkInfer's own policy widens the FC1 tile per device.
    ('v41', 2304, 2048): _WS_S14,
    ('v41', 1152, 2048): _WS_S14,
    # Kimi K3 ships the warp-specialized kernel on every coordinator prefill
    # export (TJ 2026-10-29, kernel-tie rule): the prerotated 256-wide FC1 arm
    # ties the cooperative 64-row token-major rotation at m1024-m2752 (geomean
    # 1.005, inside round spread) and wins 1.25-1.40x above 2752, where wave
    # merging hands one 4096/5504/8256-row packed extent to the kernel.
    # Interleaved duel session, GPU0 pinned 450 W, 32 exact fixtures with
    # every poisoned prefix and graph replay: rtx-tp1 1.297x m4096, rtx-tp2
    # 1.392x; m5504 1.32/1.25x and m8256 1.32/1.26x. The arm hoists FC1's
    # token-major rotation ahead of the block loop and keeps dynamic claims
    # with 64-row route blocks.
    #
    # Every prefill capacity takes it, m256 included, so the kernel sees one
    # recipe from a short prompt to a merged three-wave extent. The two decode
    # capacities (m1, m80) stay cooperative: `Exl3ReductionPlan` freezes their
    # manifest tile, route block and kernel class as the reduction geometry of
    # every decode row, so moving them would hand C1 decode the prefill kernel
    # with 256-wide FC1 tiles. The duel's floor is m1024, so that assignment is
    # unmeasured, and no other family routes a decode capacity through WS.
    ('kimik3', 3072, 256): _WS_K3_PREROTATE,
    ('kimik3', 1536, 256): _WS_K3_PREROTATE,
    ('kimik3', 3072, 1024): _WS_K3_PREROTATE,
    ('kimik3', 1536, 1024): _WS_K3_PREROTATE,
    ('kimik3', 3072, 2048): _WS_K3_PREROTATE,
    ('kimik3', 1536, 2048): _WS_K3_PREROTATE,
    ('kimik3', 3072, 2752): _WS_K3_PREROTATE,
    ('kimik3', 1536, 2752): _WS_K3_PREROTATE,
    ('kimik3', 3072, 4096): _WS_K3_PREROTATE,
    ('kimik3', 1536, 4096): _WS_K3_PREROTATE,
    ('kimik3', 3072, 5504): _WS_K3_PREROTATE,
    ('kimik3', 1536, 5504): _WS_K3_PREROTATE,
    ('kimik3', 3072, 8256): _WS_K3_PREROTATE,
    ('kimik3', 1536, 8256): _WS_K3_PREROTATE,
    # ML4 K4/empty-K5, 2026-11-01: 1.036x even / 1.060x synthetic-skew.
    # Confirmed PRO 6000: 1.05-1.07x (#924 comment 6566325329); exact cell only.
    ('ml4', 3072, 2752): _WS_K3_PREROTATE,
}


# ABI8 RTX screen (#862), GPU0 at 450 W: TP1 m256 0.8335-0.8968x,
# m2048 0.9494-0.9495x. Main retains only these cooperative prefill cells;
# other noisy cells inherit the WS decision from their measured neighbours.
COOPERATIVE_PREFILL_CELLS = {('dsv4p', 3072, 256), ('dsv4p', 3072, 2048)}


def coordinator_ws_cell(geometry: str, role: str, width: int, capacity: int) -> dict | None:
    """Measured coordinator warp-specialized options for one export cell."""
    if role != 'coordinator':
        return None
    if capacity <= 128 or (geometry, width, capacity) in COOPERATIVE_PREFILL_CELLS:
        return None
    measured = COORDINATOR_WS_CELLS.get((geometry, width, capacity))
    # Kimi RTX is owned by its separately measured kernel integration.
    if geometry == 'kimik3':
        return measured
    if measured is not None:
        return measured
    # A provisional ML4 rank is evidence for one capacity, not its neighbours.
    if geometry == 'ml4':
        return _WS_S14_M256 if capacity <= 256 else _WS_S14
    # Preserve measured cells; extend the nearest same-width WS recipe first.
    candidates = [(abs(c - capacity), options) for (g, w, c), options
                  in COORDINATOR_WS_CELLS.items() if g == geometry and w == width]
    if candidates:
        return min(candidates, key=lambda item: item[0])[1]
    return _WS_S14_M256 if capacity <= 256 else _WS_S14


# Ordinary GB10 prefill cells qualified against shipped family controls (#762).
SPARK_WS_CELLS = {
    ('qwen4', 640): dict(dynamic=False, tile=(64, 128, 64, 128)),
    ('qwen4', 384): dict(dynamic=True, tile=(64, 192, 64, 256)),
    ('qwen4', 256): dict(dynamic=False, tile=(64, 256, 64, 256)),
    ('qwen4', 128): dict(dynamic=True, tile=(64, 128, 64, 256)),
    # V4.1 MUL1 K2.5 / K3 (#898, duel A), like the coordinator's, for every `MUL1_K2P5_WS_WIDTHS`: 2304 is one
    # Spark, which only `--all-spark-counts` builds.
    ('v41', 2304): _WS_S14,
    ('v41', 1152): _WS_S14,
    ('v41', 768): _WS_S14,
    ('v41', 384): _WS_S14,
    # Muse K4, 2026-11-01 GB10: all low/median/high-Gini route fixtures
    # and random routes improve with exact expert-partial replies (#923).
    # Only measured capacities qualify; unresolved cells retain their controls.
    ('muse', 1024, 1024): dict(route_block=64, dynamic=True, tile=(64, 256, 64, 256)),
    ('muse', 896, 256): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    ('muse', 896, 1024): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    ('muse', 896, 2048): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    ('muse', 896, 4096): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    ('muse', 768, 256): dict(route_block=32, dynamic=True, tile=(64, 256, 64, 256)),
    # S4 duel round 0, GB10 2026-11-04, recorded layer-22 Muse routes, two
    # layers, median of three: dynamic tiles win m1024 4776 -> 4678 us (1.021x,
    # control spread 0.08%); m2048..m4096 tie within noise and keep the control.
    ('muse', 768, 1024): dict(route_block=64, dynamic=True, tile=(64, 256, 64, 256)),
    ('muse', 640, 256): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    ('muse', 640, 1024): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    # S4 duel round 0, GB10 2026-11-04, recorded layer-22 Muse routes, two
    # layers, median of three: m2048 wants the 256-wide FC2 N tile (the width
    # default is 128/128 here because 640 % 256 != 0), 7709 -> 7468 us (1.032x,
    # identical-control spread 1.3%; dynamic tiles at the default 128-wide N
    # are 1.007x there). The neighbouring cells already carry this recipe and
    # confirm it over their 128/128 default: m256 1.012x, m1024 1.024x, m2752
    # 1.035x, m4096 1.010x.
    ('muse', 640, 2048): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    ('muse', 640, 2752): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    ('muse', 640, 4096): dict(route_block=64, dynamic=True, tile=(64, 128, 64, 256)),
    # ML4 K4/empty-K5, GB10 2026-11-01: exact synthetic-skew-qualified cells;
    # real-route confirmation pending. No extrapolation across rows or widths.
    # S4 duel round 0, GB10 2026-11-04, recorded route histograms (layer 0),
    # two layers, median of three: the static control loses to this recipe at
    # the two cells that had no entry, m1024 6426 -> 6320 us (1.017x) and m4096
    # 13580 -> 12904 us (1.052x), both bit-identical.
    ('ml4', 1024, 256): _WS_K3_PREROTATE,
    ('ml4', 1024, 1024): _WS_K3_PREROTATE,
    ('ml4', 1024, 2048): _WS_K3_PREROTATE,
    ('ml4', 1024, 2752): _WS_K3_PREROTATE,
    ('ml4', 1024, 4096): _WS_K3_PREROTATE,
    ('ml4', 1152, 256): _WS_S14,
    ('ml4', 1152, 1024): _WS_S14,
    ('ml4', 1152, 2752): _WS_S14,
    ('ml4', 1152, 4096): _WS_S14,
    ('ml4', 1280, 256): _WS_K3_PREROTATE,
    ('ml4', 1280, 2752): _WS_K3_PREROTATE,
    ('ml4', 1280, 4096): _WS_K3_PREROTATE,
    ('ml4', 896, 256): _WS_S14,
    ('ml4', 896, 1024): _WS_S14,
    ('ml4', 896, 2752): _WS_S14,
    ('ml4', 768, 256): _WS_K3_PREROTATE,
    ('ml4', 768, 2048): _WS_K3_PREROTATE,
    ('ml4', 768, 2752): _WS_K3_PREROTATE,
    ('ml4', 768, 4096): _WS_K3_PREROTATE,
    # Step-5 K4/K6, GB10 2026-11-01: random and synthetic Gini .4/.7/.8,
    # exact against each tier's control; K6 ties within measured noise pass.
    # Real-route confirmation is pending; other capacities keep their controls.
    ('step5', 256, 256): dict(route_block=64, dynamic=True, tile=TILE_RTX_MIXED),
    # S4 duel round 0, GB10 2026-11-04, recorded route histograms (layer 0),
    # K4/K6 tiers, two layers, median of five rounds: the 256-wide FC1 tile
    # keeps the width-256 default and only the tile claims change, m4096
    # 7170 -> 6945 us (1.032x, control spread 0.15%); m2752 ties (1.004x) and
    # m1024/m2048 keep the static control.
    ('step5', 256, 4096): dict(route_block=64, dynamic=True, tile=(64, 256, 64, 256)),
    ('step5', 384, 256): dict(route_block=64, dynamic=True, tile=TILE_RTX_MIXED),
    ('step5', 384, 1024): dict(route_block=64, dynamic=True, tile=TILE_RTX_MIXED),
}


def spark_ws_cell(geometry: str, role: str, width: int, capacity: int) -> dict | None:
    if role != 'spark' or capacity <= 128:
        return None
    return SPARK_WS_CELLS.get((geometry, width, capacity), SPARK_WS_CELLS.get((geometry, width)))


def ws_route_block(geometry: str, role: str, width: int, capacity: int) -> int:
    """Packed-route M block of a warp-specialized prefill export (see
    `warp_specialized`); every cell whose measured arm split the block by
    capacity carries its own row count here.

    Note: ``CUTEAFD_EXL3_ROUTE_BLOCKS`` applies to cooperative exports only
    (``route_block`` / ``cooperative_route_block``) and intentionally does not
    override warp-specialized prefill."""
    cell = (coordinator_ws_cell(geometry, role, width, capacity)
            or spark_ws_cell(geometry, role, width, capacity))
    return cell.get('route_block', 64) if cell else 64


def warp_specialized(geometry: str, role: str, width: int, capacity: int) -> bool:
    """WS prefill except two measured V4 Pro losses; cooperative decode."""
    if role == 'coordinator' and (geometry, width, capacity) in COOPERATIVE_PREFILL_CELLS:
        return False
    if geometry == 'kimik3' and role == 'coordinator':
        return coordinator_ws_cell(geometry, role, width, capacity) is not None
    return role in ('coordinator', 'spark') and capacity > 128


# Measured compact warp-specialized cells on GB10 (SM121), keyed by
# (geometry, width): each qualified capacity maps to its measured
# (route block, FC1 N tile). The packaged compact profile carries 256, 1024
# and 4096, and 2752 is the planner's intermediate prefill unit. Unlisted
# capacities inherit the nearest recipe; unlisted widths use an N128 fallback.
COMPACT_WS_CELLS = {
    # V4 Pro TP5 has its own N128 recipe: the retired V4.1 N192 masked-tail
    # measurement does not qualify this geometry.
    ('dsv4p', 640): {256: (32, 128), 1024: (64, 128), 2048: (64, 128), 2752: (64, 128), 4096: (64, 128)},
    # GLM 5.3 K4/K5 TP6 width 384. Round 2 (same-session A/B against the
    # cooperative oracle and the entrant's N192 arm) found the 192-wide FC1
    # tile wins from m1024 up: m4096 23.019 -> 13.023 ms N128 (1.768x) /
    # 12.538 N192 (1.836x), m2752 16.646 -> 9.342 / 9.040, m1024 7.836 ->
    # 4.627 / 4.601; at m256 the 32-row N128 arm stays best (4.351 -> 3.408,
    # 1.277x, vs 3.413 for N192).
    ('glm', 384): {256: (32, 128), 1024: (64, 192), 2048: (64, 192), 2752: (64, 192), 4096: (64, 192)},
    # GLM 5.3 TP3 width 768: N192 wins from m1024 up (m4096 31.624 -> 22.012 /
    # 21.206, m2752 23.474 -> 15.701 / 15.361, m1024 11.384 -> 8.297 / 8.237);
    # m256 keeps the 64-row N128 arm (7.492 -> 6.527 vs 6.541 for N192).
    ('glm', 768): {256: (64, 128), 1024: (64, 192), 2048: (64, 192), 2752: (64, 192), 4096: (64, 192)},
    # V4.1 K3/K4 TP4 width 640 (the only uneven V4.1 world): the 32-row block
    # wins m256/m1024 and the 64-row block m2752/m4096. Round 2 of the Spark
    # duel measured a non-divisible 192-wide FC1 tile here (640 = 2 x 320-row
    # halves -> 2 x 192-wide tiles with a 128-column masked tail, uniform
    # top-6) faster than N128 at m256/m1024/m2752 (5.594 vs 5.630, 6.630 vs
    # 6.766, 9.942 vs 10.093 ms) and slower at m4096 (13.868 vs 13.831), so
    # N192 takes the three smaller capacities and m4096 keeps N128.
    # Qwen4 K4/K5 TP2 compact width 384: N192 wins m1024/m2752 (3.141 vs
    # 3.159, 5.549 vs 5.596) and ties m4096 (7.570 vs 7.559), so the large
    # capacities consolidate onto the same N192/64 arm as the GLM cells; only
    # m256 keeps N128 with 32 rows (1.933 vs 1.938 for N192, and 1.978 for
    # the 64-row arm).
    ('qwen4', 384): {256: (32, 128), 1024: (64, 192), 2048: (64, 192), 2752: (64, 192), 4096: (64, 192)},
    # TP3 and TP4 compact share width 256; one table entry serves both and
    # takes 64 everywhere (TP3 m256 1.279x vs its 32-row arm 1.282x, TP4
    # m256 1.334x vs 1.327x). Width 256 also rejects a 192-wide tile.
    ('qwen4', 256): {256: (64, 128), 1024: (64, 128), 2048: (64, 128), 2752: (64, 128), 4096: (64, 128)},
    # GLM Flash K3/K4 TP6 width 384: N192 from m1024 up (m4096 14.390 ->
    # 8.526 / 8.307, m2752 10.108 -> 6.438 / 6.241, m1024 4.779 -> 3.175 /
    # 3.062); m256 keeps 32-row N128 (2.814 -> 2.171 vs 2.177).
    ('glmf', 384): {256: (32, 128), 1024: (64, 192), 2048: (64, 192), 2752: (64, 192), 4096: (64, 192)},
    # GLM Flash TP3 width 768: N192 from m1024 up (m4096 20.085 -> 14.542 /
    # 13.928, m2752 14.319 -> 11.093 / 10.848, m1024 6.792 -> 5.645 / 5.405);
    # m256 keeps 32-row N128 (4.804 -> 4.140 vs 4.136).
    ('glmf', 768): {256: (32, 128), 1024: (64, 192), 2048: (64, 192), 2752: (64, 192), 4096: (64, 192)},
    # Ergo K4/empty-K5 MUL1 TP6 compact width 768 (appended after existing
    # width-768 peers so GLM/other fallback lookups remain unchanged): keep
    # N128 at adverse m1024 (N192 loses ~6.06% uniform: 7.9466 -> 8.4278 ms)
    # and measured controls at m256 (all-640 N128 6.1795 vs N192 6.4397) and
    # m2048 (uniform tie 11.7398 vs 11.7368); take firm N192 wins at m2752
    # (14.9955/15.0115 -> 14.332/14.442) and m4096 (19.7761/20.0246 ->
    # 19.1403/19.3848).
    ('ergo', 768): {256: (64, 128), 1024: (64, 128), 2048: (64, 128), 2752: (64, 192), 4096: (64, 192)},

}
def compact_warp_specialized(geometry: str, role: str, width: int, capacity: int) -> bool:
    """Compact two-tier prefill shares the ordinary WS execution class."""
    return role == 'spark' and capacity > 128


def compact_ws_export(geometry: str, role: str, width: int, capacity: int,
                      bits: list[int]) -> bool:
    return (len(bits) == 2 and MUL1_K2P5 not in bits
            and compact_warp_specialized(geometry, role, width, capacity))


def compact_ws_cell(geometry: str, width: int, capacity: int) -> tuple[int, int]:
    cells = COMPACT_WS_CELLS.get((geometry, width))
    if cells:
        return cells[min(cells, key=lambda c: abs(c - capacity))]
    # A same-width measured recipe is preferable to a geometry-specific guess.
    peers = [cells for (g, w), cells in COMPACT_WS_CELLS.items() if w == width]
    if peers:
        cells = peers[0]
        return cells[min(cells, key=lambda c: abs(c - capacity))]
    return (32 if capacity <= 256 else 64, 128)


def compact_ws_route_block(geometry: str, role: str, width: int, capacity: int) -> int | None:
    return (compact_ws_cell(geometry, width, capacity)[0]
            if compact_warp_specialized(geometry, role, width, capacity) else None)


def compact_ws_tile(geometry: str, role: str, width: int, capacity: int) -> tuple[int, ...] | None:
    if not compact_warp_specialized(geometry, role, width, capacity):
        return None
    n = compact_ws_cell(geometry, width, capacity)[1]
    return (64, n, 64, 256)


# Warp-specialized tile (fc1_k, fc1_n, fc2_k, fc2_n) of widths that are odd
# multiples of 128 and multiples of 192 (GLM 5.3 TP6 width 384).
TILE_384 = (64, 192, 64, 256)
# Compact singleton recipes use N128 or measured N192 cells. Merged
# programs qualify N192 separately, including masked H128 tails.
TILE_384_COMPACT = (64, 128, 64, 256)
TILE_384_COMPACT_N192 = (64, 192, 64, 256)


def wire_input(geometry: str, role: str, width: int, capacity: int, *,
               compact: bool = False) -> bool:
    """Whether a warp-specialized export reads the FP8 E4M3 + UE8M0 K32 wire
    rows itself (the worker then skips its BF16 decode pass and FC1 gathers
    half the bytes). Bit-identical. One of the GLM 5.3 GB10 changes below.
    GB10 (dodo), GLM 5.3 K4/K5 tiers, layer 40 slices, random top-8 routes,
    kernel + top-k sum, median of 3 interleaved runs, ms (m2752 / m4096), all
    bit-identical to the static cooperative-order exports, run-to-run exact:
    width 512 14.50 / 15.42 -> 11.07 / 14.33; 384 11.88 / 14.89 -> 9.70 / 13.11
    (with the 192-wide tile); 256 9.04 / 10.15 -> 7.34 / 9.36. Four input
    stages instead of three lose 0.2-0.8 ms at every width on K4/K5. Measured on
    GLM 5.3 only: GLM 5.3 Flash and V4 Pro keep the former exports until measured.

    SM120 RTX PRO 6000, 2026-10-24, width1024 m256: cooperative 1737.66 us
    -> wire/stage3/dynamic 1516.48 us (1.146x random, 1.204x median paired
    across 72 histograms), conditions in `warp_specialized`. At m1024 wire
    loses on random (0.927x); wider coordinator profiles keep BF16 input.
    """
    if compact:
        return False
    if role == 'coordinator':
        cell = coordinator_ws_cell(geometry, role, width, capacity)
        return bool(cell and cell.get('wire'))
    if role == 'spark' and width in (384, 640) and capacity in (2048, 2752):
        return False
    return geometry == 'glm' and warp_specialized(geometry, role, width, capacity)


def ws_input_stages(geometry: str, role: str, width: int, capacity: int, *,
                    compact: bool = False) -> int | None:
    """Input-row ring depth of the Spark warp-specialized exports: GB10 gathers
    the routed rows from LPDDR5X at high latency, and four stages (the ring the
    weight ring of 256-wide 4-bit tiles leaves room for) hide it; with K4/K5
    tiers three stages measure faster than four (see `wire_input`). Bit-identical.
    Compact widths keep the resolved default: wire input loses at width 384
    (see `compact_warp_specialized`), so its stages stay off too.
    """
    if compact:
        return None
    if role == 'coordinator':
        cell = coordinator_ws_cell(geometry, role, width, capacity)
        return cell.get('stages') if cell else None
    return 3 if wire_input(geometry, role, width, capacity) else None


def ws_dynamic_tiles(geometry: str, role: str, width: int, capacity: int, *,
                     compact: bool = False) -> bool:
    """Whether Spark warp-specialized exports claim tiles dynamically. With the
    static round-robin an expert's route blocks start on different CTAs at
    different times and each streams the expert's weights from LPDDR5X (ncu,
    width 512 m2752: FC1 fills 1761 MB of LPDDR5X for 805 MB of weights).
    Bit-identical; the largest of the GLM 5.3 GB10 gains (see `wire_input`).
    Compact width 384 takes them at every qualified capacity: m4096
    13.89 -> 12.94 ms, m2752 10.07 -> 9.53, m1024 5.16 -> 4.99, and m256 ties
    its static arm at 3.81 (see `compact_warp_specialized`).
    """
    if compact:
        return compact_warp_specialized(geometry, role, width, capacity)
    if role == 'coordinator':
        cell = coordinator_ws_cell(geometry, role, width, capacity)
        return bool(cell and cell.get('dynamic'))
    if (cell := spark_ws_cell(geometry, role, width, capacity)) is not None:
        return cell['dynamic']
    if (role == 'spark' and capacity in (2048, 2752)
            and (geometry in LING33_EXPERTS
                 or (geometry == 'glm' and width in (384, 640))
                 or (geometry == 'glmf' and width in (256, 384, 512, 640, 768, 1024)))):
        return True
    return wire_input(geometry, role, width, capacity)


def ws_tile(geometry: str, role: str, width: int, capacity: int, *,
            compact: bool = False) -> tuple[int, ...] | None:
    """Warp-specialized tile for widths that are odd multiples of 128, which
    the B12x policy gives 128-wide tiles on both stages (four consumer warps).
    Bit-identical (the N tiling does not change any accumulation). Width 384
    (GLM 5.3 TP6 ranks 0-3) takes 192-wide FC1 tiles: m4096 14.89 -> 12.8 ms.
    Compact ownership keeps FC1 at 128 except in the measured cells where the
    192-wide tile wins from m1024 up (`compact_ws_tile`), and widens FC2 over
    the unchanged hidden size.
    """
    if compact:
        return compact_ws_tile(geometry, role, width, capacity)
    if role == 'coordinator':
        cell = coordinator_ws_cell(geometry, role, width, capacity)
        return cell.get('tile') if cell else None
    if (cell := spark_ws_cell(geometry, role, width, capacity)) is not None:
        return cell['tile']
    if ((geometry, role, width) == ('glmf', 'spark', 384)
            and capacity in (2048, 2752)):
        return TILE_384
    if ((geometry, role, width) == ('glmf', 'spark', 640)
            and capacity in (2048, 2752)):
        return TILE_RTX_MIXED
    # GB10 w640: FC2 N256 wins 2.2-5.0% at m1024..m4096; FC1 stays N128.
    if ((geometry, role, width) == ('glm', 'spark', 640)
            and capacity in (1024, 2048, 2752, 4096)):
        return TILE_RTX_MIXED
    if (geometry != 'glm' or not warp_specialized(geometry, role, width, capacity)
            or width % 256 != 128 or width % 192):
        return None
    return TILE_384


def ws_tiling_options(geometry: str, role: str, profile: str, width: int, capacity: int,
                      bits: tuple[int, ...] | list[int], codebook: str, compute: tuple[int, int] | None, *,
                      compact: bool = False, requested: tuple[int, ...] | None = None) -> dict:
    # HY Flash selects the nearest fitting ordinary export. The SM121 m4096
    # cell serves 2753..4096-row units; smaller units have separate exports.
    if (geometry == 'hy4f' and role == 'spark' and profile == 'tp4-width384'
            and capacity == 4096 and compute == (12, 1) and codebook == 'mul1'
            and tuple(bits) == (4, 5) and not compact):
        return {'tile': requested or (64, 192, 64, 256), 'ws_dynamic_tiles': True}
    options = {}
    if ws_dynamic_tiles(geometry, role, width, capacity, compact=compact):
        options['ws_dynamic_tiles'] = True
    tile = requested or ws_tile(geometry, role, width, capacity, compact=compact)
    if tile is not None:
        options['tile'] = tile
    return options


# Decode capacities ship the tile m1 ships. B12x's mixed-Trellis planner widens
# the tile of 10..32-row batches to (128,128,128,128) (`_projection_mixed_tile_config`
# with no direct top-k routes, which no packaged EXL3 geometry uses). The tile is
# part of the reduction signature a decode plan admits, so a widened decode export
# can never be selected: rows in its range fall through to the next capacity, and
# the export ships as dead weight (#309, #887). Re-exporting it with the canonical
# tile makes m16 selectable for both V4.1 backbone and V4.1 dSpark MTP.
DECODE_TILE_PIN = ('v41', 'v41_dspark', 'nemochonk_nano', 'nemochonk_flash')


def decode_tile(geometry: str, width: int, capacity: int) -> tuple[int, ...] | None:
    """Canonical m1 tile for a decode capacity the B12x planner would widen.

    The canonical tile is the planner's own prefill/default answer at this width,
    which is what m1 and every capacity above the widened window already compile:
    tile_n is 256 when both the rank's intermediate width and the geometry's hidden
    size are whole 256 tiles, 128 otherwise.
    """
    if not 10 <= capacity <= 32 or geometry not in DECODE_TILE_PIN:
        return None
    tile_n = 256 if width % 256 == 0 and GEOMETRIES[geometry][0] % 256 == 0 else 128
    return (64, tile_n, 64, tile_n)


# SM120 persistent MUL1 routed decode (#912 Stage 1): V4.1 backbone (25, 3) already
# auto-dispatches to W4A16MixedTrellisV41Mul1SM120Decode in SparkInfer; Stage 1 admits
# V4.1 dSpark MTP (3, 4) across SM120 coordinator decode capacities (<=128, rtx-tp1 & rtx-tp2).
SM120_MUL1_ROUTED_DECODE_GEOMETRIES = frozenset({('v41_dspark', (3, 4))})


def mul1_routed_decode_export(
    geometry: str,
    role: str,
    codebook: str,
    bits,
    compact: bool,
    capacity: int,
    compute: tuple[int, int] | None,
) -> bool:
    """Whether a decode capacity opts into SM120 persistent MUL1 routed decode (#912)."""
    if (role != 'coordinator' or codebook != 'mul1' or compact
            or capacity > 128 or compute != (12, 0)):
        return False
    if (geometry, tuple(bits)) not in SM120_MUL1_ROUTED_DECODE_GEOMETRIES:
        return False
    return _sparkinfer_capabilities_module().supports_routed_mul1_sm120_decode()


# Decode-schedule variants: a capacity directory m<capacity>-<name> beside the
# default m<capacity>, exported with per-capacity options (bit-identical; the
# worker's --exl3-schedule NAME selects it). gb10 is the DGX Spark schedule of
# the GLM 5.3 Flash TP4 decode capacities (FR-G.7(b)), which the worker runs as
# m1 for one row and m80 for 2-80 rows: the b12x gb10 decode schedule (weight
# words staged L2 evict-first), and at m80 64x128 tiles at two CTAs per SM (the
# same K partition, so the same bits; it hides one CTA's tile start behind the
# other's stream). Measured on GB10, one TP4 rank slice, uniform top-8 routes,
# fastest call against the default export (b12x
# benchmarks/benchmark_glmf_decode_schedule.py, 5 rounds): 1 row (m1) 1.071x;
# 2 / 4 / 8 / 16 / 32 / 64 / 80 rows (m80) 1.112x / 1.057x / 1.032x / 1.031x /
# 1.026x / 1.020x / 1.014x. At m1 the narrow tile measured 1.053x, below 1.071x.
DECODE_SCHEDULES = {
    'gb10': {'geometry': 'glmf', 'profiles': ('tp4-',),
             'capacities': {1: {'decode_schedule': 'gb10'},
                            80: {'decode_schedule': 'gb10', 'tile': (64, 128, 64, 128),
                                 'blocks_per_sm': 2}}},
}


PURE_EVICT_FIRST = 'l2=2,pf1=0,pf2=0,pdl=1'


# The opt-in INT8 decode siblings `m<c>-a8-decode` of a FITQ package (#1057, #1105), at the kernel's own
# capacities. Never `m<c>-a8`: that suffix is the prefill sibling of a capacity above 128 rows.
A8_DECODE_SCHEDULE = 'a8-decode'
# Opt-in ragged per-expert intermediate-width sibling suffixes (#1537) of a FITQ 2.0 slot package.
RAGGED_SCHEDULE = 'ragged'
A8_RAGGED_SCHEDULE = 'a8-ragged'
A8_DECODE_RAGGED_SCHEDULE = f'{A8_DECODE_SCHEDULE}-ragged'


def supports_a8_decode(geometry: str, role: str, bits) -> bool:
    """Native INT8 programs for one rank. The slot decode kernel runs ungated experts too, on both roles."""
    return (geometry in FITQ_SLOT_A8_DECODE_GEOMETRIES.get(role, ())
            and fitq_slot_class('fitq', bits) is not None)


def a8_decode_contract(manifest: dict, variant: dict, meta: dict) -> bool:
    """Packed routes of 8 rows, FP32 row scales, the A16 decode's FC2 rows and a role-specific top-k sum."""
    target = FITQ_A8_DECODE_TARGETS.get(manifest['role'])
    if target is None:
        return False
    compute, reply = target
    ragged = bool(meta.get('ragged', False))
    if manifest.get('mul1_a8_decode') is True:
        if (ragged or manifest.get('geometry') != 'v41' or meta.get('codebook') != 'mul1'
                or 'exl3_slots' not in meta or 'fitq_abi' in meta):
            return False
    elif (meta.get('codebook') != 'fitq' or meta.get('fitq_abi') != 1
          or not supports_a8_decode(manifest['geometry'], manifest['role'], meta['bits'])):
        return False
    expected_schedule = A8_DECODE_RAGGED_SCHEDULE if ragged else A8_DECODE_SCHEDULE
    return (meta.get('a8_decode') is True and variant.get('schedule') == expected_schedule
            and meta.get('activations') == 'a8'
            and meta.get('compute') == list(compute) and meta.get('output_dtype') == reply
            and meta['capacity'] in FITQ_A8_DECODE_CAPACITIES
            and meta.get('decode_capacity') is True
            and meta.get('direct') is False
            and meta.get('requires_route_preparation') is True and 'route_block' not in meta
            and not any(meta.get(key) for key in ('warp_specialized', 'token_major_rotation', 'row_addresses',
                                                  'fitq_ws_a8', 'a8_form', 'decode_schedule'))
            and meta.get('input_format', 'bf16') == 'bf16' and meta.get('descriptor_rows', 3) == 3)


# The SM120 decode programs `m<c>-c6` of a slot package (#1053): the dedicated 16-bit kernel, for gated experts and
# up to 80 rows. It has no body for fq2p5 and fq3p5, so `m<c>` is the generic kernel at every capacity. Class X has no
# C6 program.
SLOT_C6_SCHEDULE = 'c6'
SLOT_C6_MAX_ROWS = 80
SLOT_C6_CLASSES = ('M',)


def slot_exports(geometry: str, role: str, width: int, slot_class: str, capacities, *,
                 a8_decode: bool = False, ragged: bool = False) -> list[tuple[int, str | None, dict]]:
    """(capacity, schedule, export options) of every program a slot package holds for one rank width (#1053).

    Native menus select A16 alone. MUL1 with a8_decode adds only INT8 siblings to two-tier programs. For ordinary FITQ slots,
    every capacity has a 16-bit program: the generic decode kernel up to 128 rows, the warp-specialized prefill kernel
    above, which also has an INT8 prefill program. INT8 decode is selected independently for the
    coordinator and Spark packages (#1057, #1105). All decode programs of a layout use one
    tile, so that all of them reduce alike.

    When ``ragged=True`` (#1537, FITQ 2.0 only), each supported path also emits its ragged sibling (generic A16 decode
    with 128-neuron FC1 N tiles and no C6, A16 prefill, A8 prefill, and A8 decode when enabled).

    A geometry in FITQ_SLOT_ONLY_GEOMETRIES runs INT8 only: it always has INT8 decode, and no 16-bit program."""
    native = slot_class in EXL3_SLOT_MENUS
    if ragged and native:
        raise ValueError('ragged slot exports (#1537) are supported for FITQ 2.0 slot classes only')
    int8_only = not native and geometry in FITQ_SLOT_ONLY_GEOMETRIES
    hidden = GEOMETRIES[geometry][0]
    ungated = activation(geometry) in UNGATED_ACTIVATIONS
    shared = dict(slot_class=slot_class, hidden=hidden, swiglu_limit=swiglu_limit(geometry))
    if activation(geometry) != 'silu':
        shared['activation'] = activation(geometry)
    tile_n = 256 if width % 256 == 0 and hidden % 256 == 0 else 128
    decode_tile_ = {'tile': (64, tile_n, 64, tile_n)}
    ragged_a16_decode_tile_ = {'tile': (64, 128, 64, 128)}
    if native and a8_decode:
        # Keep the ordinary two-tier programs. Only the decode siblings use slots.
        if slot_class != 'mul1' or geometry != 'v41' or role not in FITQ_A8_DECODE_TARGETS:
            return []
        return [(capacity, A8_DECODE_SCHEDULE, {**shared, **decode_tile_, 'path': 'a8_decode'})
                for capacity in FITQ_A8_DECODE_CAPACITIES]
    exports = []
    for capacity in capacities:
        if capacity <= 128:
            exports.append((capacity, None, {**shared, **decode_tile_, 'path': 'a16_decode', 'slot_kernel': 'generic'}))
            if (role == 'coordinator' and geometry not in LING33_EXPERTS
                    and not ungated and capacity <= SLOT_C6_MAX_ROWS
                    and slot_class in SLOT_C6_CLASSES):
                exports.append((capacity, SLOT_C6_SCHEDULE,
                                {**shared, **decode_tile_, 'path': 'a16_decode', 'slot_kernel': 'c6'}))
            if ragged:
                exports.append((capacity, RAGGED_SCHEDULE,
                                {**shared, **ragged_a16_decode_tile_, 'path': 'a16_decode',
                                 'slot_kernel': 'generic', 'ragged': True}))
            continue
        if native:
            exports.append((capacity, None, {**shared, 'path': 'a16_prefill', 'ws_dynamic_tiles': role == 'coordinator'}))
            continue
        # Dynamic tile claims on the coordinator, the Spark cell's tile and claims otherwise.
        tiling = ({'ws_dynamic_tiles': True} if role == 'coordinator'
                  else ws_tiling_options(geometry, role, '', width, capacity, (), 'fitq', None))
        exports.append((capacity, None, {**shared, **tiling, 'path': 'a16_prefill'}))
        # The Sparks' gated programs share one FC1 row between gate and up. Ungated experts have one projection, and
        # the kernel refuses the shared row for them.
        a8_prefill_opts = {**shared, **tiling, 'ws_dynamic_tiles': True, 'path': 'a8_prefill',
                           **({'shared_fc1_rotation': True} if role == 'spark' and not ungated else {})}
        exports.append((capacity, 'a8', a8_prefill_opts))
        if ragged:
            exports.append((capacity, RAGGED_SCHEDULE, {**shared, **tiling, 'path': 'a16_prefill', 'ragged': True}))
            exports.append((capacity, A8_RAGGED_SCHEDULE, {**a8_prefill_opts, 'ragged': True}))
    if (a8_decode or int8_only) and geometry in FITQ_SLOT_A8_DECODE_GEOMETRIES.get(role, ()):
        exports += [(capacity, A8_DECODE_SCHEDULE, {**shared, **decode_tile_, 'path': 'a8_decode'})
                    for capacity in FITQ_A8_DECODE_CAPACITIES]
        if ragged:
            exports += [(capacity, A8_DECODE_RAGGED_SCHEDULE,
                         {**shared, **decode_tile_, 'path': 'a8_decode', 'ragged': True})
                        for capacity in FITQ_A8_DECODE_CAPACITIES]
    if int8_only:
        exports = [export for export in exports if export[2]['path'].startswith('a8_')]
    return exports


def check_slot_variant(manifest: dict, variant: dict, meta: dict, slot_class: str) -> None:
    """One program of a slot package: every value the engine and the planner read from its record is the one
    `slot_exports` asks for, or the pinned kernel's own (its code menu)."""
    def refuse(what: str):
        name = slot_class.upper() if slot_class in EXL3_SLOT_MENUS else 'FITQ 2.0'
        raise ValueError(f"EXL3 invalid {name} slot program ({what}): {variant['directory']}")

    geometry, role = manifest['geometry'], manifest['role']
    capacity, schedule, width = meta['capacity'], variant.get('schedule'), meta['intermediate']
    package_ragged = bool(manifest.get('fitq_ragged', False))
    options = next((options for *name, options in slot_exports(
        geometry, role, width, slot_class, [capacity],
        a8_decode=schedule in (A8_DECODE_SCHEDULE, A8_DECODE_RAGGED_SCHEDULE),
        ragged=package_ragged)
        if name == [capacity, schedule]), None)
    if options is None:
        refuse('no such program')
    path, kernel = options['path'], options.get('slot_kernel')
    ragged = bool(options.get('ragged', False))
    spark, prefill, int8_prefill = role == 'spark', path.endswith('_prefill'), path == 'a8_prefill'
    if slot_class in EXL3_SLOT_MENUS:
        bits = list(EXL3_SLOT_MENUS[slot_class])
        if meta.get('exl3_slots') != dict(abi_version=1, slot_count=4, slot_class=slot_class,
                                         menu=bits, tile_order='input_major', path=path,
                                         **({'kernel': kernel} if kernel else {})):
            refuse('exl3_slots record')
        profile_codebook = slot_class
    else:
        bits = list(FITQ_SLOT_CLASSES[slot_class])
        menu, mask = _sparkinfer_capabilities_module().routed_fitq2_slot_menus()[path, kernel][slot_class]
        if meta.get('fitq2_slots') != dict(
                abi_version=1, slot_count=4, slot_class=slot_class, menu=menu, fitq_code_menu=mask,
                tile_order='input_major', path=path, **({'kernel': kernel} if kernel else {})):
            refuse('fitq2_slots record')
        profile_codebook = 'fitq'
    experts, topk, dtype = next((entry[2:5] for entry in profiles_for_role(role, geometry, codebook=profile_codebook)
                                 if variant['directory'].rsplit('/', 1)[0] in entry[5]), (None,) * 3)
    form = dict(bits=bits, experts=experts, top_k=topk, output_dtype=dtype,
                compute=[12, 1] if spark else [12, 0],
                direct=False, requires_route_preparation=True, decode_capacity=not prefill,
                swiglu_limit=swiglu_limit(geometry))
    if slot_class not in EXL3_SLOT_MENUS:
        form.update(fitq2_routed_layout='option_c_input_major', fitq_abi=1)
    # Keys the exporter leaves out at their default.
    defaults = dict(warp_specialized=(prefill, False), route_block=(64 if prefill else 8, 8),
                    ws_dynamic_tiles=(options.get('ws_dynamic_tiles', False), False),
                    activation=(activation(geometry), 'silu'), activations=('a8' if path.startswith('a8_') else 'a16', 'a16'),
                    a8_decode=(path == 'a8_decode', False), input_format=('bf16', 'bf16'),
                    descriptor_bits=(10 if meta['experts'] > 512 else 9, 9),
                    ragged=(ragged, False))
    wrong = [key for key, value in form.items() if meta.get(key) != value]
    wrong += [key for key, (value, default) in defaults.items() if meta.get(key, default) != value]
    wrong += ['tile'] if 'tile' in options and meta.get('tile') != list(options['tile']) else []
    wrong += [key for key in ('row_addresses', 'token_major_rotation', 'decode_schedule', 'a8_form',
                              'fc2_dtype', 'mul1_routed_decode', 'header_core', 'header_sum',
                              'segment_geometry') if meta.get(key)]
    if wrong:
        refuse(', '.join(wrong))
    objects = [(entry.get('label'), entry.get('pointer_slots'), entry.get('scalar_slots'))
               for entry in meta.get('objects') or []]
    if objects != [(label, *arguments) for label, arguments in zip(
            EXL3_OBJECTS, fitq_slot_arguments(int8_prefill, ragged=ragged))]:
        refuse('program arguments')
    contract = meta.get('fitq_ws_a8')
    if (contract is not None) != int8_prefill:
        refuse('fitq_ws_a8')
    if int8_prefill:
        # As the engine's `fitq_ws_a8::Contract::validate`: the core reduces into the workspace, after its counters,
        # or (Spark) finalizes into the FC2 rows. 16-byte rows of packed INT8 and one FP16 scale for every 16 values.
        # Three forms: the cards' separate FC1 rows with a separate sum, the Sparks' shared FC1 row of gated experts,
        # and the Sparks' separate rows of ungated experts; both Spark forms finalize in the core.
        workspace = (meta.get('buffers') or {}).get('workspace', {})
        words, tokens = contract.get('workspace_words'), contract.get('tok_exp_off')
        shared_row = bool(options.get('shared_fc1_rotation'))
        wanted = dict(schedule='fused', accum_bits=32, prerotate=True, prefill_only=True, zero_initialized=True,
                      exclusive_owner=True, in_kernel_finalize=spark, activated_stride_bytes=(width + width // 16 + 15) & ~15,
                      sum_input=dict(buffer='fc2', offset_bytes=0) if spark else dict(buffer='workspace', offset_bytes=1536))
        if (any(contract.get(key) != value for key, value in wanted.items())
                or (bool(contract.get('shared_fc1_rotation')), bool(contract.get('broadcast_suh'))) != (shared_row, not shared_row)
                or not isinstance(words, int) or not isinstance(tokens, int) or not 1536 <= tokens < words * 4
                or (workspace.get('bytes'), workspace.get('dtype'), workspace.get('allocation'),
                    workspace.get('zero_on_create')) != (words * 4, 'torch.int32', 'workspace', True)):
            refuse('fitq_ws_a8')


# Offline Duel A only. Never name these m<c>-a8: that suffix enables automatic
# prefill selection in the RTX placement reader. Ling has a separate exporter.
MUL1_A8_QUALIFICATION = 'qualify-int8'
MUL1_A8_NATIVE_PAIRS = {
    'glmf': ((3, 4),),
    'hy4f': ((4, 5),),
    'hy4': ((4, 5),),
    'ernie55f': ((4, 5),),
    'qwen4moe': ((2, 3), (4, 5)),
}


def check_mul1_a8_qualification(geometry, role, codebook, bits, capacities):
    if (role != 'coordinator' or codebook != 'mul1' or not isinstance(bits, (list, tuple))
            or tuple(bits) not in MUL1_A8_NATIVE_PAIRS.get(geometry, ())
            or not isinstance(capacities, list) or not all(type(c) is int and 1 <= c <= 4096 for c in capacities)
            or not any(c > 128 for c in capacities)):
        raise ValueError('MUL1 A8 qualification requires native SM120 coordinator prefill profiles')


def check_mul1_fc2(meta: dict, directory: str) -> None:
    # Both arms reuse rotation_gate for one FP16 row per token/expert route.
    # Packed route table padding does not contribute to the FC2 extent.
    rows, hidden = meta['capacity'] * meta['top_k'], meta['hidden']
    buffers = meta.get('buffers')
    for name in ('rotation_gate', 'fc2'):
        spec = buffers.get(name) if isinstance(buffers, dict) else None
        if (not isinstance(spec, dict) or spec.get('allocation') != 'rotation_gate'
                or spec.get('dtype') != 'torch.float16' or spec.get('zero_on_create') is not False
                or spec.get('shape') != [rows, hidden] or spec.get('bytes') != rows * hidden * 2):
            raise ValueError(f'EXL3 MUL1 A8 requires FP16 FC2 rows in rotation_gate: {directory}/{name}')
    objects = meta['objects']
    if (not isinstance(objects, list) or len(objects) != 2
            or not all(isinstance(obj, dict) and isinstance(obj.get('pointer_slots'), list) for obj in objects)):
        raise ValueError(f'EXL3 MUL1 A8 requires FC2 core and sum pointers: {directory}')
    core, reduction = objects
    slots = set(core['pointer_slots']) | set(core.get('scalar_slots', ()))
    if ('fc2' not in core['pointer_slots'] or not {'fc2_ptr', 'output_ptr'} <= set(reduction['pointer_slots'])
            or slots & {'output_ptr', 'down_svh_ptr', 'accum_shift'}):
        raise ValueError(f'EXL3 MUL1 A8 requires a separate FC2 sum: {directory}')


MUL1_A8_PROFILES = {
    ('glmf', 'coordinator'): (MUL1_A8_NATIVE_PAIRS['glmf'], (1024, 2048)),
    ('qwen4moe', 'coordinator'): (MUL1_A8_NATIVE_PAIRS['qwen4moe'], (256, 512)),
    # Qwen4 MoE K2/K3 has no Spark layouts.
    ('qwen4moe', 'spark'): (((4, 5),), (128, 256, 512)),
}


def mul1_a8_export(geometry: str, codebook: str, bits, compact: bool, width: int, capacity: int, *, role: str) -> bool:
    """Native routed INT8 prefill siblings. GLM Flash and Qwen4 MoE are opt-in (#912)."""
    if profile := MUL1_A8_PROFILES.get((geometry, role)):
        pairs, widths = profile
        return (codebook == 'mul1' and tuple(bits) in pairs
                and not compact and width in widths and capacity > 128)
    return (geometry in MUL1_K2P5_GEOMETRIES and mul1_k2p5(codebook, bits) and not compact
            and width in MUL1_K2P5_WS_WIDTHS and capacity > 128)


def mul1_a8_options(options: dict, *, geometry: str, role: str, width: int, capacity: int) -> dict:
    """Export options of the MUL1 `m<c>-a8` sibling of an export with `options`: the same geometry with INT8
    activations on the warp-specialized kernel, also where the A16 export is a cooperative one."""
    options = {**options, 'activations': 'a8', 'warp_specialized': True,
               'route_block': ws_route_block(geometry, role, width, capacity)}
    if ws_dynamic_tiles(geometry, role, width, capacity):
        options['ws_dynamic_tiles'] = True
    if 'tile' not in options and (tile := ws_tile(geometry, role, width, capacity)) is not None:
        options['tile'] = tile
    return options


# Decode tile/occupancy of the Spark TP6 cells measured in the S4 selection
# audit. GB10, one TP6 rank slice, real expert count and random top-k routes,
# the shipping K4/empty-second-tier layout, two layers, three alternating
# rounds of 20 replays, rows 1..80, bit-identical output at every screened row.
# The b12x gb10 m80 recipe -- 64x128 tiles at two CTAs per SM plus the pure
# evict-first L2 hint -- beats the cooperative default at both capacities the
# worker uses (m1 for one row, m80 for 2-80 rows). ms default -> recipe
# (ratio, rows 1 and 80): ML4 w1024 0.174/4.831 -> 0.168/4.693 (1.036/1.029x,
# 1.071x at two rows); Muse w768 0.180/4.582 -> 0.170/4.538 (1.056/1.010x,
# the hint alone 1.015x at eighty rows); Muse compact w768 0.189/4.814 ->
# 0.162/4.605 (1.164/1.045x); Step-5 w256 0.073/2.181 -> 0.057/2.064
# (1.279/1.057x). The hint alone is 1.015..1.059x. Muse w640 needs a 128-wide
# tile (its 640-row FC1 projection cannot split into 256-wide N tiles), keeps
# it, and gains 1.090/1.040x from the occupancy and hint (0.159/3.975 ->
# 0.146/3.824 ms).
SPARK_DECODE_CELLS = {
    ('ml4', 'tp6-width1024', (4, 5)): dict(decode_schedule=PURE_EVICT_FIRST,
                                          tile=(64, 128, 64, 128), blocks_per_sm=2),
    ('muse', 'tp6-width768', (4, 5)): dict(decode_schedule=PURE_EVICT_FIRST,
                                          tile=(64, 128, 64, 128), blocks_per_sm=2),
    ('muse', 'tp6-width640', (4, 5)): dict(decode_schedule=PURE_EVICT_FIRST,
                                          tile=(64, 128, 64, 128), blocks_per_sm=2),
    ('muse', 'tp6-compact-width768', (4, 5)): dict(decode_schedule=PURE_EVICT_FIRST,
                                                  tile=(64, 128, 64, 128), blocks_per_sm=2),
    ('step5', 'tp6-width256', (4, 6)): dict(decode_schedule=PURE_EVICT_FIRST,
                                           tile=(64, 128, 64, 128), blocks_per_sm=2),
    ('ergo', 'tp6-compact-width768', (4, 5)): dict(decode_schedule=PURE_EVICT_FIRST,
                                                   tile=(64, 128, 64, 128), blocks_per_sm=2),
}


def spark_decode_cell(geometry: str, role: str, profile: str, capacity: int,
                      bits: list[int], *, codebook: str = 'mcg', compute: tuple[int, int] = (12, 1)) -> dict | None:
    """Return the static Spark recipe. None retains the control."""
    valid_capacities = (1, 16, 80, 128) if geometry == 'ergo' else (1, 80, 128)
    if role != 'spark' or capacity not in valid_capacities:
        return None
    # ML4 TP5 compact qualification uses the TP6 decode schedule only
    # at the K4 singleton and packed capacities. Keep m128 cooperative.
    if (geometry, profile, tuple(bits)) == ('ml4', 'tp5-compact-width1280', (4, 5)):
        if capacity not in (1, 80) or codebook != 'mcg' or compute != (12, 1):
            return None
        # Earlier pins silently accept two blocks on the cooperative kernel.
        if not _sparkinfer_capabilities_module().supports_ml4_compact_sm121():
            return None
        profile = 'tp6-width1024'
    return SPARK_DECODE_CELLS.get((geometry, profile, tuple(bits)))


def default_decode_schedule(geometry: str, role: str, profile: str,
                            capacity: int, bits: list[int], *, codebook: str = 'mcg',
                            compute: tuple[int, int] = (12, 1)) -> str | None:
    """Select the pure streaming hint by static package profile.

    GB10, default/control/hint, three alternating rounds, rows 1..80: GLM
    compact TP6 1.054..1.123x (control .997..1.002); Flash TP4 1.027..1.082x
    (.997..1.001); Qwen compact TP4 1.003..1.094x (1.000..1.004); Kimi TP6
    1.020..1.107x (.991..1.004). Compact m16 rows 2/4/8/16: GLM
    1.067..1.119x (.995..1.003), Qwen 1.019..1.083x (.989..1.002).
    RTX TP2 m1/m80: Flash median 1.015..1.144x (control .995..1.016),
    GLM median 1.014..1.037x (.999..1.005), finite normalized fixtures.
    Those hint-only arms leave tiles, occupancy and arithmetic unchanged. The
    Spark TP6 cells of the S4 selection audit (`SPARK_DECODE_CELLS`) also pin
    their tile and occupancy, so this reports their hint too.
    """
    measured = {
        ('glm', 'tp6-compact-width384', (4, 5)),
        ('glmf', 'tp4-width512', (3, 4)),
        ('qwen4', 'tp4-compact-width256', (4, 5)),
        ('kimik3', 'tp6-width512', (2, 3)),
    }
    identity = (geometry, profile, tuple(bits))
    measured_m16 = {('glm', 'tp6-compact-width384', (4, 5)),
                    ('qwen4', 'tp4-compact-width256', (4, 5))}
    if role == 'spark' and ((capacity in (1, 80) and identity in measured)
                            or (capacity == 16 and identity in measured_m16)):
        return PURE_EVICT_FIRST
    measured_rtx = {('glm', 'rtx-tp2', (4, 5)), ('glmf', 'rtx-tp2', (3, 4))}
    if role == 'coordinator' and capacity in (1, 80) and identity in measured_rtx:
        return PURE_EVICT_FIRST
    if (cell := spark_decode_cell(geometry, role, profile, capacity, bits, codebook=codebook, compute=compute)) is not None:
        return cell['decode_schedule']
    return None


def decode_schedule_variants(geometry: str, role: str, profile: str,
                             capacity: int) -> list[tuple[str, dict]]:
    """(name, export options) of every decode-schedule variant of one export."""
    if role != 'spark':
        return []
    return [(name, dict(spec['capacities'][capacity]))
            for name, spec in sorted(DECODE_SCHEDULES.items())
            if spec['geometry'] == geometry and profile.startswith(spec['profiles'])
            and capacity in spec['capacities']]


def package_name(geometry: str, bits: list[int], codebook: str = 'mcg') -> str:
    """Package directory for one tier family and codebook; mirrors the daemon's resolver."""
    if codebook not in CODEBOOKS:
        raise ValueError(f'unsupported EXL3 codebook: {codebook}')
    tag = FITQ_SLOT_TAGS.get(tuple(bits)) or ''.join('2p5' if bit == MUL1_K2P5 else str(bit) for bit in bits)
    suffix = '' if codebook == 'mcg' else f'-{codebook}'
    return f'exl3-{geometry}-k{tag}{suffix}'


def fitq_spark_profiles(geometry: str) -> list[tuple]:
    """FITQ 2.0 Spark profiles from the universal rule (#1505): tp = gcd(N, U), ep = N // tp,
    compiled experts = ceil(E / ep), for every world N in 1..8."""
    _hidden, intermediate, experts, topk = GEOMETRIES[geometry]
    output = 'fp32' if geometry in FP32_REPLY_GEOMETRIES else 'bf16'
    profiles = []
    for world in FITQ_SPARK_WORLDS:
        ep, _tp, width = fitq_spark_split(world, intermediate)
        compiled_experts = fitq_ep_compiled_experts(experts, ep)
        profiles.append((
            f'tp{world}-width{width}', width, compiled_experts, topk, output,
            [f'tp{world}-rank{rank}' for rank in range(world)],
        ))
    return profiles


def shard_profiles(geometry: str, role: str) -> list[tuple]:
    """Profiles of a routed geometry: whole H128 blocks of the intermediate per
    rank (the first ranks own any extra block, as the Rust loader partitions),
    one export per distinct width shared by the ranks that carry it. TP6 of
    2048 (GLM 5.3, GLM 5.3 Flash): 3, 3, 3, 3, 2, 2 blocks -> tp6-width384
    for ranks 0-3 and tp6-width256 for ranks 4-5 (no padding: each rank runs
    the export of its own width)."""
    _hidden, intermediate, experts, topk = GEOMETRIES[geometry]
    blocks = intermediate // 128
    if role != 'spark':
        profiles = [('rtx-tp1', intermediate, experts, topk, 'fp32', ['rtx-tp1'])]
        if blocks % 2 == 0:
            profiles.append(('rtx-tp2', intermediate // 2, experts, topk, 'fp32', ['rtx-tp2']))
        else:
            # Unequal ranks preserve complete native H128 rotations, with no padding.
            for rank in range(2):
                width = (blocks // 2 + (rank < blocks % 2)) * 128
                name = f'rtx-tp2-rank{rank}'
                profiles.append((name, width, experts, topk, 'fp32', [name]))
        return profiles
    output = 'fp32' if geometry in FP32_REPLY_GEOMETRIES else 'bf16'
    if geometry in LING33_EXPERTS:
        # Ling-3.3 ships FITQ 2.0 slot packages only; every world 1..8 follows the universal rule.
        return fitq_spark_profiles(geometry)
    profiles = []
    # Every transport count with at least one whole rotation block per rank.
    # Qwen's five H128 blocks intentionally exclude TP6.
    worlds = range(1, min(8, blocks) + 1)
    for world in worlds:
        widths: dict[int, list[str]] = {}
        for rank in range(world):
            width = (blocks // world + (rank < blocks % world)) * 128
            widths.setdefault(width, []).append(f'tp{world}-rank{rank}')
        for width, destinations in sorted(widths.items(), reverse=True):
            profiles.append((f'tp{world}-width{width}', width, experts, topk, output, destinations))
    return profiles


def profiles_for_role(role: str, geometry: str = 'dsv4p', *, codebook: str | None = None) -> list[tuple]:
    """(profile, width, experts, top-k, dtype, [layout destinations]) per role.

    V4.1 TP4 uses the exact 640/512 pair-split because I=2304/4 is not a whole number
    of 128-wide Trellis blocks; TP2 (9 blocks/rank), TP3 (6) and TP6 (3)
    split exactly, each compiling one export per capacity shared by its ranks.
    Other geometries derive the same H128 split from their own intermediate.
    FITQ 2.0 Spark profiles follow the universal EP x TP rule across 1..8 Sparks.
    """
    if role == 'spark' and ((codebook == 'fitq' and geometry != 'v41') or geometry in LING33_EXPERTS):
        return fitq_spark_profiles(geometry)
    return shard_profiles(geometry, role)


def build_profiles(role: str, geometry: str, *, all_spark_counts: bool = False,
                   codebook: str | None = None) -> list[tuple]:
    profiles = profiles_for_role(role, geometry, codebook=codebook)
    if role != 'spark' or all_spark_counts or codebook == 'fitq' or geometry in LING33_EXPERTS:
        return profiles
    from spark_packages import package_worlds
    try:
        worlds = set(package_worlds(geometry, 'exl3'))
    except KeyError:
        if geometry in NEMOCHONK_GEOMETRIES:
            blocks = GEOMETRIES[geometry][1] // 128
            worlds = {w for w in range(1, min(8, blocks) + 1) if blocks % w == 0}
        else:
            raise
    return [entry for entry in profiles if int(entry[0].split('-')[0][2:]) in worlds]


def compact_profiles(geometry: str, profiles: list[tuple]) -> list[tuple]:
    """Own-maximum H128 pitch, shared by ranks of selected uneven worlds only."""
    _hidden, intermediate, experts, topk = GEOMETRIES[geometry]
    units = intermediate // 128
    output = 'fp32' if geometry in FP32_REPLY_GEOMETRIES else 'bf16'
    worlds = sorted({int(entry[0].split('-')[0][2:]) for entry in profiles})
    return [(f'tp{world}-compact-width{((units + world - 1) // world) * 128}',
             ((units + world - 1) // world) * 128, experts, topk, output,
             [f'tp{world}-compact-rank{rank}' for rank in range(world)])
            for world in worlds if units % world]


def parse_requested_layouts(values: list[str], role: str, geometry: str = 'dsv4p',
                            companions: list[tuple] = (), *, codebook: str | None = None) -> list[str]:
    """`--require-layout tp3-rank0,tp3-rank1` (repeatable): layouts the package needs.

    Scoped to the role being built: a coordinator cannot produce Spark ranks, so
    asking for one must fail during argument validation instead of after a full
    GPU compile.
    """
    requested: list[str] = []
    known = {layout for _, _, _, _, _, destinations in
             [*profiles_for_role(role, geometry, codebook=codebook), *companions] for layout in destinations}
    for value in values:
        for name in (part.strip() for part in value.split(',')):
            if not name:
                raise ValueError('EXL3 requested layout list has an empty entry')
            if name not in known:
                raise ValueError(f'unknown EXL3 layout requested: {name}')
            if name in requested:
                raise ValueError(f'duplicate EXL3 requested layout: {name}')
            requested.append(name)
    return sorted(requested)


def tile_overrides(values: list[str], capacities: list[int], role: str,
                   geometry: str = 'dsv4p', *, codebook: str | None = None) -> dict[str, dict[int, tuple]]:
    """Parse repeatable `--tile PROFILE=CAPACITIES:FC1_K,FC1_N,FC2_K,FC2_N`.

    Capacity scoping is the point: the pinned B12x policy already picks a wider
    tile only at m16 (verified against `_projection_mixed_tile_config`), so an A/B
    must be able to retarget one capacity without silently flattening the others.
    `CAPACITIES` is `all` or a `+`-joined list of already-selected capacities. The
    tile itself is b12x's own `(fc1_k, fc1_n, fc2_k, fc2_n)` vocabulary and is only
    shape-checked (four integers); the pinned planner decides whether a geometry is
    legal, so its rules are not restated here.
    """
    # Role-scoped for the same reason as --require-layout: an override naming a
    # profile this role does not build would otherwise be accepted and silently
    # ignored, which is a knob that ships looking effective.
    widths = {profile: width for profile, width, *_ in profiles_for_role(role, geometry, codebook=codebook)}
    result: dict[str, dict[int, tuple]] = {}
    for value in values:
        profile, sep, rest = value.partition('=')
        targets, sep2, tiles = rest.partition(':')
        if not sep or not sep2 or profile not in widths:
            raise ValueError(
                f'EXL3 tile override must name a {role} profile as '
                f'PROFILE=CAPACITIES:FC1_K,FC1_N,FC2_K,FC2_N, got: {value} '
                f'(available: {sorted(widths)})')
        if targets == 'all':
            selected = list(capacities)
        else:
            try:
                selected = sorted({int(part) for part in targets.split('+')})
            except ValueError:
                raise ValueError(f'EXL3 tile override capacities must be integers or all: {targets}') from None
            unknown = [c for c in selected if c not in capacities]
            if unknown:
                raise ValueError(
                    f'EXL3 tile override targets capacities that are not packaged: {unknown} '
                    f'(selected: {capacities})')
        try:
            tile = tuple(int(part) for part in tiles.split(','))
        except ValueError:
            raise ValueError(f'EXL3 tile override needs four integers: {tiles}') from None
        if len(tile) != 4 or any(part < 1 for part in tile):
            raise ValueError(f'EXL3 tile override needs four positive tiles: {tiles}')
        overlap = set(result.get(profile, {})) & set(selected)
        if overlap:
            raise ValueError(f'duplicate EXL3 tile override for {profile} at {sorted(overlap)}')
        per_capacity = result.setdefault(profile, {})
        per_capacity.update({capacity: tile for capacity in selected})
    return result


# The native objects of an export.
EXL3_OBJECTS = ('v41_exl3_core', 'v41_exl3_sum')


# `_sparkinfer_capabilities.MUL1_A8_FORM`, restated: package checks never import the source pin.
MUL1_A8_FORM = 'fc2_rows'


def _pinned_sparkinfer_module():
    import _pinned_sparkinfer
    return _pinned_sparkinfer


def _sparkinfer_capabilities_module():
    import _sparkinfer_capabilities
    return _sparkinfer_capabilities


def init_variant_worker():
    """Once per long-lived worker: its own session (so a failure can kill the
    compilers it started) and CPU-only visibility."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.setsid()


def variant_link_commands(args, raw: Path, destination: Path, requires_routes: bool,
                          labels=EXL3_OBJECTS):
    """Existing core/sum and packed-route link recipe, shared by opt-in Ling."""
    commands = [[args.cxx, '-shared', '-fPIC', '-std=c++17',
        f'-I{args.cuda_include}', str(raw / 'v41_exl3_bridge.cc'),
        *(str(raw / f'{label}.o') for label in labels),
        f'-L{args.cuda_libdir}', '-lcudart', f'-L{args.runtime.parent}',
        '-lcute_dsl_runtime', '-Wl,-z,defs',
        '-o', str(destination / 'libcuteafd_exl3.so')]]
    if requires_routes:
        commands.append([args.cxx, '-shared', '-fPIC', '-std=c++17',
            f'-I{args.cuda_include}', str(raw / 'routes/v41_exl3_routes.cc'),
            str(args.cuda_driver), '-Wl,-z,defs',
            '-o', str(destination / 'routes/libv41_exl3_routes.so')])
    return commands


_WORKER_PROGRAM_CACHE = None


def _resolved_link_input(raw_value) -> str:
    text = str(raw_value or '')
    return os.path.realpath(text) if text and os.path.exists(text) else text


def _link_file_digest(path: str, _ec) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    with _ec.paused():
        return _ec.file_digest(path)


def _resolve_library_in_dir(libdir: str, lib_name: str, _ec) -> tuple[str | None, str | None]:
    """Resolve ``-l<lib_name>`` in ``libdir`` (preferring ``.so`` then ``.a`` like ld) and digest it."""
    if not libdir or not os.path.isdir(libdir):
        return None, None
    for suffix in ('.so', '.a'):
        candidate = os.path.join(libdir, f'lib{lib_name}{suffix}')
        if os.path.exists(candidate):
            resolved = os.path.realpath(candidate)
            return resolved, _link_file_digest(resolved, _ec)
    return None, None


_CUDA_HEADER_SUFFIXES = ('.h', '.hpp', '.hh', '.hxx', '.cuh', '.inc', '.inl', '.tcc')


def _is_cuda_header_file(name: str) -> bool:
    """True for C/C++/CUDA header files (including extensionless standard headers like cuda/std/*)."""
    return name.endswith(_CUDA_HEADER_SUFFIXES) or '.' not in name


def _cuda_include_tree_digest(cuda_include: str, _ec) -> str | None:
    """Digest all header files recursively under ``cuda_include`` (covering transitive ``crt/`` headers)."""
    if not cuda_include or not os.path.isdir(cuda_include):
        return None
    hasher = hashlib.sha256()
    seen_dirs: set[tuple[int, int]] = set()
    entries: list[tuple[str, str]] = []
    with _ec.paused():
        for dirpath, dirnames, filenames in os.walk(cuda_include, followlinks=True):
            try:
                st = os.stat(dirpath)
            except OSError:
                dirnames[:] = []
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(key)
            dirnames.sort()
            rel_dir = os.path.relpath(dirpath, cuda_include)
            for name in sorted(filenames):
                if not _is_cuda_header_file(name):
                    continue
                full = os.path.join(dirpath, name)
                if not os.path.isfile(full):
                    continue
                rel = name if rel_dir == '.' else os.path.join(rel_dir, name)
                entries.append((rel, _ec.file_digest(full)))
    for rel, digest in sorted(entries):
        hasher.update(rel.encode('utf-8'))
        hasher.update(b'\0')
        hasher.update(digest.encode('ascii'))
        hasher.update(b'\n')
    return hasher.hexdigest()


def _exl3_link_identity(args, _ec) -> dict:
    with _ec.paused():
        cxx_raw = str(args.cxx)
        has_sep = bool(cxx_raw) and (os.sep in cxx_raw or (os.altsep is not None and os.altsep in cxx_raw))
        cxx_found = cxx_raw if has_sep else shutil.which(cxx_raw)
        cxx = _ec.resolve_compiler_shim(cxx_found or cxx_raw) or _resolved_link_input(cxx_found or cxx_raw)
        runtime = _resolved_link_input(getattr(args, 'runtime', ''))
        runtime_dir = _resolved_link_input(Path(args.runtime).parent) if getattr(args, 'runtime', None) else ''
        cuda_include = _resolved_link_input(getattr(args, 'cuda_include', ''))
        cuda_libdir = _resolved_link_input(getattr(args, 'cuda_libdir', ''))
        cuda_driver = _resolved_link_input(getattr(args, 'cuda_driver', ''))
        cudart_path, cudart_sha256 = _resolve_library_in_dir(cuda_libdir, 'cudart', _ec)
        dsl_rt_path, dsl_rt_sha256 = _resolve_library_in_dir(runtime_dir, 'cute_dsl_runtime', _ec)
        return {
            'cxx': cxx,
            'cxx_sha256': _link_file_digest(cxx, _ec),
            'runtime': runtime,
            'runtime_sha256': _link_file_digest(runtime, _ec),
            'cute_dsl_runtime': dsl_rt_path,
            'cute_dsl_runtime_sha256': dsl_rt_sha256,
            'cuda_include': cuda_include,
            'cuda_include_tree_sha256': _cuda_include_tree_digest(cuda_include, _ec),
            'cuda_libdir': cuda_libdir,
            'cudart': cudart_path,
            'cudart_sha256': cudart_sha256,
            'cuda_driver': cuda_driver,
            'cuda_driver_sha256': _link_file_digest(cuda_driver, _ec),
        }


def _exl3_variant_cache_identity(args, target_compute, width, experts, capacity, topk, dtype, run_options, _ec,
                                 *, link_identity: dict | None = None):
    link = link_identity if link_identity is not None else _exl3_link_identity(args, _ec)
    return {
        'exporter': 'exl3_variant',
        'compute': list(target_compute),
        'bits': list(args.bits),
        'width': width,
        'experts': experts,
        'capacity': capacity,
        'topk': topk,
        'dtype': dtype,
        'options': json.loads(json.dumps(run_options, sort_keys=True)),
        **link,
    }


def _export_variant(args, target_compute, raw, width, experts, capacity, topk, dtype, routing, export_options):
    from export_b12x_exl3_aot import export
    if 'slot_class' in export_options:
        from export_b12x_exl3_aot import export_slots
        options = dict(export_options)
        meta = export_slots(raw, width, experts, capacity, options.pop('slot_class'), options.pop('path'), topk=topk,
                            output_dtype=dtype, **options)
    else:
        meta = export(raw, width, experts, capacity, tuple(args.bits), routing, topk, dtype, **export_options)
    if meta['compute'] != list(target_compute):
        raise ValueError('EXL3 worker exported the wrong compute target')
    return meta


def _compile_exl3_variant(args, target_compute, raw: Path, width, experts, capacity, topk, dtype,
                          routing, export_options):
    """Export, verify, and link one EXL3 variant (tracked recipe for ProgramCache)."""
    meta = _export_variant(args, target_compute, raw, width, experts, capacity, topk, dtype, routing, export_options)
    labels = EXL3_OBJECTS
    if tuple(entry['label'] for entry in meta['objects']) != labels:
        raise ValueError(f'EXL3 export objects must be core and sum: {raw}')
    if 'header_sum' in meta:
        if meta['header_sum']['label'] != 'v41_exl3_headersum':
            raise ValueError('unexpected optional EXL3 header sum')
        labels = (*labels, 'v41_exl3_headersum')
    if 'header_core' in meta:
        if 'header_sum' not in meta or meta['header_core']['label'] != 'v41_exl3_headercore':
            raise ValueError('unexpected optional EXL3 header core')
        labels = (*labels, 'v41_exl3_headercore')
    for label in labels:
        verify_object_target(raw / f'{label}.o', target_compute)
    for command in variant_link_commands(args, raw, raw, meta['requires_route_preparation'], labels):
        subprocess.run(command, check=True)
    runtime_files = ['v41_exl3.json', 'trellis_lut.bin', 'libcuteafd_exl3.so']
    if meta['requires_route_preparation']:
        runtime_files += ['routes/v41_exl3_routes.json', 'routes/libv41_exl3_routes.so']
    for name in runtime_files:
        if name.endswith('.so'):
            verify_object_target(raw / name, target_compute)
    return meta, runtime_files


def _restore_exl3_variant_manifests(raw: Path, cached: dict, target_compute, revision: str):
    meta = json.loads(json.dumps(cached['meta']))
    runtime_files = list(cached['runtime_files'])
    for name in runtime_files:
        if name.endswith('.so'):
            verify_object_target(raw / name, target_compute)
    if meta.get('requires_route_preparation'):
        route_meta = json.loads(json.dumps(cached['route_meta']))
        route_meta['sparkinfer_revision'] = revision
        route_path = raw / 'routes/v41_exl3_routes.json'
        route_path.parent.mkdir(parents=True, exist_ok=True)
        route_path.write_text(json.dumps(route_meta, indent=2) + '\n')
        meta['route_preparation'] = {
            'manifest': 'routes/v41_exl3_routes.json',
            'sha256': digest(route_path),
        }
    meta['sparkinfer_revision'] = revision
    (raw / 'v41_exl3.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta, runtime_files


def _verify_variant_prediction(prediction, meta):
    from _exl3_metadata import verify_metadata

    directory, snapshot = prediction
    try:
        verify_metadata(json.loads(snapshot), meta)
    except ValueError as error:
        raise ValueError(f'{directory}: {error}') from error


def _lookup_variant(cache, cache_id, raw, prediction, revision):
    if prediction is None:
        return cache.lookup(cache_id, output_dir=raw)

    def validate(cached):
        # Restore rebinds the manifest to this source revision. Check that
        # view before the cache materializes any of the compiled blobs.
        meta = dict(cached['meta'], sparkinfer_revision=revision)
        _verify_variant_prediction(prediction, meta)

    return cache.lookup(cache_id, output_dir=raw, validate_metadata=validate)


_WORKER_HOLDING_EXPORT_SLOT = False


def _compile_variant_body(payload):
    global _WORKER_PROGRAM_CACHE
    import contextlib
    args, target_compute, raw, width, experts, capacity, topk, dtype, run_options = payload
    recording = getattr(args, 'record_inputs', False)
    first = recording and _WORKER_PROGRAM_CACHE is None
    if first:
        from cuteafd_aot_compile import start_recording
        _WORKER_PROGRAM_CACHE = start_recording(args.build_dir.parent)
    _pinned_sparkinfer_module()
    from b12x._lib.aot_target import describe_target
    import torch

    describe_target(tuple(target_compute))
    _ec = _sys.modules.get('_export_cache')
    worker_cache = None
    if _ec is not None:
        if _WORKER_PROGRAM_CACHE is None:
            _WORKER_PROGRAM_CACHE = _ec.standalone_program_cache(args.build_dir)
        worker_cache = _WORKER_PROGRAM_CACHE
        if first:
            worker_cache.start()
    if torch.cuda.get_device_capability(0) != tuple(target_compute):
        raise ValueError(f'EXL3 worker cannot target {target_compute}')
    export_options = dict(run_options)
    routing = export_options.pop('routing', 'auto')
    with (worker_cache.scope(recipe=_compile_exl3_variant) if worker_cache is not None else contextlib.nullcontext()) as scope:
        meta, runtime_files = _compile_exl3_variant(
            args, target_compute, raw, width, experts, capacity, topk, dtype, routing, export_options
        )
    # The comparison is outside the tracked recipe. The plan is an admission
    # constraint, never part of the generated program or its cache identity.
    if getattr(args, 'verify_metadata', None) is not None:
        _verify_variant_prediction(args.variant_prediction, meta)
        emitted = json.loads((raw / 'v41_exl3.json').read_bytes())
        if json.dumps(emitted, sort_keys=True) != json.dumps(meta, sort_keys=True):
            raise ValueError(f'EXL3 manifest differs from compiler result: {raw}')
    if recording:
        identity = {'recipe': '_compile_exl3_variant',
                    'prediction': json.loads(args.variant_prediction[1])}
        files = {name: digest(raw / name) for name in runtime_files}
        receipt = worker_cache.input_receipt(identity, scope, files['libcuteafd_exl3.so'])
        receipt['files'] = files
        (raw / 'inputs.json').write_text(json.dumps(receipt, sort_keys=True, allow_nan=False))
    elif worker_cache is not None:
        cache_id = _exl3_variant_cache_identity(
            args, target_compute, width, experts, capacity, topk, dtype, run_options, _ec
        )
        cached_files = ['trellis_lut.bin', 'libcuteafd_exl3.so']
        route_meta = None
        if meta['requires_route_preparation']:
            cached_files.append('routes/libv41_exl3_routes.so')
            route_meta = json.loads((raw / 'routes/v41_exl3_routes.json').read_text())
        worker_cache.store_program(
            cache_id, scope, cached_files,
            {'meta': json.loads(json.dumps(meta)), 'runtime_files': runtime_files, 'route_meta': route_meta},
            output_dir=raw,
        )
    gc.collect()
    if torch.cuda.is_initialized():
        raise RuntimeError('EXL3 worker initialized CUDA during CPU export')
    return meta, runtime_files


def compile_variant(payload):
    """Compile one EXL3 variant, reserving an export slot strictly before
    importing SparkInfer/b12x/Torch when not already held by the worker pool."""
    if _WORKER_HOLDING_EXPORT_SLOT:
        return _compile_variant_body(payload)
    from _export_jobs import export_slot
    with export_slot():
        return _compile_variant_body(payload)


def _format_worker_exception(exc: BaseException) -> tuple[str, str, str]:
    """Serialize a worker exception to plain built-in strings so result_queue
    never pickles arbitrary/unpicklable exception objects or drops tracebacks."""
    cls = type(exc)
    exc_type = f'{cls.__qualname__}' if cls.__module__ == 'builtins' else f'{cls.__module__}.{cls.__qualname__}'
    try:
        exc_message = f'{exc}'
    except Exception as str_exc:
        exc_message = f'<unprintable {exc_type}: {str_exc!r}>'
    try:
        tb_text = f'{traceback.format_exc()}'
    except Exception as tb_exc:
        tb_text = f'<traceback unavailable: {tb_exc!r}>\n'
    return exc_type, exc_message, tb_text


def _describe_variant_payload(index: int, payload) -> str:
    if isinstance(payload, tuple) and len(payload) == 9:
        _args, target_compute, raw, width, experts, capacity, topk, dtype, run_options = payload
        parts = [
            f'compute={target_compute}',
            f'width={width}',
            f'experts={experts}',
            f'capacity={capacity}',
            f'topk={topk}',
            f'dtype={dtype}',
        ]
        if raw is not None:
            parts.append(f'raw={raw}')
        if run_options:
            parts.append(f'options={run_options}')
        return f'variant[{index}] ({", ".join(parts)})'
    return f'variant[{index}]'


def _raise_all_slots_timed_out(jobs: int, slot_timeouts: dict[int, tuple[str, str, str]]) -> None:
    worker_id = min(slot_timeouts)
    exc_type, exc_message, tb_text = slot_timeouts[worker_id]
    header = (
        f'All {jobs} EXL3 workers timed out waiting for an export slot '
        f'(0 workers acquired a slot; worker {worker_id}: {exc_type}: {exc_message})'
    )
    if tb_text and tb_text.strip():
        raise TimeoutError(f'{header}\nWorker traceback:\n{tb_text.rstrip()}')
    raise TimeoutError(header)


def _variant_worker_main(worker_id, work_queue, result_queue, stop_event, acquired_event):
    global _WORKER_HOLDING_EXPORT_SLOT
    try:
        init_variant_worker()
        if stop_event.is_set():
            return
        from _export_jobs import export_slot
        # Hold one /export-slots reservation for the worker's entire lifetime
        # BEFORE pulling any task or importing torch/cutlass/b12x so blocked
        # workers from overlapping Ninja targets never hold ~1.5-2.2 GiB of
        # resident Torch memory outside /export-slots, and active workers release
        # their slot only as their Torch process exits.
        slot_cm = export_slot()
        try:
            slot_cm.__enter__()
        except TimeoutError as exc:
            if stop_event.is_set():
                return
            exc_type, exc_message, tb_text = _format_worker_exception(exc)
            result_queue.put(('slot_timeout', int(worker_id), exc_type, exc_message, tb_text))
            return
    except BaseException as exc:
        if stop_event.is_set():
            return
        exc_type, exc_message, tb_text = _format_worker_exception(exc)
        result_queue.put(('worker_error', int(worker_id), exc_type, exc_message, tb_text))
        stop_event.set()
        return
    try:
        if stop_event.is_set():
            return
        acquired_event.set()
        _WORKER_HOLDING_EXPORT_SLOT = True
        while not stop_event.is_set():
            item = work_queue.get()
            if item is None:
                break
            index, payload = item
            try:
                result = compile_variant(payload)
            except BaseException as exc:
                exc_type, exc_message, tb_text = _format_worker_exception(exc)
                result_queue.put(('error', int(index), exc_type, exc_message, tb_text))
                stop_event.set()
                return
            result_queue.put(('ok', int(index), result))
    finally:
        _WORKER_HOLDING_EXPORT_SLOT = False
        slot_cm.__exit__(None, None, None)


def compile_variants(payloads, jobs):
    """Observe failures in completion order, assemble successes in input order."""
    if not payloads:
        return []
    context = multiprocessing.get_context('spawn')
    return _compile_variants(payloads, min(jobs, len(payloads)), context)


def _terminate_worker_processes(processes, owned):
    groups = sorted(owned | {process.pid for process in processes if process.pid})
    for session in groups:
        try:
            os.killpg(session, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
    # A compiler can outlive a terminated or crashed worker. Kill its owned
    # session even when the group's original leader has already exited.
    for group in groups:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _compile_variants(payloads, jobs, context):
    if not payloads:
        return []
    if jobs < 1:
        raise ValueError('EXL3 worker count must be positive')
    work_queue = context.Queue()
    result_queue = context.Queue()
    stop_event = context.Event()
    processes = []
    acquired_events = []
    owned = set()
    try:
        for index, payload in enumerate(payloads):
            work_queue.put((index, payload))
        for _ in range(jobs):
            work_queue.put(None)
        for worker_id in range(jobs):
            acquired = context.Event()
            process = context.Process(
                target=_variant_worker_main,
                args=(worker_id, work_queue, result_queue, stop_event, acquired),
            )
            process.start()
            processes.append(process)
            acquired_events.append(acquired)
            if process.pid:
                owned.add(process.pid)
        results = [None] * len(payloads)
        done = 0
        slot_timeouts: dict[int, tuple[str, str, str]] = {}
        while done < len(payloads):
            try:
                message = result_queue.get(timeout=0.2)
            except queue.Empty:
                try:
                    message = result_queue.get_nowait()
                except queue.Empty:
                    crashed = [p for p in processes if p.exitcode not in (None, 0)]
                    if crashed:
                        raise RuntimeError(
                            f'EXL3 worker {crashed[0].pid} exited unexpectedly with code {crashed[0].exitcode}'
                        )
                    if all(not p.is_alive() for p in processes):
                        try:
                            message = result_queue.get_nowait()
                        except queue.Empty:
                            if len(slot_timeouts) >= jobs and not any(ev.is_set() for ev in acquired_events):
                                _raise_all_slots_timed_out(jobs, slot_timeouts)
                            raise RuntimeError('EXL3 worker pool exited before completing all variants')
                    else:
                        continue
            kind = message[0]
            if kind == 'ok':
                _, index, value = message
                results[index] = value
                done += 1
            elif kind == 'error':
                _, index, exc_type, exc_message, tb_text = message
                variant_desc = _describe_variant_payload(index, payloads[index])
                header = f'EXL3 worker failed on {variant_desc}: {exc_type}: {exc_message}'
                if tb_text and tb_text.strip():
                    raise RuntimeError(f'{header}\nWorker traceback:\n{tb_text.rstrip()}')
                raise RuntimeError(header)
            elif kind == 'worker_error':
                _, worker_id, exc_type, exc_message, tb_text = message
                header = f'EXL3 worker {worker_id} failed before compiling variants: {exc_type}: {exc_message}'
                if tb_text and tb_text.strip():
                    raise RuntimeError(f'{header}\nWorker traceback:\n{tb_text.rstrip()}')
                raise RuntimeError(header)
            elif kind == 'slot_timeout':
                _, worker_id, exc_type, exc_message, tb_text = message
                slot_timeouts[worker_id] = (exc_type, exc_message, tb_text)
                if len(slot_timeouts) >= jobs and not any(ev.is_set() for ev in acquired_events):
                    _raise_all_slots_timed_out(jobs, slot_timeouts)
            else:
                raise RuntimeError(f'EXL3 worker sent unknown message kind: {kind!r}')
        stop_event.set()
        # Active workers that acquired a slot exit cleanly on None/stop_event;
        # terminate any remaining waiters still blocked in export_slot() so
        # pool shutdown never stalls waiting on another target's slots.
        for process, acquired in zip(processes, acquired_events):
            if acquired.is_set():
                process.join(timeout=5)
        stragglers = [process for process in processes if process.is_alive()]
        if stragglers:
            _terminate_worker_processes(stragglers, {p.pid for p in stragglers if p.pid})
        for process in processes:
            process.join(timeout=5)
        return results
    except BaseException:
        stop_event.set()
        _terminate_worker_processes(processes, owned)
        raise
    finally:
        for q in (work_queue, result_queue):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass


SEGMENT_MAX_ROWS = 8192


def profile_world(name: str) -> int | None:
    """TP world of a Spark profile or layout name (`tp4-width1024`, `tp4-rank0`)."""
    head = name.split('-')[0]
    return int(head[2:]) if head.startswith('tp') and head[2:].isdigit() else None


def fp32_segment_qualified(geometry: str, world: int | None, width: int) -> bool:
    """An FP32-reply layout whose merged waves were measured byte-identical to
    singleton units: BF16 rows in, FP32 weighted sums out through reply-row
    addresses. Keyed by TP world and stored width."""
    if geometry not in FP32_REPLY_GEOMETRIES or world is None:
        return False
    from spark_packages import package_entry
    return package_entry(geometry, 'exl3').get('fp32_segment_layouts', {}).get(str(world)) == width


def partial_segment_qualified(geometry: str, world: int | None, width: int) -> bool:
    """A partial-reply (per-expert output norm) layout whose merged waves were
    measured byte-identical to singleton units: the row-addressed core, then
    each member's own partial epilogue. Keyed by TP world and stored width."""
    if geometry not in PARTIAL_REPLY_GEOMETRIES or world is None:
        return False
    from spark_packages import package_entry
    return package_entry(geometry, 'exl3').get('partial_segment_layouts', {}).get(str(world)) == width


def segment_export_options(geometry: str, role: str, width: int, *, compact: bool = False,
                           world: int | None = None, codebook: str = 'mcg', bits=None) -> dict | None:
    """One format-matched row-address program per shipping WS Spark layout."""
    check_codebook(geometry, codebook, bits=bits)
    if (codebook == 'fitq' or geometry == 'v41_dspark' or activation(geometry) in UNGATED_ACTIVATIONS
            or (bits is not None and mul1_k2p5(codebook, bits))):
        return None
    fp32_reply = geometry in FP32_REPLY_GEOMETRIES
    if fp32_reply and (compact or not fp32_segment_qualified(geometry, world, width)):
        return None
    partial = geometry in PARTIAL_REPLY_GEOMETRIES
    if partial and (compact or not partial_segment_qualified(geometry, world, width)):
        return None
    if (geometry not in GEOMETRIES
            or role != 'spark' or GEOMETRIES[geometry][0] % 512
            or not any(warp_specialized(geometry, role, width, rows)
                       for rows in (256, 1024, 2048, 2752, 4096))):
        return None
    options = dict(hidden=GEOMETRIES[geometry][0], warp_specialized=True,
                   row_addresses=True, route_block=64,
                   tile=(64, 256 if width % 256 == 0 else 128, 64, 256))
    if compact:
        from spark_packages import package_entry
        # A shared pitch does not qualify a different TP rotation (TP6 vs TP7).
        layouts = package_entry(geometry, 'exl3').get('compact_segment_layouts', {})
        if layouts.get(str(world)) != width:
            return None
        options.update(compact_weights=True, ws_dynamic_tiles=True, tile=(64, 192, 64, 256))
    if codebook != 'mcg':
        options['codebook'] = codebook
    # Spark requests carry K32 wire even when ordinary cores decode to BF16;
    # FP32-reply families keep their BF16 ingress (the program reads it as is).
    if GEOMETRIES[geometry][0] % 512 == 0:
        options['ws_input_stages'] = 3
        if not fp32_reply:
            options['wire_input'] = True
    if activation(geometry) != 'silu':
        options['activation'] = activation(geometry)
    if (limit := swiglu_limit(geometry)) != 10.0:
        options['swiglu_limit'] = limit
    return options


def package_capacities(geometry: str, requested: str) -> list[int]:
    capacities = sorted(set(int(v) for v in requested.split(',')))
    # Kimi K3 pads a <=2752-row prefill unit into merged waves of up to three
    # units, so its packed extents reach 8256; every other family stops at 4096.
    limit = 8256 if geometry == 'kimik3' else 4096
    if not capacities or any(v < 1 or v > limit for v in capacities):
        raise ValueError(f'EXL3 capacities must be in 1..{limit}')
    if geometry == 'kimik3':
        # m16 takes K128 tiles that drift against M1 decode; rows 2..16 run on
        # m80 (like GLM Flash). Every other capacity is allowed.
        capacities = [v for v in capacities if v != 16]
        if not capacities:
            raise ValueError('Kimi EXL3 needs a capacity other than 16')
    return capacities


def _variant_keys(pending, keys):
    by_directory = {}
    for item, key in zip(pending, keys, strict=True):
        _, _, capacity, _, _, _, destinations, schedule, _ = item
        for destination in destinations:
            directory = _variant_directory(destination, capacity, schedule)
            if directory in by_directory:
                raise ValueError(f'duplicate EXL3 variant: {directory}')
            by_directory[directory] = key
    return by_directory


def _read_predictions(path, predicted=None):
    """Freeze the admitted metadata once, before cache lookup or worker dispatch."""
    variants = json.loads(path.read_bytes()) if predicted is None else predicted
    if not isinstance(variants, dict):
        raise ValueError('EXL3 metadata mismatch: expected a variant map')
    snapshots = {}
    for directory, prediction in variants.items():
        if not isinstance(prediction, dict):
            raise ValueError(f'EXL3 metadata mismatch: expected an object for {directory}')
        snapshots[directory] = json.dumps(prediction, sort_keys=True, allow_nan=False)
    return snapshots


def _load_predictions(path, pending, keys, *, predicted=None):
    variants = _read_predictions(path, predicted)
    directories = _variant_keys(pending, keys)
    if variants.keys() != directories.keys():
        raise ValueError('EXL3 metadata mismatch: expected exactly the requested variant directories')
    predictions = {}
    for directory, key in directories.items():
        snapshot = variants[directory]
        first, expected = predictions.setdefault(key, (directory, snapshot))
        if expected != snapshot:
            raise ValueError(f'EXL3 metadata mismatch: shared variant differs for {first} and {directory}')
    return predictions


def _predict_package(args, target_compute, pending, keys, unique):
    """Use the actual package recipes, without entering the artifact cache or linker."""
    from b12x._lib.aot_target import describe_target
    from _exl3_metadata import metadata_diff
    import torch

    describe_target(target_compute)
    reference = getattr(args, 'compare_package', None)
    predictions = {}
    for key, item in unique.items():
        width, experts, capacity, topk, dtype, options = item[:6]
        options = dict(options, metadata_only=True)
        routing = options.pop('routing', 'auto')
        predictions[key] = _export_variant(args, target_compute, args.output, width, experts,
                                           capacity, topk, dtype, routing, options)
    if torch.cuda.is_initialized():
        raise RuntimeError('offline EXL3 metadata initialized CUDA')
    variants = {directory: predictions[key] for directory, key in _variant_keys(pending, keys).items()}
    if reference is not None:
        manifest = json.loads((reference / 'manifest.json').read_bytes())
        shipped = [variant['directory'] for variant in manifest['variants']]
        if sorted(shipped) != sorted(variants):
            raise ValueError(f'EXL3 package variant mismatch: {sorted(set(shipped) ^ variants.keys())}')
        differences = {}
        for directory, predicted in variants.items():
            path = reference / directory / 'v41_exl3.json'
            schedule = directory.rsplit('/', 1)[-1].partition('-')[2] or 'default'
            for field, diff in metadata_diff(predicted, json.loads(path.read_bytes())).items():
                fields = differences.setdefault(schedule, {})
                entry = fields.setdefault(field, {'count': 0, 'first': directory, **diff})
                entry['count'] += 1
        if differences:
            raise ValueError(f'EXL3 metadata mismatch in {reference}: {json.dumps(differences, sort_keys=True)}')
    output = args.output / 'exl3.metadata.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(variants, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'metadata': str(output), 'variants': len(variants), 'compared': reference is not None}))


def _variant_directory(destination, capacity, schedule):
    return f'{destination}/m{capacity}' + ('' if schedule is None else f'-{schedule}')


def build(args: argparse.Namespace, *, predicted: dict | None = None) -> None:
    codebook = getattr(args, 'codebook', 'mcg')
    native = codebook in EXL3_SLOT_MENUS and tuple(args.bits) == EXL3_SLOT_MENUS[codebook]
    slot_class = codebook if native else fitq_slot_class(codebook, args.bits)
    if len(args.bits) != 2 and slot_class is None:
        raise ValueError('EXL3 packages require two decoder tiers or a complete slot menu')
    metadata_only = getattr(args, 'metadata_only', False)
    if not metadata_only:
        validate_destination(args.output)
    elif (args.output / 'manifest.json').exists():
        raise ValueError('metadata output must be separate from an installed package')
    geometry = getattr(args, 'geometry', 'dsv4p')
    check_codebook(geometry, codebook, args.bits, args.role)
    hidden = GEOMETRIES[geometry][0]
    capacities = package_capacities(geometry, args.capacities)
    qualify = getattr(args, 'qualify_mul1_a8', False)
    if qualify:
        check_mul1_a8_qualification(geometry, args.role, codebook, args.bits, capacities)
        if any(getattr(args, key, False) for key in ('loopback', 'compact_companions', 'tile', 'hy4f_live_core')):
            raise ValueError('MUL1 A8 qualification requires canonical RTX profiles')
    ernie_persistent = getattr(args, 'ernie_persistent_decode', False)
    if ernie_persistent and (
            (geometry, args.role, codebook, tuple(args.bits)) != ('ernie55f', 'coordinator', 'mul1', (4, 5))
            or qualify or getattr(args, 'loopback', False) or not any(c <= 128 for c in capacities)):
        raise ValueError('--ernie-persistent-decode requires coordinator ERNIE MUL1 K4/K5 decode')
    live_hy4 = getattr(args, 'hy4f_live_core', False)
    if live_hy4 and ((geometry, args.role, codebook, tuple(args.bits)) !=
                     ('hy4f', 'coordinator', 'mul1', (4, 5)) or 80 not in capacities):
        raise ValueError('--hy4f-live-core requires coordinator Hy4-Flash MUL1 K4/K5 with m80')
    if geometry in FP32_REPLY_GEOMETRIES and args.role == 'spark' and getattr(args, 'loopback', False):
        raise ValueError('native ERNIE Spark packages require SM121')
    all_counts = getattr(args, 'all_spark_counts', False)
    if all_counts and args.role != 'spark':
        raise ValueError('--all-spark-counts requires a Spark role')
    only = set(getattr(args, 'profile', None) or [])
    profiles = build_profiles(args.role, geometry, all_spark_counts=all_counts or bool(only), codebook=codebook)
    if only:
        unknown = only - {profile for profile, *_ in profiles}
        if unknown:
            raise ValueError(f'unknown EXL3 profiles for {geometry} {args.role}: {sorted(unknown)}')
        profiles = [entry for entry in profiles if entry[0] in only]
    if native and args.role == 'spark':
        uneven = sorted({entry[0] for entry in profiles if not even_world(geometry, int(entry[0].split('-')[0][2:]))})
        if only & set(uneven):
            raise ValueError(f'{codebook.upper()} has no compact storage for uneven Spark profiles: {sorted(only & set(uneven))}')
        profiles = [entry for entry in profiles if entry[0] not in uneven]
    companions = []
    if getattr(args, 'compact_companions', False):
        if args.role != 'spark' or len(args.bits) != 2:
            raise ValueError('--compact-companions requires two-tier Spark exports')
        companions = compact_profiles(geometry, profiles)
    requested_layouts = parse_requested_layouts(
        getattr(args, 'require_layout', []), args.role, geometry, companions, codebook=codebook)
    requested_layouts = sorted(set(requested_layouts) | {
        destination for *_, destinations in companions for destination in destinations})
    if qualify or native or ernie_persistent:
        requested_layouts = sorted(set(requested_layouts) | {d for *_, destinations in profiles for d in destinations})
    profiles += companions
    tiles = tile_overrides(getattr(args, 'tile', []), capacities, args.role, geometry, codebook=codebook)
    # Import the source-pinned compiler only for builds, never package checks.
    pinned_sparkinfer = _pinned_sparkinfer_module()
    if codebook == 'mul1':
        caps = _sparkinfer_capabilities_module()
        if hasattr(caps, 'require_routed_mul1'):
            caps.require_routed_mul1()
        if ernie_persistent:
            caps.require_routed_mul1_sm120_decode()
        if mul1_k2p5(codebook, args.bits):
            caps.require_routed_mul1_k2p5()
    if codebook == 'fitq':
        caps = _sparkinfer_capabilities_module()
        caps.require_routed_fitq()
    if slot_class is not None:
        if getattr(args, 'loopback', False) or tiles:
            raise ValueError('FITQ 2.0 slot packages take no --loopback or --tile')
        _sparkinfer_capabilities_module().require_routed_fitq2_slots()
    # Loopback compiles Spark layouts for SM120 and cannot carry native INT8 decode.
    expected_compute = (12, 1) if args.role == 'spark' and not getattr(args, 'loopback', False) else (12, 0)
    a8_decode = getattr(args, 'fitq_a8_decode', False) or (
        codebook == 'fitq' and slot_class is not None and geometry in FITQ_SLOT_ONLY_GEOMETRIES)
    mul1_decode = getattr(args, 'mul1_a8_decode', False)
    if mul1_decode:
        if (native or geometry != 'v41' or codebook != 'mul1' or qualify or a8_decode or getattr(args, 'loopback', False)
                or not any(c <= 128 for c in capacities)):
            raise ValueError('--mul1-a8-decode requires a native V4.1 MUL1 package with exact decode')
        _sparkinfer_capabilities_module().require_routed_fitq2_slots()
    if a8_decode:
        if (getattr(args, 'loopback', False) or codebook != 'fitq'
                or not supports_a8_decode(geometry, args.role, args.bits)):
            raise ValueError(f'--fitq-a8-decode requires a FITQ 2.0 slot class {tuple(FITQ_SLOT_CLASSES)} of '
                             f'{FITQ_SLOT_A8_DECODE_GEOMETRIES.get(args.role, ())}')
    fitq_ragged = getattr(args, 'fitq_ragged', False)
    if fitq_ragged:
        if (getattr(args, 'loopback', False) or codebook != 'fitq'
                or slot_class is None or native or qualify or mul1_decode):
            raise ValueError('--fitq-ragged requires a FITQ 2.0 slot package (not --loopback or native EXL3)')
    if a8_decode or mul1_decode:
        # Bind the role to the export target before a cache lookup or worker
        # dispatch, then recheck each manifest in a8_decode_contract.
        target = FITQ_A8_DECODE_TARGETS[args.role]
        for profile, _, _, _, dtype, _ in profiles:
            if (expected_compute, dtype) != target:
                raise ValueError(f'INT8 decode for {args.role} requires {target}, '
                                 f'got {(expected_compute, dtype)} on {profile}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not metadata_only:
        args.build_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.exl3-package-', dir=args.output.parent) as temporary:
        stage = Path(temporary)
        variants = []
        pending = []
        for profile, width, experts, topk, dtype, destinations in profiles:
            if slot_class is not None:
                pending += [(width, experts, capacity, topk, dtype, options, destinations, schedule, None)
                            for capacity, schedule, options in slot_exports(
                                geometry, args.role, width, slot_class, capacities,
                                a8_decode=a8_decode, ragged=fitq_ragged)]
                continue
            compact = '-compact-' in profile
            for capacity in capacities:
                requested = tiles.get(profile, {}).get(capacity)
                tile = (64, 128, 64, 128) if compact else requested
                if tile is None:
                    # A decode capacity the B12x policy widens is pinned back to the
                    # canonical tile (an explicit override above still wins).
                    tile = decode_tile(geometry, width, capacity)
                compact_ws = compact and len(args.bits) == 2 and compact_ws_export(
                    geometry, args.role, width, capacity, args.bits)
                compact_block = (compact_ws_route_block(geometry, args.role, width, capacity)
                                 if compact_ws else None)
                options = {'compact_weights': True} if compact else {}
                if codebook != 'mcg':
                    options['codebook'] = codebook
                if activation(geometry) != 'silu':
                    options['activation'] = activation(geometry)
                if fc2_dtype(geometry) != 'fp16':
                    options['fc2_dtype'] = fc2_dtype(geometry)
                if activation(geometry) in UNGATED_ACTIVATIONS:
                    options['routing'] = 'packed'
                if tile is not None:
                    options['tile'] = tile
                options['hidden'] = hidden
                cooperative_only = cooperative_only_export(codebook, args.bits, width=width, capacity=capacity,
                                                           compact=compact)
                block = (cooperative_route_block(geometry, capacity, args.role) if cooperative_only
                         else route_block(geometry, capacity, args.role))
                # Coordinator Kimi retains its independently qualified K2/K3 recipe.
                ws = compact_ws or (not compact and len(args.bits) == 2 and not cooperative_only
                                    and warp_specialized(geometry, args.role, width, capacity)
                                    and (geometry != 'kimik3' or args.role != 'coordinator'
                                         or tuple(args.bits) == (2, 3)))
                if ws:
                    block = (compact_block if compact_block is not None
                             else ws_route_block(geometry, args.role, width, capacity))
                if block != 8:
                    options['route_block'] = block
                if ws:
                    options['warp_specialized'] = True
                    if wire_input(geometry, args.role, width, capacity, compact=compact_ws):
                        options['wire_input'] = True
                    if (stages := ws_input_stages(geometry, args.role, width, capacity,
                                                 compact=compact_ws)) is not None:
                        options['ws_input_stages'] = stages
                    options.update(ws_tiling_options(
                        geometry, args.role, profile, width, capacity, args.bits, codebook,
                        expected_compute, compact=compact_ws, requested=requested))
                elif len(args.bits) == 2 and token_major_rotation(geometry, capacity, args.role):
                    options['token_major_rotation'] = True
                if (limit := swiglu_limit(geometry)) != 10.0:
                    options['swiglu_limit'] = limit
                if (not ws and mul1_routed_decode_export(
                        geometry, args.role, codebook, args.bits, compact, capacity, expected_compute)):
                    options['mul1_routed_decode'] = True
                if ernie_persistent and capacity <= 128:
                    options.update(routing='packed', mul1_routed_decode=True)
                default_options = options
                if (cell := spark_decode_cell(geometry, args.role, profile, capacity,
                                              args.bits, codebook=codebook, compute=expected_compute)) is not None:
                    # An operator's --tile override of this capacity still wins.
                    default_options = {**options, **{
                        key: value for key, value in cell.items()
                        if key != 'decode_schedule' and not (key == 'tile' and requested is not None)}}
                if (schedule_hint := default_decode_schedule(
                        geometry, args.role, profile, capacity, args.bits, codebook=codebook, compute=expected_compute)) is not None:
                    default_options = {**default_options, 'decode_schedule': schedule_hint}
                if live_hy4 and capacity == 80:
                    # Keep the default tile, reduction and exact programs. The additional
                    # device-count entries get a distinct export and program-cache key.
                    default_options = dict(default_options, live_core=True, routing='packed')
                exports = [(None, default_options)]
                # Decode-schedule variants were measured on MCG/MUL1 decode specializations.
                for schedule, schedule_options in ([] if compact else decode_schedule_variants(
                        geometry, args.role, profile, capacity)):
                    exports.append((schedule, {**options, **schedule_options}))
                if (qualify and capacity > 128) or mul1_a8_export(
                        geometry, codebook, args.bits, compact, width, capacity, role=args.role):
                    exports.append((MUL1_A8_QUALIFICATION if qualify else 'a8', mul1_a8_options(
                        default_options, geometry=geometry, role=args.role, width=width, capacity=capacity)))
                for schedule, run_options in exports:
                    pending.append((width, experts, capacity, topk, dtype, run_options,
                                    destinations, schedule, requested))
            segment_options = segment_export_options(
                geometry, args.role, width, compact=compact, codebook=codebook,
                world=profile_world(profile), bits=args.bits)
            if segment_options is not None:
                # The program replies at the layout's own precision (FP32 for ERNIE).
                pending.append((width, experts, SEGMENT_MAX_ROWS, topk, dtype, segment_options,
                                destinations, 'segments', None))
            if mul1_decode and '-compact-' not in profile:
                pending += [(width, experts, capacity, topk, dtype, options, destinations, schedule, None)
                            for capacity, schedule, options in slot_exports(
                                geometry, args.role, width, 'mul1', capacities, a8_decode=True)]
        # World and rank destinations do not determine generated code. Keep all
        # arithmetic/schedule options in the key, including compact descriptor ABI.
        unique = {}
        keys = []
        for item in pending:
            key = (*item[:5], json.dumps(item[5], sort_keys=True))
            keys.append(key)
            unique.setdefault(key, item)
        if metadata_only:
            return _predict_package(args, expected_compute, pending, keys, unique)
        plan = getattr(args, 'verify_metadata', None)
        predictions = _load_predictions(plan, pending, keys, predicted=predicted) if plan is not None else {}
        from _export_jobs import export_jobs
        jobs = min(export_jobs(), len(pending))
        print(f'EXL3 variants: {len(pending)} independent exports, {jobs} workers', flush=True)
        # Stable width/options cache identity, independent of the first world
        # that happened to request this variant. ABI and schedule are in options.
        for key, item in list(unique.items()):
            identity = json.dumps([geometry, args.role, args.bits, expected_compute, key], sort_keys=True)
            raw = args.build_dir / f'width{item[0]}-{hashlib.sha256(identity.encode()).hexdigest()[:20]}' / f'm{item[2]}'
            unique[key] = (raw, *item)
        _ec = _sys.modules.get('_export_cache')
        recording = getattr(args, 'record_inputs', False)
        program_cache = _ec.standalone_program_cache(args.build_dir) if _ec and not recording else None
        link_identity = _exl3_link_identity(args, _ec) if program_cache is not None else None
        compiled = {}
        miss_keys = []
        miss_payloads = []
        try:
            for key, item in unique.items():
                raw, width, experts, capacity, topk, dtype, run_options = item[:7]
                if program_cache is not None:
                    cache_id = _exl3_variant_cache_identity(
                        args, expected_compute, width, experts, capacity, topk, dtype, run_options, _ec,
                        link_identity=link_identity,
                    )
                    cached = _lookup_variant(program_cache, cache_id, raw, predictions.get(key),
                                             pinned_sparkinfer.REVISION)
                    if cached is not None:
                        compiled[key] = _restore_exl3_variant_manifests(
                            raw, cached, expected_compute, pinned_sparkinfer.REVISION
                        )
                        continue
                miss_keys.append(key)
                worker_args = args
                if plan is not None:
                    worker_args = argparse.Namespace(**vars(args), variant_prediction=predictions[key])
                miss_payloads.append((worker_args, expected_compute, *item[:7]))
            if miss_payloads:
                miss_jobs = min(jobs, len(miss_payloads))
                if program_cache is not None and program_cache.hits:
                    print(f'EXL3 variants: {len(miss_payloads)} exports to compile, {miss_jobs} workers ({program_cache.hits} cached)', flush=True)
                for key, result in zip(miss_keys, compile_variants(miss_payloads, miss_jobs)):
                    compiled[key] = result
                if program_cache is not None:
                    program_cache.misses += len(miss_keys)
        finally:
            if program_cache is not None:
                program_cache.report()
                program_cache.close()
        if recording:
            # A worker may serve several identical rank/world destinations.
            # Store one receipt per distinct compilation and preserve coverage.
            coverage = {key: [] for key in unique}
            for name, key in _variant_keys(pending, keys).items():
                coverage[key].append(name)
            receipts = []
            for key, directories in coverage.items():
                receipt = json.loads((unique[key][0] / 'inputs.json').read_bytes())
                receipts.append(dict(receipt, directories=sorted(directories)))
            (args.build_dir.parent / 'inputs.json').write_text(
                json.dumps(receipts, sort_keys=True, allow_nan=False))
        for item, key in zip(pending, keys):
            meta, runtime_files = compiled[key]
            source = unique[key][0]
            width, experts, capacity, topk, dtype, run_options, destinations, schedule, requested = item
            if run_options.get('live_core'):
                # Cache hits must supply the same three device-count entry points.
                route = json.loads((source / 'routes/v41_exl3_routes.json').read_bytes())
                if (route.get('live_route_abi') != 'header_cap_rows'
                        or meta.get('header_core', {}).get('label') != 'v41_exl3_headercore'
                        or meta.get('header_sum', {}).get('label') != 'v41_exl3_headersum'):
                    raise ValueError('incomplete Hy4-Flash live m80 package')
            for destination in destinations:
                directory = _variant_directory(destination, capacity, schedule)
                for name in runtime_files:
                    target = stage / directory / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / name, target)
                variant = {'directory': directory, **{key: meta[key] for key in
                    ('capacity', 'intermediate', 'experts', 'top_k', 'output_dtype', 'bits', 'blocks_per_sm')}}
                for key in ('descriptor_rows', 'native_info_version', 'codebook', 'fc2_dtype', 'fitq_abi'):
                    if key in meta:
                        variant[key] = meta[key]
                if 'tile' in meta:
                    # What the compiler actually resolved, always: the pinned
                    # policy varies per capacity (m16 is the known special case),
                    # so a build without an override still has a real tile.
                    variant['tile'] = meta['tile']
                if requested is not None and schedule is None:
                    # An A/B tile override applies to the default export; a
                    # schedule variant brings its own options. A capacity the
                    # packaging pins itself is not a request: the field records
                    # what an operator asked for, so that a package can be told
                    # apart from one whose policy resolved the tile.
                    variant['tile_requested'] = list(requested)
                if 'route_block' in meta:
                    variant['route_block'] = meta['route_block']
                if meta.get('token_major_rotation'):
                    variant['token_major_rotation'] = True
                if meta.get('warp_specialized'):
                    variant['warp_specialized'] = True
                if meta.get('ws_dynamic_tiles'):
                    variant['ws_dynamic_tiles'] = True
                if meta.get('ws_input_stages') is not None:
                    variant['ws_input_stages'] = meta['ws_input_stages']
                if 'input_format' in meta:
                    variant['input_format'] = meta['input_format']
                if meta.get('row_addresses'):
                    variant['row_addresses'] = True
                if schedule not in (None, 'segments'):
                    variant['schedule'] = schedule
                if meta.get('activations', 'a16') != 'a16':
                    variant['activations'] = meta['activations']
                if meta.get('decode_schedule') is not None:
                    variant['decode_schedule'] = meta['decode_schedule']
                if meta.get('mul1_routed_decode'):
                    variant['mul1_routed_decode'] = True
                if meta.get('ragged'):
                    variant['ragged'] = True
                variants.append(variant)
        files = {str(p.relative_to(stage)): {'bytes': p.stat().st_size, 'sha256': digest(p)}
                 for p in sorted(stage.rglob('*')) if p.is_file()}
        manifest = {'schema': 'cuteafd.exl3-package.v1', 'role': args.role,
                    'decode_capacities': [n for n in capacities if n <= 128],
                    'sparkinfer_revision': pinned_sparkinfer.REVISION,
                    'compute': list(expected_compute), 'sms': 48 if expected_compute == (12, 1) else 188,
                    'variants': variants, 'files': files,
                    'runtime': {'library': 'libcute_dsl_runtime.so', 'sha256': digest(args.runtime),
                                'provider': 'installed nvidia-cutlass-dsl CUDA runtime; release entrypoint sets its library path'}}
        manifest['geometry'] = geometry
        if ernie_persistent:
            manifest['ernie_persistent_decode'] = True
        if native:
            manifest['native_slot_menu'] = list(args.bits)
        if mul1_decode:
            manifest['mul1_a8_decode'] = True
        if fitq_ragged:
            manifest['fitq_ragged'] = True
        if qualify:
            manifest['mul1_a8_qualification'] = list(args.bits)
        if codebook != 'mcg':
            manifest['codebook'] = codebook
        if codebook == 'fitq':
            manifest['fitq_abi'] = 1
        if requested_layouts:
            present = {v['directory'].split('/')[0] for v in variants}
            missing = sorted(set(requested_layouts) - present)
            if missing:
                raise ValueError(
                    f'EXL3 package did not produce requested layouts: {missing}')
            manifest['requested_layouts'] = requested_layouts
            manifest['requested_capacities'] = capacities
        # Per-variant `tile` already records what each capacity compiled with; the
        # B12x policy legitimately picks a wider tile only at m16, so a package may
        # mix tile values across capacities and that is not an error.
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        # Recheck the actual staged files, including each shared destination,
        # against the same snapshots used by cache lookup and workers.
        snapshots = None if plan is None else {
            directory: predictions[key][1] for directory, key in _variant_keys(pending, keys).items()}
        verify(stage, pinned_sparkinfer.REVISION, predictions=snapshots)
        install_package(stage, args.output, qualification=qualify)
    print(json.dumps({'package': str(args.output), 'role': args.role, 'variants': len(variants)}), flush=True)


def main(*, predicted: dict | None = None, record_inputs=False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('build')
    create.add_argument('--role', choices=('spark', 'coordinator'), required=True)
    create.add_argument('--geometry', choices=sorted(GEOMETRIES), default='dsv4p',
                        help='Routed-expert geometry (cuteafd_core::ExpertGeometry::family)')
    create.add_argument('--hy4f-live-core', action='store_true',
                        help='Add the optional Hy4-Flash m80 device-count route, core and sum to RTX exports')
    create.add_argument('--all-spark-counts', action='store_true',
                        help='Opt in to all nonempty H128 Spark TP profiles (1..8)')
    create.add_argument('--compact-companions', action='store_true',
                        help='Add compact two-tier exports for selected uneven Spark worlds only')
    create.add_argument('--profile', action='append', default=[],
                        help='Build only these profiles (repeatable), for bring-up; '
                             'without selection the family role profiles remain the default')
    create.add_argument('--require-layout', action='append', default=[],
                        help='Layouts this package must contain (comma list, repeatable). '
                             'Recorded in the manifest and re-checked on verify, so a '
                             'partial build cannot be published as a full contract.')
    create.add_argument('--tile', action='append', default=[],
                        help='Opt-in tile override PROFILE=CAPACITIES:FC1_K,FC1_N,FC2_K,FC2_N '
                             '(CAPACITIES is all or 16+80) for a controlled A/B, for example '
                             'tp3-width768=16:64,256,64,256; default is the B12x per-capacity policy')
    create.add_argument('--loopback', action='store_true',
                        help='Build Spark-role layouts for the SM120 coordinator GPU (loopback worker tests)')
    create.add_argument('--capacities', default='1,16,80,128,256,1024,2048,2752,4096')
    create.add_argument('--qualify-mul1-a8', action='store_true',
                        help='offline SM120 MUL1 prefill qualification only, ineligible for serving releases')
    create.add_argument('--ernie-persistent-decode', action='store_true',
                        help='use persistent SM120 MUL1 routed decode for ERNIE K4/K5')
    create.add_argument('--mul1-a8-decode', action='store_true',
                        help='add V4.1 MUL1 INT8 decode siblings for ordinary three-row descriptors')
    create.add_argument('--fitq-a8-decode', action='store_true',
                        help='include the INT8 decode programs of a FITQ 2.0 slot package')
    create.add_argument('--fitq-ragged', action='store_true',
                        help='include ragged per-expert intermediate-width siblings (#1537) in a FITQ 2.0 slot package')
    create.add_argument('--bits', type=int, nargs='+', default=[3, 4])
    create.add_argument('--codebook', choices=CODEBOOKS, default='mcg',
                        help='EXL3 routed-expert codebook (default: mcg)')
    mode = create.add_mutually_exclusive_group()
    mode.add_argument('--verify-metadata', type=Path,
                      help='Check each cached or newly compiled variant against Stage A exl3.metadata.json')
    create.add_argument('--installed-prediction', action='store_true',
                        help='reserve an installed lazy compiler slot before metadata prediction')
    mode.add_argument('--metadata-only', action='store_true',
                      help='Write exl3.metadata.json with all variant predictions, without compiling')
    create.add_argument('--compare-package', type=Path,
                        help='Check predictions against a compiled package (--metadata-only)')
    create.add_argument('--build-dir', type=Path)
    create.add_argument('--output', type=Path, required=True)
    create.add_argument('--cxx')
    create.add_argument('--cuda-include', type=Path)
    create.add_argument('--cuda-libdir', type=Path)
    create.add_argument('--cuda-driver', type=Path)
    create.add_argument('--runtime', type=Path)
    install = commands.add_parser('install')
    install.add_argument('--package', type=Path, required=True)
    install.add_argument('--output', type=Path, required=True)
    check = commands.add_parser('verify')
    check.add_argument('--package', type=Path, required=True)
    check.add_argument('--verify-metadata', type=Path,
                       help='Require the single package to match Stage A exl3.metadata.json')
    check.add_argument('--sparkinfer-revision')
    check.add_argument('--runtime', type=Path)
    check.add_argument('--role', choices=('spark', 'expert', 'coordinator'))
    args = parser.parse_args()
    if args.command == 'build':
        if args.installed_prediction:
            if not args.metadata_only or args.role != 'coordinator' or 'torch' in _sys.modules:
                parser.error('installed prediction requires a fresh coordinator metadata-only process')
            from cuteafd_aot_compile import configure_workers, jobs
            configure_workers(args.role)
            with jobs.export_slot():
                return build(args)
        if not args.metadata_only:
            if args.compare_package:
                parser.error('--compare-package requires --metadata-only')
            for option in ('build-dir', 'cxx', 'cuda-include', 'cuda-libdir', 'cuda-driver', 'runtime'):
                if getattr(args, option.replace('-', '_')) is None:
                    parser.error(f'build requires --{option}')
        if record_inputs:
            if not args.verify_metadata:
                parser.error('EXL3 recording requires Stage A metadata')
            args.record_inputs = True
        build(args, predicted=predicted)
    elif args.command == 'install':
        install_package(args.package, args.output)
    else:
        manifests = verify_root(args.package, args.sparkinfer_revision, args.runtime, args.role,
                                verify_metadata=args.verify_metadata)
        print(json.dumps({
            'verified': True,
            'packages': [
                {'role': manifest['role'], 'variants': len(manifest['variants'])}
                for manifest in manifests
            ],
        }))


if __name__ == '__main__':
    main()
