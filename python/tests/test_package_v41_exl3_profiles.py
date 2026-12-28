"""Exercise package contents with a fake compiler; no CUDA, no device context.

The tile assertions ask the pinned B12x planner what its own policy resolves, so
this file does not restate numbers it cannot own. That import is a pure arithmetic
resolver and creates no CUDA context; it is not fully isolated, because unloading
torch's C extensions corrupts later imports in the same process (see
`_load_planner_tile`), so the pin may stay cached for the session. Where the pin is
absent the dependent tests skip rather than error.
"""
import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]

def _load_planner_tile(source=None):
    """Import the pinned planner's tile resolver without leaking into this process.

    `_projection_mixed_tile_config` is pure arithmetic, so no CUDA context is created.
    On success only `sys.path` is restored: the import drags in torch's C extensions,
    and deleting those from `sys.modules` afterwards leaves them half-registered, so a
    later `import torch` in the same process fails with
    `SystemError: ... bad call flags`. Anything unavailable yields None so the
    dependent tests skip instead of erroring. `source` is a parameter so the failure
    path is testable.
    """
    source = str(source or ROOT / 'third_party' / 'sparkinfer')
    path_snapshot, modules_before = list(sys.path), set(sys.modules)
    try:
        sys.path.insert(0, source)
        from b12x.moe.fused_moe._impl import _projection_mixed_tile_config
        return _projection_mixed_tile_config
    except Exception:
        # A failed import may leave half-initialized b12x modules behind. Drop only
        # the newly added b12x ones: torch and the rest of the dependency graph are
        # shared with the rest of the session and unloading them corrupts later
        # imports (SystemError: bad call flags).
        for name in set(sys.modules) - modules_before:
            if name == 'b12x' or name.startswith('b12x.'):
                sys.modules.pop(name, None)
        return None
    finally:
        sys.path[:] = path_snapshot


POLICY_TILE = _load_planner_tile()


def _load_direct_route_policy():
    """The same helper production uses to choose direct vs packed routing.

    Imported the way the tile policy is, so the fixture follows the pin's rule
    instead of freezing a constant that happens to be right today.
    """
    path_snapshot = list(sys.path)
    try:
        sys.path.insert(0, str(ROOT / 'third_party' / 'sparkinfer'))
        from b12x.moe.fused_moe._impl import _projection_mixed_direct_topk_routes
        return _projection_mixed_direct_topk_routes
    except Exception:  # pragma: no cover - absence only relaxes the fixture
        return None
    finally:
        sys.path[:] = path_snapshot


DIRECT_ROUTES = _load_direct_route_policy()
# Positive placeholder used when the pinned planner is unavailable. Never compared
# against the planner; it exists so non-policy tests still carry a valid tile shape.
NEUTRAL_POLICY_TILE = [16, 32, 16, 32]

spec = importlib.util.spec_from_file_location('exl3_package_profiles',
    Path(__file__).resolve().parents[1] / 'tools/aot/package_exl3_aot.py')
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class PackageProfileTests(unittest.TestCase):
    def test_muse_uses_shared_tp_profiles_for_spark_and_rtx(self):
        for role in ('spark', 'coordinator'):
            profiles = package.profiles_for_role(role, 'muse')
            self.assertEqual(profiles, package.shard_profiles('muse', role))
            self.assertTrue(all('ep' not in dest for p in profiles for dest in p[-1]))
        profiles = package.profiles_for_role('coordinator', 'muse')
        self.assertIn(('rtx-tp2', 2048, 256, 8, 'fp32', ['rtx-tp2']), profiles)

    def test_muse_spark_policy_only_changes_qualified_exact_cells(self):
        qualified = {(1024, 1024): (64, (64, 256, 64, 256)),
            (896, 256): (64, (64, 128, 64, 256)),
            (896, 1024): (64, (64, 128, 64, 256)),
            (896, 2048): (64, (64, 128, 64, 256)),
            (896, 4096): (64, (64, 128, 64, 256)),
            (768, 256): (32, (64, 256, 64, 256)),
            (768, 1024): (64, (64, 256, 64, 256)),
            (640, 256): (64, (64, 128, 64, 256)),
            (640, 1024): (64, (64, 128, 64, 256)),
            (640, 2048): (64, (64, 128, 64, 256)),
            (640, 2752): (64, (64, 128, 64, 256)),
            (640, 4096): (64, (64, 128, 64, 256))}
        for width in (512, 640, 768, 896, 1024, 1280, 1408, 2048):
            for capacity in (1, 16, 80, 256, 1024, 2048, 2752, 4096):
                with self.subTest(width=width, capacity=capacity):
                    cell = package.spark_ws_cell('muse', 'spark', width, capacity)
                    if (width, capacity) not in qualified:
                        self.assertIsNone(cell)
                        continue
                    block, tile = qualified[width, capacity]
                    self.assertEqual(cell, dict(route_block=block, dynamic=True, tile=tile))
                    self.assertEqual(package.ws_route_block('muse', 'spark', width, capacity), block)
                    self.assertEqual(package.ws_tile('muse', 'spark', width, capacity), tile)
                    self.assertTrue(package.ws_dynamic_tiles('muse', 'spark', width, capacity))
        # Max-Q rankings are not PRO 6000 qualification: RTX remains unchanged.
        for width in (2048, 4096):
            for capacity in (256, 1024, 2048, 2752, 4096):
                self.assertIsNone(package.spark_ws_cell('muse', 'coordinator', width, capacity))
                self.assertEqual(package.ws_route_block('muse', 'coordinator', width, capacity),
                                 32 if capacity == 256 else 64)
                self.assertEqual(package.ws_tile('muse', 'coordinator', width, capacity), package.TILE_RTX_MIXED)

    @staticmethod
    def expected_policy_tile(variant):
        """Ask the pinned planner; never restate its numbers in a test."""
        # Two-tier fixture exports are direct-capacity-bound exactly as production;
        # with this pin the resolver says packed for the capacities used here.
        direct = (False if DIRECT_ROUTES is None else bool(DIRECT_ROUTES(
            variant['capacity'], variant['top_k'], direct_exl3=True)))
        return list(POLICY_TILE(None, hidden_size=5120, intermediate_size=variant['intermediate'],
                                token_count=variant['capacity'], direct_topk_routes=direct))

    @staticmethod
    def pinned_tile(variant):
        """The package's own answer for a variant: the pin, or the planner's value."""
        return None

    # How many ranks share one export per width, from the layout contract.
    expected_rank_count = {'tp2-rank': 2, 'tp3-rank': 3}

    @staticmethod
    def cuda_image(compute):
        image = bytearray(64)
        image[:6] = b'\x7fELF\x02\x01'
        struct.pack_into('<H', image, 18, 190)
        struct.pack_into('<I', image, 48, (10 * compute[0] + compute[1]) << 8)
        return image

    def build_fixture(self, root, role, bits, require=(), tiles=(), geometry='dsv4p',
                      capacities=(1, 80), compact=False, profiles=(), segments=False,
                      codebook='mcg', loopback=False, fitq_q_a8=False,
                      mul1_k2p5_pin=True, mul1_sm120_decode_pin=True, hy4f_live_core=False,
                      ml4_compact_pin=True, nemochonk_fitq_pin=True, qualify_mul1_a8=False,
                      fitq_a8_decode=False):
        args = argparse.Namespace(
            qualify_mul1_a8=qualify_mul1_a8, fitq_a8_decode=fitq_a8_decode,
            hy4f_live_core=hy4f_live_core, fitq_q_a8=fitq_q_a8, output=root / 'package', build_dir=root / 'build', role=role, geometry=geometry,
            bits=list(bits), capacities=','.join(map(str, capacities)),
            require_layout=list(require), tile=list(tiles), loopback=loopback,
            compact_companions=compact, profile=list(profiles), codebook=codebook,
            cxx='unused-cxx', cuda_include=root, cuda_libdir=root,
            cuda_driver=root / 'libcuda.so', runtime=root / 'libcute_dsl_runtime.so')
        args.runtime.write_bytes(b'runtime fixture')
        pinned = ModuleType('_pinned_sparkinfer')
        pinned.REVISION = 'fixture-revision'
        caps = ModuleType('_sparkinfer_capabilities')
        caps.supports_ml4_compact_sm121 = Mock(return_value=ml4_compact_pin)
        caps.require_routed_mul1 = Mock()
        caps.require_routed_mul1_k2p5 = Mock(side_effect=None if mul1_k2p5_pin else ValueError(
            'EXL3 routed-expert MUL1 K=2.5 (tiers 25/3) requires a newer SparkInfer pin '
            '(current revision fixture-revision has no MUL1_K2P5_BITS)'))
        caps.require_routed_fitq = Mock()
        caps.require_routed_fitq_q = Mock()
        caps.require_routed_fitq_q_a8 = Mock()
        caps.require_routed_fitq_a8_decode = Mock()
        caps.require_routed_fitq2_slots = Mock()
        # Each kernel's own menu: C6 decodes one code fewer here, the others a class's.
        caps.routed_fitq2_slot_menus = lambda: {
            (path, kernel): {name: (list(menu)[:n], (1 << len(list(menu)[:n])) - 1)
                             for name, menu in package.FITQ_SLOT_CLASSES.items()}
            for path, kernel, n in (('a8_decode', None, None), ('a16_decode', 'generic', None), ('a16_decode', 'c6', -1),
                                    ('a8_prefill', None, None), ('a16_prefill', None, None))}
        caps.require_routed_fitq_q_spark_a8 = Mock()
        caps.require_routed_ungated_clamped_relu2_fitq = Mock(
            side_effect=None if nemochonk_fitq_pin else ValueError(
                'EXL3 routed-expert ungated clamped_relu2 FITQ 2.0 requires a newer SparkInfer pin '
                '(current revision fixture-revision has no ungated clamped_relu2 FITQ 2.0 support)'
            )
        )
        self.pinned = pinned
        self.caps = caps
        caps.supports_routed_fitq_ws_a8 = Mock(return_value=True)
        caps.supports_routed_fitq_ws_a8_shared_rotation = Mock(return_value=True)
        caps.supports_routed_fitq_segments = Mock(return_value=True)
        caps.supports_routed_mul1_sm120_decode = Mock(return_value=mul1_sm120_decode_pin)
        exporter = ModuleType('export_b12x_exl3_aot')
        torch = ModuleType('torch')
        compute = [12, 1 if role == 'spark' and not loopback else 0]
        torch.cuda = SimpleNamespace(
            get_device_properties=Mock(return_value=SimpleNamespace(
                major=compute[0], minor=compute[1], multi_processor_count=48)),
            get_device_capability=Mock(return_value=tuple(compute)),
            current_device=Mock(return_value=0),
            is_initialized=Mock(return_value=False))
        jobs = ModuleType('_export_jobs')
        jobs.export_jobs = lambda: 1
        jobs.export_slot = nullcontext
        image = self.cuda_image(compute)

        def export(raw, width, experts, capacity, tiers, routing, topk, dtype, **options):
            expected_routing = (
                'packed'
                if package.activation(geometry) in package.UNGATED_ACTIVATIONS or options.get('live_core')
                or options.get('a8_decode')
                else 'auto'
            )
            self.assertEqual(routing, expected_routing)
            key_options = {**options, 'routing': routing} if routing != 'auto' else options
            key = (width, experts, capacity, topk, dtype, json.dumps(key_options, sort_keys=True))
            identity = json.dumps([geometry, role, list(bits), tuple(compute), key], sort_keys=True)
            expected = root / 'build' / f'width{width}-{hashlib.sha256(identity.encode()).hexdigest()[:20]}' / f'm{capacity}'
            self.assertEqual(raw, expected)
            raw.mkdir(parents=True)
            meta = dict(capacity=capacity, intermediate=width, experts=experts,
                        top_k=topk, output_dtype=dtype, bits=list(tiers),
                        blocks_per_sm=options.get('blocks_per_sm', 1),
                        compute=compute, sparkinfer_revision=pinned.REVISION)
            for label in ('v41_exl3_core', 'v41_exl3_sum'):
                (raw / f'{label}.o').write_bytes(image)
            if hy4f_live_core and capacity == 80:
                self.assertIs(options['live_core'], True)
                for field, label in [('header_core', 'v41_exl3_headercore'), ('header_sum', 'v41_exl3_headersum')]:
                    meta[field] = dict(label=label)
                    (raw / f'{label}.o').write_bytes(image)
            meta['objects'] = [dict(label=label) for label in ('v41_exl3_core', 'v41_exl3_sum')]
            # Preserve the policy's options in the fake export record.
            allowed = {'tile', 'blocks_per_sm', 'route_block',
                       'hidden', 'swiglu_limit', 'decode_schedule',
                       'compact_weights', 'token_major_rotation', 'warp_specialized',
                       'wire_input', 'ws_input_stages', 'ws_dynamic_tiles', 'activation',
                       'row_addresses', 'codebook', 'activations',
                       'shared_fc1_rotation', 'broadcast_suh', 'mul1_routed_decode'}
            if fitq_q_a8 and options.get('activations') == 'a8' and not options.get('a8_decode') \
                    and (role == 'coordinator' or geometry in package.FITQ_CLAMPED_PAIR_A8_GEOMETRIES):
                allowed.add('fitq_q_geometry')
                self.assertEqual(options['fitq_q_geometry'], geometry)
            if fitq_a8_decode:
                allowed.add('a8_decode')
            if geometry == 'ergo':
                allowed.add('fc2_dtype')
            if hy4f_live_core and capacity == 80:
                allowed.add('live_core')
            self.assertLessEqual(set(options), allowed,
                                 'unexpected option consumed by the fake export')
            if codebook == 'fitq':
                meta['fitq_abi'] = 1
            meta['swiglu_limit'] = options.get('swiglu_limit', package.swiglu_limit(geometry))
            if 'activation' in options:
                meta['activation'] = options['activation']
            if 'fc2_dtype' in options:
                meta['fc2_dtype'] = options['fc2_dtype']
            if 'codebook' in options:
                self.assertIn(options['codebook'], ('mul1', 'fitq'))
                meta['codebook'] = options['codebook']
            if (qualify_mul1_a8 or (geometry, role, codebook) == ('glmf', 'coordinator', 'mul1')) and capacity > 128:
                rows, hidden = capacity * topk, options['hidden']
                route_rows = dict(allocation='rotation_gate', shape=[rows, hidden], bytes=rows * hidden * 2,
                                  dtype='torch.float16', zero_on_create=False)
                meta['buffers'] = dict(rotation_gate=route_rows, fc2=route_rows)
                meta['objects'][0]['pointer_slots'] = ['fc2']
                meta['objects'][1]['pointer_slots'] = ['fc2_ptr', 'output_ptr']
            if options.get('activations') == 'a8' and options.get('codebook') == 'mul1':
                self.assertTrue(options.get('warp_specialized'))
                meta.update(activations='a8', a8_form='fc2_rows')
            elif options.get('a8_decode'):
                self.assertFalse(options.get('warp_specialized') or 'route_block' in options)
                meta.update(activations='a8', a8_decode=True, decode_capacity=True)
            elif options.get('activations') == 'a8':
                self.assertEqual((options.get('codebook'), options.get('warp_specialized')), ('fitq', True))
                meta['activations'] = 'a8'
                meta['fitq_ws_a8'] = dict(abi_version=315, schedule='fused', zero_initialized=True,
                                          exclusive_owner=True, prefill_only=True)
                if options.get('shared_fc1_rotation'):
                    meta['fitq_ws_a8'].update(shared_fc1_rotation=True, prerotate=True, accum_bits=32,
                                               in_kernel_finalize=True)
                if options.get('broadcast_suh'):
                    meta['fitq_ws_a8'].update(broadcast_suh=True, prerotate=True, accum_bits=32,
                                               in_kernel_finalize=False)
            if options.get('compact_weights'):
                self.assertEqual(len(tiers), 2)
                meta.update(descriptor_rows=7, native_info_version=3)
            if 'warp_specialized' in options:
                meta['warp_specialized'] = options['warp_specialized']
            if options.get('ws_input_stages') is not None:
                meta['ws_input_stages'] = options['ws_input_stages']
            if options.get('ws_dynamic_tiles'):
                meta['ws_dynamic_tiles'] = True
            if options.get('wire_input'):
                meta['input_format'] = 'e4m3_k32'
            if options.get('row_addresses'):
                meta['row_addresses'] = True
                meta.setdefault('input_format', 'bf16')
                if options.get('activations') == 'a8':
                    meta['fitq_ws_a8']['fc2_split_rows'] = 6144
                    meta['segment_geometry'] = dict(fitq_a8=dict(rotation_row_bytes=width, rotation_per_token=True))
            if 'token_major_rotation' in options:
                meta['token_major_rotation'] = options['token_major_rotation']
            if 'route_block' in options:
                meta['route_block'] = options['route_block']
            if 'decode_schedule' in options:
                # Pure schedules are already canonical; retain the alias sentinel.
                schedule = options['decode_schedule']
                meta['decode_schedule'] = schedule if schedule.startswith('l2=') else f'canonical:{schedule}'
            if options.get('mul1_routed_decode'):
                meta['mul1_routed_decode'] = True
            if options.get('hidden') is not None:
                meta['hidden'] = options['hidden']
                self.assertEqual(options['hidden'], package.GEOMETRIES[geometry][0])
                self.assertEqual(options.get('swiglu_limit', 10.0), package.swiglu_limit(geometry))
            # Same derivation as the exporter: direct vs packed routing decides the
            # route bridge, so m1 needs it too whenever routing is packed.
            direct = (False if routing == 'packed' or DIRECT_ROUTES is None else bool(DIRECT_ROUTES(
                capacity, topk, direct_exl3=len(tiers) == 2)))
            meta['direct'] = direct
            meta['requires_route_preparation'] = not direct
            # The real exporter always records the tile it resolved, and the pinned policy differs per width *and* per capacity,
            # so the fixture asks the planner itself rather than restating numbers.
            if 'tile' in options:
                meta['tile'] = list(options['tile'])
            elif POLICY_TILE is None:
                # A positive placeholder that is clearly not a policy value: the
                # ungated tests only need "a tile was recorded and survives
                # verification", and verify() rejects zeros outright.
                meta['tile'] = list(NEUTRAL_POLICY_TILE)
            else:
                meta['tile'] = list(POLICY_TILE(None, hidden_size=package.GEOMETRIES[geometry][0],
                    intermediate_size=width, token_count=capacity,
                    direct_topk_routes=direct))
            if meta['requires_route_preparation']:
                routes = raw / 'routes'
                routes.mkdir()
                route_manifest = routes / 'v41_exl3_routes.json'
                route_manifest.write_text(json.dumps(
                    {'live_route_abi': 'header_cap_rows'} if options.get('live_core') else {}))
                meta['route_preparation'] = dict(manifest='routes/v41_exl3_routes.json',
                                                  sha256=package.digest(route_manifest))
            (raw / 'v41_exl3.json').write_text(json.dumps(meta))
            (raw / 'trellis_lut.bin').write_bytes(b'lut fixture')
            return meta

        def export_slots(raw, width, experts, capacity, slot_class, path, *, topk, output_dtype, hidden, swiglu_limit,
                         tile=None, activation='silu', slot_kernel=None, ws_dynamic_tiles=False, shared_fc1_rotation=False,
                         package_class=None):
            prefill = path.endswith('_prefill')
            raw.mkdir(parents=True)
            for label in ('v41_exl3_core', 'v41_exl3_sum'):
                (raw / f'{label}.o').write_bytes(image)
            menu, mask = caps.routed_fitq2_slot_menus()[path, slot_kernel][slot_class]
            reduce = path == 'a8_prefill'
            objects = [dict(label=label, pointer_slots=pointers, scalar_slots=scalars) for label, (pointers, scalars) in zip(
                ('v41_exl3_core', 'v41_exl3_sum'), package.fitq_slot_arguments(reduce))]
            meta = dict(capacity=capacity, intermediate=width, experts=experts, top_k=topk, output_dtype=output_dtype,
                        bits=list(package.FITQ_SLOT_CLASSES[package_class or slot_class]), blocks_per_sm=1, compute=compute,
                        sparkinfer_revision=pinned.REVISION, hidden=hidden, decode_capacity=not prefill, objects=objects,
                        swiglu_limit=swiglu_limit, codebook='fitq', fitq_abi=1, native_info_version=4, direct=False,
                        requires_route_preparation=True, tile=list(tile or NEUTRAL_POLICY_TILE),
                        fitq2_routed_layout='option_c_input_major',
                        fitq2_slots=dict(abi_version=1, slot_count=4, slot_class=slot_class, menu=menu, fitq_code_menu=mask,
                                         tile_order='input_major', path=path))
            if slot_kernel:
                meta['fitq2_slots']['kernel'] = slot_kernel
            if activation != 'silu':
                meta['activation'] = activation
            if experts > 512:
                meta['descriptor_bits'] = 10
            if path.startswith('a8_'):
                meta['activations'] = 'a8'
            if path == 'a8_decode':
                meta['a8_decode'] = True
            if path == 'a8_prefill':
                meta['buffers'] = dict(workspace=dict(
                    bytes=8192, dtype='torch.int32', allocation='workspace', zero_on_create=True))
                meta['fitq_ws_a8'] = dict(
                    schedule='fused', accum_bits=32, workspace_words=2048, tok_exp_off=4096, prerotate=True, prefill_only=True,
                    zero_initialized=True, exclusive_owner=True, in_kernel_finalize=shared_fc1_rotation,
                    activated_stride_bytes=(width + width // 16 + 15) // 16 * 16,
                    sum_input=dict(buffer='fc2', offset_bytes=0) if shared_fc1_rotation else dict(
                        buffer='workspace', offset_bytes=1536),
                    **({'shared_fc1_rotation': True} if shared_fc1_rotation else {'broadcast_suh': True}))
            if prefill:
                meta.update(route_block=64, warp_specialized=True)
                if ws_dynamic_tiles:
                    meta['ws_dynamic_tiles'] = True
            routes = raw / 'routes' / 'v41_exl3_routes.json'
            routes.parent.mkdir()
            routes.write_text('{}')
            meta['route_preparation'] = dict(manifest='routes/v41_exl3_routes.json', sha256=package.digest(routes))
            (raw / 'v41_exl3.json').write_text(json.dumps(meta))
            (raw / 'trellis_lut.bin').write_bytes(b'lut fixture')
            return meta

        exporter.export = Mock(side_effect=export)
        exporter.export_slots = Mock(side_effect=export_slots)

        def link(command, *, check):
            self.assertTrue(check)
            self.assertEqual(command[0], 'unused-cxx')
            Path(command[-1]).write_bytes(image)

        # Keep fake compiler modules in-process; exercise the real worker and
        # package assembly, not multiprocessing's serialization of local mocks.
        def compile_inline(payloads, _jobs):
            return [package.compile_variant(payload) for payload in payloads]

        # Ordinary segment coverage opts in. Qualified compact, FP32-reply and
        # partial-reply layouts must always ship their merged program (verify
        # requires it), including decode-only fixtures.
        real_policy = package.segment_export_options
        def segment_policy(*args, **kwargs):
            if (segments or kwargs.get('compact') or args[0] in package.FP32_REPLY_GEOMETRIES
                    or args[0] in package.PARTIAL_REPLY_GEOMETRIES):
                return real_policy(*args, **kwargs)
            return None
        aot_target = ModuleType('b12x._lib.aot_target')
        aot_target.describe_target = Mock(return_value=SimpleNamespace(capability=tuple(compute)))
        with patch.object(package, 'segment_export_options', side_effect=segment_policy), \
                patch.dict(sys.modules, {'_pinned_sparkinfer': pinned, '_sparkinfer_capabilities': caps,
                                     '_export_jobs': jobs,
                                     'export_b12x_exl3_aot': exporter, 'torch': torch,
                                     'b12x._lib.aot_target': aot_target}), \
                patch.object(package, 'compile_variants', side_effect=compile_inline), \
                patch.object(package.os, 'setsid'), \
                patch.object(package.subprocess, 'run', side_effect=link):
            package.build(args)
        with patch.dict(sys.modules, {'_sparkinfer_capabilities': caps}):
            manifest = package.verify(args.output, pinned.REVISION, args.runtime, role)
        return args.output, manifest, exporter.export.call_args_list, capacities

    def test_compile_cache_identity_tracks_options_without_invalidating_unchanged_cells(self):
        recipes = [
            {},
            {'ws_dynamic_tiles': True},
            {'ws_tile': (64, 128, 64, 256)},
            {'ws_input_stages': 2},
            {'wire_input': True},
            {'ws_route_block': 32},
            {},
        ]
        paths = []
        for recipe in recipes:
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                # Hold the remaining compiled options fixed so every changed
                # path proves isolation for exactly one option.
                values = dict(ws_dynamic_tiles=False, ws_tile=(64, 256, 64, 256),
                              ws_input_stages=None, wire_input=False, ws_route_block=64)
                values.update(recipe)
                for name, value in values.items():
                    stack.enter_context(patch.object(package, name, return_value=value))
                _, _, calls, _ = self.build_fixture(
                    Path(temporary), 'spark', (4, 5), geometry='muse',
                    capacities=(1024,), profiles=('tp4-width1024',))
                calls = [call for call in calls if not call.kwargs.get('row_addresses')]
                self.assertEqual(len(calls), 1)
                paths.append(calls[0].args[0].parent.name)
        self.assertEqual(paths[0], paths[-1])
        self.assertEqual(len(set(paths[:-1])), len(paths) - 1)

    def test_compact_companions_only_follow_selected_uneven_worlds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, manifest, calls, capacities = self.build_fixture(
                root, 'spark', (4, 5), geometry='glm', capacities=(1, 16),
                compact=True, profiles=('tp6-width256',))
            self.assertEqual(len(calls), 5)  # fixed and compact per capacity plus one segment
            compact_calls = [call for call in calls if call.kwargs.get('compact_weights')
                             and not call.kwargs.get('row_addresses')]
            self.assertEqual(len(compact_calls), 2)
            for call in compact_calls:
                self.assertEqual(call.args[1], 384)
                self.assertEqual(call.kwargs['tile'], (64, 128, 64, 128))
                self.assertNotIn('warp_specialized', call.kwargs)
                expected = package.default_decode_schedule('glm', 'spark', 'tp6-compact-width384',
                                                           call.args[3], [4, 5])
                self.assertEqual(call.kwargs.get('decode_schedule'), expected)
            self.assertEqual(manifest['requested_layouts'],
                             [f'tp6-compact-rank{rank}' for rank in range(6)])
            self.assertEqual(manifest['requested_capacities'], [1, 16])
            self.assertEqual(len(manifest['variants']), 22)
            for variant in manifest['variants']:
                compact = '-compact-' in variant['directory']
                self.assertEqual(variant.get('descriptor_rows'), 7 if compact else None)
                self.assertEqual(variant.get('native_info_version'), 3 if compact else None)
            # Re-sign the record: rejection must be semantic, not only a checksum.
            variant = next(v for v in manifest['variants'] if '-compact-' in v['directory'])
            path = output / variant['directory'] / 'v41_exl3.json'
            meta = json.loads(path.read_text())
            meta['descriptor_rows'] = 3
            path.write_text(json.dumps(meta))
            name = str(path.relative_to(output))
            manifest['files'][name] = {'bytes': path.stat().st_size, 'sha256': package.digest(path)}
            (output / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'descriptor contract mismatch'):
                package.verify(output)

    def test_v4pro_compact_recipe_does_not_inherit_retired_geometry(self):
        for capacity in (256, 1024, 2048, 2752, 4096):
            self.assertEqual(package.compact_ws_cell('dsv4p', 640, capacity),
                             (32 if capacity == 256 else 64, 128))
            self.assertEqual(package.compact_ws_tile('dsv4p', 'spark', 640, capacity),
                             (64, 128, 64, 256))

    def test_compact_ws_qualifies_measured_glm_cells(self):
        capacities = (1, 16, 80, 256, 1024, 2752, 4096)
        self.assertEqual([package.compact_warp_specialized('glm', 'spark', 384, c)
                          for c in capacities], [False] * 3 + [True] * 4)
        self.assertEqual([package.compact_ws_route_block('glm', 'spark', 384, c)
                          for c in capacities], [None] * 3 + [32, 64, 64, 64])
        # TP3 compact width 768 is the second measured cell: 64-row blocks at
        # every served capacity (32 ties at m256 and loses from m1024 up).
        self.assertEqual([package.compact_warp_specialized('glm', 'spark', 768, c)
                          for c in capacities], [False] * 3 + [True] * 4)
        self.assertEqual([package.compact_ws_route_block('glm', 'spark', 768, c)
                          for c in capacities], [None] * 3 + [64] * 4)
        for geometry in package.GEOMETRIES:
            for width in (256, 384, 512, 640, 768):
                for capacity in capacities:
                    self.assertEqual(package.compact_warp_specialized(geometry, 'spark', width, capacity),
                                     capacity > 80)
        self.assertFalse(package.compact_warp_specialized('glm', 'coordinator', 384, 4096))
        # The 192-wide FC1 tile wins from m1024 up on both measured widths;
        # m256 keeps the N128 tile that names the cooperative geometry.
        for width in (384, 768):
            self.assertEqual(package.ws_tile('glm', 'spark', width, 1024, compact=True),
                             package.TILE_384_COMPACT_N192)
            self.assertEqual(package.ws_tile('glm', 'spark', width, 2752, compact=True),
                             package.TILE_384_COMPACT_N192)
            self.assertEqual(package.ws_tile('glm', 'spark', width, 4096, compact=True),
                             package.TILE_384_COMPACT_N192)
            self.assertEqual(package.ws_tile('glm', 'spark', width, 256, compact=True),
                             package.TILE_384_COMPACT)
            self.assertEqual(package.compact_ws_tile('glm', 'spark', width, 4096),
                             package.TILE_384_COMPACT_N192)
            self.assertIsNone(package.compact_ws_tile('glm', 'coordinator', width, 4096))
        self.assertEqual(package.compact_ws_tile('glm', 'spark', 384, 256),
                         package.TILE_384_COMPACT)
        self.assertIsNone(package.compact_ws_tile('glm', 'spark', 384, 80))
        self.assertIsNone(package.ws_tile('glm', 'spark', 384, 80, compact=True))
        self.assertEqual(package.ws_tile('glm', 'spark', 640, 4096, compact=True), (64, 128, 64, 256))
        # Ordinary width-384 packs keep their 192-wide FC1 tile.
        self.assertEqual(package.ws_tile('glm', 'spark', 384, 4096), package.TILE_384)
        # The measured cells are the K4/K5 tier family; another tier pair is a
        # different, unmeasured cell.
        self.assertTrue(package.compact_ws_export('glm', 'spark', 384, 4096, (4, 5)))
        self.assertTrue(package.compact_ws_export('glm', 'spark', 768, 4096, (4, 5)))
        self.assertTrue(package.compact_ws_export('glm', 'spark', 384, 4096, (3, 4)))
        self.assertTrue(package.compact_ws_export('glm', 'spark', 768, 4096, (3, 4)))
        self.assertFalse(package.compact_ws_export('glm', 'spark', 384, 4096, (3, 4, 5)))
        self.assertFalse(package.compact_ws_export('glm', 'spark', 768, 4096, (3, 4, 5)))
        self.assertFalse(package.compact_ws_export('glm', 'spark', 384, 80, (4, 5)))
        self.assertFalse(package.compact_ws_export('glm', 'spark', 768, 80, (4, 5)))


    def test_compact_ws_qualifies_qwen_cells(self):
        capacities = (1, 16, 80, 256, 1024, 2752, 4096)
        # Qwen4 K4/K5 TP2 compact width 384: 32 rows at m256, 64 above.
        self.assertEqual([package.compact_warp_specialized('qwen4', 'spark', 384, c)
                          for c in capacities], [False] * 3 + [True] * 4)
        self.assertEqual([package.compact_ws_route_block('qwen4', 'spark', 384, c)
                          for c in capacities], [None] * 3 + [32, 64, 64, 64])
        # TP3 and TP4 share width 256 and take 64 at every served capacity.
        self.assertEqual([package.compact_warp_specialized('qwen4', 'spark', 256, c)
                          for c in capacities], [False] * 3 + [True] * 4)
        self.assertEqual([package.compact_ws_route_block('qwen4', 'spark', 256, c)
                          for c in capacities], [None] * 3 + [64] * 4)
        for width in (256, 384, 640):
            for capacity in (256, 512, 1536, 8192):
                self.assertTrue(package.compact_warp_specialized('qwen4', 'spark', width, capacity))
        self.assertFalse(package.compact_warp_specialized('qwen4', 'coordinator', 384, 4096))
        for capacity in (256, 1024, 2752, 4096):
            self.assertEqual(package.ws_tile('qwen4', 'spark', 256, capacity,
                                             compact=True),
                             package.TILE_384_COMPACT)
        self.assertIsNone(package.ws_tile('qwen4', 'spark', 256, 80, compact=True))
        # Qwen4 width 384 divides 192: the large capacities consolidate onto
        # the N192 arm and m256 keeps N128 behind the 32-row block.
        self.assertEqual([package.ws_tile('qwen4', 'spark', 384, c, compact=True)
                          for c in capacities],
                         [None] * 3 + [package.TILE_384_COMPACT]
                         + [package.TILE_384_COMPACT_N192] * 3)
        # All two-tier pairs use the same width/capacity recipe.
        self.assertTrue(package.compact_ws_export('qwen4', 'spark', 384, 4096, (4, 5)))
        self.assertTrue(package.compact_ws_export('qwen4', 'spark', 256, 4096, (4, 5)))
        self.assertTrue(package.compact_ws_export('qwen4', 'spark', 384, 4096, (3, 4)))
        self.assertTrue(package.compact_ws_export('qwen4', 'spark', 256, 4096, (3, 4)))
        # GLM Flash K3/K4: TP6 compact width 384 and TP3 compact width 768
        # both take 32-row N128 blocks at m256 and 64-row N192 blocks above.
        for width in (384, 768):
            self.assertEqual([package.compact_warp_specialized('glmf', 'spark', width, c)
                              for c in capacities], [False] * 3 + [True] * 4)
            self.assertEqual([package.compact_ws_route_block('glmf', 'spark', width, c)
                              for c in capacities], [None] * 3 + [32, 64, 64, 64])
            self.assertEqual([package.ws_tile('glmf', 'spark', width, c, compact=True)
                              for c in capacities],
                             [None] * 3 + [package.TILE_384_COMPACT]
                             + [package.TILE_384_COMPACT_N192] * 3)
            self.assertTrue(package.compact_ws_export('glmf', 'spark', width, 4096, (3, 4)))
            self.assertTrue(package.compact_ws_export('glmf', 'spark', width, 4096, (4, 5)))
        for capacity in capacities:
            self.assertEqual(package.compact_warp_specialized('glmf', 'spark', 512, capacity), capacity > 80)

    def test_compact_glm_ws_prefill_export_and_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _output, manifest, calls, _ = self.build_fixture(
                root, 'spark', (4, 5), geometry='glm', capacities=(1, 4096),
                compact=True, profiles=('tp6-width256',))
            compact_calls = [call for call in calls if call.kwargs.get('compact_weights')]
            ws_calls = [call for call in compact_calls if call.args[3] == 4096]
            self.assertTrue(ws_calls)
            for call in ws_calls:
                self.assertTrue(call.kwargs['warp_specialized'])
                self.assertEqual(call.kwargs['route_block'], 64)
                self.assertEqual(call.kwargs['tile'], package.TILE_384_COMPACT_N192)
                self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                self.assertNotIn('token_major_rotation', call.kwargs)
                self.assertNotIn('wire_input', call.kwargs)
                self.assertNotIn('ws_input_stages', call.kwargs)
            for call in [call for call in compact_calls if call.args[3] == 1]:
                self.assertNotIn('warp_specialized', call.kwargs)
                self.assertEqual(call.kwargs['tile'], (64, 128, 64, 128))
            variant = next(v for v in manifest['variants']
                           if '-compact-' in v['directory'] and v['capacity'] == 4096)
            self.assertTrue(variant['warp_specialized'])
            self.assertEqual(variant['tile'], list(package.TILE_384_COMPACT_N192))
            self.assertEqual(variant['route_block'], 64)
            self.assertTrue(variant['ws_dynamic_tiles'])

    def test_step5_measured_spark_cells_do_not_extrapolate(self):
        measured = {(256, 256), (256, 4096), (384, 256), (384, 1024)}
        for width in (256, 384, 512):
            for rows in (1, 16, 80, 256, 1024, 2048, 2752, 4096):
                with self.subTest(width=width, rows=rows):
                    cell = package.spark_ws_cell('step5', 'spark', width, rows)
                    if (width, rows) in measured:
                        tile = (64, 256, 64, 256) if (width, rows) == (256, 4096) else package.TILE_RTX_MIXED
                        self.assertEqual(cell, dict(route_block=64, dynamic=True, tile=tile))
                        self.assertTrue(package.ws_dynamic_tiles('step5', 'spark', width, rows))
                        self.assertEqual(package.ws_tile('step5', 'spark', width, rows), tile)
                    else:
                        self.assertIsNone(cell)
                        self.assertFalse(package.ws_dynamic_tiles('step5', 'spark', width, rows))
                        self.assertIsNone(package.ws_tile('step5', 'spark', width, rows))
                    self.assertFalse(package.wire_input('step5', 'spark', width, rows))
                    self.assertEqual(package.ws_dynamic_tiles('step5', 'spark', width, rows, compact=True),
                                     package.compact_warp_specialized('step5', 'spark', width, rows))
        for width in (768, 1536):
            for rows in (256, 1024, 2048, 2752, 4096):
                with self.subTest(role='coordinator', width=width, rows=rows):
                    self.assertIsNone(package.spark_ws_cell('step5', 'coordinator', width, rows))
                    self.assertEqual(package.coordinator_ws_cell('step5', 'coordinator', width, rows),
                                     package._WS_S14_M256 if rows == 256 else package._WS_S14)

    def test_ordinary_spark_ws_cells_preserve_compact_cache_keys(self):
        for geometry, bits in (('qwen4', (4, 5)),):
            with self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as temporary:
                _, _, calls, _ = self.build_fixture(
                    Path(temporary), 'spark', bits, geometry=geometry,
                    capacities=(2048, 2752), compact=True)
                compact_calls = [call for call in calls
                                 if call.kwargs.get('compact_weights')
                                 and call.kwargs.get('warp_specialized')]
                self.assertTrue(compact_calls)
                for call in compact_calls:
                    self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                    self.assertEqual(call.kwargs['route_block'], 64)
                    self.assertFalse(call.kwargs.get('token_major_rotation', False))

    def test_compact_ws_small_capacity_keeps_the_32_row_block(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _output, manifest, calls, _ = self.build_fixture(
                root, 'spark', (4, 5), geometry='glm', capacities=(256, 1024, 4096),
                compact=True, profiles=('tp6-width256',))
            ws_calls = [call for call in calls if call.kwargs.get('compact_weights')
                        and call.kwargs.get('warp_specialized') and not call.kwargs.get('row_addresses')]
            self.assertEqual({call.args[3]: call.kwargs['route_block'] for call in ws_calls},
                             {256: 32, 1024: 64, 4096: 64})
            tiles = {call.args[3]: call.kwargs['tile'] for call in ws_calls}
            self.assertEqual(tiles, {256: package.TILE_384_COMPACT,
                                     1024: package.TILE_384_COMPACT_N192,
                                     4096: package.TILE_384_COMPACT_N192})
            for variant in manifest['variants']:
                if '-compact-' in variant['directory'] and variant['capacity'] == 256:
                    self.assertEqual(variant['route_block'], 32)
                    self.assertEqual(variant['tile'], list(package.TILE_384_COMPACT))

    def test_compact_unmeasured_tier_family_uses_same_ws_recipe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, manifest, calls, _ = self.build_fixture(
                root, 'spark', (3, 4), geometry='glm', capacities=(4096,),
                compact=True, profiles=('tp6-width256',))
            compact_calls = [call for call in calls if call.kwargs.get('compact_weights')]
            self.assertTrue(compact_calls)
            for call in compact_calls:
                self.assertTrue(call.kwargs['warp_specialized'])
                self.assertEqual(call.kwargs['tile'], (64, 192, 64, 256))
            package.verify(output)
            # The same package may not claim the qualified cell's contract.
            variant = next(v for v in manifest['variants']
                           if '-compact-' in v['directory'] and v['capacity'] == 4096)
            path = output / variant['directory'] / 'v41_exl3.json'
            meta = json.loads(path.read_text())
            meta.update(warp_specialized=True, route_block=64,
                        ws_dynamic_tiles=True, tile=list(package.TILE_384_COMPACT))
            path.write_text(json.dumps(meta))
            manifest['files'][str(path.relative_to(output))] = {
                'bytes': path.stat().st_size, 'sha256': package.digest(path)}
            (output / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'invalid compact geometry or execution contract'):
                package.verify(output)

    def test_compact_ws_verifier_rejects_unqualified_execution_contracts(self):
        cases = [
            ('glm', 384, 256, (4, 5), {'route_block': 64}),
            ('glm', 384, 1024, (4, 5), {'route_block': 32}),
            ('glm', 384, 256, (4, 5), {'ws_dynamic_tiles': False}),
            ('glm', 384, 256, (4, 5), {'ws_input_stages': 3}),
            ('glm', 384, 256, (4, 5), {'token_major_rotation': True}),
            ('glm', 384, 256, (4, 5), {'fused_input_rotation': True}),
            ('glm', 384, 1024, (4, 5), {'tile': [64, 128, 64, 128]}),
            ('glm', 768, 4096, (4, 5), {'tile': [64, 128, 64, 256]}),
            ('glmf', 384, 4096, (3, 4), {'tile': [64, 128, 64, 256]}),
            ('glm', 384, 80, (4, 5), {}),
            # Measured cells with the wrong per-capacity block: width 256 takes
            # 64 rows at m256, V4.1 width 640 takes 32.
            ('qwen4', 256, 256, (4, 5), {'route_block': 32}),
            # A measured width of another tier pair, and compact cells that
            # were never measured, may not claim the warp-specialized contract.
        ]
        # Reuse the built fixture across mutations that share (geometry, capacity, bits).
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            fixtures = {}
            for geometry, width, capacity, bits, overrides in cases:
                key = (geometry, capacity, bits)
                if key not in fixtures:
                    sub = base / f'{geometry}-{capacity}-{"_".join(map(str, bits))}'
                    sub.mkdir()
                    out, man, _, _ = self.build_fixture(
                        sub, 'spark', bits, geometry=geometry, capacities=(capacity,), compact=True)
                    fixtures[key] = (out, (out / 'manifest.json').read_text())
                output, orig_manifest_text = fixtures[key]
                manifest = json.loads(orig_manifest_text)
                with self.subTest(geometry=geometry, width=width, capacity=capacity, overrides=overrides):
                    variant = next(v for v in manifest['variants']
                                   if '-compact-' in v['directory'] and v['intermediate'] == width)
                    path = output / variant['directory'] / 'v41_exl3.json'
                    orig_meta_text = path.read_text()
                    try:
                        meta = json.loads(orig_meta_text)
                        # Seed the policy's own block/tile so a case fails only for
                        # what it overrides; an unqualified cell falls back to the
                        # canonical N128 contract, which the verifier still rejects.
                        block = package.compact_ws_route_block(geometry, 'spark', width, capacity)
                        tile = package.ws_tile(geometry, 'spark', width, capacity, compact=True)
                        meta.update(warp_specialized=True,
                                    route_block=block if block is not None else 64,
                                    ws_dynamic_tiles=True,
                                    tile=list(tile) if tile is not None
                                    else list(package.TILE_384_COMPACT))
                        meta.update(overrides)
                        path.write_text(json.dumps(meta))
                        manifest['files'][str(path.relative_to(output))] = {
                            'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                        (output / 'manifest.json').write_text(json.dumps(manifest))
                        with self.assertRaisesRegex(ValueError, 'invalid compact geometry or execution contract'):
                            package.verify(output)
                    finally:
                        path.write_text(orig_meta_text)
                        (output / 'manifest.json').write_text(orig_manifest_text)

    def test_compact_segments_share_one_program_and_keep_singleton_input_contract(self):
        for geometry, world, width, codebook in [('glm', 6, 384, 'mcg'), ('hy4', 6, 384, 'mul1'),
                                                 ('ml4', 5, 1280, 'mcg'), ('inkling2', 4, 640, 'mcg')]:
            with self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as temporary:
                output, manifest, calls, _ = self.build_fixture(
                    Path(temporary), 'spark', (4, 5), geometry=geometry, codebook=codebook,
                    capacities=(2752,), compact=True, segments=True, profiles=(f'tp{world}-width{width}',))
                self.assertEqual(sum(bool(c.kwargs.get('compact_weights') and c.kwargs.get('row_addresses'))
                                     for c in calls), 1)
                variants = {v['directory']: v for v in manifest['variants']}
                for rank in range(world):
                    layout = f'tp{world}-compact-rank{rank}'
                    self.assertEqual(variants[f'{layout}/m2752'].get('input_format', 'bf16'), 'bf16')
                    segment = variants[f'{layout}/m8192-segments']
                    self.assertEqual((segment['descriptor_rows'], segment['native_info_version']), (7, 3))
                    self.assertEqual(segment['input_format'], 'e4m3_k32')
                    self.assertEqual(segment['tile'], [64, 192, 64, 256])
                name = f"{segment['directory']}/v41_exl3.json"
                meta = json.loads((output / name).read_text())
                for key, bad in [('tile', [64, 256, 64, 256]), ('input_format', 'bf16'),
                                 ('ws_input_stages', 4), ('ws_dynamic_tiles', False), ('route_block', 32),
                                 ('direct', True), ('requires_route_preparation', False), ('activations', 'a8'),
                                 ('descriptor_rows', 3), ('native_info_version', 2)]:
                    # Reseal the file and mirror the forged claim in the variant.
                    # The execution policy must reject it independently of hashes.
                    (output / name).write_text(json.dumps({**meta, key: bad}))
                    manifest['files'][name] = dict(bytes=(output / name).stat().st_size,
                                                   sha256=package.digest(output / name))
                    original = segment.copy()
                    segment[key] = bad
                    (output / 'manifest.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, 'compact|descriptor'):
                        package.verify(output)
                    segment.clear()
                    segment.update(original)

    def test_compact_segments_require_the_qualified_world_and_complete_inventory(self):
        for geometry, codebook in [('glm', 'mcg'), ('hy4', 'mul1')]:
            with self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as temporary:
                output, manifest, _, _ = self.build_fixture(Path(temporary), 'spark', (4, 5),
                    geometry=geometry, codebook=codebook, capacities=(2752,), compact=True,
                    profiles=('tp6-width384', 'tp7-width384'))
                programs = [v for v in manifest['variants'] if v.get('row_addresses')]
                self.assertEqual({v['directory'] for v in programs},
                                 {f'tp6-compact-rank{rank}/m8192-segments' for rank in range(6)})
                # A pre-change package lacking even one admitted program must fail,
                # even if its remaining files and signatures are consistent.
                manifest['variants'].remove(programs[-1])
                for name in list(manifest['files']):
                    if name.startswith(programs[-1]['directory'] + '/'):
                        (output / name).unlink()
                        del manifest['files'][name]
                (output / 'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'missing compact segments'):
                    package.verify(output)

    def test_compact_decode_preserves_cooperative_cache_keys(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, manifest, calls, _ = self.build_fixture(
                root, 'spark', (4, 5), geometry='qwen4', capacities=(1, 16),
                compact=True, profiles=('tp2-width384', 'tp2-width256'))
            compact = [call for call in calls if call.kwargs.get('compact_weights')]
            self.assertTrue(compact)
            for call in compact:
                self.assertNotIn('warp_specialized', call.kwargs)
                self.assertTrue(call.kwargs['compact_weights'])
            self.assertTrue(any('-compact-' in v['directory'] for v in manifest['variants']))

    def test_unmeasured_compact_cell_switches_prefill_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _output, _manifest, calls, _ = self.build_fixture(
                root, 'spark', (2, 3), geometry='glm', capacities=(16, 4096),
                compact=True, profiles=('tp3-width768',))
            compact_calls = [call for call in calls if call.kwargs.get('compact_weights')]
            self.assertTrue(compact_calls)
            for call in compact_calls:
                ws = call.args[3] > 80
                self.assertEqual(call.kwargs.get('warp_specialized', False), ws)
                self.assertEqual(call.kwargs['tile'], (64, 192, 64, 256) if ws else (64, 128, 64, 128))

    def test_compact_even_control_preserves_legacy_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            _output, manifest, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (4, 5), geometry='glm', capacities=(1, 16),
                compact=True, profiles=('tp2-width1024',))
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(not call.kwargs.get('compact_weights') for call in calls))
            self.assertNotIn('requested_layouts', manifest)
            self.assertEqual({v['directory'].split('/')[0] for v in manifest['variants']},
                             {'tp2-rank0', 'tp2-rank1'})

    def test_compact_rejects_coordinator_and_non_two_tier_before_cuda(self):
        for role, bits in [('coordinator', (4, 5)), ('spark', (2, 3, 4))]:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as temporary:
                with self.assertRaisesRegex(ValueError, 'two-tier Spark exports|two decoder tiers'):
                    self.build_fixture(Path(temporary), role, bits, compact=True)

    def test_compact_profile_inventory_uses_h128_ceil_only_when_uneven(self):
        expected = {'glm': {3: 768, 5: 512, 6: 384, 7: 384},
                    'qwen4': {2: 384, 3: 256, 4: 256},
                    'dsv4p': {5: 640, 7: 512}}
        for geometry, widths in expected.items():
            profiles = package.build_profiles('spark', geometry)
            companions = package.compact_profiles(geometry, profiles)
            self.assertEqual({int(name.split('-')[0][2:]): width
                              for name, width, *_ in companions}, widths)

    def assert_layouts(self, manifest, capacities, expected, bits):
        variants = {v['directory']: v for v in manifest['variants']}
        self.assertEqual(set(variants),
                         {f'{layout}/m{capacity}' for layout in expected for capacity in capacities})
        for directory, variant in variants.items():
            width, experts, topk, dtype = expected[directory.split('/')[0]]
            self.assertEqual((variant['intermediate'], variant['experts'], variant['top_k'],
                              variant['output_dtype']), (width, experts, topk, dtype))
            self.assertEqual(variant['bits'], list(bits))

    def test_spark_disjoint_families_include_tp2_tp3_and_preserve_tp4(self):
        """One Spark package serves TP4, exact TP2 and exact TP3 ownership.

        I=3072 contains 24 native H128 blocks. Worlds 2..8 split those
        blocks without padding; worlds 5 and 7 have unequal rank widths.
        Equal width/options share one compile even across different worlds.
        """
        expected = {f'tp4-rank{rank}': (768, 384, 6, 'bf16')
                    for rank in range(4)}
        expected.update({f'tp2-rank{rank}': (1536, 384, 6, 'bf16') for rank in range(2)})
        expected.update({f'tp3-rank{rank}': (1024, 384, 6, 'bf16') for rank in range(3)})
        expected.update({f'tp6-rank{rank}': (512, 384, 6, 'bf16') for rank in range(6)})
        expected.update({f'tp5-rank{rank}': (640 if rank < 4 else 512, 384, 6, 'bf16')
                         for rank in range(5)})
        expected.update({f'tp7-rank{rank}': (512 if rank < 3 else 384, 384, 6, 'bf16')
                         for rank in range(7)})
        expected.update({f'tp8-rank{rank}': (384, 384, 6, 'bf16') for rank in range(8)})
        for bits in ((2, 3), (3, 4)):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as temporary:
                output, manifest, calls, capacities = self.build_fixture(Path(temporary), 'spark', bits)
                self.assert_layouts(manifest, capacities, expected, bits)
                self.assertEqual(len(calls), 6 * len(capacities))
                self.assertEqual({call.args[1] for call in calls}, {384, 512, 640, 768, 1024, 1536})
                for group, width in (('tp2-rank', 1536), ('tp3-rank', 1024)):
                    for capacity in capacities:
                        shared = [call for call in calls
                                  if call.args[1] == width and call.args[3] == capacity]
                        self.assertEqual(
                            len(shared), 1,
                            f'compile width {width} once per capacity, not per rank')
                        ranks = sorted(layout for layout in expected if layout.startswith(group))
                        self.assertEqual(len(ranks), self.expected_rank_count[group])
                        first = output / f'{ranks[0]}/m{capacity}'
                        for twin_layout in ranks[1:]:
                            twin = output / f'{twin_layout}/m{capacity}'
                            for path in first.rglob('*'):
                                if path.is_file():
                                    self.assertEqual(
                                        path.read_bytes(),
                                        (twin / path.relative_to(first)).read_bytes())

    def test_qwen_spark_tp1_packages_whole_width_bf16_experts(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, calls, capacities = self.build_fixture(
                Path(temporary), 'spark', (4, 5), require=['tp1-rank0'], geometry='qwen4')
            self.assertEqual(manifest['geometry'], 'qwen4')
            self.assertEqual(manifest['requested_layouts'], ['tp1-rank0'])
            variants = [v for v in manifest['variants'] if v['directory'].startswith('tp1-rank0/')]
            self.assertEqual(len(variants), len(capacities))
            for variant in variants:
                self.assertEqual((variant['intermediate'], variant['experts'], variant['top_k'],
                                  variant['output_dtype'], variant['bits']), (640, 512, 10, 'bf16', [4, 5]))
                meta = json.loads((output / variant['directory'] / 'v41_exl3.json').read_text())
                self.assertEqual(meta['hidden'], 2560)
            whole = [call for call in calls if call.args[1] == 640]
            self.assertEqual(len(whole), len(capacities))
            for call in whole:
                self.assertEqual(call.kwargs['hidden'], 2560)
                self.assertIsNone(call.kwargs['swiglu_limit'])

    def test_glmf_spark_tp4_decode_capacities_carry_the_gb10_schedule(self):
        """GLM 5.3 Flash's TP4 decode exports (m1, m80) get an m<capacity>-gb10 sibling with
        the gb10 decode schedule, compiled once per capacity and shared by the four ranks;
        default m1/m80 instead carry the measured pure evict-first identity."""
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, calls, capacities = self.build_fixture(
                Path(temporary), 'spark', (3, 4), geometry='glmf')
            scheduled = {v['directory']: v for v in manifest['variants'] if 'schedule' in v}
            self.assertEqual(set(scheduled), {f'tp4-rank{rank}/m{capacity}-gb10'
                                              for rank in range(4) for capacity in capacities})
            for directory, variant in scheduled.items():
                self.assertEqual((variant['schedule'], variant['decode_schedule']),
                                 ('gb10', 'canonical:gb10'))
                meta = json.loads((output / directory / 'v41_exl3.json').read_text())
                self.assertEqual(meta['decode_schedule'], 'canonical:gb10')
                default = json.loads((output / directory.removesuffix('-gb10') / 'v41_exl3.json').read_text())
                self.assertEqual(default['decode_schedule'], package.PURE_EVICT_FIRST)
                default_variant = next(v for v in manifest['variants']
                                       if v['directory'] == directory.removesuffix('-gb10'))
                self.assertNotIn('schedule', default_variant)
                self.assertEqual(default_variant['decode_schedule'], default['decode_schedule'])
                # m80-gb10 runs 64x128 tiles at two CTAs per SM; m1-gb10 keeps the default tile.
                wide = directory.endswith('/m80-gb10')
                self.assertEqual(variant['blocks_per_sm'], 2 if wide else 1)
                if wide:
                    self.assertEqual(variant['tile'], [64, 128, 64, 128])
                    self.assertNotIn('tile_requested', variant)
            gb10 = [call for call in calls if call.kwargs.get('decode_schedule') == 'gb10']
            self.assertEqual(sorted(call.args[3] for call in gb10), sorted(capacities))
            self.assertTrue(all(call.args[1] == 512 for call in gb10))
            for call in gb10:
                expected = ({'tile': (64, 128, 64, 128), 'blocks_per_sm': 2} if call.args[3] == 80 else {})
                self.assertEqual({key: call.kwargs[key] for key in ('tile', 'blocks_per_sm')
                                  if key in call.kwargs}, expected)
            self.assertEqual(len(calls) - len(gb10), 7 * len(capacities))
            self.assertEqual({call.args[1] for call in calls if call not in gb10},
                             {256, 384, 512, 640, 768, 1024})
            expected_layouts = {f'tp{world}-rank{rank}/m{capacity}'
                                for world in range(2, 9) for rank in range(world)
                                for capacity in capacities}
            self.assertEqual({v['directory'] for v in manifest['variants'] if 'schedule' not in v},
                             expected_layouts)

    def test_verify_rejects_a_relabelled_decode_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, _, _ = self.build_fixture(Path(temporary), 'spark', (3, 4), geometry='glmf')
            for mutate in (lambda v: v.pop('schedule'), lambda v: v.update(decode_schedule='l2=2'),
                           lambda v: v.update(schedule='gb11')):
                broken = json.loads(json.dumps(manifest))
                mutate(next(v for v in broken['variants'] if v.get('schedule') == 'gb10'))
                (output / 'manifest.json').write_text(json.dumps(broken))
                with self.assertRaisesRegex(ValueError, 'decode schedule mismatch'):
                    package.verify(output)

    def test_decode_schedules_leave_every_other_family_untouched(self):
        for geometry in package.GEOMETRIES:
            for role in ('spark', 'coordinator'):
                for profile, *_ in package.profiles_for_role(role, geometry):
                    for capacity in (1, 16, 80, 256, 1024, 4096):
                        variants = package.decode_schedule_variants(geometry, role, profile, capacity)
                        options = {1: {'decode_schedule': 'gb10'},
                                   80: {'decode_schedule': 'gb10', 'tile': (64, 128, 64, 128),
                                        'blocks_per_sm': 2}}
                        expected = ([('gb10', options[capacity])]
                                    if (geometry, role) == ('glmf', 'spark')
                                    and profile.startswith('tp4-') and capacity in (1, 80) else [])
                        self.assertEqual(variants, expected, (geometry, role, profile, capacity))

    def test_requested_layouts_are_recorded_and_reverified(self):
        """A declared contract survives into verify(); its absence does not (v9)."""
        require = ['tp3-rank0', 'tp3-rank1', 'tp3-rank2']
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, _, _ = self.build_fixture(Path(temporary), 'spark', (2, 3),
                                                        require=require)
            self.assertEqual(manifest['requested_layouts'], require)
            self.assertEqual(package.verify(output, 'fixture-revision'), manifest)

    def test_spark_decode_cells_carry_the_measured_gb10_recipe(self):
        """ML4/Muse/Step-5 TP6 decode: 128-wide tiles at two CTAs per SM, evict-first."""
        cells = {
            ('ml4', 'tp6-width1024', (4, 5)),
            ('muse', 'tp6-width768', (4, 5)),
            ('muse', 'tp6-width640', (4, 5)),
            ('muse', 'tp6-compact-width768', (4, 5)),
            ('step5', 'tp6-width256', (4, 6)),
        }
        recipe = dict(decode_schedule=package.PURE_EVICT_FIRST,
                      tile=(64, 128, 64, 128), blocks_per_sm=2)
        for geometry, profile, bits in cells:
            for capacity in (1, 80):
                with self.subTest(geometry=geometry, profile=profile, capacity=capacity):
                    self.assertEqual(package.spark_decode_cell(
                        geometry, 'spark', profile, capacity, list(bits)), recipe)
                    self.assertEqual(package.default_decode_schedule(
                        geometry, 'spark', profile, capacity, list(bits)), package.PURE_EVICT_FIRST)
            # Prefill capacities, the other role, and every other bit pair keep the control.
            for capacity in (16, 256, 1024, 4096):
                self.assertIsNone(package.spark_decode_cell(geometry, 'spark', profile, capacity, list(bits)))
                self.assertIsNone(package.default_decode_schedule(geometry, 'spark', profile, capacity,
                                                                  list(bits)))
            self.assertIsNone(package.spark_decode_cell(geometry, 'coordinator', profile, 1, list(bits)))
            self.assertIsNone(package.default_decode_schedule(geometry, 'coordinator', profile, 1,
                                                              list(bits)))
            self.assertIsNone(package.spark_decode_cell(geometry, 'spark', profile, 1, [4, 4]))

    def test_ml4_compact_tp5_decode_requires_sm121_and_synchronized_pin(self):
        for loopback, supported in ((False, True), (False, False), (True, True)):
            with self.subTest(loopback=loopback, supported=supported), tempfile.TemporaryDirectory() as temporary:
                output, manifest, calls, capacities = self.build_fixture(
                    Path(temporary), 'spark', (4, 5), geometry='ml4', capacities=(1, 80, 128, 256),
                    compact=True, profiles=('tp5-width1280',), loopback=loopback, ml4_compact_pin=supported)
                compact = {c.args[3]: c.kwargs for c in calls if c.kwargs.get('compact_weights')}
                self.assertTrue(set(capacities) <= compact.keys())
                for capacity, options in compact.items():
                    if supported and not loopback and capacity in (1, 80):
                        self.assertEqual(options['blocks_per_sm'], 2)
                        self.assertEqual(options['decode_schedule'], package.PURE_EVICT_FIRST)
                    else:
                        self.assertNotIn('blocks_per_sm', options)
                        self.assertNotIn('decode_schedule', options)
                self.assertEqual(package.verify(output, 'fixture-revision'), manifest)

    def test_spark_decode_cells_export_and_reverify(self):
        for geometry, bits, profile, compact in (('ml4', (4, 5), 'tp6-width1024', False),
                                                 ('muse', (4, 5), 'tp6-width768', True),
                                                 ('step5', (4, 6), 'tp6-width256', False)):
            with self.subTest(geometry=geometry, profile=profile), tempfile.TemporaryDirectory() as temporary:
                output, manifest, calls, _ = self.build_fixture(
                    Path(temporary), 'spark', bits, geometry=geometry,
                    capacities=(1, 80, 256), compact=compact, profiles=(profile,))
                decode = [call for call in calls if call.args[3] in (1, 80)
                          and call.kwargs.get('compact_weights', False) == compact]
                self.assertTrue(decode)
                for call in decode:
                    self.assertEqual(call.kwargs['tile'], (64, 128, 64, 128))
                    self.assertEqual(call.kwargs['blocks_per_sm'], 2)
                    self.assertEqual(call.kwargs['decode_schedule'], package.PURE_EVICT_FIRST)
                # A prefill capacity at the same width keeps the cooperative control.
                for call in calls:
                    if call.args[3] == 256 and call.kwargs.get('compact_weights', False) == compact:
                        self.assertNotEqual(call.kwargs.get('decode_schedule'), package.PURE_EVICT_FIRST)
                self.assertEqual(package.verify(output, 'fixture-revision'), manifest)

    def test_requesting_a_layout_the_role_cannot_build_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError) as caught:
                self.build_fixture(Path(temporary), 'coordinator', (2, 3), require=['tp3-rank0'])
        self.assertIn('unknown EXL3 layout requested: tp3-rank0', str(caught.exception))

    def test_verify_rejects_a_package_missing_a_requested_layout(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, _, _ = self.build_fixture(Path(temporary), 'spark', (2, 3),
                                                        require=['tp3-rank0'])
            tampered = dict(manifest, requested_layouts=['tp3-rank0', 'tp4-rank0', 'tp9-rank0'])
            (output / 'manifest.json').write_text(json.dumps(tampered))
            with self.assertRaises(ValueError) as caught:
                package.verify(output)
        self.assertIn('missing requested layout', str(caught.exception))

    def test_a_spark_only_tile_knob_cannot_be_requested_on_the_coordinator(self):
        """No silent knobs: an override for a profile this role never builds fails.

        Accepting it and ignoring it would ship looking effective, so the profile
        set is scoped to the role being built, exactly like --require-layout.
        """
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError) as caught:
                self.build_fixture(Path(temporary), 'coordinator', (2, 3),
                                   tiles=['tp3-width1024=1:64,256,64,256'])
        message = str(caught.exception)
        self.assertIn('must name a coordinator profile', message)
        self.assertIn('rtx-tp1', message, 'the error lists what the role can build')

    def test_the_tile_grammar_documented_in_help_is_the_grammar_parsed(self):
        """The help example has to parse; a typo in it is an invalid shipped knob.

        Reads the example straight out of the argparse help text so the two cannot
        drift apart, and keeps the two historical malformed spellings rejected.
        """
        import argparse
        tool = argparse.ArgumentParser()
        tool.add_argument('--tile', action='append', default=[])
        source = Path(package.__file__).read_text()
        examples = [token for token in source.split() if 'tp3-width768=' in token]
        self.assertTrue(examples, 'the package tool documents no tile example')
        for example in examples:
            cleaned = example.strip("'(),;")
            with self.subTest(example=cleaned):
                parsed = package.tile_overrides([cleaned], [1, 16, 80], 'spark', 'glm')
                self.assertEqual(list(parsed), ['tp3-width768'])
        for bad in ('tp3-width1024=64,256,64,256', 'tp3-width1024=16=64,256,64,256'):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as caught:
                package.tile_overrides([bad], [1, 16, 80], 'spark')
            self.assertIn('must name a spark profile as PROFILE=CAPACITIES', str(caught.exception))

    @unittest.skipIf(POLICY_TILE is None, 'requires the pinned b12x planner')
    def test_recorded_tiles_are_the_planner_values_for_their_own_shape(self):
        """Policy equality alone: what the pin resolved per width and capacity.

        Split from the tamper negatives so those always run; only this comparison
        needs the planner importable.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, manifest, _calls, _ = self.build_fixture(root, 'spark', (2, 3), capacities=(1, 16, 80))
            for variant in manifest['variants']:
                with self.subTest(directory=variant['directory']):
                    pin = self.pinned_tile(variant)
                    self.assertEqual(variant['tile'],
                                     list(pin) if pin else self.expected_policy_tile(variant))
                    self.assertNotIn('tile_requested', variant)
                    if pin:
                        self.assertNotEqual(variant['tile'], self.expected_policy_tile(variant),
                                            'the pin exists because the planner widens this capacity')
                    self.assertEqual(package.verify(output, 'fixture-revision')['variants'],
                                     manifest['variants'])

    def test_verify_cross_checks_the_recorded_tile_against_the_export(self):
        """A tile in the manifest is a claim about compiled geometry.

        The export's own record is the authority: an edited manifest must not be
        able to rename the geometry a variant was compiled for, and a requested
        override that the compiler resolved differently must fail closed.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            built = self.build_fixture(root, 'spark', (2, 3), tiles=['tp3-width1024=80:64,256,64,256'])
            manifest = json.loads((root / 'package/manifest.json').read_text())
            variant = next(v for v in manifest['variants'] if v['directory'] == 'tp3-rank0/m80')
            self.assertEqual(variant['tile'], [64, 256, 64, 256], 'the override is the compiled tile')
            self.assertEqual(variant['tile_requested'], variant['tile'])
            policy = next(v for v in manifest['variants'] if v['directory'] == 'tp3-rank0/m1')
            self.assertIn('tile', policy, 'a build with no override still records a tile')
            self.assertNotIn('tile_requested', policy)

            for key, expected in (('tile', 'variant tile mismatch'),
                                  ('tile_requested', 'override was not applied')):
                with self.subTest(field=key):
                    tampered = json.loads((root / 'package/manifest.json').read_text())
                    target = next(v for v in tampered['variants'] if v['directory'] == 'tp3-rank0/m80')
                    target[key] = [128, 128, 128, 128]
                    with tempfile.TemporaryDirectory() as other:
                        copy = Path(other) / 'package'
                        shutil.copytree(root / 'package', copy)
                        (copy / 'manifest.json').write_text(json.dumps(tampered))
                        with self.assertRaises(ValueError) as caught:
                            package.verify(copy, 'fixture-revision')
                    self.assertIn(expected, str(caught.exception))

    def test_six_rank_profiles_split_whole_blocks(self):
        """V4 Pro's 24 H128 blocks split four apiece; a 2048 intermediate's 16
        split 3, 3, 3, 3, 2, 2 (one export per width). V4.1's exporter
        carries three blocks per rank; Qwen's five blocks cannot span TP6."""
        pro = {name: (width, dest) for name, width, _, _, _, dest in package.shard_profiles('dsv4p', 'spark')}
        self.assertEqual(pro['tp6-width512'], (512, [f'tp6-rank{rank}' for rank in range(6)]))
        for geometry in ('glm', 'glmf'):
            six = {name: (width, dest) for name, width, _, _, _, dest in package.shard_profiles(geometry, 'spark')
                   if name.startswith('tp6')}
            self.assertEqual(six, {'tp6-width384': (384, [f'tp6-rank{rank}' for rank in range(4)]),
                                   'tp6-width256': (256, ['tp6-rank4', 'tp6-rank5'])})
        qwen = [name for name, *_ in package.shard_profiles('qwen4', 'spark')]
        self.assertFalse([name for name in qwen if name.startswith('tp6')])
        v41 = [name for name, *_ in package.profiles_for_role('spark')]
        self.assertEqual([name for name in v41 if name.startswith('tp6')], ['tp6-width512'])
        coordinator = [name for name, *_ in package.shard_profiles('dsv4p', 'coordinator')]
        self.assertFalse([name for name in coordinator if name.startswith('tp6')])

    def test_qwen_coordinator_rank0_prefill_units_use_qualified_n192(self):
        for capacity in (2048, 2752):
            self.assertEqual(package.ws_tile('qwen4', 'coordinator', 384, capacity),
                             (64, 192, 64, 256))
            self.assertTrue(package.ws_dynamic_tiles('qwen4', 'coordinator', 384, capacity))
            self.assertEqual(package.ws_route_block('qwen4', 'coordinator', 384, capacity), 64)
        for capacity in (256, 1024, 4096):
            self.assertEqual(package.ws_tile('qwen4', 'coordinator', 384, capacity),
                             package.TILE_RTX_MIXED)
        for capacity in (2048, 2752):
            self.assertEqual(package.ws_tile('qwen4', 'coordinator', 640, capacity),
                             package.TILE_RTX_MIXED)
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'coordinator', (4, 5), geometry='qwen4',
                capacities=(2048, 2752), profiles=('rtx-tp2-rank0',))
            self.assertTrue(calls)
            for call in calls:
                self.assertEqual(call.kwargs['tile'], (64, 192, 64, 256))
                self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                self.assertEqual(call.kwargs['route_block'], 64)

    def test_qwen_coordinator_rank1_prefill_units_use_qualified_n256(self):
        for capacity in (2048, 2752):
            self.assertEqual(package.ws_tile('qwen4', 'coordinator', 256, capacity),
                             (64, 256, 64, 256))
            self.assertTrue(package.ws_dynamic_tiles('qwen4', 'coordinator', 256, capacity))
            self.assertEqual(package.ws_route_block('qwen4', 'coordinator', 256, capacity), 64)
        for capacity in (256, 1024, 4096):
            self.assertEqual(package.ws_tile('qwen4', 'coordinator', 256, capacity),
                             package.TILE_RTX_MIXED)
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'coordinator', (4, 5), geometry='qwen4',
                capacities=(2048, 2752), profiles=('rtx-tp2-rank1',))
            self.assertTrue(calls)
            for call in calls:
                self.assertEqual(call.kwargs['tile'], (64, 256, 64, 256))
                self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                self.assertEqual(call.kwargs['route_block'], 64)



    def test_glm_spark_width640_widens_only_qualified_fc2_tiles(self):
        for capacity in (1024, 2048, 2752, 4096):
            self.assertEqual(package.ws_tile('glm', 'spark', 640, capacity),
                             package.TILE_RTX_MIXED)
            wire = capacity in (1024, 4096)
            self.assertEqual(package.wire_input('glm', 'spark', 640, capacity), wire)
            self.assertEqual(package.ws_input_stages('glm', 'spark', 640, capacity),
                             3 if wire else None)
            self.assertTrue(package.ws_dynamic_tiles('glm', 'spark', 640, capacity))
            self.assertEqual(package.ws_route_block('glm', 'spark', 640, capacity), 64)
        for capacity in (1, 80):
            self.assertIsNone(package.ws_tile('glm', 'spark', 640, capacity))
        self.assertIsNone(package.ws_tile('dsv4p', 'spark', 640, 2048))
        self.assertEqual(package.ws_tile('glm', 'coordinator', 640, 2048), package.TILE_RTX_MIXED)
        self.assertEqual(package.ws_tile('glm', 'spark', 640, 2048, compact=True), package.TILE_384_COMPACT)
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (4, 5), geometry='glm',
                capacities=(1024, 2048, 2752, 4096), profiles=('tp3-width640',))
            for call in calls:
                self.assertEqual(call.kwargs['tile'], package.TILE_RTX_MIXED)
                wire = call.args[3] in (1024, 4096)
                self.assertEqual(call.kwargs.get('wire_input', False), wire)
                self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                self.assertEqual(call.kwargs.get('ws_input_stages'), 3 if wire else None)
                self.assertEqual(call.kwargs['route_block'], 64)

    def test_glm_spark_width384_prefill_units_use_bf16_dynamic_n192(self):
        for capacity in (2048, 2752):
            self.assertFalse(package.wire_input('glm', 'spark', 384, capacity))
            self.assertIsNone(package.ws_input_stages('glm', 'spark', 384, capacity))
            self.assertTrue(package.ws_dynamic_tiles('glm', 'spark', 384, capacity))
            self.assertEqual(package.ws_tile('glm', 'spark', 384, capacity), package.TILE_384)
        for capacity in (1024, 4096):
            self.assertTrue(package.wire_input('glm', 'spark', 384, capacity))
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (4, 5), geometry='glm',
                capacities=(2048, 2752), profiles=('tp6-width384',))
            self.assertTrue(calls)
            for call in calls:
                self.assertFalse(call.kwargs.get('wire_input', False))
                self.assertIsNone(call.kwargs.get('ws_input_stages'))
                self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                self.assertEqual(call.kwargs['tile'], package.TILE_384)
                self.assertEqual(call.kwargs['route_block'], 64)

    def test_flash_spark_qualified_prefill_units_use_dynamic_tiles(self):
        tiles = {384: package.TILE_384, 640: package.TILE_RTX_MIXED}
        for width in (256, 384, 512, 640, 768, 1024):
            for capacity in (2048, 2752):
                self.assertTrue(package.ws_dynamic_tiles('glmf', 'spark', width, capacity))
                self.assertFalse(package.wire_input('glmf', 'spark', width, capacity))
                self.assertEqual(package.ws_tile('glmf', 'spark', width, capacity),
                                 tiles.get(width))
            for capacity in (80, 256, 1024, 4096):
                self.assertFalse(package.ws_dynamic_tiles('glmf', 'spark', width, capacity))
        self.assertIsNone(package.ws_tile('glmf', 'spark', 384, 1024))
        self.assertIsNone(package.ws_tile('glmf', 'spark', 384, 4096))
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (3, 4), geometry='glmf',
                capacities=(2048, 2752))
            self.assertTrue(calls)
            for call in calls:
                width = call.args[1]
                self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                if width in tiles:
                    self.assertEqual(call.kwargs['tile'], tiles[width])
                self.assertEqual(call.kwargs['route_block'], 64)

    def test_qwen_ordinary_spark_prefill_units_use_qualified_ws_cells(self):
        cells = {
            640: (False, (64, 128, 64, 128)),
            384: (True, (64, 192, 64, 256)),
            256: (False, (64, 256, 64, 256)),
            128: (True, (64, 128, 64, 256)),
        }
        for width, (dynamic, tile) in cells.items():
            for capacity in (256, 1024, 2048, 2752, 4096):
                self.assertTrue(package.warp_specialized('qwen4', 'spark', width, capacity))
                self.assertEqual(package.ws_tile('qwen4', 'spark', width, capacity), tile)
                self.assertEqual(package.ws_dynamic_tiles('qwen4', 'spark', width, capacity), dynamic)
                self.assertFalse(package.wire_input('qwen4', 'spark', width, capacity))
            for capacity in (1, 16, 80):
                self.assertFalse(package.warp_specialized('qwen4', 'spark', width, capacity))
        self.assertTrue(package.warp_specialized('qwen4', 'spark', 512, 2048))
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (4, 5), geometry='qwen4',
                capacities=(1024, 2048, 2752, 4096))
            self.assertTrue(calls)
            for call in calls:
                width, capacity = call.args[1], call.args[3]
                ws = capacity > 80
                self.assertEqual(call.kwargs.get('warp_specialized', False), ws)
                if ws:
                    dynamic, tile = cells[width]
                    self.assertEqual(call.kwargs['tile'], tile)
                    self.assertEqual(call.kwargs.get('ws_dynamic_tiles', False), dynamic)
                    self.assertEqual(call.kwargs['route_block'], 64)
                    self.assertFalse(call.kwargs.get('token_major_rotation', False))
                    self.assertFalse(call.kwargs.get('compact_weights', False))
                else:
                    self.assertEqual(call.kwargs['route_block'], 32)
                    self.assertTrue(call.kwargs['token_major_rotation'])


    def test_two_tier_prefill_uses_ws_except_measured_losses(self):
        from itertools import combinations
        for geometry in package.GEOMETRIES:
            for role in ('coordinator', 'spark'):
                if geometry == 'kimik3' and role == 'coordinator':
                    continue
                # Every width a role can build: a geometry without a Spark package
                # range yet (qwen4moe) has no default Spark world selection.
                for _, width, *_ in package.build_profiles(role, geometry, all_spark_counts=role == 'spark'):
                    for capacity in (1, 16, 80, 256, 1024, 2048, 2752, 4096):
                        with self.subTest(geometry=geometry, role=role, width=width, capacity=capacity):
                            self.assertEqual(package.warp_specialized(geometry, role, width, capacity),
                                             capacity > 80 and not (role == 'coordinator' and
                                                 (geometry, width, capacity) in package.COOPERATIVE_PREFILL_CELLS))
                            for bits in combinations(range(2, 6), 2):
                                self.assertEqual(package.compact_ws_export(geometry, role, width, capacity, bits),
                                                 role == 'spark' and capacity > 80)

    def test_all_coordinator_tier_pairs_preserve_decode_and_exceptions(self):
        # Standard tier covers every unique coordinator tier-pair branch (MCG with cooperative
        # prefill exception, MCG standard, MUL1-only, ernie55f K4 SiTU refusal/acceptance, and
        # ergo K4 MUL1 refusal/acceptance); the exhaustive GEOMETRIES x C(4, 2) 90-fixture
        # Cartesian sweep lives in python/tests/test_package_v41_exl3_profiles_dev.py.
        representative_cases = [
            ('dsv4p', (2, 3)),
            ('dsv4p', (4, 5)),
            ('qwen4moe', (3, 4)),
            ('hy4f', (3, 4)),
            ('ernie55f', (2, 3)),
            ('ernie55f', (4, 5)),
            ('ergo', (2, 3)),
            ('ergo', (4, 5)),
        ]
        for geometry, bits in representative_cases:
            with self.subTest(geometry=geometry, bits=bits), tempfile.TemporaryDirectory() as temporary:
                kwargs = dict(geometry=geometry, capacities=(80, 256, 2752),
                              codebook='mul1' if geometry in package.MUL1_ONLY_GEOMETRIES else 'mcg')
                if geometry == 'ernie55f' and 4 not in bits:
                    with self.assertRaisesRegex(ValueError, 'must preserve K4 SiTU'):
                        self.build_fixture(Path(temporary), 'coordinator', bits, **kwargs)
                    continue
                if geometry == 'ergo' and 4 not in bits:
                    with self.assertRaisesRegex(ValueError, 'must preserve ungated packed K4 MUL1'):
                        self.build_fixture(Path(temporary), 'coordinator', bits, **kwargs)
                    continue
                _, _, calls, _ = self.build_fixture(Path(temporary), 'coordinator', bits, **kwargs)
                for call in calls:
                    ws = call.args[3] > 80 and (geometry, call.args[1], call.args[3]) not in package.COOPERATIVE_PREFILL_CELLS
                    self.assertEqual(call.kwargs.get('warp_specialized', False), ws)
                    self.assertFalse(call.kwargs.get('token_major_rotation', False))
                    self.assertFalse(call.kwargs.get('fused_input_rotation', False))

    def test_ml4_spark_policy_is_exact_and_preserves_unmeasured_cells(self):
        selected = {
            768: {256, 2048, 2752, 4096},
            896: {256, 1024, 2752},
            1024: {256, 1024, 2048, 2752, 4096},
            1152: {256, 1024, 2752, 4096},
            1280: {256, 2752, 4096},
        }
        for width, capacities in selected.items():
            tile = (64, 128, 64, 256) if width in (896, 1152) else (64, 256, 64, 256)
            for capacity in (1, 16, 80, 256, 1024, 2048, 2752, 4096, 5504):
                with self.subTest(width=width, capacity=capacity):
                    cell = package.spark_ws_cell('ml4', 'spark', width, capacity)
                    if capacity in capacities:
                        self.assertEqual(cell, dict(route_block=64, dynamic=True, tile=tile))
                        self.assertTrue(package.ws_dynamic_tiles('ml4', 'spark', width, capacity))
                        self.assertEqual(package.ws_tile('ml4', 'spark', width, capacity), tile)
                    else:
                        self.assertIsNone(cell)
                        self.assertFalse(package.ws_dynamic_tiles('ml4', 'spark', width, capacity))
                        self.assertIsNone(package.ws_tile('ml4', 'spark', width, capacity))
                    self.assertFalse(package.wire_input('ml4', 'spark', width, capacity))
                    self.assertIsNone(package.spark_ws_cell('ml4', 'coordinator', width, capacity))
            self.assertIsNone(package.spark_ws_cell('ml4', 'spark', width + 1, 2752))
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (4, 5), geometry='ml4',
                profiles=('tp5-width1280', 'tp5-width1152', 'tp6-width1024', 'tp7-width896',
                          'tp7-width768', 'tp8-width768'),
                capacities=(80, 256, 1024, 2048, 2752, 4096))
            self.assertTrue(calls)
            for call in calls:
                width, capacity = call.args[1], call.args[3]
                qualified = capacity in selected[width]
                self.assertEqual(call.kwargs.get('ws_dynamic_tiles', False), qualified)
                if qualified:
                    self.assertEqual(call.kwargs['tile'], package.SPARK_WS_CELLS['ml4', width, capacity]['tile'])
                    self.assertEqual(call.kwargs['route_block'], 64)
                elif package.spark_decode_cell('ml4', 'spark', f'tp6-width{width}', capacity, [4, 5]):
                    # The measured decode cell: 128-wide tiles, two CTAs per SM.
                    self.assertEqual(call.kwargs['tile'], (64, 128, 64, 128))
                    self.assertEqual(call.kwargs['blocks_per_sm'], 2)
                else:
                    self.assertNotIn('tile', call.kwargs)

    def test_ml4_provisional_coordinator_cell_does_not_extrapolate(self):
        for width in (6144, 3072):
            for capacity in (1, 16, 80, 256, 1024, 2048, 2752, 4096, 5504):
                with self.subTest(width=width, capacity=capacity):
                    expected = (None if capacity <= 80 else
                                package._WS_K3_PREROTATE if (width, capacity) == (3072, 2752) else
                                package._WS_S14_M256 if capacity <= 256 else package._WS_S14)
                    self.assertEqual(package.coordinator_ws_cell('ml4', 'coordinator', width, capacity), expected)
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'coordinator', (4, 5), geometry='ml4',
                capacities=(80, 256, 1024, 2048, 2752, 4096))
            self.assertTrue(calls)
            for call in calls:
                width, capacity = call.args[1], call.args[3]
                if capacity <= 80:
                    self.assertFalse(call.kwargs.get('warp_specialized', False))
                    continue
                tile = ((64, 256, 64, 256) if (width, capacity) == (3072, 2752)
                        else package.TILE_RTX_MIXED)
                self.assertEqual(call.kwargs['tile'], tile)
                self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                self.assertEqual(call.kwargs['route_block'], 32 if capacity == 256 else 64)

    def test_coordinator_fallback_preserves_nearest_same_width_recipe(self):
        self.assertEqual(package.coordinator_ws_cell('glm', 'coordinator', 2048, 2752),
                         dict(route_block=64, dynamic=True))
        self.assertEqual(package.coordinator_ws_cell('glmf', 'coordinator', 2048, 2752),
                         dict(route_block=64))
        self.assertEqual(package.coordinator_ws_cell('dsv4p', 'coordinator', 640, 256),
                         package._WS_S14_M256)
        self.assertIsNone(package.coordinator_ws_cell('dsv4p', 'coordinator', 640, 80))

    def test_glm_tp2_dynamic_ws_preserves_wire_and_losing_static_cells(self):
        for capacity in (1024, 4096):
            self.assertEqual(package.coordinator_ws_cell('glm', 'coordinator', 1024, capacity),
                             dict(route_block=64, dynamic=True))
        self.assertTrue(package.wire_input('glm', 'coordinator', 1024, 256))
        for capacity in (2048, 2752):
            self.assertEqual(package.coordinator_ws_cell('glm', 'coordinator', 1024, capacity),
                             dict(route_block=64))
            self.assertFalse(package.ws_dynamic_tiles('glm', 'coordinator', 1024, capacity))

    def test_flash_tp2_dynamic_ws_preserves_tune2048_static_cell(self):
        for capacity in (256, 1024, 2752, 4096):
            cell = package.coordinator_ws_cell('glmf', 'coordinator', 1024, capacity)
            self.assertEqual(cell, dict(route_block=64, dynamic=True))
            self.assertIsNone(package.ws_tile('glmf', 'coordinator', 1024, capacity))
            self.assertFalse(package.wire_input('glmf', 'coordinator', 1024, capacity))
        self.assertEqual(package.coordinator_ws_cell('glmf', 'coordinator', 1024, 2048),
                         dict(route_block=64))
        self.assertFalse(package.ws_dynamic_tiles('glmf', 'coordinator', 1024, 2048))

    def test_kimi_spark_m256_switches_with_wide_prefill(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (2, 3), geometry='kimik3',
                capacities=(80, 256, 1024, 4096), profiles=('tp6-width512',))
            for call in calls:
                self.assertEqual(call.kwargs['activation'], 'situ')
                self.assertEqual(call.kwargs.get('warp_specialized', False), call.args[3] > 80)
                if call.args[3] > 80:
                    self.assertEqual(call.kwargs['route_block'], 64)

    def test_kimi_coordinator_prefill_policy(self):
        # Every Kimi K3 coordinator prefill row count on both RTX splits ships
        # the warp-specialized prerotated arm (TJ 2026-10-29): it ties the
        # cooperative 64-row token-major rotation at m1024-m2752 and wins
        # 1.25-1.40x above 2752, where wave merging pads one <=2752-row unit to
        # two or three merged units (4096, 5504, 8256). The two decode
        # capacities (m1, m80) keep the cooperative export: the reduction plan
        # freezes their tile and kernel class for every decode row.
        capacities = (1, 80, 256, 1024, 2048, 2752, 4096, 5504, 8256)
        prefill = capacities[2:]
        for width in (1536, 3072):
            self.assertEqual([package.warp_specialized('kimik3', 'coordinator', width, c)
                              for c in capacities], [False, False] + [True] * len(prefill))
            self.assertEqual([package.ws_tile('kimik3', 'coordinator', width, c)
                              for c in prefill], [(64, 256, 64, 256)] * len(prefill))
            self.assertIsNone(package.ws_tile('kimik3', 'coordinator', width, 80))
        self.assertEqual([package.route_block('kimik3', c, 'coordinator') for c in capacities],
                         [8] * len(capacities))
        self.assertEqual([package.route_block('kimik3', c, 'spark') for c in capacities],
                         [8] * len(capacities))
        self.assertEqual([package.token_major_rotation('kimik3', c, 'coordinator') for c in capacities],
                         [False] * len(capacities))
        self.assertEqual([package.token_major_rotation('kimik3', c, 'spark') for c in capacities],
                         [False] * len(capacities))
        for bits in ((2, 3), (3, 4)):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as temporary:
                _, _, calls, _ = self.build_fixture(
                    Path(temporary), 'coordinator', bits, geometry='kimik3',
                    capacities=(80, 256, 1024, 2048, 2752, 4096, 5504, 8256))
                for call in calls:
                    ws = bits == (2, 3) and call.args[3] >= 256
                    self.assertEqual(call.kwargs.get('warp_specialized', False), ws)
                    self.assertEqual(call.kwargs.get('route_block', 8), 64 if ws else 8)
                    self.assertFalse(call.kwargs.get('token_major_rotation', False))
                    self.assertEqual(call.kwargs.get('ws_dynamic_tiles', False), ws)
                    if ws:
                        self.assertEqual(call.kwargs['tile'], (64, 256, 64, 256))


    def test_explicit_tile_overrides_the_decode_pin_without_leaking_requests(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, manifest, calls, _ = self.build_fixture(
                root, 'spark', (2, 3), capacities=(1, 16, 80),
                tiles=['tp3-width1024=16:64,128,64,128'])
            requested = {v['directory'] for v in manifest['variants'] if 'tile_requested' in v}
            self.assertEqual(requested, {f'tp3-rank{rank}/m16' for rank in range(3)})
            for variant in manifest['variants']:
                if variant['directory'] in requested:
                    self.assertEqual(variant['tile_requested'], [64, 128, 64, 128])
                    self.assertEqual(variant['tile'], variant['tile_requested'])
                elif variant['capacity'] == 16:
                    self.assertEqual(variant['tile'], list(self.pinned_tile(variant) or variant['tile']))
            for call in calls:
                if call.args[3] == 16:
                    width = call.args[1]
                    tile = ((64, 128, 64, 128) if width == 1024 else
                            None)
                    self.assertEqual(call.kwargs.get('tile'), tile)
            self.assertEqual(package.verify(output, 'fixture-revision'), manifest)

    def test_cooperative_routes_only_keep_v4pro_prefill(self):
        for geometry in package.GEOMETRIES:
            for capacity in (1, 16, 80, 256, 1024, 2048, 2752, 4096):
                self.assertEqual(package.route_block(geometry, capacity, 'spark'), 8)
                expected = geometry == 'dsv4p' and capacity == 2048
                self.assertEqual(package.route_block(geometry, capacity, 'coordinator'), 64 if expected else 8)
                self.assertEqual(package.token_major_rotation(geometry, capacity, 'coordinator'), expected)
                self.assertFalse(package.token_major_rotation(geometry, capacity, 'spark'))

    def test_dsv4p_two_tier_prefill_keeps_only_measured_losses_cooperative(self):
        for bits in ((2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5)):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as temporary:
                output, manifest, calls, _ = self.build_fixture(
                    Path(temporary), 'coordinator', bits, geometry='dsv4p',
                    capacities=(80, 256, 1024, 2048, 2752, 4096))
                for call in calls:
                    width, capacity = call.args[1], call.args[3]
                    exception = width == 3072 and capacity in (256, 2048)
                    ws = capacity > 80 and not exception
                    self.assertEqual(call.kwargs.get('warp_specialized', False), ws)
                    self.assertEqual(call.kwargs.get('token_major_rotation', False), exception and capacity == 2048)
                    if exception:
                        self.assertIsNone(package.coordinator_ws_cell('dsv4p', 'coordinator', width, capacity))
                        self.assertEqual(call.kwargs.get('route_block', 8), 64 if capacity == 2048 else 8)
                self.assertEqual(package.verify(output, 'fixture-revision'), manifest)

    def test_qwen4_uneven_blocks_and_route_policy(self):
        """Qwen's five H128 blocks use native unequal TP2 and Spark shards."""
        coordinator = {name: (width, dest) for name, width, _, _, _, dest
                       in package.shard_profiles('qwen4', 'coordinator')}
        self.assertEqual(coordinator, {'rtx-tp1': (640, ['rtx-tp1']),
                                      'rtx-tp2-rank0': (384, ['rtx-tp2-rank0']),
                                      'rtx-tp2-rank1': (256, ['rtx-tp2-rank1'])})
        self.assertEqual(package.parse_requested_layouts(['rtx-tp2-rank0', 'rtx-tp2-rank1'],
                                                        'coordinator', 'qwen4'),
                         ['rtx-tp2-rank0', 'rtx-tp2-rank1'])
        spark = {name: (width, dest) for name, width, _, _, _, dest in package.shard_profiles('qwen4', 'spark')}
        self.assertEqual(spark['tp1-width640'], (640, ['tp1-rank0']))
        tp1 = next(p for p in package.shard_profiles('qwen4', 'spark') if p[0] == 'tp1-width640')
        self.assertEqual(tp1[2:5], (512, 10, 'bf16'))
        self.assertEqual(package.parse_requested_layouts(['tp1-rank0'], 'spark', 'qwen4'), ['tp1-rank0'])
        self.assertEqual(spark['tp4-width256'], (256, ['tp4-rank0']))
        self.assertEqual(spark['tp4-width128'], (128, ['tp4-rank1', 'tp4-rank2', 'tp4-rank3']))
        self.assertEqual(spark['tp3-width256'], (256, ['tp3-rank0', 'tp3-rank1']))
        self.assertEqual(spark['tp2-width384'], (384, ['tp2-rank0']))
        self.assertTrue(all(topk == 10 and experts == 512
                            for _, _, experts, topk, _, _ in package.shard_profiles('qwen4', 'spark')))
        self.assertEqual([package.route_block('qwen4', c, 'coordinator') for c in (1, 16, 80, 256, 1024, 4096)],
                         [8, 8, 8, 8, 8, 8])
        self.assertIsNone(package.swiglu_limit('qwen4'))

    def test_qwen4_coordinator_requires_both_native_tp2_widths(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, calls, capacities = self.build_fixture(
                Path(temporary), 'coordinator', (4, 5),
                require=['rtx-tp2-rank0', 'rtx-tp2-rank1'], geometry='qwen4')
            for rank, width in enumerate((384, 256)):
                variants = [v for v in manifest['variants']
                            if v['directory'].startswith(f'rtx-tp2-rank{rank}/')]
                self.assertEqual({v['capacity'] for v in variants}, set(capacities))
                self.assertTrue(all(v['intermediate'] == width and v['output_dtype'] == 'fp32'
                                    for v in variants))
            package.verify(output)

    def test_verify_cross_checks_the_recorded_route_block(self):
        """A variant's route block must be the one its export compiled."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.build_fixture(root, 'spark', (2, 3))
            manifest = json.loads((root / 'package/manifest.json').read_text())
            self.assertFalse(any('route_block' in v for v in manifest['variants']),
                             'V4.1 manifests keep their 8-row records unchanged')
            manifest['variants'][0]['route_block'] = 32
            (root / 'package/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError) as caught:
                package.verify(root / 'package', 'fixture-revision')
            self.assertIn('route block mismatch', str(caught.exception))

    def test_verify_rejects_malformed_tile_fields_even_when_a_planner_is_absent(self):
        """A recorded tile is data, so it has to be shaped like one.

        Runs without the pinned planner: the check protects every package, and v9
        manifests are exempt only because they carry neither key.
        """
        broken = {
            'zeros': [0, 0, 0, 0],
            'negative': [-1, 64, 64, 64],
            'short': [64, 256, 64],
            'long': [64, 256, 64, 256, 64],
            'string': '64,256,64,256',
            'floats': [64.0, 256.0, 64.0, 256.0],
            'booleans': [True, True, True, True],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.build_fixture(root, 'spark', (2, 3),
                               tiles=['tp3-width1024=80:64,256,64,256'])
            manifest_path = root / 'package/manifest.json'
            orig_manifest_text = manifest_path.read_text()
            for field in ('tile', 'tile_requested'):
                for label, value in broken.items():
                    if field == 'tile_requested' and label in ('zeros', 'short'):
                        continue  # covered by the tile column; same validation path
                    with self.subTest(field=field, value=label):
                        manifest = json.loads(orig_manifest_text)
                        target = next(v for v in manifest['variants']
                                      if v['directory'] == 'tp3-rank0/m80')
                        target[field] = value
                        manifest_path.write_text(json.dumps(manifest))
                        try:
                            with self.assertRaises(ValueError) as caught:
                                package.verify(root / 'package', 'fixture-revision')
                            self.assertIn(f'{field} must be four positive integers',
                                          str(caught.exception))
                        finally:
                            manifest_path.write_text(orig_manifest_text)

    def test_planner_import_failure_cleans_only_b12x(self):
        """A failed planner import must not unload the shared dependency graph.

        Deleting `b12x` from `sys.modules` is not enough to force the failure path
        in a full-suite run, since the pin is importable from elsewhere; a meta-path
        blocker makes it deterministic. Unloading torch alongside a half-imported
        pin is exactly what corrupted later torch imports, so that is asserted too.
        """
        class BlockB12x:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'b12x' or fullname.startswith('b12x.'):
                    raise ImportError(f'blocked for {self.name}')
                return None
            name = 'b12x-blocker'

        cached = {name: module for name, module in list(sys.modules.items())
                  if name == 'b12x' or name.startswith('b12x.')}
        torch_before = sys.modules.get('torch')
        path_snapshot = list(sys.path)
        blocker = BlockB12x()
        sys.meta_path.insert(0, blocker)
        for name in cached:
            del sys.modules[name]
        try:
            with tempfile.TemporaryDirectory() as temporary:
                self.assertIsNone(_load_planner_tile(source=Path(temporary) / 'absent'))
            leaked = {name for name in sys.modules if name == 'b12x' or name.startswith('b12x.')}
            self.assertEqual(leaked - set(cached), set(), 'half-imported b12x modules leaked')
            self.assertIs(sys.modules.get('torch'), torch_before,
                          'torch and other shared deps must survive a failed pin import')
            self.assertEqual(sys.path, path_snapshot, 'sys.path must be restored verbatim')
        finally:
            sys.meta_path.remove(blocker)
            sys.modules.update(cached)

    def test_a_v9_package_without_tile_records_still_verifies(self):
        """Backward compatibility: the tile check is conditional on the key existing."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.build_fixture(root, 'spark', (3, 4))
            manifest_path = root / 'package/manifest.json'
            manifest = json.loads(manifest_path.read_text())
            for variant in manifest['variants']:
                variant.pop('tile', None)
                variant.pop('tile_requested', None)
            manifest_path.write_text(json.dumps(manifest))
            verified = package.verify(root / 'package', 'fixture-revision')
            self.assertEqual(len(verified['variants']), len(manifest['variants']))

    def test_verify_catches_a_contract_that_outruns_the_package(self):
        """A declared capacity with no variant for a required rank is an error.

        Deriving the capacity set from the variants alone would let a build that
        silently lost one capacity for every rank verify cleanly, so the recorded
        capacities drive the cross-product check.
        """
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, _, capacities = self.build_fixture(
                Path(temporary), 'spark', (2, 3), require=['tp3-rank0'])
            self.assertEqual(manifest['requested_capacities'], list(capacities))
            inflated = dict(manifest, requested_capacities=[*capacities, 999])
            (output / 'manifest.json').write_text(json.dumps(inflated))
            with self.assertRaises(ValueError) as caught:
                package.verify(output)
        self.assertIn('tp3-rank0/m999', str(caught.exception))

    def test_tile_override_is_capacity_scoped_and_directory_keyed(self):
        """An A/B retargets one capacity without flattening the policy at others.

        The m16 geometry is where the pinned policy already differs, so scoping is
        what keeps an override honest; the override also must not reuse the
        policy-keyed export directory.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, manifest, calls, _ = self.build_fixture(
                root, 'spark', (2, 3), tiles=['tp3-width1024=80:64,256,64,256'])
            overridden = [call for call in calls if call.args[1] == 1024 and 'tile' in call.kwargs]
            self.assertEqual([call.args[3] for call in overridden], [80])
            self.assertEqual(overridden[0].kwargs['tile'], (64, 256, 64, 256))
            by_directory = {v['directory']: v for v in manifest['variants']}
            self.assertEqual(by_directory['tp3-rank0/m80']['tile'], [64, 256, 64, 256])
            self.assertEqual(by_directory['tp3-rank0/m80']['tile_requested'], [64, 256, 64, 256])
            # Every variant records the tile the compiler resolved, so an override
            # is distinguished by the *request*, not by a missing key elsewhere.
            self.assertNotIn('tile_requested', by_directory['tp3-rank0/m1'])
            requested = {v['directory'] for v in manifest['variants'] if 'tile_requested' in v}
            self.assertEqual(requested, {f'tp3-rank{rank}/m80' for rank in range(3)})
            # Every capacity keeps its own export directory; the override does not
            # flatten the policy at the others.
            self.assertEqual({v['directory'] for v in manifest['variants']
                              if v['directory'].startswith('tp3')},
                             {f'tp3-rank{rank}/m{cap}' for rank in range(3) for cap in (1, 80)})
            self.assertTrue(overridden[0].args[0].is_dir())
            decode = next(call for call in calls if call.args[1] == 1024 and call.args[3] == 1)
            self.assertTrue(decode.args[0].is_dir())
            self.assertNotEqual(overridden[0].args[0].parent, decode.args[0].parent)
            self.assertEqual(package.verify(output, 'fixture-revision'), manifest)

    def test_tile_override_rejects_unscoped_requests(self):
        for value, reason in (
                ('tp9-width1=1:64,256,64,256', 'must name a spark profile'),
                ('tp3-width1024=99:64,256,64,256', 'not packaged'),
                ('tp3-width1024=1:64,256,64', 'four positive tiles'),
                ('tp3-width1024:64,256,64,256', 'must name a spark profile')):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temporary:
                with self.assertRaises(ValueError) as caught:
                    self.build_fixture(Path(temporary), 'spark', (2, 3), tiles=[value])
            self.assertIn(reason, str(caught.exception))
    def test_coordinator_families_unchanged(self):
        expected = {'rtx-tp1': (3072, 384, 6, 'fp32'),
                    'rtx-tp2': (1536, 384, 6, 'fp32')}
        for bits in ((2, 3), (3, 4)):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as temporary:
                _, manifest, calls, capacities = self.build_fixture(Path(temporary), 'coordinator', bits)
                self.assert_layouts(manifest, capacities, expected, bits)
                self.assertEqual(len(calls), 2 * len(capacities))

    def test_ernie_fp32_segments_ship_only_on_qualified_worlds_with_bf16_fp32_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (4, 5), geometry='ernie55f', capacities=(2752,),
                profiles=('tp2-width1024', 'tp4-width512'), codebook='mul1')
            programs = [v for v in manifest['variants'] if v.get('row_addresses')]
            # TP2 width 1024 is qualified (min card); TP4 stays singleton.
            self.assertEqual({v['directory'] for v in programs}, {f'tp2-rank{rank}/m8192-segments' for rank in range(2)})
            segment_calls = [c for c in calls if c.kwargs.get('row_addresses')]
            self.assertEqual(len(segment_calls), 1)
            # BF16 ingress in, native FP32 sums out, at the layout's own precision.
            self.assertEqual(segment_calls[0].args[7], 'fp32')
            self.assertFalse(segment_calls[0].kwargs.get('wire_input', False))
            self.assertEqual(segment_calls[0].kwargs['activation'], 'situ')
            self.assertEqual(segment_calls[0].kwargs['codebook'], 'mul1')
            segment = programs[0]
            name = f"{segment['directory']}/v41_exl3.json"
            meta = json.loads((output / name).read_text())
            self.assertEqual((meta['input_format'], meta['output_dtype'], meta['tile'], meta['route_block'],
                              meta['ws_input_stages']), ('bf16', 'fp32', [64, 256, 64, 256], 64, 3))
            pristine = {name: (output / name).read_bytes() for name in [*manifest['files'], 'manifest.json']}

            def forge(directory, **fields):
                """Rewrite one variant's export record and manifest entry consistently."""
                forged = json.loads(json.dumps(manifest))
                name = f'{directory}/v41_exl3.json'
                record = {**json.loads((output / name).read_text()), **fields}
                record = {key: value for key, value in record.items() if value is not None}
                (output / name).write_text(json.dumps(record))
                forged['files'][name] = dict(bytes=(output / name).stat().st_size, sha256=package.digest(output / name))
                for variant in forged['variants']:
                    if variant['directory'] == directory:
                        variant.update({key: value for key, value in fields.items() if key in variant or value is not None})
                        for key in [key for key, value in fields.items() if value is None]:
                            variant.pop(key, None)
                (output / 'manifest.json').write_text(json.dumps(forged))

            def restore():
                for name, text in pristine.items():
                    (output / name).write_bytes(text)

            # The FP32 program reads BF16 rows and writes FP32 rows: wire ingress,
            # a BF16 reply or a drifted WS recipe fails closed.
            for key, bad, message in [('input_format', 'e4m3_k32', 'invalid segments contract'),
                                      ('output_dtype', 'bf16', 'K4 SiTU|segments contract'),
                                      ('tile', [64, 128, 64, 256], 'FP32-reply segments contract'),
                                      ('route_block', 32, 'FP32-reply segments contract'),
                                      ('ws_input_stages', 4, 'FP32-reply segments contract'),
                                      ('direct', True, 'FP32-reply segments contract'),
                                      ('ws_dynamic_tiles', True, 'FP32-reply segments contract')]:
                forge(segment['directory'], **{key: bad})
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                    package.verify(output)
                restore()
            package.verify(output)
            # A consistently recorded wrong width cannot route a qualified layout
            # around its required program: width comes from the layout's profile.
            for directory in ('tp2-rank1/m2752', 'tp2-rank1/m8192-segments'):
                forge(directory, intermediate=768)
                with self.subTest(width=directory), self.assertRaisesRegex(ValueError, 'width differs from its Spark profile'):
                    package.verify(output)
                restore()
            # A schedule sibling named `-segments` is not a row-addressed program.
            forge('tp2-rank1/m8192-segments', row_addresses=None, schedule='segments',
                  decode_schedule='l2=2,pf1=0,pf2=0,pdl=1')
            with self.assertRaisesRegex(ValueError, 'missing FP32-reply segments'):
                package.verify(output)
            restore()
            package.verify(output)
            # A package lacking even one admitted rank's program fails closed.
            manifest['variants'].remove(programs[-1])
            for file in list(manifest['files']):
                if file.startswith(programs[-1]['directory'] + '/'):
                    (output / file).unlink()
                    del manifest['files'][file]
            (output / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'missing FP32-reply segments'):
                package.verify(output)

    def test_muse_partial_segments_ship_only_on_qualified_worlds_with_wire_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest, calls, _ = self.build_fixture(
                Path(temporary), 'spark', (4, 5), geometry='muse', capacities=(2752,),
                profiles=('tp4-width1024', 'tp6-width768', 'tp6-width640'))
            programs = [v for v in manifest['variants'] if v.get('row_addresses')]
            # TP4 is qualified; TP6 (uneven, compact #661) never merges partial replies.
            self.assertEqual({v['directory'] for v in programs},
                             {f'tp4-rank{rank}/m8192-segments' for rank in range(4)})
            self.assertEqual(sum(bool(c.kwargs.get('row_addresses')) for c in calls), 1)
            segment = programs[0]
            name = f"{segment['directory']}/v41_exl3.json"
            meta = json.loads((output / name).read_text())
            self.assertEqual((meta['input_format'], meta['tile'], meta['route_block'], meta['ws_input_stages']),
                             ('e4m3_k32', [64, 256, 64, 256], 64, 3))
            for key, bad in [('input_format', 'bf16'), ('tile', [64, 128, 64, 256]), ('route_block', 32),
                             ('ws_input_stages', 4), ('direct', True), ('ws_dynamic_tiles', True)]:
                original = (output / name).read_text()
                (output / name).write_text(json.dumps({**meta, key: bad}))
                manifest['files'][name] = dict(bytes=(output / name).stat().st_size,
                                               sha256=package.digest(output / name))
                variant = dict(segment)
                for record in manifest['variants']:
                    if record['directory'] == segment['directory'] and key in record:
                        record[key] = bad
                (output / 'manifest.json').write_text(json.dumps(manifest))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'partial-reply segments|mismatch'):
                    package.verify(output)
                for record in manifest['variants']:
                    if record['directory'] == segment['directory']:
                        record.clear()
                        record.update(variant)
                (output / name).write_text(original)
                manifest['files'][name] = dict(bytes=(output / name).stat().st_size,
                                               sha256=package.digest(output / name))
            (output / 'manifest.json').write_text(json.dumps(manifest))
            package.verify(output)
            pristine = {name: (output / name).read_bytes() for name in [*manifest['files'], 'manifest.json']}

            def forge(directory, **fields):
                """Rewrite one variant's export record and manifest entry consistently."""
                forged = json.loads(json.dumps(manifest))
                name = f'{directory}/v41_exl3.json'
                record = {**json.loads((output / name).read_text()), **fields}
                record = {key: value for key, value in record.items() if value is not None}
                (output / name).write_text(json.dumps(record))
                forged['files'][name] = dict(bytes=(output / name).stat().st_size, sha256=package.digest(output / name))
                for variant in forged['variants']:
                    if variant['directory'] == directory:
                        variant.update({key: value for key, value in fields.items() if key in variant or value is not None})
                        for key in [key for key, value in fields.items() if value is None]:
                            variant.pop(key, None)
                (output / 'manifest.json').write_text(json.dumps(forged))

            def restore():
                for name, text in pristine.items():
                    (output / name).write_bytes(text)

            # A consistently recorded wrong width cannot route a qualified layout
            # around its required program: width comes from the layout's profile.
            for directory in ('tp4-rank3/m2752', 'tp4-rank3/m8192-segments'):
                forge(directory, intermediate=768)
                with self.subTest(width=directory), self.assertRaisesRegex(ValueError, 'width differs from its Spark profile'):
                    package.verify(output)
                restore()
            # A schedule sibling named `-segments` is not a row-addressed program.
            forge('tp4-rank3/m8192-segments', row_addresses=None, schedule='segments',
                  decode_schedule='l2=2,pf1=0,pf2=0,pdl=1')
            with self.assertRaisesRegex(ValueError, 'missing partial-reply segments'):
                package.verify(output)
            restore()
            package.verify(output)
            # A package lacking even one admitted rank's program fails closed.
            manifest['variants'].remove(programs[-1])
            for file in list(manifest['files']):
                if file.startswith(programs[-1]['directory'] + '/'):
                    (output / file).unlink()
                    del manifest['files'][file]
            (output / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'missing partial-reply segments'):
                package.verify(output)

    def test_mul1_codebook_tracks_distinct_cache_and_manifest_while_mcg_stays_omitted(self):
        with tempfile.TemporaryDirectory() as mcg_dir, tempfile.TemporaryDirectory() as mul1_dir:
            mcg_out, mcg_manifest, mcg_calls, _ = self.build_fixture(
                Path(mcg_dir), 'spark', (4, 5), geometry='glm',
                capacities=(1, 1024), profiles=('tp4-width512',), segments=True, codebook='mcg')
            mul1_out, mul1_manifest, mul1_calls, _ = self.build_fixture(
                Path(mul1_dir), 'spark', (4, 5), geometry='glm',
                capacities=(1, 1024), profiles=('tp4-width512',), segments=True, codebook='mul1')
            self.assertNotIn('codebook', mcg_manifest)
            self.assertEqual(mul1_manifest['codebook'], 'mul1')
            self.assertTrue(all('codebook' not in v for v in mcg_manifest['variants']))
            self.assertTrue(all(v.get('codebook') == 'mul1' for v in mul1_manifest['variants']))
            self.assertTrue(all('codebook' not in c.kwargs for c in mcg_calls))
            self.assertTrue(all(c.kwargs.get('codebook') == 'mul1' for c in mul1_calls))
            mcg_caches = {c.args[0].parent.name for c in mcg_calls}
            mul1_caches = {c.args[0].parent.name for c in mul1_calls}
            self.assertFalse(mcg_caches & mul1_caches)
            # Re-sign a variant with mismatched codebook to verify semantic rejection.
            variant = mul1_manifest['variants'][0]
            path = mul1_out / variant['directory'] / 'v41_exl3.json'
            meta = json.loads(path.read_text())
            meta.pop('codebook', None)
            path.write_text(json.dumps(meta))
            name = str(path.relative_to(mul1_out))
            mul1_manifest['files'][name] = {'bytes': path.stat().st_size, 'sha256': package.digest(path)}
            (mul1_out / 'manifest.json').write_text(json.dumps(mul1_manifest))
            with self.assertRaisesRegex(ValueError, 'variant codebook mismatch'):
                package.verify(mul1_out)

    def test_hy4f_m4096_exact_export_scope(self):
        for family, role, profile, bits, loopback, tiles, expected in (
            ('hy4f', 'spark', 'tp4-width384', (4, 5), False, (), (64, 192, 64, 256)),
            ('hy4f', 'spark', 'tp4-width384', (4, 5), False,
             ('tp4-width384=4096:64,128,64,128',), (64, 128, 64, 128)),
            ('hy4f', 'spark', 'tp4-width384', (4, 5), True, (), None),
            ('hy4f', 'spark', 'tp4-width384', (3, 4), False, (), None),
            ('hy4f', 'spark', 'tp5-width384', (4, 5), False, (), None),
            ('hy4f', 'coordinator', 'rtx-tp1', (4, 5), False, (), None),
            ('hy4', 'spark', 'tp4-width512', (4, 5), False, (), None),
            ('ernie55f', 'spark', 'tp4-width512', (4, 5), False, (), None),
        ):
            with (self.subTest(family=family, profile=profile, bits=bits, loopback=loopback, tiles=tiles),
                  tempfile.TemporaryDirectory() as root):
                _, _, calls, _ = self.build_fixture(Path(root), role, bits, tiles=tiles,
                    geometry=family, capacities=(1024, 2752, 4096), profiles=(profile,),
                    segments=True, codebook='mul1', loopback=loopback)
                for call in calls:
                    width, cap = call.args[1], call.args[3]
                    if call.kwargs.get('row_addresses'):
                        self.assertFalse(call.kwargs.get('ws_dynamic_tiles', False))
                    elif cap == 4096 and expected:
                        self.assertEqual(call.kwargs['tile'], expected)
                        self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                    else:
                        self.assertEqual(call.kwargs.get('tile'), package.ws_tile(family, role, width, cap))
                        self.assertEqual(call.kwargs.get('ws_dynamic_tiles', False),
                                         package.ws_dynamic_tiles(family, role, width, cap))

    def test_glmf_fitq_coordinator_package_records_its_codebook_and_drops_unsupported_forms(self):
        self.assertEqual(package.package_name('glmf', [4, 1046], 'fitq'), 'exl3-glmf-k4q4k6-fitq')
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, capacities = self.build_fixture(
                Path(root), 'coordinator', (4, 1046), geometry='glmf',
                capacities=(1, 16, 80, 256, 1024, 4096), profiles=('rtx-tp1', 'rtx-tp2'), codebook='fitq')
            self.assertEqual(manifest['codebook'], 'fitq')
            self.assertTrue(all(v.get('codebook') == 'fitq' for v in manifest['variants']))
            self.assertTrue(all(c.kwargs.get('codebook') == 'fitq' for c in calls))
            # FITQ kernels run BF16 rows over resident weights: no wire, compact or row-address form.
            self.assertFalse(any(c.kwargs.get(key) for c in calls
                                 for key in ('wire_input', 'compact_weights', 'row_addresses')))
            # Prefill keeps the warp-specialized cells; decode stays cooperative.
            ws = {c.args[3] for c in calls if c.kwargs.get('warp_specialized')}
            self.assertEqual(ws, {256, 1024, 4096})
            # EXL3_PREFILL=int8 (#491, #587): each prefill capacity of both coordinator layouts
            # adds its additive A8 sibling; every decode capacity keeps only the A16 export.
            a8 = {v['directory']: v for v in manifest['variants'] if v.get('activations') == 'a8'}
            self.assertEqual(set(a8), {f'{p}/m{c}-a8' for p in ('rtx-tp1', 'rtx-tp2') for c in (256, 1024, 4096)})
            self.assertTrue(all(v['schedule'] == 'a8' and v['warp_specialized'] and v['output_dtype'] == 'fp32'
                                for v in a8.values()))
            self.assertEqual({v['directory'] for v in manifest['variants'] if 'activations' not in v},
                             {f'{p}/m{c}' for p in ('rtx-tp1', 'rtx-tp2') for c in capacities})
            for call in (c for c in calls if c.kwargs.get('activations') == 'a8'):
                twin = next(c for c in calls if c.args[1:4] == call.args[1:4] and 'activations' not in c.kwargs)
                # #750: one SUH and dynamic claims at the measured prefill capacities.
                shared = dict(broadcast_suh=True, ws_dynamic_tiles=True) if call.args[3] >= 1024 else {}
                self.assertEqual(call.kwargs, {**twin.kwargs, 'activations': 'a8', **shared})
            self.assertEqual(package.verify(out)['codebook'], 'fitq')
            for mutate in (lambda v: v.pop('activations'), lambda v: v.update(schedule='gb10'),
                           lambda v: v.update(activations='a16')):
                broken = json.loads(json.dumps(manifest))
                mutate(next(v for v in broken['variants'] if v.get('activations') == 'a8'))
                (out / 'manifest.json').write_text(json.dumps(broken))
                with self.assertRaisesRegex(ValueError, 'activations mismatch|FITQ WS A8|decode schedule mismatch|incomplete'):
                    package.verify(out)
            # A coordinator A8 sibling sums in FP32; a BF16 one is a Spark export.
            (out / 'manifest.json').write_text(json.dumps(manifest))
            export = out / 'rtx-tp1/m256-a8/v41_exl3.json'
            meta = json.loads(export.read_text())
            export.write_text(json.dumps({**meta, 'output_dtype': 'bf16'}))
            with self.assertRaisesRegex(ValueError, 'FITQ WS A8|mismatch|incomplete'):
                package.verify(out)
        for role, geometry, bits, profiles in (
                ('coordinator', 'step5', (4, 1046), ('rtx-tp2',)),
                ('coordinator', 'glmf', (3, 4), ('rtx-tp1',))):
            with self.subTest(role=role, geometry=geometry, bits=bits), tempfile.TemporaryDirectory() as root:
                with self.assertRaisesRegex(ValueError, 'FITQ routed experts ship GLM Flash'):
                    self.build_fixture(Path(root), role, bits, geometry=geometry,
                                       capacities=(1,), profiles=profiles, codebook='fitq')

    def test_glmf_fitq_spark_package_carries_the_even_worlds_without_compact_wire_or_schedule_forms(self):
        even = ('tp1-width2048', 'tp2-width1024', 'tp4-width512', 'tp8-width256')
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'spark', (4, 1046), geometry='glmf', capacities=(1, 80, 256, 2048), codebook='fitq',
                profiles=even, require=('tp2-rank0,tp2-rank1,tp4-rank3,tp8-rank7',))
            self.assertEqual(manifest['codebook'], 'fitq')
            self.assertEqual(manifest['compute'], [12, 1])
            layouts = {v['directory'].split('/')[0] for v in manifest['variants']}
            self.assertEqual(layouts, {'tp1-rank0', *(f'tp2-rank{r}' for r in range(2)),
                                       *(f'tp4-rank{r}' for r in range(4)), *(f'tp8-rank{r}' for r in range(8))})
            # Ordinary capacities and their A8 prefill siblings (#587) only: no gb10
            # decode-schedule variants, no row-address segments.
            self.assertEqual({v['directory'].split('/')[1] for v in manifest['variants']},
                             {'m1', 'm80', 'm256', 'm2048', 'm256-a8', 'm2048-a8'})
            a8 = [v for v in manifest['variants'] if v.get('activations') == 'a8']
            self.assertEqual({v['directory'] for v in a8},
                             {f'{layout}/m{c}-a8' for layout in layouts for c in (256, 2048)})
            self.assertTrue(all(v['schedule'] == 'a8' and v['warp_specialized'] and v['output_dtype'] == 'bf16'
                                and v['ws_dynamic_tiles'] for v in a8))
            # #622: the GB10 sibling quantizes each token once under the checkpoint's one
            # SUH (shared FC1 rotation) and claims tiles dynamically at every capacity.
            for call in (c for c in calls if c.kwargs.get('activations') == 'a8'):
                twin = next(c for c in calls if c.args[1:4] == call.args[1:4] and 'activations' not in c.kwargs)
                self.assertEqual(call.kwargs, {**twin.kwargs, 'activations': 'a8',
                                               'shared_fc1_rotation': True, 'ws_dynamic_tiles': True})
            for v in a8:
                export = json.loads((out / v['directory'] / 'v41_exl3.json').read_text())
                self.assertTrue(export['fitq_ws_a8']['shared_fc1_rotation'])
            self.assertTrue(all(c.kwargs.get('codebook') == 'fitq' for c in calls))
            self.assertFalse(any(c.kwargs.get(key) for c in calls
                                 for key in ('wire_input', 'compact_weights', 'row_addresses', 'decode_schedule')))
            self.assertEqual({c.args[1] for c in calls if c.kwargs.get('warp_specialized')}, {2048, 1024, 512, 256})
            self.assertEqual(package.verify(out)['codebook'], 'fitq')
        # Uneven worlds need compact storage, which FITQ does not have.
        for options in (dict(profiles=('tp3-width768',)), dict(profiles=even, compact=True)):
            with self.subTest(**options), tempfile.TemporaryDirectory() as root:
                with self.assertRaisesRegex(ValueError, 'FITQ has no compact|no compact companions'):
                    self.build_fixture(Path(root), 'spark', (4, 1046), geometry='glmf', capacities=(1,),
                                       codebook='fitq', **options)
        self.assertTrue(package.even_world('glmf', 8) and not package.even_world('glmf', 6))

    def test_glmf_fitq_spark_package_ships_bf16_merged_wave_programs_and_their_a8_twins(self):
        # #659: every even Spark world gets m8192-segments (A16) and m8192-segments-a8,
        # BF16 row-address input (the worker decodes FP8 K32 per member), the m2752
        # prefill unit's route block, dynamic claims, and the m<c>-a8 sibling options.
        even = ('tp2-width1024', 'tp4-width512')
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'spark', (4, 1046), geometry='glmf', capacities=(1, 2752), codebook='fitq',
                profiles=even, segments=True)
            layouts = {v['directory'].split('/')[0] for v in manifest['variants']}
            self.assertEqual({v['directory'].split('/')[1] for v in manifest['variants']},
                             {'m1', 'm2752', 'm2752-a8', 'm8192-segments', 'm8192-segments-a8'})
            merged = [v for v in manifest['variants'] if v.get('row_addresses')]
            self.assertEqual({v['directory'] for v in merged},
                             {f'{layout}/m8192-{kind}' for layout in layouts for kind in ('segments', 'segments-a8')})
            self.assertTrue(all(v['input_format'] == 'bf16' and 'schedule' not in v and v['ws_dynamic_tiles']
                                and v['route_block'] == 64 and v['codebook'] == 'fitq' for v in merged))
            self.assertEqual({v['directory'].rsplit('-', 1)[-1] for v in merged if v.get('activations') == 'a8'},
                             {'a8'})
            seg = [c for c in calls if c.kwargs.get('row_addresses')]
            self.assertFalse(any(c.kwargs.get('wire_input') or c.kwargs.get('ws_input_stages') for c in seg))
            for call in seg:
                if call.kwargs.get('activations') == 'a8':
                    twin = next(c for c in seg if c.args[1] == call.args[1] and 'activations' not in c.kwargs)
                    self.assertEqual(call.kwargs, {**twin.kwargs, 'activations': 'a8', 'shared_fc1_rotation': True})
            self.assertEqual(package.verify(out)['codebook'], 'fitq')
        for supported in (True, False):
            caps = SimpleNamespace(supports_routed_fitq_segments=lambda: supported)
            with patch.object(package, '_sparkinfer_capabilities_module', return_value=caps):
                self.assertIsNone(package.segment_export_options('glmf', 'coordinator', 2048, codebook='fitq'))
                self.assertIsNone(package.fitq_segment_export_options('glmf', 1024, compact=True))
                options = package.segment_export_options('glmf', 'spark', 1024, codebook='fitq')
            if not supported:
                self.assertIsNone(options, 'an older pin has no FITQ row-address programs')
                continue
            self.assertEqual({k: options[k] for k in ('row_addresses', 'warp_specialized', 'codebook', 'route_block',
                                                      'ws_dynamic_tiles')},
                             dict(row_addresses=True, warp_specialized=True, codebook='fitq', route_block=64,
                                  ws_dynamic_tiles=True))
            self.assertFalse({'wire_input', 'ws_input_stages', 'compact_weights'} & set(options))

    def test_hy4f_geometry_profiles_and_mul1_only_contract(self):
        self.assertEqual(package.GEOMETRIES['hy4f'], (1536, 1536, 512, 16))
        self.assertEqual(package.activation('hy4f'), 'silu')
        self.assertEqual(package.swiglu_limit('hy4f'), 10.0)
        coord = [(p, w) for p, w, *_ in package.profiles_for_role('coordinator', 'hy4f')]
        self.assertEqual(coord, [('rtx-tp1', 1536), ('rtx-tp2', 768)])
        with tempfile.TemporaryDirectory() as mcg_dir, tempfile.TemporaryDirectory() as mul1_dir:
            with self.assertRaisesRegex(ValueError, 'requires --codebook mul1'):
                self.build_fixture(
                    Path(mcg_dir), 'coordinator', (4, 5), geometry='hy4f',
                    capacities=(1, 80), profiles=('rtx-tp1',), codebook='mcg')
            _, manifest, calls, _ = self.build_fixture(
                Path(mul1_dir), 'coordinator', (4, 5), geometry='hy4f',
                capacities=(1, 80, 1024), profiles=('rtx-tp1', 'rtx-tp2'), codebook='mul1')
            self.assertEqual(manifest['geometry'], 'hy4f')
            self.assertEqual(manifest['codebook'], 'mul1')
            self.assertTrue(all(c.kwargs.get('codebook') == 'mul1' for c in calls))
            self.assertTrue(all(c.kwargs.get('hidden') == 1536 for c in calls))
            self.assertTrue(all('swiglu_limit' not in c.kwargs for c in calls))

            self.assertFalse(any('live_core' in c.kwargs for c in calls))

    def test_hy4f_live_core_only_on_requested_coordinator_m80(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, calls, _ = self.build_fixture(Path(d), 'coordinator', (4, 5), geometry='hy4f',
                capacities=(1, 16, 80, 128, 1024), codebook='mul1', hy4f_live_core=True)
            live = [(c.args[1], c.args[3], c.args[5]) for c in calls if c.kwargs.get('live_core')]
            self.assertEqual(sorted(live), [(768, 80, 'packed'), (1536, 80, 'packed')])
        for role, geometry, caps in [('spark', 'hy4f', (1, 80)), ('coordinator', 'hy4', (1, 80)),
                                     ('coordinator', 'hy4f', (1, 16))]:
            with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, 'hy4f-live-core'):
                self.build_fixture(Path(d), role, (4, 5), geometry=geometry, capacities=caps,
                                   codebook='mul1', hy4f_live_core=True)

    def test_hy4f_fitq_packages_are_clamped_and_hold_int8_prefill(self):
        for role, widths in (('coordinator', {1536, 768}), ('spark', {1536, 768, 512, 384, 256})):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as root:
                out, manifest, _, _ = self.build_fixture(Path(root), role, package.FITQ_SLOT_CLASSES['L'], geometry='hy4f',
                                                         capacities=(1, 16, 256), codebook='fitq')
                self.assertLessEqual({v['intermediate'] for v in manifest['variants']}, widths)
                self.assertTrue(all((v['experts'], v['top_k']) == (512, 16) for v in manifest['variants']))
                self.assertEqual({json.loads((out / v['directory'] / 'v41_exl3.json').read_text())['swiglu_limit']
                                  for v in manifest['variants']}, {10.0})
                self.assertEqual({v['directory'].split('/')[1] for v in manifest['variants']},
                                 {'m1', 'm16', 'm256', 'm256-a8'} | (
                                     {'m1-c6', 'm16-c6'} if role == 'coordinator' else set()))
                self.assertEqual(package.verify(out)['codebook'], 'fitq')
        for role, expected_a8 in (
            ('coordinator', {'rtx-tp1/m256-a8', 'rtx-tp2/m256-a8'}),
            ('spark', {f'tp{w}-rank{r}/m256-a8' for w in (1, 2, 3, 4, 6) for r in range(w)}),
        ):
            with self.subTest(pair_role=role), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), role, (2020, 2030), geometry='hy4f',
                    capacities=(16, 256), codebook='fitq', fitq_q_a8=True)
                self.assertEqual({v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'},
                                 expected_a8)
                a8_calls = [c for c in calls if c.kwargs.get('activations') == 'a8']
                self.assertTrue(a8_calls)
                for c in a8_calls:
                    self.assertEqual(c.kwargs.get('swiglu_limit', 10.0), 10.0)
                    self.assertEqual(c.kwargs.get('fitq_q_geometry'), 'hy4f')
                    self.assertEqual(bool(c.kwargs.get('shared_fc1_rotation')), role == 'spark')
                    self.assertEqual(bool(c.kwargs.get('broadcast_suh')), role == 'coordinator')
                package.verify(out)
        for codebook, bits in (('mcg', [4, 5]), ('fitq', [4, 5])):
            with self.subTest(codebook=codebook), self.assertRaises(ValueError):
                package.check_codebook('hy4f', codebook, bits, 'coordinator')

    def test_qwen4moe_geometry_profiles_and_codebooks(self):
        # Qwen4-35B-A3B MC: cuteafd_core ExpertGeometry::QWEN4_MOE ("qwen4moe").
        self.assertEqual(package.GEOMETRIES['qwen4moe'], (2048, 512, 256, 8))
        self.assertEqual(package.activation('qwen4moe'), 'silu')
        self.assertIsNone(package.swiglu_limit('qwen4moe'))
        self.assertEqual([(p, w, dtype) for p, w, _, _, dtype, _ in package.profiles_for_role('coordinator', 'qwen4moe')],
                         [('rtx-tp1', 512, 'fp32'), ('rtx-tp2', 256, 'fp32')])
        self.assertEqual({p: w for p, w, *_ in package.profiles_for_role('spark', 'qwen4moe')},
                         {'tp1-width512': 512, 'tp2-width256': 256, 'tp3-width256': 256,
                          'tp3-width128': 128, 'tp4-width128': 128})
        for bits, tag in package.FITQ_NATIVE_TAGS.items():
            self.assertEqual(package.package_name("qwen4moe", list(bits), "fitq"), f"exl3-qwen4moe-k{tag}-fitq")
            for role in ("coordinator", "spark"):
                package.check_codebook("qwen4moe", "fitq", list(bits), role)
        for geometry, bits in (('qwen4moe', [4, 5]), ('qwen4moe', [2, 4]), ('qwen4moe', [3, 4]), ('glmf', [2, 3]),
                               ('qwen4moe', [3, 25]), ('qwen4moe', [2, 25]), ('qwen4moe', [25, 4]),
                               ('glmf', [25, 3]), ('qwen4moe', [1033, 1032]), ('qwen4moe', [1032, 1023]),
                               ('qwen4moe', [1032, 3]), ('glmf', [1032, 1033])):
            with self.subTest(geometry=geometry, bits=bits):
                with self.assertRaisesRegex(ValueError, 'FITQ routed experts ship GLM Flash'):
                    package.check_codebook(geometry, 'fitq', bits, 'coordinator')
        self.assertEqual([package.even_world('qwen4moe', world) for world in range(1, 5)], [True, True, False, True])

    def test_qwen4moe_coordinator_packages_keep_bf16_input_and_fitq_a8_siblings(self):
        # Boundary capacities covering decode (1, 80, 128), WS A8 without broadcast_suh (256),
        # and broadcast_suh >= 1024 (1024, 4096); full 9-capacity FITQ (4, 1046) sweep is in *_dev.py.
        capacities = (1, 80, 128, 256, 1024, 4096)
        prefill = (256, 1024, 4096)
        for codebook, bits in (('mcg', (4, 5)), ('mul1', (4, 5)), ('fitq', (4, 1046))):
            with self.subTest(codebook=codebook), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'coordinator', bits, geometry='qwen4moe', capacities=capacities, codebook=codebook)
                self.assertEqual((manifest['geometry'], manifest['role'], manifest['compute']),
                                 ('qwen4moe', 'coordinator', [12, 0]))
                self.assertEqual(manifest.get('codebook', 'mcg'), codebook)
                layouts = {v['directory'].split('/')[0]: v['intermediate'] for v in manifest['variants']}
                self.assertEqual(layouts, {'rtx-tp1': 512, 'rtx-tp2': 256})
                self.assertTrue(all((v['experts'], v['top_k'], v['output_dtype']) == (256, 8, 'fp32')
                                    for v in manifest['variants']))
                # Unclamped SiLU: the exporter elides the SwiGLU clamp (limit None).
                self.assertTrue(all(c.kwargs['hidden'] == 2048 and c.kwargs['swiglu_limit'] is None
                                    and 'activation' not in c.kwargs for c in calls))
                # The engine runs Qwen4 MoE EXL3 experts on BF16 rows: no wire (E4M3 K32) input.
                self.assertFalse(any(c.kwargs.get(key) for c in calls
                                     for key in ('wire_input', 'compact_weights', 'row_addresses', 'decode_schedule')))
                self.assertFalse(any('input_format' in json.loads((out / v['directory'] / 'v41_exl3.json').read_text())
                                     for v in manifest['variants']))
                self.assertEqual({c.args[3] for c in calls if c.kwargs.get('warp_specialized')}, set(prefill))
                a8 = {v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'}
                expected = ({f'{p}/m{c}-a8' for p in ('rtx-tp1', 'rtx-tp2') for c in prefill}
                            if codebook == 'fitq' else set())
                self.assertEqual(a8, expected)
                # #750: one SUH on one RTX at the measured capacities only.
                self.assertEqual({(c.args[1], c.args[3]) for c in calls if c.kwargs.get('broadcast_suh')},
                                 {(512, c) for c in prefill if c >= 1024} if codebook == 'fitq' else set())
                self.assertEqual(package.verify(out).get('codebook', 'mcg'), codebook)

    def test_qwen4moe_k23_coordinator_packages_take_ws_prefill(self):
        capacities = (1, 80, 128, 256, 1024, 4096)
        prefill = {256, 1024, 4096}
        for codebook in ('mcg', 'mul1'):
            with self.subTest(codebook=codebook), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'coordinator', (2, 3), geometry='qwen4moe', capacities=capacities, codebook=codebook)
                self.assertEqual(manifest.get('codebook', 'mcg'), codebook)
                self.assertTrue(all(v['bits'] == [2, 3] for v in manifest['variants']))
                self.assertEqual({v['directory'].split('/')[0] for v in manifest['variants']}, {'rtx-tp1', 'rtx-tp2'})
                ws = {c.args[3] for c in calls if c.kwargs.get('warp_specialized')}
                self.assertEqual(ws, prefill)
                self.assertEqual({v['capacity']: v.get('route_block', 8) for v in manifest['variants']},
                                 {c: package.ws_route_block('qwen4moe', 'coordinator', 512, c) if c in prefill
                                  else 8 for c in capacities})
                a8 = {v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'}
                self.assertFalse(a8)
                self.assertFalse(any(c.kwargs.get(key) for c in calls
                                     for key in ('wire_input', 'compact_weights', 'row_addresses')))
                self.assertEqual(package.verify(out).get('codebook', 'mcg'), codebook)

    def test_reject_retired_fitq_pairs(self):
        for bits in ((4, 6), (2, 3), (25, 3), (1032, 1033), (1022, 1023)):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                package.check_codebook("qwen4moe", "fitq", list(bits), "coordinator")

    def test_fitq_row_scale_width_does_not_mutate_schedule_options(self):
        policy = package.fitq_ws_a8_options
        recipes = []

        def capture(*args, **kwargs):
            options = policy(*args, **kwargs)
            recipes.append(options)
            return options

        with patch.object(package, 'fitq_ws_a8_options', side_effect=capture):
            with tempfile.TemporaryDirectory() as root:
                _, _, calls, _ = self.build_fixture(
                    Path(root), 'coordinator', (4, 1046), geometry='qwen4moe',
                    capacities=(16, 256), codebook='fitq')
                self.assertTrue(any(call.kwargs.get('activations') == 'a8' for call in calls))
        self.assertTrue(recipes)
        self.assertFalse(any('fitq_srow_bytes' in recipe for recipe in recipes))

    def test_fitq_row_scale_abi_matches_all_package_variants(self):
        for role in ('coordinator', 'spark'):
            for bits in package.FITQ_NATIVE_TAGS:
                with self.subTest(role=role, bits=bits), tempfile.TemporaryDirectory() as root:
                    out, manifest, calls, _ = self.build_fixture(
                        Path(root), role, bits, geometry='qwen4moe', capacities=(16, 256), codebook='fitq',
                        fitq_q_a8=package.fitq_q('fitq', bits))
                    self.assertTrue(calls)
                    self.assertEqual(package.verify(out)['fitq_abi'], 1)
                    self.assertTrue(all(v['fitq_abi'] == 1 for v in manifest['variants']))
                    manifest['variants'][0]['fitq_abi'] = 2
                    (out / 'manifest.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, 'FITQ ABI'):
                        package.verify(out)

    def test_native_pair_preserves_marker_order(self):
        for bits in (
                (2020, 2030), (2020, 10325), (10325, 2030), (2030, 10235), (2030, 4),
                (10325, 10235), (10235, 4), (10235, 10345), (4, 10345), (4, 1035), (10345, 1035)):
            self.assertTrue(package.fitq_q('fitq', bits))
            self.assertFalse(package.fitq_q('fitq', bits[::-1]))

    def test_fitq_q_default_is_exact_even_with_an_a8_capable_pin(self):
        for geometry in ('qwen4moe', 'glmf'):
            for bits in ((2020, 2030), (10325, 10235), (10235, 10345)):
                with self.subTest(geometry=geometry, bits=bits), tempfile.TemporaryDirectory() as root:
                    out, manifest, calls, _ = self.build_fixture(Path(root), 'coordinator', bits,
                        geometry=geometry, capacities=(128, 256, 1024, 4096), codebook='fitq')
                    self.assertTrue(calls)
                    self.assertEqual({v['directory'] for v in manifest['variants']},
                                     {f'rtx-tp{tp}/m{m}' for tp in (1, 2) for m in (128, 256, 1024, 4096)})
                    # #1114: gated Qwen4 and GLM Flash FITQ 2.0 pairs run WS A16 prefill (>128)
                    # and cooperative decode (<=128) on RTX without adding -a8 siblings.
                    self.assertEqual({c.args[3] for c in calls if c.kwargs.get('warp_specialized')},
                                     {256, 1024, 4096})
                    for call in calls:
                        cap = call.args[3]
                        if cap <= 128:
                            self.assertFalse(call.kwargs.get('warp_specialized'))
                            self.assertEqual(call.kwargs.get('route_block', 8), 8)
                        else:
                            self.assertTrue(call.kwargs.get('warp_specialized'))
                            self.assertTrue(call.kwargs.get('ws_dynamic_tiles'))
                            self.assertEqual(call.kwargs.get('tile'), (64, 256, 64, 256))
                            expected_block = 32 if (geometry == 'qwen4moe' and cap == 256) else 64
                            self.assertEqual(call.kwargs.get('route_block'), expected_block)
                    self.caps.require_routed_fitq_q_a8.assert_not_called()
                    package.verify(out)

    def test_glmf_fitq_q_a8_requires_the_coordinator_clamp_and_fp32_scales(self):
        for bits in ((2020, 2030), (2030, 4), (2030, 10235)):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'coordinator', bits, geometry='glmf', capacities=(128, 256, 1024, 4096),
                    codebook='fitq', fitq_q_a8=True)
                self.assertEqual(package.verify(out)['fitq_abi'], 1)
                self.assertEqual({v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'},
                                 {f'rtx-tp{tp}/m{m}-a8' for tp in (1, 2) for m in (256, 1024, 4096)})
                for call in calls:
                    cap = call.args[3]
                    self.assertEqual(call.kwargs.get('swiglu_limit', 10.0), 10.0)
                    if call.kwargs.get('activations') == 'a8':
                        self.assertTrue(call.kwargs['broadcast_suh'])
                        self.assertEqual(call.kwargs['route_block'], 64)
                    elif cap > 128:
                        self.assertTrue(call.kwargs.get('warp_specialized'))
                        self.assertTrue(call.kwargs.get('ws_dynamic_tiles'))
                        self.assertEqual(call.kwargs.get('route_block'), 64)
                        self.assertEqual(call.kwargs.get('tile'), (64, 256, 64, 256))
                    else:
                        self.assertFalse(call.kwargs.get('warp_specialized'))
                        self.assertEqual(call.kwargs.get('route_block', 8), 8)
                for suffix, limit, error in (('-a8', None, 'in its coordinator form'),
                                             ('-a8', 7.0, 'in its coordinator form'),
                                             ('', None, 'matched A16 and A8 siblings')):
                    path = out / f'rtx-tp2/m1024{suffix}/v41_exl3.json'
                    original = path.read_bytes()
                    path.write_text(json.dumps({**json.loads(original), 'swiglu_limit': limit}))
                    manifest['files'][str(path.relative_to(out))] = {
                        'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                    (out / 'manifest.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, error):
                        package.verify(out)
                    path.write_bytes(original)
                    manifest['files'][str(path.relative_to(out))] = {
                        'bytes': path.stat().st_size, 'sha256': package.digest(path)}
        for bits in ((2020, 2030), (2030, 4), (10325, 10235)):
            with self.subTest(spark_bits=bits), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'spark', bits, geometry='glmf', capacities=(128, 256, 1024, 4096),
                    codebook='fitq', fitq_q_a8=True)
                self.assertEqual(package.verify(out)['fitq_abi'], 1)
                self.caps.require_routed_fitq_q_spark_a8.assert_called_once_with()
                self.caps.require_routed_fitq_q_a8.assert_not_called()
                self.assertEqual(
                    {v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'},
                    {f'tp{w}-rank{r}/m{m}-a8' for w in (2, 4, 8) for r in range(w) for m in (256, 1024, 4096)},
                )
                for call in calls:
                    self.assertEqual(call.kwargs.get('swiglu_limit', 10.0), 10.0)
                    if call.kwargs.get('activations') == 'a8':
                        self.assertTrue(call.kwargs['shared_fc1_rotation'])
                        self.assertTrue(call.kwargs['ws_dynamic_tiles'])
                        self.assertEqual(call.kwargs['fitq_q_geometry'], 'glmf')
                        self.assertEqual(call.kwargs['route_block'], 64)
                for suffix, limit, error in (('-a8', None, 'in its spark form'),
                                             ('-a8', 7.0, 'in its spark form'),
                                             ('', None, 'matched A16 and A8 siblings')):
                    path = out / f'tp2-rank0/m1024{suffix}/v41_exl3.json'
                    original = path.read_bytes()
                    path.write_text(json.dumps({**json.loads(original), 'swiglu_limit': limit}))
                    manifest['files'][str(path.relative_to(out))] = {
                        'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                    (out / 'manifest.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, error):
                        package.verify(out)
                    path.write_bytes(original)
                    manifest['files'][str(path.relative_to(out))] = {
                        'bytes': path.stat().st_size, 'sha256': package.digest(path)}

    def test_qwen4moe_fitq_q_packages_add_only_coordinator_ws_a8_prefill(self):
        capacities = (1, 16, 80, 128, 256, 1024, 4096)
        for bits, tag in (((2020, 2030), "fq2fq3"), ((10325, 10235), 'q3k2p5q2k3p5'), ((10235, 10345), 'q2k3p5q3k4p5')):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'coordinator', bits, geometry='qwen4moe', capacities=capacities, codebook='fitq',
                    fitq_q_a8=True)
                self.assertEqual(package.package_name('qwen4moe', list(bits), 'fitq'), f'exl3-qwen4moe-k{tag}-fitq')
                self.assertTrue(all(v['bits'] == list(bits) for v in manifest['variants']))
                self.assertTrue(all(tuple(c.args[4]) == bits for c in calls))
                exact = [v for v in manifest['variants'] if v.get('activations', 'a16') == 'a16']
                self.assertEqual({v['capacity'] for v in exact if v.get('warp_specialized')}, {256, 1024, 4096})
                self.assertEqual({v['capacity']: v.get('route_block', 8) for v in exact},
                                 {c: 8 if c <= 128 else (32 if c == 256 else 64) for c in capacities})
                self.assertTrue(all(v.get('ws_dynamic_tiles') for v in exact if v['capacity'] > 128))
                # m16 is pinned to the canonical m1 tile (64, 256, 64, 256) on both rtx-tp1 and rtx-tp2
                # without leaking tile_requested (#929).
                m16_variants = [v for v in exact if v['capacity'] == 16]
                self.assertEqual(len(m16_variants), 2)
                self.assertEqual({tuple(v['tile']) for v in m16_variants}, {(64, 256, 64, 256)})
                self.assertFalse(any('tile_requested' in v for v in m16_variants))
                self.assertFalse(any(c.kwargs.get(key) for c in calls
                                     for key in ('wire_input', 'compact_weights', 'row_addresses', 'decode_schedule')))
                a8 = {v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'}
                expected = {f'{layout}/m{c}-a8' for layout in ('rtx-tp1', 'rtx-tp2') for c in capacities if c > 128}
                self.assertEqual(a8, expected)
                self.caps.require_routed_fitq_q_a8.assert_called_once_with()
                for directory in a8:
                    meta = json.loads((out / directory / 'v41_exl3.json').read_text())
                    self.assertTrue(meta['warp_specialized'] and meta['ws_dynamic_tiles'])
                    self.assertTrue(meta['fitq_ws_a8']['broadcast_suh'])
                    self.assertEqual(meta['route_block'], 64)
                self.caps.require_routed_fitq_q.assert_called_once_with()
                self.caps.require_routed_fitq_q_spark_a8.assert_not_called()
                self.assertEqual(package.verify(out)['codebook'], 'fitq')
                # Legacy cooperative A16 prefill variants remain accepted by verify().
                prefill_variant = next(v for v in manifest['variants']
                                       if v['capacity'] == 1024 and 'activations' not in v)
                meta_path = out / prefill_variant['directory'] / 'v41_exl3.json'
                original = meta_path.read_text()
                legacy = {k: v for k, v in json.loads(original).items()
                          if k not in ('warp_specialized', 'ws_dynamic_tiles')}
                meta_path.write_text(json.dumps(legacy))
                signed = json.loads(json.dumps(manifest))
                v_entry = next(v for v in signed['variants'] if v['directory'] == prefill_variant['directory'])
                v_entry.pop('warp_specialized', None)
                v_entry.pop('ws_dynamic_tiles', None)
                signed['files'][str(meta_path.relative_to(out))] = {'bytes': meta_path.stat().st_size,
                                                                    'sha256': package.digest(meta_path)}
                (out / 'manifest.json').write_text(json.dumps(signed))
                self.assertEqual(package.verify(out)['codebook'], 'fitq')
                meta_path.write_text(original)
                for change, refusal in (
                        ({'activations': 'a8'}, 'in its coordinator form'),
                        ({'activations': 'a4'}, 'require A16 activations'),
                        ({'route_block': 8}, 'route_block \\(64\\), ws_dynamic_tiles and tile contract'),
                        ({'route_block': 16}, 'route_block \\(64\\), ws_dynamic_tiles and tile contract'),
                        ({'route_block': 32}, 'route_block \\(64\\), ws_dynamic_tiles and tile contract'),
                        ({'ws_dynamic_tiles': False}, 'route_block \\(64\\), ws_dynamic_tiles and tile contract'),
                        ({'ws_dynamic_tiles': None}, 'route_block \\(64\\), ws_dynamic_tiles and tile contract'),
                        ({'tile': [64, 128, 64, 256]}, 'route_block \\(64\\), ws_dynamic_tiles and tile contract'),
                        ({'direct': True}, 'route_block \\(64\\), ws_dynamic_tiles and tile contract'),
                        ({'input_format': 'e4m3_k32'}, 'read BF16 input only'),
                        ({'row_addresses': True}, 'no row-addressed segment form')):
                    mutated = json.loads(original)
                    signed = json.loads(json.dumps(manifest))
                    v_entry = next(v for v in signed['variants'] if v['directory'] == prefill_variant['directory'])
                    for key, value in change.items():
                        if value is None:
                            mutated.pop(key, None)
                            v_entry.pop(key, None)
                        else:
                            mutated[key] = value
                            if key in ('input_format', 'route_block', 'activations', 'ws_dynamic_tiles', 'tile'):
                                v_entry[key] = value
                    meta_path.write_text(json.dumps(mutated))
                    signed['files'][str(meta_path.relative_to(out))] = {'bytes': meta_path.stat().st_size,
                                                                        'sha256': package.digest(meta_path)}
                    (out / 'manifest.json').write_text(json.dumps(signed))
                    with self.assertRaisesRegex(ValueError, refusal, msg=str(change)):
                        package.verify(out)
                meta_path.write_text(original)
                # Qwen4 m256 expects route_block=32: tampering it to 64 must fail closed.
                m256_variant = next(v for v in manifest['variants']
                                    if v['capacity'] == 256 and 'activations' not in v)
                m256_path = out / m256_variant['directory'] / 'v41_exl3.json'
                m256_orig = m256_path.read_text()
                m256_path.write_text(json.dumps({**json.loads(m256_orig), 'route_block': 64}))
                signed = json.loads(json.dumps(manifest))
                next(v for v in signed['variants'] if v['directory'] == m256_variant['directory'])['route_block'] = 64
                signed['files'][str(m256_path.relative_to(out))] = {'bytes': m256_path.stat().st_size,
                                                                    'sha256': package.digest(m256_path)}
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaisesRegex(ValueError, 'route_block \\(32\\), ws_dynamic_tiles and tile contract'):
                    package.verify(out)
                m256_path.write_text(m256_orig)
                # Explicit --tile A/B overrides record tile_requested and continue to verify.
                with tempfile.TemporaryDirectory() as ab_root:
                    ab_out, ab_manifest, _, _ = self.build_fixture(
                        Path(ab_root), 'coordinator', bits, geometry='qwen4moe', capacities=(1024,),
                        codebook='fitq', tiles=('rtx-tp1=1024:64,128,64,256',))
                    ab_v = next(v for v in ab_manifest['variants'] if v['directory'] == 'rtx-tp1/m1024')
                    self.assertEqual(ab_v['tile'], [64, 128, 64, 256])
                    self.assertEqual(ab_v['tile_requested'], [64, 128, 64, 256])
                    self.assertEqual(package.verify(ab_out)['codebook'], 'fitq')
                # Decode capacities remain cooperative A16 only.
                decode_variant = next(v for v in manifest['variants'] if v['capacity'] == 128)
                decode_path = out / decode_variant['directory'] / 'v41_exl3.json'
                decode_orig = decode_path.read_text()
                decode_path.write_text(json.dumps({**json.loads(decode_orig), 'warp_specialized': True, 'route_block': 64}))
                signed = json.loads(json.dumps(manifest))
                next(v for v in signed['variants'] if v['directory'] == decode_variant['directory']).update(
                    warp_specialized=True, route_block=64)
                signed['files'][str(decode_path.relative_to(out))] = {'bytes': decode_path.stat().st_size,
                                                                      'sha256': package.digest(decode_path)}
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaisesRegex(ValueError, 'cooperative A16 only'):
                    package.verify(out)
                decode_path.write_text(decode_orig)
        # Other FITQ packages never ask for the Q codes.
        with tempfile.TemporaryDirectory() as root:
            self.build_fixture(Path(root), 'coordinator', (4, 1046), geometry='qwen4moe', capacities=(1,), codebook='fitq')
            self.caps.require_routed_fitq_q.assert_not_called()

    def test_fitq_q_coordinator_ws_tiling_matches_arm_c_and_ignores_coop_route_block_env(self):
        # Review #4152 [NIT] 5: every native FITQ Q pair on Qwen4 MoE and GLM Flash coordinator
        # gets dynamic tiles with the canonical 256-wide tile (never the generic _WS_S14 128-wide
        # TILE_RTX_MIXED fallback), and CUTEAFD_EXL3_ROUTE_BLOCKS applies only to cooperative
        # exports (decode and ungated NemoChonk), never to paired WS prefill.
        for geom in ('qwen4moe', 'glmf'):
            inter_full = package.GEOMETRIES[geom][1]
            for profile, width in (('rtx-tp1', inter_full), ('rtx-tp2', inter_full // 2)):
                for cap in (256, 1024, 2048, 2752, 4096):
                    for bits in package.FITQ_Q_BITS:
                        tiling = package.ws_tiling_options(
                            geom, 'coordinator', profile, width, cap, bits, 'fitq', (12, 0))
                        self.assertEqual(tiling, {'ws_dynamic_tiles': True, 'tile': (64, 256, 64, 256)},
                                         (geom, profile, cap, bits))
                        self.assertNotEqual(tiling['tile'], package.TILE_RTX_MIXED)

        with patch.dict('os.environ', {'CUTEAFD_EXL3_ROUTE_BLOCKS': '128=16,256=16,1024=16'}):
            for geom, expected_m256 in (('qwen4moe', 32), ('glmf', 64)):
                with tempfile.TemporaryDirectory() as root:
                    _, _, calls, _ = self.build_fixture(
                        Path(root), 'coordinator', (10325, 10235), geometry=geom,
                        capacities=(128, 256, 1024), codebook='fitq')
                    by_cap = {c.args[3]: c.kwargs for c in calls}
                    # Cooperative decode still honors CUTEAFD_EXL3_ROUTE_BLOCKS; WS prefill ignores it.
                    self.assertEqual(by_cap[128].get('route_block'), 16)
                    self.assertEqual(by_cap[256].get('route_block'), expected_m256)
                    self.assertEqual(by_cap[1024].get('route_block'), 64)
            # Ungated NemoChonk coordinator stays cooperative and continues to honor the env override.
            with tempfile.TemporaryDirectory() as root:
                _, _, calls, _ = self.build_fixture(
                    Path(root), 'coordinator', (10325, 10235), geometry='nemochonk_nano',
                    capacities=(128, 256, 1024), codebook='fitq')
                for cap in (128, 256, 1024):
                    self.assertEqual(next(c.kwargs for c in calls if c.args[3] == cap).get('route_block'), 16)

        # When torch + a #1099/#1041-capable SparkInfer pin (>= f59acd76, no legacy fitq_srow_bytes)
        # are importable, assert exact kernel __cache_key__ equality between the packager/exporter
        # recipe and #1099 Arm C across all 8 measured cells and all 11 FITQ Q pairs.
        if POLICY_TILE is None:
            return
        import inspect
        path_snapshot = list(sys.path)
        try:
            sys.path.insert(0, str(ROOT / 'third_party' / 'sparkinfer'))
            sys.path.insert(0, str(ROOT / 'third_party' / 'sparkinfer' / 'benchmarks'))
            import torch
            from b12x._lib.aot_target import describe_target
            from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
            from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
            import b12x.moe._shared.kernels.w4a16.kernel as kmod
            import bench_fitq2_general as bench
        except Exception:
            return
        finally:
            sys.path[:] = path_snapshot
        if 'fitq_srow_bytes' in inspect.signature(mt.compile_mixed_trellis).parameters:
            return
        describe_target((12, 0))
        seen = []
        with patch.object(mt, 'b12x_compile', side_effect=lambda k, *a, **kw: (seen.append(k), lambda *x, **y: None)[1]), \
                patch.object(kmod, 'compile_w4a16_topk_sum',
                             return_value=SimpleNamespace(compiled=None, live_rows=False)):
            for model_key, geom in (('q4', 'qwen4moe'), ('glmf', 'glmf')):
                hidden, width, experts, topk = package.GEOMETRIES[geom]
                for cap in (1024, 2048, 2752, 4096):
                    arm_c = bench.planner_options(model_key, 'a16p', cap, 'sm120')
                    block = package.ws_route_block(geom, 'coordinator', width, cap)
                    tiling = package.ws_tiling_options(
                        geom, 'coordinator', 'rtx-tp1', width, cap, (10325, 10235), 'fitq', (12, 0))
                    slots = route_pack_capacity(cap * topk, block, experts, topk=topk)[1]
                    mblocks = (slots + block - 1) // block
                    force = POLICY_TILE(tiling.get('tile'), hidden_size=hidden, intermediate_size=width,
                                        token_count=cap, direct_topk_routes=False)
                    for bits in package.FITQ_Q_BITS:
                        seen.clear(); mt._CACHE.clear()
                        mt.compile_mixed_trellis(**dict(arm_c, tier0_bits=bits[0], tier1_bits=bits[1]))
                        key_arm_c = seen[0].__cache_key__
                        seen.clear(); mt._CACHE.clear()
                        mt.compile_mixed_trellis(
                            size_m=cap, hidden_size=hidden, intermediate_size=width,
                            tier0_num_experts=experts, tier1_num_experts=experts, top_k=topk,
                            route_num_experts=experts, max_m_blocks=mblocks, sms=188, workspace_sms=188,
                            max_shared_mem=101376, direct_topk_routes=False, force_tile_config=force,
                            tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook='fitq',
                            swiglu_limit=package.swiglu_limit(geom), moe_block_size=block,
                            rotation_input_dtype='bf16', full_rotation_output_dtype='fp32',
                            route_ids_dtype=torch.int32, warp_specialized=True,
                            ws_dynamic_tiles=tiling['ws_dynamic_tiles'],
                        )
                        self.assertEqual(seen[0].__cache_key__, key_arm_c, (geom, cap, bits))

    def test_int8_decode_siblings_are_opt_in_and_change_no_other_variant(self):
        capacities = (1, 16, 80, 128, 256, 1024)
        for bits in ((10325, 10235), (10235, 4), (4, 1046)):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as plain:
                common = dict(geometry='qwen4moe', capacities=capacities, codebook='fitq', fitq_q_a8=bits != (4, 1046))
                _, exact, _, _ = self.build_fixture(Path(plain), 'coordinator', bits, **common)
                self.caps.require_routed_fitq_a8_decode.assert_not_called()
                out, manifest, _, _ = self.build_fixture(Path(root), 'coordinator', bits, fitq_a8_decode=True, **common)
                self.caps.require_routed_fitq_a8_decode.assert_called_once_with()
                decode = [v for v in manifest['variants'] if v['directory'].endswith('-a8-decode')]
                self.assertEqual([v for v in manifest['variants'] if v not in decode], exact['variants'])
                self.assertEqual({v['directory'] for v in decode},
                                 {f'{layout}/m{c}-a8-decode' for layout in ('rtx-tp1', 'rtx-tp2') for c in (1, 16, 64)})
                self.assertEqual({tuple(v['tile']) for v in decode}, {(64, 256, 64, 256)}, 'one reduction for every capacity')
                self.assertEqual(package.verify(out)['codebook'], 'fitq')
                directory = 'rtx-tp1/m16-a8-decode'
                path = out / directory / 'v41_exl3.json'
                original = json.loads(path.read_text())
                for change in ({'a8_decode': False}, {'activations': 'a16'}, {'warp_specialized': True}, {'capacity': 80},
                               {'output_dtype': 'bf16'}, {'direct': True}, {'route_block': 64}, {'a8_decode': None},
                               {'decode_capacity': False}):
                    path.write_text(json.dumps({**original, **change}))
                    signed = json.loads(json.dumps(manifest))
                    next(v for v in signed['variants'] if v['directory'] == directory).update(change)
                    signed['files'][str(path.relative_to(out))] = {'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                    (out / 'manifest.json').write_text(json.dumps(signed))
                    with self.assertRaises(ValueError, msg=str(change)):
                        package.verify(out)
                path.write_text(json.dumps(original))
                variant = next(v for v in manifest['variants'] if v['directory'] == directory)
                self.assertTrue(package.a8_decode_contract(manifest, variant, original))
                self.assertFalse(package.a8_decode_contract({**manifest, 'geometry': 'glm'}, variant, original))
                # An unsupported ABI is invalid even when every variant agrees.
                manifest['fitq_abi'] = 2
                for variant in manifest['variants']:
                    path = out / variant['directory'] / 'v41_exl3.json'
                    path.write_text(json.dumps({**json.loads(path.read_text()), 'fitq_abi': 2}))
                    variant['fitq_abi'] = 2
                    manifest['files'][str(path.relative_to(out))] = {'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                (out / 'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'FITQ ABI mismatch'):
                    package.verify(out)
        # Paired coordinator packages for GLM 5.3 Flash and NemoChonk Nano/Flash also carry opt-in INT8 decode.
        for geometry in ('glmf', 'nemochonk_nano', 'nemochonk_flash'):
            with self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as plain:
                common = dict(geometry=geometry, capacities=capacities, codebook='fitq', fitq_q_a8=geometry == 'glmf')
                _, exact, _, _ = self.build_fixture(Path(plain), 'coordinator', (10325, 10235), **common)
                self.caps.require_routed_fitq_a8_decode.assert_not_called()
                out, manifest, _, _ = self.build_fixture(Path(root), 'coordinator', (10325, 10235),
                                                         fitq_a8_decode=True, **common)
                self.caps.require_routed_fitq_a8_decode.assert_called_once_with()
                decode = [v for v in manifest['variants'] if v['directory'].endswith('-a8-decode')]
                self.assertEqual([v for v in manifest['variants'] if v not in decode], exact['variants'])
                self.assertEqual({v['directory'] for v in decode},
                                 {f'{layout}/m{c}-a8-decode' for layout in ('rtx-tp1', 'rtx-tp2') for c in (1, 16, 64)})
                self.assertEqual({tuple(v['tile']) for v in decode}, {(64, 256, 64, 256)},
                                 f'{geometry}: one reduction for every capacity')
                self.assertEqual(package.verify(out)['codebook'], 'fitq')
        # A code without an INT8 form and another codebook refuse the option.
        for role, bits, codebook in (('coordinator', (4, 1035), 'fitq'), ('spark', (4, 1035), 'fitq'),
                                     ('coordinator', (3, 4), 'mul1')):
            with self.subTest(refused=(role, bits, codebook)), tempfile.TemporaryDirectory() as root:
                with self.assertRaisesRegex(ValueError, '--fitq-a8-decode requires'):
                    self.build_fixture(Path(root), role, bits, geometry='qwen4moe', capacities=(1,), codebook=codebook,
                                       fitq_a8_decode=True)

    def test_int8_decode_refuses_mismatched_role_before_export(self):
        for role, wrong in (('spark', 'fp32'), ('coordinator', 'bf16')):
            profile, width, experts, topk, _, destinations = package.build_profiles(role, 'qwen4moe')[0]
            profiles = [(profile, width, experts, topk, wrong, destinations)]
            for bits in ((10325, 10235), package.FITQ_SLOT_CLASSES['L']):
                with self.subTest(role=role, bits=bits), tempfile.TemporaryDirectory() as root:
                    with patch.object(package, 'build_profiles', return_value=profiles), self.assertRaisesRegex(
                            ValueError, f'INT8 decode for {role} requires'):
                        self.build_fixture(Path(root), role, bits, geometry='qwen4moe', codebook='fitq',
                                           fitq_a8_decode=True)
                    self.caps.require_routed_fitq_a8_decode.assert_not_called()

    def test_ling33_slot_packages_keep_activation_and_ep_stride(self):
        for geometry, (activation, limit) in {
            'ling33_unclamped': ('silu', None), 'ling33_clamp10': ('silu_post_clamp', 10.0),
        }.items():
            for wrong in ('mcg', 'mul1', 'fitq'):
                with self.assertRaisesRegex(ValueError, 'slot packages'):
                    package.check_codebook(geometry, wrong, [4, 1046])
            self.assertEqual(list(package.fitq_slot_classes(geometry)), list('LMHX'))
            self.assertEqual([w for w in range(1, 9) if package.even_world(geometry, w)], [1, 2, 4])
            for role in ('coordinator', 'spark'):
                profiles = package.build_profiles(role, geometry)
                expected = ([(1280, 512), (640, 512), (640, 256)] if role == 'spark'
                            else [(1280, 512), (640, 512)])
                self.assertEqual([p[1:3] for p in profiles], expected)
                for cls, menu in package.FITQ_SLOT_CLASSES.items():
                    package.check_codebook(geometry, 'fitq', menu, role)
                    self.assertEqual(package.fitq_slot_a8_decode(geometry, cls, role=role),
                                     'X' if cls == 'H' else cls)
                with self.subTest(geometry=geometry, role=role), tempfile.TemporaryDirectory() as root:
                    out, manifest, _, _ = self.build_fixture(
                        Path(root), role, package.FITQ_SLOT_CLASSES['H'], geometry=geometry,
                        capacities=(1, 128, 2048), codebook='fitq', fitq_a8_decode=True)
                    with patch.dict(sys.modules, {'_sparkinfer_capabilities': self.caps}):
                        package.verify(out)
                    for variant in manifest['variants']:
                        rank, name = variant['directory'].split('/')
                        meta = json.loads((out / variant['directory'] / 'v41_exl3.json').read_text())
                        self.assertEqual((meta.get('activation', 'silu'), meta['swiglu_limit']), (activation, limit))
                        self.assertEqual((meta['hidden'], meta['top_k']), (4096, 8))
                        self.assertEqual(meta['experts'], 256 if rank.startswith('tp4-') else 512)
                        self.assertEqual(meta['intermediate'], 1280 if 'tp1' in rank else 640)
                        self.assertIn(name, ('m1', 'm128', 'm2048', 'm2048-a8',
                                             'm1-a8-decode', 'm16-a8-decode', 'm64-a8-decode'))
                        if name.endswith('-a8-decode'):
                            self.assertEqual(meta['fitq2_slots']['slot_class'], 'X')

    def test_slot_int8_decode_support_by_role(self):
        self.assertFalse(package.fitq_slot_a8_decode('nemochonk_nano', 'H'), 'inventory uses the coordinator')
        for role in ('spark', 'coordinator'):
            for geometry in ('qwen4moe', 'glmf', 'nemochonk_nano', 'nemochonk_flash', 'hy4f'):
                for cls, bits in package.FITQ_SLOT_CLASSES.items():
                    with self.subTest(role=role, geometry=geometry, cls=cls):
                        allowed = geometry in ('glmf', 'hy4f') or cls != 'X' and (geometry == 'qwen4moe' or role == 'spark')
                        self.assertEqual(package.supports_a8_decode(geometry, role, bits), allowed)

    def test_spark_int8_decode_adds_native_bf16_siblings_to_every_layout(self):
        for geometry in ('qwen4moe', 'glmf', 'nemochonk_nano', 'nemochonk_flash'):
            with self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as root:
                common = dict(geometry=geometry, capacities=(1, 16, 80, 128, 256), codebook='fitq',
                              fitq_q_a8=geometry == 'qwen4moe')
                out, manifest, _, _ = self.build_fixture(Path(root), 'spark', (10325, 10235), fitq_a8_decode=True, **common)
                package.verify(out)
                layouts = {v['directory'].split('/')[0] for v in manifest['variants']}
                decode = [v for v in manifest['variants'] if v['directory'].endswith('-a8-decode')]
                self.assertEqual({v['directory'] for v in decode},
                                 {f'{layout}/m{c}-a8-decode' for layout in layouts for c in (1, 16, 64)})
                for variant in decode:
                    meta = json.loads((out / variant['directory'] / 'v41_exl3.json').read_text())
                    self.assertTrue(package.a8_decode_contract(manifest, variant, meta))
                    self.assertFalse(package.a8_decode_contract({**manifest, 'role': 'coordinator'}, variant, meta))
                    self.assertEqual(meta.get('activation', 'silu'), package.activation(geometry))
                    self.assertEqual(meta['swiglu_limit'], package.swiglu_limit(geometry))
                    for bad in ({'compute': [12, 0]}, {'output_dtype': 'fp32'}):
                        self.assertFalse(package.a8_decode_contract(manifest, variant, {**meta, **bad}))
                if len(layouts) > 1:
                    missing = min(layouts)
                    manifest['variants'] = [v for v in manifest['variants']
                                            if v not in decode or v['directory'].split('/')[0] != missing]
                    (out / 'manifest.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, 'Spark layouts missing FITQ INT8 decode'):
                        package.verify(out)
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, '--fitq-a8-decode requires'):
            self.build_fixture(Path(root), 'spark', (10325, 10235), geometry='qwen4moe', codebook='fitq',
                               fitq_a8_decode=True, loopback=True)

    def test_slot_packages_hold_every_program_of_every_path_and_nothing_else(self):
        """#1053: a slot package needs no other package, and verify refuses one that lacks a program."""
        capacities = (1, 16, 80, 128, 256, 1024)
        decode, prefill = (1, 16, 80, 128), (256, 1024)
        for geometry, role, slot_class, layouts in (
                ('glmf', 'coordinator', 'L', ('rtx-tp1', 'rtx-tp2')),
                ('glmf', 'spark', 'H', tuple(f'tp{w}-rank{r}' for w in (2, 4, 8) for r in range(w))),
                ('glmf', 'spark', 'X', tuple(f'tp{w}-rank{r}' for w in (2, 4, 8) for r in range(w))),
                ('hy4f', 'coordinator', 'X', ('rtx-tp1', 'rtx-tp2')),
                ('glm', 'coordinator', 'H', ('rtx-tp1', 'rtx-tp2')),
                ('glm', 'spark', 'H', tuple(f'tp{w}-rank{r}' for w in (2, 4, 8) for r in range(w))),
                ('qwen4moe', 'coordinator', 'L', ('rtx-tp1', 'rtx-tp2')),
                ('qwen4moe', 'spark', 'M', ('tp1-rank0', 'tp2-rank0', 'tp2-rank1', *(f'tp4-rank{r}' for r in range(4)))),
                ('nemochonk_nano', 'coordinator', 'H', None), ('nemochonk_nano', 'spark', 'L', None)):
            gated = geometry in ('qwen4moe', 'glmf', 'hy4f', 'glm')
            menu = package.FITQ_SLOT_CLASSES[slot_class]
            decode_supported = geometry in ('qwen4moe', 'glm') or (role == 'spark' and slot_class != 'X')
            for a8_decode in (False, True) if decode_supported else (False,):
                with self.subTest(geometry=geometry, role=role, a8_decode=a8_decode), tempfile.TemporaryDirectory() as root:
                    out, manifest, pairs, _ = self.build_fixture(
                        Path(root), role, menu, geometry=geometry, capacities=capacities, codebook='fitq',
                        fitq_a8_decode=a8_decode)
                    self.assertFalse(pairs, 'no pair program')
                    # GLM-5.4's experts run in INT8 only, whatever the build asks for. All others keep the 16-bit programs.
                    int8_only = geometry == 'glm'
                    names = [] if int8_only else [f'm{c}' for c in capacities]
                    c6 = role == 'coordinator' and gated and slot_class != 'X' and not int8_only
                    names += [f'm{c}-c6' for c in (1, 16, 80)] if c6 else []
                    names += [f'm{c}-a8' for c in prefill] if gated else []
                    names += [f'm{c}-a8-decode' for c in (1, 16, 64)] if a8_decode or int8_only else []
                    found = {}
                    for v in manifest['variants']:
                        layout, name = v['directory'].split('/')
                        found.setdefault(layout, []).append(name)
                    self.assertEqual({tuple(sorted(v)) for v in found.values()}, {tuple(sorted(names))})
                    if layouts:
                        self.assertEqual(set(found), set(layouts))
                    self.assertEqual({len({tuple(v['tile']) for v in manifest['variants'] if v['directory'].startswith(l + '/')
                                           and v['capacity'] in (*decode, 64)}) for l in found}, {1}, 'one decode tile')
                    self.assertTrue(all(v['bits'] == list(menu) for v in manifest['variants']))

        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(Path(root), 'coordinator', package.FITQ_SLOT_CLASSES['L'],
                geometry='qwen4moe', capacities=(16, 256), codebook='fitq')
            context = patch.dict(sys.modules, {'_sparkinfer_capabilities': self.caps})
            context.start()
            self.addCleanup(context.stop)

            def refused(directory, change, match):
                path = out / directory / 'v41_exl3.json'
                original = path.read_text()
                meta = json.loads(original)
                signed = json.loads(json.dumps(manifest))
                variant = next(v for v in signed['variants'] if v['directory'] == directory)
                change(meta)
                variant.update({k: meta[k] for k in variant if k in meta})
                path.write_text(json.dumps(meta))
                signed['files'][str(path.relative_to(out))] = {'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaisesRegex(ValueError, match):
                    package.verify(out)
                path.write_text(original)

            slot = lambda **change: lambda meta: meta['fitq2_slots'].update(change)
            a8 = lambda **change: lambda meta: meta['fitq_ws_a8'].update(change)
            top = lambda **change: lambda meta: meta.update(change)

            def arguments(index, key, edit):
                return lambda meta: edit(meta['objects'][index][key])

            def swap(first, second):
                def edit(names):
                    a, b = names.index(first), names.index(second)
                    names[a], names[b] = names[b], names[a]
                return edit

            menus = self.caps.routed_fitq2_slot_menus()
            c6, menu = menus['a16_decode', 'c6']['L'][0], menus['a16_decode', 'generic']['L'][0]
            for directory, change, what in (
                    # The code menu: one code gone, one added, another kernel's, in another order; or the mask's.
                    ('rtx-tp1/m16', slot(menu=menu[:-1], fitq_code_menu=0x7F), 'fitq2_slots record'),
                    ('rtx-tp1/m16', slot(menu=[*menu, 2030], fitq_code_menu=0x1FF), 'fitq2_slots record'),
                    ('rtx-tp1/m16-c6', slot(menu=menu, fitq_code_menu=0xFF), 'fitq2_slots record'),
                    ('rtx-tp1/m256-a8', slot(menu=menu[::-1]), 'fitq2_slots record'),
                    ('rtx-tp1/m16-c6', slot(menu=c6[:-1]), 'fitq2_slots record'),
                    ('rtx-tp1/m256', slot(fitq_code_menu=0x7F), 'fitq2_slots record'),
                    ('rtx-tp1/m256', lambda meta: meta['fitq2_slots'].pop('fitq_code_menu'), 'fitq2_slots record'),
                    ('rtx-tp1/m16', slot(abi_version=2), 'fitq2_slots record'),
                    ('rtx-tp1/m16', slot(slot_count=2), 'fitq2_slots record'),
                    ('rtx-tp1/m16', slot(kernel='c6'), 'fitq2_slots record'),
                    ('rtx-tp1/m16-c6', slot(kernel='generic'), 'fitq2_slots record'),
                    ('rtx-tp1/m16', slot(path='a8_decode'), 'fitq2_slots record'),
                    ('rtx-tp1/m256', slot(path='a16_decode'), 'fitq2_slots record'),
                    ('rtx-tp1/m256', slot(slot_class='M'), 'fitq2_slots record'),
                    ('rtx-tp1/m256', slot(tile_order='n64_major'), 'fitq2_slots record'),
                    ('rtx-tp1/m256', lambda meta: meta.pop('fitq2_slots'), 'fitq2_slots record'),
                    ('rtx-tp1/m16', top(experts=288), 'experts'), ('rtx-tp1/m16', top(top_k=6), 'top_k'),
                    ('rtx-tp1/m16', top(output_dtype='bf16'), 'output_dtype'),
                    ('rtx-tp1/m16', top(tile=[64, 128, 64, 128]), 'tile'),
                    ('rtx-tp1/m16', top(decode_capacity=False), 'decode_capacity'),
                    ('rtx-tp1/m16', top(warp_specialized=True), 'warp_specialized'),
                    ('rtx-tp1/m16', top(input_format='e4m3_k32'), 'input_format'),
                    ('rtx-tp1/m16', top(descriptor_bits=10), 'descriptor_bits'),
                    ('rtx-tp1/m16', top(fitq2_routed_layout='option_c_n64_major'), 'fitq2_routed_layout'),
                    ('rtx-tp1/m256', top(route_block=8), 'route_block'),
                    ('rtx-tp1/m256', top(ws_dynamic_tiles=False), 'ws_dynamic_tiles'),
                    # Values are passed in the order of these lists.
                    ('rtx-tp1/m16', arguments(0, 'pointer_slots', swap('t0_w13_ptr', 't0_w2_ptr')), 'program arguments'),
                    ('rtx-tp1/m16', arguments(0, 'pointer_slots', lambda names: names.append('fc1')), 'program arguments'),
                    ('rtx-tp1/m16', arguments(0, 'scalar_slots', swap('tier0_code', 'tier3_code')), 'program arguments'),
                    ('rtx-tp1/m16-c6', arguments(1, 'pointer_slots', swap('fc2_ptr', 'output_ptr')), 'program arguments'),
                    ('rtx-tp1/m16', arguments(1, 'scalar_slots', lambda names: names.append('x')), 'program arguments'),
                    ('rtx-tp1/m256-a8', arguments(1, 'scalar_slots', lambda names: names.remove('accum_shift')),
                     'program arguments'),
                    ('rtx-tp1/m256', lambda meta: meta['objects'].reverse(), 'program arguments'),
                    ('rtx-tp1/m256-a8', a8(shared_fc1_rotation=True), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(accum_bits=64), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(schedule='grouped'), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(prerotate=False), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(in_kernel_finalize=True), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(sum_input=dict(buffer='workspace', offset_bytes=0)), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(activated_stride_bytes=512), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(tok_exp_off=8192), 'fitq_ws_a8'),
                    ('rtx-tp1/m256-a8', a8(workspace_words=1024), 'fitq_ws_a8'),
                    ('rtx-tp1/m256', lambda meta: meta.update(fitq_ws_a8={}), 'fitq_ws_a8')):
                with self.subTest(directory=directory, what=what):
                    refused(directory, change, rf'invalid FITQ 2.0 slot program \(.*{what}.*\)')
            refused('rtx-tp1/m16', lambda meta: meta.update(native_info_version=2), 'descriptor contract mismatch')
            # A package that lost its INT8 prefill, fully signed.
            shutil.rmtree(out / 'rtx-tp1/m256-a8')
            signed = json.loads(json.dumps(manifest))
            signed['variants'] = [v for v in signed['variants'] if v['directory'] != 'rtx-tp1/m256-a8']
            signed['files'] = {k: v for k, v in signed['files'].items() if not k.startswith('rtx-tp1/m256-a8/')}
            (out / 'manifest.json').write_text(json.dumps(signed))
            with self.assertRaisesRegex(ValueError, 'does not hold the programs of its capacities'):
                package.verify(out)

    def test_only_glm_leaves_the_16_bit_slot_programs_out(self):
        capacities = (1, 16, 64, 80, 128, 256, 1024, 2752, 4096)
        self.assertEqual(package.FITQ_SLOT_ONLY_GEOMETRIES, ('glm',))
        for geometry in sorted({g for names in package.FITQ_SLOT_CLASS_GEOMETRIES.values() for g in names}):
            for role, width, slot_class, a8_decode in itertools.product(
                    ('coordinator', 'spark'), (2048, 1024, 512), package.fitq_slot_classes(geometry), (False, True)):
                exports = package.slot_exports(geometry, role, width, slot_class, capacities, a8_decode=a8_decode)
                wide = {c for c, schedule, options in exports if schedule is None}
                with self.subTest(geometry=geometry, role=role, slot_class=slot_class, a8_decode=a8_decode):
                    if geometry != 'glm':
                        self.assertEqual(wide, set(capacities))
                        continue
                    self.assertFalse(wide)
                    self.assertTrue(all(options['path'] in ('a8_prefill', 'a8_decode') for *_, options in exports))
                    # Nothing of the INT8 programs changes for it: they are what a build with both would hold.
                    with patch.object(package, 'FITQ_SLOT_ONLY_GEOMETRIES', ()):
                        both = package.slot_exports(geometry, role, width, slot_class, capacities, a8_decode=True)
                    self.assertEqual(exports, [e for e in both if e[2]['path'].startswith('a8_')])

    def test_an_int8_only_package_must_hold_every_requested_layout(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(Path(root), 'spark', package.FITQ_SLOT_CLASSES['M'], geometry='glm',
                                                     capacities=(1, 16, 128, 256), codebook='fitq',
                                                     require=('tp2-rank0', 'tp2-rank1'))
            self.assertEqual({v['directory'].split('/')[1] for v in manifest['variants']},
                             {'m1-a8-decode', 'm16-a8-decode', 'm64-a8-decode', 'm256-a8'})
            with patch.dict(sys.modules, {'_sparkinfer_capabilities': self.caps}):
                package.verify(out)
                # A whole layout is gone, in a package that is signed correctly otherwise.
                shutil.rmtree(out / 'tp2-rank1')
                manifest['variants'] = [v for v in manifest['variants'] if not v['directory'].startswith('tp2-rank1/')]
                manifest['files'] = {k: v for k, v in manifest['files'].items() if not k.startswith('tp2-rank1/')}
                (out / 'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'missing requested layout tp2-rank1/m256-a8'):
                    package.verify(out)

    def test_slot_packages_are_named_by_class_and_refused_where_nothing_loads_them(self):
        menus = package.FITQ_SLOT_CLASSES
        self.assertEqual(package.package_name('qwen4moe', list(menus['L']), 'fitq'),
                         'exl3-qwen4moe-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5-fitq')
        for name, menu in menus.items():
            self.assertEqual(package.fitq_slot_class('fitq', list(menu)), name)
            self.assertIsNone(package.fitq_slot_class('mul1', list(menu)))
            for geometry in ('qwen4moe', 'nemochonk_nano', 'nemochonk_flash', 'glm'):
                if name != 'X':
                    package.check_codebook(geometry, 'fitq', list(menu), 'spark')
                    continue
                with self.assertRaisesRegex(ValueError, f'{geometry} has no loader for FITQ 2.0 slot packages of class X'):
                    package.check_codebook(geometry, 'fitq', list(menu), 'spark')
            package.check_codebook('glmf', 'fitq', list(menu), 'coordinator')
            package.check_codebook('glmf', 'fitq', list(menu), 'spark')
            package.check_codebook('hy4f', 'fitq', list(menu), 'coordinator')
            package.check_codebook('hy4f', 'fitq', list(menu), 'spark')
            with self.assertRaisesRegex(ValueError, 'kimik3 has no loader for FITQ 2.0 slot packages'):
                package.check_codebook('kimik3', 'fitq', list(menu), 'coordinator')
        names = {package.package_name('hy4f', list(menu), 'fitq') for menu in menus.values()}
        self.assertEqual(len(names), len(menus), 'every class has its own package name')
        self.assertIn('exl3-hy4f-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq', names)
        # The class of the INT8 decode programs in a package (#1193): fq5 has a body in class X only, so the class H
        # packages of the geometries with X hold X's.
        for geometry, classes in (('qwen4moe', 'LMH-'), ('glmf', 'LMXX'), ('hy4f', 'LMXX'), ('nemochonk_nano', '----'),
                                  ('glm', 'LMH-')):
            self.assertEqual([package.fitq_slot_a8_decode(geometry, name) or '-' for name in 'LMHX'], list(classes))
        # The Sparks have the same (#1246), and NemoChonk's too.
        for geometry, classes in (('qwen4moe', 'LMH-'), ('glmf', 'LMXX'), ('nemochonk_nano', 'LMH-'), ('hy4f', 'LMXX'),
                                  ('glm', 'LMH-')):
            self.assertEqual([package.fitq_slot_a8_decode(geometry, name, role='spark') or '-' for name in 'LMHX'], list(classes))
        for name in 'HX':
            for role, width in (('coordinator', 1536), ('spark', 1536), ('spark', 768), ('spark', 384)):
                int8 = [options for _, schedule, options in package.slot_exports('hy4f', role, width, name, (16,),
                        a8_decode=True) if schedule == package.A8_DECODE_SCHEDULE]
                self.assertEqual([options['slot_class'] for options in int8], ['X'] * 3)
                self.assertEqual({options.get('package_class', 'X') for options in int8}, {name})
        with self.assertRaises(ValueError):
            package.check_codebook('qwen4moe', 'fitq', list(menus['L'][:-1]), 'coordinator')
        with self.assertRaisesRegex(ValueError, 'glm takes FITQ 2.0 slot packages only'):
            package.check_codebook('glm', 'fitq', [2020, 2030], 'coordinator')
        package.check_codebook('glm', 'mul1', [4, 5], 'coordinator')
        for change, message in ((dict(fitq_q_a8=True), '--fitq-q-a8 requires'), (dict(loopback=True), 'slot packages take no'),
                                (dict(geometry='nemochonk_nano', fitq_a8_decode=True), '--fitq-a8-decode requires'),
                                (dict(geometry='nemochonk_flash', fitq_a8_decode=True), '--fitq-a8-decode requires')):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as root:
                role = change.pop('role', 'spark' if change.get('loopback') else 'coordinator')
                with self.assertRaisesRegex(ValueError, message):
                    self.build_fixture(Path(root), role, menus['L'], capacities=(1,), codebook='fitq',
                                       **{'geometry': 'qwen4moe', **change})

    def test_class_h_packages_of_glm_flash_and_hy4_flash_hold_the_int8_decode_of_class_x(self):
        menus = package.FITQ_SLOT_CLASSES
        sparks = tuple(f'tp{world}-rank{rank}' for world in (1, 2, 4) for rank in range(world))
        for geometry, program, role, layouts in (
                ('glmf', 'X', 'coordinator', ('rtx-tp1', 'rtx-tp2')), ('hy4f', 'X', 'coordinator', ('rtx-tp1', 'rtx-tp2')),
                ('qwen4moe', 'H', 'coordinator', ('rtx-tp1', 'rtx-tp2')), ('hy4f', 'X', 'spark', sparks)):
            with self.subTest(geometry=geometry, role=role), tempfile.TemporaryDirectory() as root:
                out, manifest, _, _ = self.build_fixture(Path(root), role, menus['H'], geometry=geometry,
                                                         capacities=(1, 80, 256), codebook='fitq', fitq_a8_decode=True,
                                                         require=layouts)
                metas = {v['directory']: json.loads((out / v['directory'] / 'v41_exl3.json').read_text())
                         for v in manifest['variants']}
                int8 = {name for name in metas if name.endswith('-a8-decode')}
                self.assertLessEqual({f'{layout}/m{c}-a8-decode' for layout in layouts for c in (1, 16, 64)}, int8)
                self.assertEqual({name.split('/')[0] for name in int8}, {name.split('/')[0] for name in metas})
                for name, meta in metas.items():
                    self.assertEqual(meta['bits'], list(menus['H']))
                    self.assertEqual(meta['fitq2_slots']['slot_class'], program if name in int8 else 'H')
                with patch.dict(sys.modules, {'_sparkinfer_capabilities': self.caps}):
                    package.verify(out)
                    # Nor may it hold the other class's INT8 decode, or a class X program of another path.
                    for name, other in ((f'{layouts[-1]}/m16-a8-decode', 'H' if program == 'X' else 'X'), (f'{layouts[-1]}/m1', 'X')):
                        path = out / name / 'v41_exl3.json'
                        record = json.loads(path.read_text())
                        menu, mask = self.caps.routed_fitq2_slot_menus()['a8_decode', None][other]
                        record['fitq2_slots'].update(slot_class=other, menu=menu, fitq_code_menu=mask)
                        signed, before = json.loads(json.dumps(manifest)), path.read_bytes()
                        path.write_text(json.dumps(record))
                        signed['files'][f'{name}/v41_exl3.json'] = {'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                        (out / 'manifest.json').write_text(json.dumps(signed))
                        with self.assertRaisesRegex(ValueError, 'fitq2_slots record'):
                            package.verify(out)
                        path.write_bytes(before)

    def test_fitq_q_ws_a8_refuses_mismatched_siblings_and_wrong_rotation(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(Path(root), 'coordinator', (10325, 10235),
                geometry='qwen4moe', capacities=(16, 256), codebook='fitq', fitq_q_a8=True)
            directory = 'rtx-tp2/m256-a8'
            path = out / directory / 'v41_exl3.json'
            original = json.loads(path.read_text())
            for change, refusal in (
                    ({'bits': [10235, 10345]}, 'matched A16 and A8 siblings'),
                    ({'fitq_ws_a8': {**original['fitq_ws_a8'], 'broadcast_suh': False}}, 'PerExpertGU'),
                    ({'fitq_ws_a8': {**original['fitq_ws_a8'], 'shared_fc1_rotation': True}}, 'PerExpertGU'),
                    ({'fitq_ws_a8': {**original['fitq_ws_a8'], 'accum_bits': 64}}, 'in its coordinator form'),
                    ({'fitq_ws_a8': {**original['fitq_ws_a8'], 'prerotate': False}}, 'in its coordinator form'),
                    ({'direct': True}, 'in its coordinator form')):
                path.write_text(json.dumps({**original, **change}))
                signed = json.loads(json.dumps(manifest))
                if 'bits' in change:
                    next(v for v in signed['variants'] if v['directory'] == directory).update(change)
                signed['files'][str(path.relative_to(out))] = {'bytes': path.stat().st_size,
                                                              'sha256': package.digest(path)}
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaisesRegex(ValueError, refusal):
                    package.verify(out)

    def test_qwen4moe_fitq_q_spark_packages_take_the_native_k23_recipe(self):
        # cooperative decode and warp-specialized A16 prefill, no row-addressed segments, and the
        # shared-row A8 siblings only with --fitq-q-a8. Only the pin checks differ.
        # Standard tier covers decode/threshold/prefill boundaries and pin assertions; full 9-capacity recipe-parity sweep is in *_dev.py.
        capacities = (1, 80, 128, 256, 2752)
        profiles = ('tp1-width512', 'tp2-width256', 'tp4-width128')

        def recipe(bits, **flag):
            with tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'spark', bits, geometry='qwen4moe', capacities=capacities, codebook='fitq',
                    profiles=profiles, segments=True, **flag)
                self.assertTrue(all(v['bits'] == list(bits) for v in manifest['variants']))
                self.assertEqual(package.verify(out)['codebook'], 'fitq')
                return ({v['directory'] for v in manifest['variants']},
                        sorted((c.args[1], c.args[3], c.args[6], c.args[7], json.dumps(c.kwargs, sort_keys=True))
                               for c in calls))

        def exact(layouts, calls):
            return ({d for d in layouts if not d.endswith('-a8')},
                    [c for c in calls if json.loads(c[-1]).get('activations') != 'a8'])
        native = recipe((10325, 10235), fitq_q_a8=True)
        self.assertEqual(native[0] - exact(*native)[0], {f'tp{w}-rank{r}/m{c}-a8' for w in (1, 2, 4) for r in range(w)
                                                     for c in (256, 2752)})
        for bits in ((2020, 2030), (10325, 10235), (10235, 10345)):
            with self.subTest(bits=bits):
                self.assertEqual(recipe(bits), exact(*native))
                self.caps.require_routed_fitq_q.assert_called_once_with()
                self.caps.require_routed_fitq_q_spark_a8.assert_not_called()
                self.assertEqual(recipe(bits, fitq_q_a8=True), native)
                self.caps.require_routed_fitq_q_spark_a8.assert_called_once_with()
                self.caps.require_routed_fitq_q_a8.assert_not_called()

    def test_fitq_q_spark_ws_a8_refuses_the_coordinator_form(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(Path(root), 'spark', (10325, 10235), geometry='qwen4moe',
                capacities=(16, 256), codebook='fitq', profiles=('tp2-width256',), fitq_q_a8=True)
            path = out / 'tp2-rank0/m256-a8/v41_exl3.json'
            original = json.loads(path.read_text())
            contract = original['fitq_ws_a8']
            for change in ({'fitq_ws_a8': {**contract, 'shared_fc1_rotation': False}},
                           {'fitq_ws_a8': {**contract, 'broadcast_suh': True}},
                           {'fitq_ws_a8': {**contract, 'prerotate': False}},
                           {'route_block': 32}, {'warp_specialized': False}):
                refusal = ('warp specialization mismatch' if 'warp_specialized' in change
                           else 'one SUH for every expert .*in its spark form')
                path.write_text(json.dumps({**original, **change}))
                signed = json.loads(json.dumps(manifest))
                signed['files'][str(path.relative_to(out))] = {'bytes': path.stat().st_size,
                                                              'sha256': package.digest(path)}
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaisesRegex(ValueError, refusal):
                    package.verify(out)

    def test_qwen4moe_spark_packages_cover_every_world_and_fitq_drops_the_uneven_one(self):
        # Compact Spark segments exist only for a family's measured Spark worlds (a7d12cc624);
        # Qwen4 MoE MC has none (its layouts are RTX-only), so its Spark packages are ordinary.
        ordinary = ('tp1-width512', 'tp2-width256', 'tp3-width256', 'tp3-width128', 'tp4-width128')
        for codebook in ('mcg', 'mul1'):
            with self.subTest(codebook=codebook), tempfile.TemporaryDirectory() as root:
                _, manifest, _, _ = self.build_fixture(
                    Path(root), 'spark', (4, 5), geometry='qwen4moe', capacities=(1, 80, 256),
                    codebook=codebook, profiles=ordinary)
                layouts = {v['directory'].split('/')[0] for v in manifest['variants']}
                self.assertEqual(layouts, {f'tp{w}-rank{r}' for w in range(1, 5) for r in range(w)})
        even = ('tp1-width512', 'tp2-width256', 'tp4-width128')
        # The default Spark selection (#614) takes the package range's even worlds only, for
        # every codebook, so MCG/MUL1 builds carry no compact companion.
        self.assertEqual([p for p, *_ in package.build_profiles('spark', 'qwen4moe')], list(even))
        self.assertEqual(package.compact_profiles('qwen4moe', package.build_profiles('spark', 'qwen4moe')), [])
        # K4 Spark layouts require even worlds,
        # SM121, cooperative decode, WS prefill with its A8 siblings, no compact storage.
        bits = (4, 1046)
        with self.subTest(bits=bits), tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'spark', bits, geometry='qwen4moe', capacities=(1, 80, 256, 2048),
                codebook='fitq', profiles=even)
            self.assertEqual((manifest['role'], manifest['compute']), ('spark', [12, 1]))
            self.assertTrue(all(v['bits'] == list(bits) for v in manifest['variants']))
            layouts = {v['directory'].split('/')[0] for v in manifest['variants']}
            self.assertEqual(layouts, {f'tp{w}-rank{r}' for w in (1, 2, 4) for r in range(w)})
            self.assertEqual({c.args[3] for c in calls if c.kwargs.get('warp_specialized')}, {256, 2048})
            self.assertEqual({v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'},
                             {f'{layout}/m{c}-a8' for layout in layouts for c in (256, 2048)})
            self.assertFalse(any(c.kwargs.get(key) for c in calls
                                 for key in ('wire_input', 'compact_weights', 'row_addresses', 'decode_schedule')))
            self.assertEqual(package.verify(out)['codebook'], 'fitq')
        for options in (dict(profiles=('tp3-width256',)), dict(profiles=even, compact=True)):
            with self.subTest(bits=bits, **options), tempfile.TemporaryDirectory() as root:
                with self.assertRaisesRegex(ValueError, 'FITQ has no compact|no compact companions'):
                    self.build_fixture(Path(root), 'spark', bits, geometry='qwen4moe', capacities=(1,),
                                       codebook='fitq', **options)

    def test_qwen4moe_fitq_q_spark_builds_omit_row_addressed_segments(self):
        even = ('tp1-width512', 'tp2-width256', 'tp4-width128')
        caps = SimpleNamespace(supports_routed_fitq_segments=lambda: True)
        for bits in ((10325, 10235), (10235, 10345)):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as root:
                with patch.object(package, '_sparkinfer_capabilities_module', return_value=caps):
                    self.assertIsNone(package.segment_export_options(
                        'qwen4moe', 'spark', 512, world=1, codebook='fitq', bits=bits))
                    self.assertIsNone(package.fitq_segment_export_options('qwen4moe', 512, bits=bits))
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'spark', bits, geometry='qwen4moe', capacities=(1, 256),
                    codebook='fitq', profiles=even, segments=True)
                self.assertFalse(any(c.kwargs.get('row_addresses') for c in calls))
                self.assertFalse(any(v.get('row_addresses') for v in manifest['variants']))
                self.assertEqual(package.verify(out)['codebook'], 'fitq')
        with patch.object(package, '_sparkinfer_capabilities_module', return_value=caps):
            self.assertIsNotNone(package.segment_export_options(
                'qwen4moe', 'spark', 512, world=1, codebook='fitq', bits=(4, 1046)))

    def test_v41_mul1_k2p53_runs_decode_and_narrow_prefill_on_the_cooperative_kernel(self):
        self.assertEqual(package.GEOMETRIES['v41'], (5120, 2304, 384, 6))
        self.assertEqual(package.package_name('v41', [25, 3], 'mul1'), 'exl3-v41-k2p53-mul1')
        self.assertEqual(package.activation('v41'), 'silu')
        self.assertEqual(package.swiglu_limit('v41'), 10.0)
        capacities = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)
        # Coordinator (RTX TP1=2304, TP2=1152, FP32): 64-row blocks at >=1024, where A16 runs the warp-specialized
        # kernel with the tile and claims of duel A (#898).
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'coordinator', (25, 3), geometry='v41', capacities=capacities,
                codebook='mul1', segments=True)
            self.caps.require_routed_mul1.assert_called_once_with()
            self.caps.require_routed_mul1_k2p5.assert_called_once_with()
            self.assertEqual((manifest['role'], manifest['geometry'], manifest['codebook']),
                             ('coordinator', 'v41', 'mul1'))
            self.assertEqual({v['directory'].split('/')[0] for v in manifest['variants']},
                             {'rtx-tp1', 'rtx-tp2'})
            self.assertTrue(all(v['bits'] == [25, 3] and v['output_dtype'] == 'fp32'
                                for v in manifest['variants']))
            for call in calls:
                width, cap = call.args[1], call.args[3]
                self.assertEqual(call.kwargs.get('codebook'), 'mul1')
                self.assertEqual(call.kwargs.get('hidden'), 5120)
                int8 = call.kwargs.get('activations') == 'a8'
                ws = int8 or cap >= 1024
                self.assertEqual(call.kwargs.get('route_block', 8), 64 if ws else 8)
                expected_tile = ((64, 256 if width % 256 == 0 else 128, 64, 256 if width % 256 == 0 else 128) if cap == 16
                                 else (64, 128, 64, 256) if ws else None)
                self.assertEqual(call.kwargs.get('tile'), expected_tile, (width, cap))
                self.assertEqual((call.kwargs.get('warp_specialized', False), call.kwargs.get('ws_dynamic_tiles', False)),
                                 (ws, ws), (width, cap, int8))
                for forbidden in ('wire_input', 'row_addresses', 'ws_input_stages', 'decode_schedule'):
                    self.assertNotIn(forbidden, call.kwargs, (cap, forbidden))
            self.assertFalse(any('tile_requested' in v for v in manifest['variants']))
            self.assertEqual(package.verify(out)['codebook'], 'mul1')
            # Tampering any MUL1 K=2.5 variant to claim WS/A8/wire/segments fails closed.
            path = out / 'rtx-tp1/m256/v41_exl3.json'
            original = json.loads(path.read_text())
            for change, refusal in (
                ({'warp_specialized': True}, 'warp-specialized A16 only for the prefill of the widths'),
                ({'activations': 'a8'}, 'variant activations mismatch'),
                ({'activations': 'a8', 'warp_specialized': True}, 'warp specialization mismatch'),
                ({'input_format': 'e4m3_k32'}, 'exports are BF16-input'),
                ({'row_addresses': True}, 'exports are BF16-input'),
            ):
                with self.subTest(change=change):
                    path.write_text(json.dumps({**original, **change}))
                    signed = json.loads(json.dumps(manifest))
                    signed['files'][str(path.relative_to(out))] = {
                        'bytes': path.stat().st_size, 'sha256': package.digest(path),
                    }
                    (out / 'manifest.json').write_text(json.dumps(signed))
                    with self.assertRaisesRegex(ValueError, refusal):
                        package.verify(out)
        # Spark (even tp2 + uneven tp4 with cooperative compact companion): BF16, no segments, and only tp2 has the
        # warp-specialized kernel.
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'spark', (25, 3), geometry='v41', capacities=capacities,
                codebook='mul1', profiles=('tp2-width1152', 'tp4-width640', 'tp4-width512'),
                compact=True, segments=True)
            layouts = {v['directory'].split('/')[0] for v in manifest['variants']}
            self.assertIn('tp2-rank0', layouts)
            self.assertIn('tp2-rank1', layouts)
            self.assertIn('tp4-compact-rank0', layouts)
            self.assertIn('tp4-compact-rank3', layouts)
            self.assertFalse(any(v.get('row_addresses') for v in manifest['variants']))
            self.assertEqual({(c.args[1], c.args[3], c.kwargs.get('activations', 'a16')) for c in calls
                              if c.kwargs.get('warp_specialized')},
                             {(1152, cap, 'a16') for cap in capacities if cap >= 1024}
                             | {(1152, cap, 'a8') for cap in capacities if cap > 128})
            self.assertFalse(any(c.kwargs.get('wire_input') for c in calls))
            compact_calls = [c for c in calls if c.kwargs.get('compact_weights')]
            self.assertEqual(len(compact_calls), len(capacities))
            for call in compact_calls:
                self.assertEqual(call.kwargs.get('tile'), (64, 128, 64, 128))
                self.assertEqual(call.kwargs.get('route_block', 8), 64 if call.args[3] >= 1024 else 8)
            self.assertEqual(package.verify(out)['codebook'], 'mul1')
        # Missing MUL1 K=2.5 pin fails early before creating package outputs.
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, r'MUL1 K=2\.5 .*requires a newer SparkInfer pin'):
                self.build_fixture(Path(root), 'coordinator', (25, 3), geometry='v41',
                                   capacities=(1, 1024), codebook='mul1', mul1_k2p5_pin=False)
            self.assertFalse((Path(root) / 'package').exists())
        # Reject wrong codebooks / geometries / bit orders for MUL1 K=2.5.
        for bad_geom, bad_cb, bad_bits in (
            ('v41', 'mcg', [25, 3]), ('v41', 'fitq', [25, 3]),
            ('v41', 'mul1', [3, 25]), ('glm', 'mul1', [25, 3]),
        ):
            with self.subTest(bad=(bad_geom, bad_cb, bad_bits)):
                with self.assertRaises(ValueError):
                    package.check_codebook(bad_geom, bad_cb, bad_bits, 'coordinator')

    def test_v41_mul1_k2p53_ships_int8_prefill_siblings_at_the_widths_with_the_kernel(self):
        # Standard tier covers decode/threshold/prefill boundaries, coordinator, and tamper refusals; full 9-capacity spark sweep is in *_dev.py.
        capacities = (1, 80, 128, 256, 1024, 4096)
        prefill = {c for c in capacities if c > 128}
        for role, kw, layouts in (
                ('coordinator', {}, {'rtx-tp1', 'rtx-tp2'}),
                # Uneven worlds mix a width that has the kernel with one that has none.
                ('spark', dict(profiles=('tp2-width1152', 'tp3-width768', 'tp5-width512', 'tp5-width384', 'tp6-width384'),
                               compact=True),
                 {'tp2-rank0', 'tp2-rank1', *(f'tp3-rank{r}' for r in range(3)), *(f'tp6-rank{r}' for r in range(6))})):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), role, (25, 3), geometry='v41', capacities=capacities, codebook='mul1', segments=True, **kw)
                siblings = [v for v in manifest['variants'] if v.get('schedule') == 'a8']
                ordinary = {v['directory'].split('/')[0]: v['intermediate'] for v in manifest['variants']
                            if 'descriptor_rows' not in v}
                able = {layout for layout, width in ordinary.items() if width in package.MUL1_K2P5_WS_WIDTHS}
                self.assertLessEqual(layouts, able)
                self.assertEqual(able == set(ordinary), role == 'coordinator')
                self.assertEqual({v['directory'] for v in siblings},
                                 {f'{layout}/m{capacity}-a8' for layout in able for capacity in prefill})
                self.assertTrue(all(v['activations'] == 'a8' and v['capacity'] > 128 for v in siblings))
                for call in calls:
                    if call.kwargs.get('activations') == 'a8':
                        self.assertFalse({'compact_weights', 'token_major_rotation', 'wire_input', 'row_addresses'}
                                         & set(call.kwargs))
                self.assertEqual(package.verify(out)['codebook'], 'mul1')

                def refused(path, change, refusal):
                    original = path.read_text()
                    path.write_text(json.dumps({**json.loads(original), **change}))
                    signed = json.loads(json.dumps(manifest))
                    signed['files'][str(path.relative_to(out))] = {
                        'bytes': path.stat().st_size, 'sha256': package.digest(path)}
                    (out / 'manifest.json').write_text(json.dumps(signed))
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, refusal):
                        package.verify(out)
                    path.write_text(original)
                layout = sorted(layouts)[0]
                for change, refusal in (
                        ({'a8_form': 'fused'}, 'invalid MUL1 A8 contract'),
                        ({'a8_form': None}, 'invalid MUL1 A8 contract'),
                        ({'fitq_ws_a8': {}}, 'invalid MUL1 A8 contract'),
                        ({'output_dtype': 'bf16' if role == 'coordinator' else 'fp32'}, 'metadata mismatch'),
                        ({'input_format': 'e4m3_k32'}, 'exports are BF16-input')):
                    refused(out / f'{layout}/m1024-a8/v41_exl3.json', change, refusal)
                # A layout with one int8 capacity missing is refused: the plan takes all or none.
                signed = json.loads(json.dumps(manifest))
                signed['variants'] = [v for v in signed['variants'] if v['directory'] != f'{layout}/m1024-a8']
                signed['files'] = {name: entry for name, entry in signed['files'].items()
                                   if not name.startswith(f'{layout}/m1024-a8/')}
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaises(ValueError):
                    package.verify(out)

    def test_v41_every_width_with_the_kernel_exports_the_tile_the_kernel_starts_from(self):
        # SparkInfer widens a 128-wide FC1 tile per device and precision. A width missing from the table would get
        # another tile and so another kernel: 2304 on one Spark (`--all-spark-counts`) did.
        widths = (384, 768, 1152, 2304)  # SparkInfer's `_is_v41_mul1_shape`
        self.assertEqual(package.MUL1_K2P5_WS_WIDTHS, widths)
        self.assertEqual({key[1] for key in package.SPARK_WS_CELLS if key[0] == 'v41'}, set(widths))
        spark = {width for _, width, *_ in package.build_profiles('spark', 'v41', all_spark_counts=True)}
        coordinator = {width for _, width, *_ in package.build_profiles('coordinator', 'v41')}
        self.assertLessEqual(set(widths), spark)
        for role, built in (('spark', spark), ('coordinator', coordinator)):
            for width in built & set(widths):
                for capacity in (256, 1024, 2048, 2752, 4096):
                    with self.subTest(role=role, width=width, capacity=capacity):
                        cell = (role, width, capacity)
                        self.assertEqual(package.ws_tile('v41', *cell), (64, 128, 64, 256))
                        self.assertTrue(package.ws_dynamic_tiles('v41', *cell))
                        self.assertEqual(package.ws_route_block('v41', *cell), 64)

    def test_private_mul1_a8_pairs_cannot_enable_serving_or_release(self):
        for geometry, bits in [('glmf', (3, 4)), ('hy4f', (4, 5)), ('hy4', (4, 5)),
                               ('ernie55f', (4, 5)), ('qwen4moe', (2, 3)), ('qwen4moe', (4, 5))]:
            with self.subTest(geometry=geometry, bits=bits), tempfile.TemporaryDirectory() as root:
                out, manifest, _, _ = self.build_fixture(
                    Path(root), 'coordinator', bits, geometry=geometry, capacities=(1, 256, 1024),
                    codebook='mul1', qualify_mul1_a8=True)
                variants = {v['directory']: v.get('activations', 'a16') for v in manifest['variants']}
                self.assertFalse(any(name.endswith('-a8') for name in variants))
                self.assertEqual({k for k, v in variants.items() if v == 'a8'},
                                 {f'rtx-tp{tp}/m{c}-qualify-int8' for tp in (1, 2) for c in (256, 1024)})
                for tp in (1, 2):
                    for capacity in (1, 256, 1024):
                        self.assertEqual(variants[f'rtx-tp{tp}/m{capacity}'], 'a16')
                with self.assertRaisesRegex(ValueError, 'cannot be released'):
                    package.verify_root(out)
                with self.assertRaisesRegex(ValueError, 'cannot be installed'):
                    package.install_package(out, Path(root) / 'release')

    def test_private_mul1_a8_rejects_non_native_requests(self):
        for geometry, role, bits, capacities in [
                ('qwen4', 'coordinator', (4, 5), (256,)), ('glmf', 'coordinator', (4, 5), (256,)),
                ('v41', 'coordinator', (25, 3), (256,)), ('hy4', 'spark', (4, 5), (256,)),
                ('hy4f', 'coordinator', (4, 5), (128,))]:
            with self.subTest(geometry=geometry, role=role), tempfile.TemporaryDirectory() as root:
                with self.assertRaisesRegex(ValueError, 'MUL1 A8 qualification'):
                    self.build_fixture(Path(root), role, bits, geometry=geometry, capacities=capacities,
                                       codebook='mul1', qualify_mul1_a8=True)

    def test_private_mul1_a8_requires_both_siblings_and_native_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(
                Path(root), 'coordinator', (4, 5), geometry='qwen4moe', profiles=('rtx-tp2',),
                capacities=(256,), codebook='mul1', qualify_mul1_a8=True)
            for variant in manifest['variants']:
                signed = dict(manifest, variants=[variant])
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaisesRegex(ValueError, 'matched A16 and A8'):
                    package.verify(out)
                name = variant['directory'] + '/v41_exl3.json'
                path = out / name
                original = path.read_text()
                changes = [{'input_format': 'e4m3_k32'}, {'row_addresses': True},
                           {'descriptor_rows': 7}, {'swiglu_limit': 10.0},
                           {'compute': [12, 1]}, {'direct': True}, {'objects': []}]
                if variant.get('activations') == 'a8':
                    objects = json.loads(original)['objects']
                    objects[0]['scalar_slots'] = ['accum_shift']
                    changes.append({'objects': objects})
                for change in changes:
                    path.write_text(json.dumps({**json.loads(original), **change}))
                    signed = json.loads(json.dumps(manifest))
                    signed['files'][name] = dict(bytes=path.stat().st_size, sha256=package.digest(path))
                    (out / 'manifest.json').write_text(json.dumps(signed))
                    with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                        package.verify(out)
                path.write_text(original)

    def test_private_glmf_mul1_prefill_requires_fc2_rows_in_both_arms(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(
                Path(root), 'coordinator', (3, 4), geometry='glmf', profiles=('rtx-tp2',),
                capacities=(256,), codebook='mul1', qualify_mul1_a8=True)
            for variant in manifest['variants']:
                name = variant['directory'] + '/v41_exl3.json'
                path = out / name
                original = path.read_bytes()
                for field, key, bad in [
                        ('fc2', 'dtype', 'torch.bfloat16'), ('fc2', 'allocation', 'workspace'),
                        ('fc2', 'shape', [256, 4096]), ('fc2', 'bytes', 256 * 4096 * 2),
                        ('rotation_gate', 'bytes', 256 * 4096 * 2), ('rotation_gate', 'zero_on_create', True),
                        (0, 'pointer_slots', []), (1, 'pointer_slots', ['output_ptr'])]:
                    meta = json.loads(original)
                    meta['objects' if isinstance(field, int) else 'buffers'][field][key] = bad
                    path.write_text(json.dumps(meta))
                    signed = json.loads(json.dumps(manifest))
                    signed['files'][name] = dict(bytes=path.stat().st_size, sha256=package.digest(path))
                    (out / 'manifest.json').write_text(json.dumps(signed))
                    with self.subTest(name=name, field=field, key=key), self.assertRaisesRegex(ValueError, 'FC2'):
                        package.verify(out)
                path.write_bytes(original)
            (out / 'manifest.json').write_text(json.dumps(manifest))
            package.verify(out)

    def test_glmf_mul1_rtx_ships_fc2_int8_prefill_only(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(
                Path(root), 'coordinator', (3, 4), geometry='glmf', capacities=(1, 128, 256, 1024, 2048, 2752, 4096),
                codebook='mul1')
            self.assertNotIn('mul1_a8_qualification', manifest)
            self.assertEqual({v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'},
                             {f'rtx-tp{tp}/m{c}-a8' for tp in (1, 2) for c in (256, 1024, 2048, 2752, 4096)})
            package.verify(out)

    def test_routed_mul1_int8_sibling_scope(self):
        # The drafter prefills more than 128 rows at a time and must stay exact (#898).
        with tempfile.TemporaryDirectory() as root:
            _, manifest, calls, _ = self.build_fixture(
                Path(root), 'coordinator', (3, 4), geometry='v41_dspark', capacities=(1, 256, 4096), codebook='mul1')
            self.assertFalse(any('activations' in c.kwargs for c in calls))
            self.assertFalse(any('activations' in v for v in manifest['variants']))
        for width in (384, 768, 1152, 2304):
            self.assertTrue(package.mul1_a8_export('v41', 'mul1', (25, 3), False, width, 256, role='coordinator'))
        for case in (('v41', 'mul1', (25, 3), False, 2304, 128), ('v41', 'mul1', (25, 3), True, 384, 256),
                     ('v41', 'mul1', (25, 3), False, 640, 256), ('v41', 'mul1', (3, 4), False, 2304, 256),
                     ('v41_dspark', 'mul1', (3, 4), False, 2304, 256), ('glmf', 'mul1', (4, 6), False, 2048, 256),
                     ('qwen4moe', 'fitq', (25, 3), False, 512, 256)):
            self.assertFalse(package.mul1_a8_export(*case, role='coordinator'), case)
        tiers = [(low, high) for low in (package.MUL1_K2P5, 2, 3, 4, 5, 6) for high in (3, 4, 5, 6)]
        widths = {spec[1] // ranks for spec in package.GEOMETRIES.values() for ranks in range(1, 9)} | {384, 768, 1152, 2304}
        for role, expected in [('coordinator', {'v41', 'glmf'}), ('spark', {'v41'})]:
            self.assertEqual({geometry for geometry in package.GEOMETRIES for bits in tiers for width in widths
                              if package.mul1_a8_export(geometry, 'mul1', bits, False, width, 4096, role=role)}, expected)

    def test_v41_dspark_mul1_k34_is_coordinator_only_with_rtx_ws_prefill(self):
        self.assertEqual(package.GEOMETRIES['v41_dspark'], (5120, 2304, 128, 3))
        self.assertEqual(package.package_name('v41_dspark', [3, 4], 'mul1'), 'exl3-v41_dspark-k34-mul1')
        self.assertIsNone(package.segment_export_options('v41_dspark', 'spark', 1152, codebook='mul1'))
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'coordinator', (3, 4), geometry='v41_dspark',
                capacities=(1, 16, 80, 128, 256, 1024, 4096), codebook='mul1')
            self.caps.require_routed_mul1.assert_called_once_with()
            self.caps.require_routed_mul1_k2p5.assert_not_called()
            self.assertEqual((manifest['role'], manifest['geometry'], manifest['codebook']),
                             ('coordinator', 'v41_dspark', 'mul1'))
            self.assertEqual({v['directory'].split('/')[0] for v in manifest['variants']},
                             {'rtx-tp1', 'rtx-tp2'})
            self.assertTrue(all(v['experts'] == 128 and v['top_k'] == 3 and v['output_dtype'] == 'fp32'
                                for v in manifest['variants']))
            for call in calls:
                width, cap = call.args[1], call.args[3]
                if cap <= 128:
                    self.assertNotIn('warp_specialized', call.kwargs)
                    self.assertTrue(call.kwargs.get('mul1_routed_decode'), (width, cap))
                    self.assertEqual(call.kwargs.get('route_block', 8), 8)
                    expected_tile = (64, 256 if width % 256 == 0 else 128, 64, 256 if width % 256 == 0 else 128) if cap == 16 else None
                    self.assertEqual(call.kwargs.get('tile'), expected_tile, (width, cap))
                else:
                    self.assertNotIn('mul1_routed_decode', call.kwargs)
                    self.assertTrue(call.kwargs.get('warp_specialized'))
                    self.assertTrue(call.kwargs.get('ws_dynamic_tiles'))
                    self.assertEqual(call.kwargs.get('tile'), package.TILE_RTX_MIXED)
                    self.assertEqual(call.kwargs.get('route_block'), 32 if cap == 256 else 64)
            for v in manifest['variants']:
                self.assertEqual(v.get('mul1_routed_decode', False), v['capacity'] <= 128, v['directory'])
            self.assertFalse(any('tile_requested' in v for v in manifest['variants']))
            self.assertEqual(package.verify(out)['codebook'], 'mul1')
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, 'coordinator-only'):
                self.build_fixture(Path(root), 'spark', (3, 4), geometry='v41_dspark',
                                   capacities=(1,), codebook='mul1')
        for bad_cb in ('mcg', 'fitq'):
            with self.assertRaises(ValueError):
                package.check_codebook('v41_dspark', bad_cb, [3, 4], 'coordinator')

    def test_v41_and_v41_dspark_decode_capacities_ship_the_canonical_m1_tile(self):
        # Restored from c85c0a1e55^ (#309, #887): B12x widens 10..32-row batches to
        # (128,128,128,128), breaking m1's K=64 reduction signature so Rust would
        # reject m16. Pin both v41 and v41_dspark m16 back to m1's canonical tile,
        # while leaving all other 14 EXL3 geometries untouched.
        d = package.decode_tile
        for geometry in ('v41', 'v41_dspark'):
            for width, expected in (
                (2304, (64, 256, 64, 256)), (1152, (64, 128, 64, 128)),
                (768, (64, 256, 64, 256)), (640, (64, 128, 64, 128)),
                (512, (64, 256, 64, 256)), (384, (64, 128, 64, 128)),
                (256, (64, 256, 64, 256)),
            ):
                with self.subTest(geometry=geometry, width=width):
                    self.assertEqual(d(geometry, width, 16), expected)
            for capacity in (1, 9, 33, 80, 128, 256, 4096):
                self.assertIsNone(d(geometry, 2304, capacity))
        for geometry in ('nemochonk_nano', 'nemochonk_flash'):
            for width, expected in (
                (7168, (64, 256, 64, 256)), (3584, (64, 256, 64, 256)),
                (1792, (64, 256, 64, 256)), (1024, (64, 256, 64, 256)),
                (896, (64, 128, 64, 128)), (512, (64, 256, 64, 256)),
            ):
                with self.subTest(geometry=geometry, width=width):
                    self.assertEqual(d(geometry, width, 16), expected)
            for capacity in (1, 9, 33, 80, 128, 256, 4096):
                self.assertIsNone(d(geometry, 4096, capacity))
        for geometry in package.GEOMETRIES:
            if geometry not in package.DECODE_TILE_PIN:
                self.assertIsNone(d(geometry, 512, 16), geometry)
        # Qwen4 MoE pins m16 for all 11 FITQ Q pairs only, leaving MCG/MUL1 and k4q4k6-fitq untouched (#929).
        for bits in package.FITQ_Q_BITS:
            for width, expected in ((512, (64, 256, 64, 256)), (256, (64, 256, 64, 256)), (128, (64, 128, 64, 128))):
                self.assertEqual(d('qwen4moe', width, 16, codebook='fitq', bits=bits), expected, (bits, width))
            for capacity in (1, 9, 33, 80, 128, 256, 4096):
                self.assertIsNone(d('qwen4moe', 512, capacity, codebook='fitq', bits=bits))
        for codebook, bits in (('mcg', (4, 5)), ('mul1', (4, 5)), ('mul1', (2, 3)), ('fitq', (4, 1046))):
            self.assertIsNone(d('qwen4moe', 512, 16, codebook=codebook, bits=bits), (codebook, bits))
            self.assertIsNone(d('qwen4moe', 256, 16, codebook=codebook, bits=bits), (codebook, bits))
        for geometry in ('glmf', 'glm', 'qwen4'):
            self.assertIsNone(d(geometry, 512, 16, codebook='fitq', bits=(10325, 10235)), geometry)
        # An explicit --tile override still wins over the decode pin without leaking tile_requested.
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'coordinator', (3, 4), geometry='v41_dspark',
                capacities=(1, 16, 80), codebook='mul1',
                tiles=['rtx-tp1=16:64,128,64,128'])
            requested = {v['directory'] for v in manifest['variants'] if 'tile_requested' in v}
            self.assertEqual(requested, {'rtx-tp1/m16'})
            by_dir = {v['directory']: v for v in manifest['variants']}
            self.assertEqual(by_dir['rtx-tp1/m16']['tile'], [64, 128, 64, 128])
            self.assertEqual(by_dir['rtx-tp2/m16']['tile'], [64, 128, 64, 128])
            self.assertNotIn('tile_requested', by_dir['rtx-tp2/m16'])
            self.assertEqual(package.verify(out)['codebook'], 'mul1')

    def test_verify_rejects_raw_sm121_mul1_routed_decode(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(
                Path(root), 'coordinator', (3, 4), geometry='v41_dspark',
                capacities=(80,), codebook='mul1')
            self.assertTrue(all(v['mul1_routed_decode'] for v in manifest['variants']))

            # Keep the admitted coordinator role so only the compute guard
            # separates this raw qualification target from a shippable package.
            manifest['compute'] = [12, 1]
            for name, spec in manifest['files'].items():
                path = out / name
                if path.suffix == '.so':
                    path.write_bytes(self.cuda_image(manifest['compute']))
                elif path.name == 'v41_exl3.json':
                    meta = json.loads(path.read_text())
                    meta['compute'] = manifest['compute']
                    path.write_text(json.dumps(meta))
                else:
                    continue
                spec.update(bytes=path.stat().st_size, sha256=package.digest(path))
            (out / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'invalid mul1_routed_decode contract'):
                package.verify(out)

    def test_v41_dspark_k34_sm120_persistent_decode_admission_and_verify_contract(self):
        # Stage 1 (#912): admit SM120 persistent MUL1 routed decode strictly for v41_dspark (3, 4)
        # coordinator decode capacities (<=128, rtx-tp1 & rtx-tp2) when SparkInfer supports it;
        # leave all other families, prefill capacities (>128), SM121, and older pins untouched.
        from _sparkinfer_capabilities import supports_routed_mul1_sm120_decode
        self.assertTrue(supports_routed_mul1_sm120_decode())

        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            off_dir, on_dir = root_path / 'off', root_path / 'on'
            off_dir.mkdir()
            on_dir.mkdir()
            # Older pin without _mul1_routed_decode_override omits mul1_routed_decode cleanly.
            out_off, manifest_off, calls_off, _ = self.build_fixture(
                off_dir, 'coordinator', (3, 4), geometry='v41_dspark',
                capacities=(1, 16, 80, 128, 256), codebook='mul1', mul1_sm120_decode_pin=False)
            self.assertFalse(any('mul1_routed_decode' in c.kwargs for c in calls_off))
            self.assertFalse(any('mul1_routed_decode' in v for v in manifest_off['variants']))
            self.assertEqual(package.verify(out_off)['codebook'], 'mul1')

            # Capable pin opts in ONLY for v41_dspark (3, 4) decode capacities <= 128.
            out_on, manifest_on, calls_on, _ = self.build_fixture(
                on_dir, 'coordinator', (3, 4), geometry='v41_dspark',
                capacities=(1, 16, 80, 128, 256), codebook='mul1', mul1_sm120_decode_pin=True)
            self.assertEqual(
                {v['directory'] for v in manifest_on['variants'] if v.get('mul1_routed_decode')},
                {f'{layout}/m{cap}' for layout in ('rtx-tp1', 'rtx-tp2') for cap in (1, 16, 80, 128)},
            )
            self.assertEqual(package.verify(out_on)['codebook'], 'mul1')

            # Verify fails closed if manifest variant disagrees with per-variant v41_exl3.json.
            pkg_manifest_path = out_on / 'manifest.json'
            original_manifest = pkg_manifest_path.read_text()
            mutated = json.loads(original_manifest)
            for v in mutated['variants']:
                if v['directory'] == 'rtx-tp1/m1':
                    del v['mul1_routed_decode']
            pkg_manifest_path.write_text(json.dumps(mutated))
            with self.assertRaisesRegex(ValueError, 'mul1_routed_decode mismatch'):
                package.verify(out_on)
            pkg_manifest_path.write_text(original_manifest)

            # Verify fails closed if a mul1_routed_decode variant violates exporter preconditions
            # (e.g. direct routing, non-8 route_block, token_major_rotation, or missing route prep).
            meta_path = out_on / 'rtx-tp1' / 'm1' / 'v41_exl3.json'
            original_meta = meta_path.read_text()
            for label, meta_patch, variant_patch in (
                ('direct', {'direct': True, 'requires_route_preparation': False}, {}),
                ('no-route-prep', {'requires_route_preparation': False}, {}),
                ('route-block-16', {'route_block': 16}, {'route_block': 16}),
                ('token-major-rot', {'token_major_rotation': True}, {}),
                ('input-format', {'input_format': 'e4m3_k32'}, {'input_format': 'e4m3_k32'}),
            ):
                with self.subTest(bad_contract=label):
                    bad_meta = {**json.loads(original_meta), **meta_patch}
                    bad_meta_bytes = json.dumps(bad_meta).encode()
                    meta_path.write_bytes(bad_meta_bytes)
                    bad_manifest = json.loads(original_manifest)
                    bad_manifest['files']['rtx-tp1/m1/v41_exl3.json'] = {
                        'bytes': len(bad_meta_bytes),
                        'sha256': hashlib.sha256(bad_meta_bytes).hexdigest(),
                    }
                    for v in bad_manifest['variants']:
                        if v['directory'] == 'rtx-tp1/m1':
                            v.update(variant_patch)
                    pkg_manifest_path.write_text(json.dumps(bad_manifest))
                    with self.assertRaisesRegex(ValueError, 'invalid mul1_routed_decode contract'):
                        package.verify(out_on)
            meta_path.write_text(original_meta)
            pkg_manifest_path.write_text(original_manifest)
            self.assertEqual(package.verify(out_on)['codebook'], 'mul1')

            # Non-v41_dspark MUL1 families (e.g. glmf, hy4f, v41 backbone) stay untouched in Stage 1.
            for geom, bits in (('v41', (25, 3)), ('hy4f', (4, 5)), ('glmf', (4, 6))):
                other_dir = root_path / f'other-{geom}'
                other_dir.mkdir()
                _, _, other_calls, _ = self.build_fixture(
                    other_dir, 'coordinator', bits, geometry=geom,
                    capacities=(1, 80, 128, 256), codebook='mul1', mul1_sm120_decode_pin=True)
                self.assertFalse(any('mul1_routed_decode' in c.kwargs for c in other_calls), geom)

    def test_nemochonk_flash_and_nano_fitq2_packaging_and_fail_closed_pin_guard(self):
        # #993 Phase 3: NemoChonk Flash (1536, 7168, 512, 10) and Nano (768, 4096, 512, 10)
        # ungated clamped_relu2(16.0) FITQ 2.0 packages,
        # SM120 coordinator A16 & opt-in --fitq-q-a8 broadcast_suh, SM121 Spark A16-only prefill (#31367),
        # m16 canonical decode tile pinning, zero segments, and fail-closed old-pin refusal.
        self.assertEqual(package.GEOMETRIES['nemochonk_flash'], (1536, 7168, 512, 10))
        self.assertEqual(package.GEOMETRIES['nemochonk_nano'], (768, 4096, 512, 10))
        self.assertEqual(
            package.package_name('nemochonk_flash', [10325, 10235], 'fitq'),
            'exl3-nemochonk_flash-kq3k2p5q2k3p5-fitq',
        )
        self.assertEqual(
            package.package_name('nemochonk_nano', [10325, 10235], 'fitq'),
            'exl3-nemochonk_nano-kq3k2p5q2k3p5-fitq',
        )
        self.assertEqual(package.activation('nemochonk_flash'), 'clamped_relu2')
        self.assertEqual(package.activation('nemochonk_nano'), 'clamped_relu2')
        self.assertEqual(package.swiglu_limit('nemochonk_flash'), 16.0)
        self.assertEqual(package.swiglu_limit('nemochonk_nano'), 16.0)

        # Even Spark worlds: Flash 56 H128 blocks -> [1, 2, 4, 7, 8]; Nano 32 blocks -> [1, 2, 4, 8].
        self.assertEqual(
            [p[0] for p in package.build_profiles('spark', 'nemochonk_flash')],
            ['tp1-width7168', 'tp2-width3584', 'tp4-width1792', 'tp7-width1024', 'tp8-width896'],
        )
        self.assertEqual(
            [p[0] for p in package.build_profiles('spark', 'nemochonk_nano')],
            ['tp1-width4096', 'tp2-width2048', 'tp4-width1024', 'tp8-width512'],
        )
        self.assertEqual(
            package.build_profiles('coordinator', 'nemochonk_flash'),
            [('rtx-tp1', 7168, 512, 10, 'fp32', ['rtx-tp1']),
             ('rtx-tp2', 3584, 512, 10, 'fp32', ['rtx-tp2'])],
        )

        # Older SparkInfer pin (246f3646234f without clamped_relu2 FITQ) fails closed before writing outputs.
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, 'ungated clamped_relu2 FITQ 2.0 requires a newer SparkInfer pin'):
                self.build_fixture(
                    Path(root), 'coordinator', (10325, 10235), geometry='nemochonk_flash',
                    capacities=(1, 16, 256), codebook='fitq', nemochonk_fitq_pin=False,
                )
            self.assertFalse((Path(root) / 'package').exists())

        capacities = (1, 16, 80, 128, 256, 1024, 4096)
        for geom in ('nemochonk_flash', 'nemochonk_nano'):
            with self.subTest(geom=geom), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'coordinator', (10325, 10235), geometry=geom,
                    capacities=capacities, codebook='fitq',
                )
                self.caps.require_routed_ungated_clamped_relu2_fitq.assert_called_once_with()
                self.assertEqual(manifest['fitq_abi'], 1)
                self.assertEqual(manifest['codebook'], 'fitq')
                self.assertEqual({v['directory'].split('/')[0] for v in manifest['variants']}, {'rtx-tp1', 'rtx-tp2'})
                self.assertTrue(all(v.get('activations', 'a16') == 'a16' for v in manifest['variants']))
                self.assertFalse(any(v.get('warp_specialized') for v in manifest['variants']))
                self.assertEqual(
                    {v['capacity']: v.get('route_block', 8) for v in manifest['variants']},
                    {c: 64 if c >= 1024 else 8 for c in capacities},
                )
                # m16 is pinned to the canonical m1 tile (64, 256, 64, 256) so m1..m128 match bitwise.
                m16_tiles = {tuple(v['tile']) for v in manifest['variants'] if v['capacity'] == 16}
                self.assertEqual(m16_tiles, {(64, 256, 64, 256)})
                self.assertTrue(all(c.kwargs.get('activation') == 'clamped_relu2' for c in calls))
                self.assertTrue(all(c.kwargs.get('swiglu_limit') == 16.0 for c in calls))
                self.assertFalse(any(c.kwargs.get(k) for c in calls for k in ('wire_input', 'compact_weights', 'row_addresses')))
                self.assertEqual(package.verify(out)['fitq_abi'], 1)
                # Ungated NemoChonk coordinator FITQ Q pairs stay cooperative A16 only (#1114):
                # tampering m1024 to warp_specialized=True must fail closed in verify().
                m1024 = next(v for v in manifest['variants'] if v['capacity'] == 1024)
                meta_path = out / m1024['directory'] / 'v41_exl3.json'
                meta_orig = meta_path.read_text()
                meta_path.write_text(json.dumps({**json.loads(meta_orig), 'warp_specialized': True}))
                signed = json.loads(json.dumps(manifest))
                next(v for v in signed['variants'] if v['directory'] == m1024['directory'])['warp_specialized'] = True
                signed['files'][str(meta_path.relative_to(out))] = {
                    'bytes': meta_path.stat().st_size, 'sha256': package.digest(meta_path)}
                (out / 'manifest.json').write_text(json.dumps(signed))
                with self.assertRaisesRegex(ValueError, 'cooperative A16 only'):
                    package.verify(out)
                meta_path.write_text(meta_orig)

        # SM120 coordinator opt-in --fitq-q-a8 emits broadcast_suh=True A8 prefill siblings (>128) cleanly.
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'coordinator', (10325, 10235), geometry='nemochonk_flash',
                capacities=(1, 16, 128, 256, 1024), codebook='fitq', fitq_q_a8=True,
            )
            a8_dirs = {v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'}
            self.assertEqual(a8_dirs, {f'{layout}/m{c}-a8' for layout in ('rtx-tp1', 'rtx-tp2') for c in (256, 1024)})
            for d in a8_dirs:
                meta = json.loads((out / d / 'v41_exl3.json').read_text())
                self.assertEqual((meta['activation'], meta['swiglu_limit']), ('clamped_relu2', 16.0))
                self.assertTrue(meta['fitq_ws_a8']['broadcast_suh'])
                self.assertFalse(meta['fitq_ws_a8'].get('shared_fc1_rotation', False))
            self.assertEqual(package.verify(out)['fitq_abi'], 1)

        # With INT8 decode off, Spark runs A16 only (cooperative decode + WS A16 prefill, zero -a8 siblings),
        # and refuses --fitq-q-a8 fail-closed (#31367).
        for bits in ((10325, 10235), (4, 1046)):
            with self.subTest(spark_bits=bits), tempfile.TemporaryDirectory() as root:
                out, manifest, calls, _ = self.build_fixture(
                    Path(root), 'spark', bits, geometry='nemochonk_flash',
                    capacities=(1, 16, 80, 128, 256, 1024), codebook='fitq',
                    profiles=('tp2-width3584', 'tp8-width896'), segments=True,
                )
                self.assertFalse(any(v.get('activations') == 'a8' for v in manifest['variants']))
                self.assertFalse(any(v.get('row_addresses') for v in manifest['variants']))
                self.assertEqual({c.args[3] for c in calls if c.kwargs.get('warp_specialized')}, {256, 1024})
                # tp8-width896 (896 % 256 != 0) pins m16 to (64, 128, 64, 128); tp2-width3584 pins m16 to (64, 256, 64, 256).
                tp8_m16 = next(v['tile'] for v in manifest['variants'] if v['directory'] == 'tp8-rank0/m16')
                tp2_m16 = next(v['tile'] for v in manifest['variants'] if v['directory'] == 'tp2-rank0/m16')
                self.assertEqual(tp8_m16, [64, 128, 64, 128])
                self.assertEqual(tp2_m16, [64, 256, 64, 256])
                self.assertEqual(package.verify(out)['fitq_abi'], 1)

        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, r'--fitq-q-a8 is unsupported on Spark for ungated nemochonk_flash'):
                self.build_fixture(
                    Path(root), 'spark', (10325, 10235), geometry='nemochonk_flash',
                    capacities=(1, 256), codebook='fitq', profiles=('tp2-width3584',),
                    fitq_q_a8=True,
                )

        # Non-NemoChonk FITQ packages never invoke require_routed_ungated_clamped_relu2_fitq.
        with tempfile.TemporaryDirectory() as root:
            self.build_fixture(
                Path(root), 'coordinator', (10325, 10235), geometry='qwen4moe',
                capacities=(1, 256), codebook='fitq', nemochonk_fitq_pin=False,
            )
            self.caps.require_routed_ungated_clamped_relu2_fitq.assert_not_called()

    def test_verify_rejects_tampered_canonical_rank_width_even_when_manifests_agree(self):
        # Review #3464: verify() must validate meta['intermediate'] against the canonical
        # rank-local profile width for each layout (both Spark and coordinator), not merely
        # against manifest.json's own copy of the same tampered width.
        def forge_intermediate(out: Path, manifest: dict, directory: str, width: int) -> None:
            forged = json.loads(json.dumps(manifest))
            meta_rel = f'{directory}/v41_exl3.json'
            meta_path = out / meta_rel
            meta = json.loads(meta_path.read_text())
            meta['intermediate'] = width
            meta_path.write_text(json.dumps(meta))
            forged['files'][meta_rel] = {
                'bytes': meta_path.stat().st_size,
                'sha256': package.digest(meta_path),
            }
            for variant in forged['variants']:
                if variant['directory'] == directory:
                    variant['intermediate'] = width
            (out / 'manifest.json').write_text(json.dumps(forged))

        # 1. Nano Spark tp2-rank0 canonical width is 2048; tampering both v41_exl3.json
        #    and manifest.json to 4096 must fail closed.
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(
                Path(root), 'spark', (10325, 10235), geometry='nemochonk_nano',
                capacities=(1,), codebook='fitq', profiles=('tp2-width2048',),
            )
            self.assertEqual(package.verify(out)['geometry'], 'nemochonk_nano')
            forge_intermediate(out, manifest, 'tp2-rank0/m1', 4096)
            with self.assertRaisesRegex(ValueError, 'width differs from its Spark profile'):
                package.verify(out)

        # 2. Nano coordinator rtx-tp2 canonical width is 2048; tampering both manifests to
        #    4096 must likewise fail closed.
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(
                Path(root), 'coordinator', (10325, 10235), geometry='nemochonk_nano',
                capacities=(1,), codebook='fitq',
            )
            self.assertEqual(package.verify(out)['geometry'], 'nemochonk_nano')
            forge_intermediate(out, manifest, 'rtx-tp2/m1', 4096)
            with self.assertRaisesRegex(ValueError, 'width differs from its coordinator profile'):
                package.verify(out)

        # 3. Uneven FITQ Spark layout (tp3-rank0 on Nano, 32 H128 blocks) is also rejected
        #    even if its intermediate matches the non-compact shard width (1408).
        with tempfile.TemporaryDirectory() as root:
            out, manifest, _, _ = self.build_fixture(
                Path(root), 'spark', (10325, 10235), geometry='nemochonk_nano',
                capacities=(1,), codebook='fitq', profiles=('tp2-width2048',),
            )
            src_dir = out / 'tp2-rank0'
            dst_dir = out / 'tp3-rank0'
            shutil.copytree(src_dir, dst_dir)
            meta_path = dst_dir / 'm1' / 'v41_exl3.json'
            meta = json.loads(meta_path.read_text())
            meta['intermediate'] = 1408
            meta_path.write_text(json.dumps(meta))
            forged = json.loads(json.dumps(manifest))
            v = json.loads(json.dumps(next(v for v in forged['variants'] if v['directory'] == 'tp2-rank0/m1')))
            v['directory'] = 'tp3-rank0/m1'
            v['intermediate'] = 1408
            forged['variants'].append(v)
            for p in dst_dir.rglob('*'):
                if p.is_file():
                    rel = str(p.relative_to(out))
                    forged['files'][rel] = {'bytes': p.stat().st_size, 'sha256': package.digest(p)}
            (out / 'manifest.json').write_text(json.dumps(forged))
            with self.assertRaisesRegex(ValueError, 'FITQ Spark packages require even non-compact worlds'):
                package.verify(out)


if __name__ == '__main__':
    unittest.main()
