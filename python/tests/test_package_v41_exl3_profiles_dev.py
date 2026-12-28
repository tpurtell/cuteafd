"""Dev-tier Cartesian package-profile sweeps for package_exl3_aot.

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev python/tests/test_package_v41_exl3_profiles_dev.py
"""
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_package_v41_exl3_profiles as base  # noqa: E402

package = base.package


class PackageProfileDevTests(unittest.TestCase):
    build_fixture = base.PackageProfileTests.build_fixture

    def test_all_coordinator_tier_pairs_preserve_decode_and_exceptions_full_matrix(self):
        for geometry in package.GEOMETRIES:
            if geometry == 'kimik3':
                continue
            for bits in combinations(range(2, 6), 2):
                with self.subTest(geometry=geometry, bits=bits), tempfile.TemporaryDirectory() as temporary:
                    kwargs = dict(geometry=geometry, capacities=(80, 256, 2752),
                                  codebook='mul1' if geometry in package.MUL1_ONLY_GEOMETRIES else 'mcg')
                    if geometry in package.LING33_EXPERTS:
                        with self.assertRaisesRegex(ValueError, r'requires FITQ 2\.0 slot packages'):
                            self.build_fixture(Path(temporary), 'coordinator', bits, **kwargs)
                        continue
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
                        ws = (call.args[3] > 80
                              and (geometry, call.args[1], call.args[3]) not in package.COOPERATIVE_PREFILL_CELLS)
                        self.assertEqual(call.kwargs.get('warp_specialized', False), ws)
                        self.assertFalse(call.kwargs.get('token_major_rotation', False))
                        self.assertFalse(call.kwargs.get('fused_input_rotation', False))

    def test_qwen4moe_fitq_q_spark_packages_full_capacity_sweep(self):
        capacities = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)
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
                                                     for c in (256, 1024, 2048, 2752, 4096)})
        for bits in ((2020, 2030), (10325, 10235), (10235, 10345)):
            with self.subTest(bits=bits):
                self.assertEqual(recipe(bits), exact(*native))
                self.assertEqual(recipe(bits, fitq_q_a8=True), native)

    def test_qwen4moe_and_v41_full_nine_capacity_sweeps(self):
        capacities = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)
        prefill = {256, 1024, 2048, 2752, 4096}
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'coordinator', (4, 1046), geometry='qwen4moe', capacities=capacities, codebook='fitq')
            a8 = {v['directory'] for v in manifest['variants'] if v.get('activations') == 'a8'}
            self.assertEqual(a8, {f'{p}/m{c}-a8' for p in ('rtx-tp1', 'rtx-tp2') for c in prefill})
            self.assertEqual(package.verify(out).get('codebook'), 'fitq')
        with tempfile.TemporaryDirectory() as root:
            out, manifest, calls, _ = self.build_fixture(
                Path(root), 'spark', (25, 3), geometry='v41', capacities=capacities, codebook='mul1',
                segments=True, compact=True,
                profiles=('tp2-width1152', 'tp3-width768', 'tp5-width512', 'tp5-width384', 'tp6-width384'))
            siblings = [v for v in manifest['variants'] if v.get('schedule') == 'a8']
            ordinary = {v['directory'].split('/')[0]: v['intermediate'] for v in manifest['variants']
                        if 'descriptor_rows' not in v}
            able = {layout for layout, width in ordinary.items() if width in package.MUL1_K2P5_WS_WIDTHS}
            self.assertEqual({v['directory'] for v in siblings},
                             {f'{layout}/m{capacity}-a8' for layout in able for capacity in prefill})
            self.assertEqual(package.verify(out)['codebook'], 'mul1')
