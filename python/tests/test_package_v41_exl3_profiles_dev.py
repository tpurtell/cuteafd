"""Dev-tier Cartesian package-profile sweeps for package_exl3_aot.

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev python/tests/test_package_v41_exl3_profiles_dev.py
"""
from itertools import combinations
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

    def test_v41_full_nine_capacity_sweep(self):
        capacities = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)
        prefill = {256, 1024, 2048, 2752, 4096}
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
