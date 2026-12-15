"""Configure the real EXL3 build rules without compiling or accessing CUDA."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


import importlib.util
from types import ModuleType

RULES = Path(__file__).resolve().parents[2] / 'native/cmake/shared/exl3.cmake'

_spec = importlib.util.spec_from_file_location('exl3_cmake_tile_grammar',
    Path(__file__).resolve().parents[1] / 'tools/aot/package_exl3_aot.py')
package = importlib.util.module_from_spec(_spec)
_pinned = ModuleType('_pinned_sparkinfer')
_pinned.REVISION = 'pinned-for-tests'
import sys
from unittest.mock import patch

with patch.dict(sys.modules, {'_pinned_sparkinfer': _pinned}):
    _spec.loader.exec_module(package)

DISJOINT_SPARK_LAYOUTS = [f'tp4-rank{i}' for i in range(4)] + ['tp2-rank0', 'tp2-rank1'] \
                         + ['tp3-rank0', 'tp3-rank1', 'tp3-rank2']


def documented_tile_examples():
    """Tile examples scraped from the TILES cache documentation, not any other option's.

    A help example is a promise: if it does not configure and parse, the knob ships
    looking usable while being invalid.
    """
    doc = re.search(r'CUTEAFD_EXL3_TILES[^)]*CACHE STRING "([^"]+)"',
                    RULES.read_text()).group(1)
    # Match the grammar shape itself so the count cannot drift with the wording.
    # Loose token scan: finding the candidates is this test's job, validating them
    # is the parser's and CMake's, which the two tests below then drive.
    return [value.rstrip(',').strip('()')
            for value in re.findall(r'[A-Za-z0-9._+-]+=(?:all|[0-9+]+):[0-9,]+', doc)]


def harness(architecture='121'):
    return f'''
cmake_minimum_required(VERSION 3.24)
project(exl3_options NONE)
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES {architecture} CACHE STRING "test architecture")
set(CUTEAFD_EXPERT_FAMILIES "dsv4p:exl3-k23;dsv4p:exl3-k34" CACHE STRING "test families")
set(CUDAToolkit_INCLUDE_DIRS "${{CMAKE_CURRENT_SOURCE_DIR}}")
set(Python3_EXECUTABLE python3)
add_library(CUDA::cudart SHARED IMPORTED)
set_target_properties(CUDA::cudart PROPERTIES IMPORTED_LOCATION /unused/libcudart.so)
add_library(CUDA::cuda_driver SHARED IMPORTED)
set_target_properties(CUDA::cuda_driver PROPERTIES IMPORTED_LOCATION /unused/libcuda.so)
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{RULES.parents[2]}")
include("{RULES}")
'''


@unittest.skipUnless(shutil.which('cmake') and shutil.which('ninja'), 'requires CMake and Ninja')
class Exl3CmakeOptionsTests(unittest.TestCase):
    @staticmethod
    def cmake(source: Path, build: Path, options):
        return subprocess.run(['cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja', *options],
                              text=True, capture_output=True)

    def configure(self, *options):
        """Configure once into a throwaway tree and return the generated rules."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'CMakeLists.txt').write_text(harness())
            result = self.cmake(root, root / 'build', options)
            rules = root / 'build/build.ninja'
            return result, rules.read_text() if rules.exists() else ''

    def test_default_keeps_disjoint_export(self):
        for architecture in ('120', '121'):
            with self.subTest(architecture=architecture):
                result, rules = self.configure(f'-DCUTEAFD_CUDA_ARCHITECTURES={architecture}')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn('--paired-tp4', rules)
                self.assertNotIn('--residency', rules)

    def test_default_families_declare_all_disjoint_layouts(self):
        for architecture, layouts in (
            ('121', [f'tp{world}-rank{rank}' for world in range(2, 9) for rank in range(world)]),
            ('120', ['rtx-tp1', 'rtx-tp2']),
            ('120f', ['rtx-tp1', 'rtx-tp2']),
        ):
            with self.subTest(architecture=architecture):
                result, rules = self.configure(f'-DCUTEAFD_CUDA_ARCHITECTURES={architecture}')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                for family, bits in (('23', '2 3'), ('34', '3 4')):
                    self.assertIn(f'--bits {bits}', rules)
                    self.assertIn('exl3-dsv4p-k' + family + '/manifest.json', rules)
                    self.assertIn('--require-layout ' + ','.join(layouts), rules)
                if architecture != '121':
                    self.assertNotIn('/tp2-rank', rules)
                    self.assertNotIn('/tp3-rank', rules)

    def test_spark_package_requests_exactly_its_declared_layouts(self):
        """The requested-layout contract is one comma-joined argument per family.

        A CMake list would expand into separate arguments and the package tool's
        argparse would reject the command, so this pins the shape that reaches the
        build: every declared Spark rank, including the exact width-768 TP3 group.
        """
        expected = {
            '121': ','.join([f'tp{world}-rank{rank}' for world in range(2, 9) for rank in range(world)]),
            '120': 'rtx-tp1,rtx-tp2',
        }
        for architecture, layouts in expected.items():
            with self.subTest(architecture=architecture):
                result, rules = self.configure(f'-DCUTEAFD_CUDA_ARCHITECTURES={architecture}')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                requests = re.findall(r'--require-layout +(\S+)', rules)
                self.assertEqual(requests, [layouts] * 2,
                                 'one request per tier family')
                self.assertNotIn('--require-layout tp4-rank0 tp4-rank1', rules)

    def test_qwen_tp1_layout_is_required_and_stamped_on_sparks_only(self):
        for architecture, layouts in (
            ('121', [f'tp{world}-rank{rank}' for world in range(1, 5) for rank in range(world)]),
            ('120', ['rtx-tp1']),
        ):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'CMakeLists.txt').write_text(harness(architecture))
                result = self.cmake(root, root / 'build', ['-DCUTEAFD_EXPERT_FAMILIES=qwen4:exl3-k45'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (root / 'build/build.ninja').read_text()
                self.assertIn('--geometry qwen4', rules)
                self.assertIn('--require-layout ' + ','.join(layouts), rules)
                stamp = (root / 'build/exl3_qwen4_k45_config.stamp').read_text()
                self.assertIn('layouts=' + ','.join(layouts), stamp)
                self.assertIn('exl3-qwen4-k45/manifest.json', rules)
                if architecture != '121':
                    self.assertNotIn('tp1-rank0', stamp)

    def test_compact_companions_reach_selected_spark_worlds_only(self):
        for architecture in ('120', '121'):
            with self.subTest(architecture=architecture):
                result, rules = self.configure(
                    f'-DCUTEAFD_CUDA_ARCHITECTURES={architecture}',
                    '-DCUTEAFD_EXPERT_FAMILIES=glm:exl3-k45',
                    '-DCUTEAFD_GENERIC_SPARK_COUNTS=glm:exl3=6')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                commands = [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line]
                glm = next(line for line in commands if '--geometry glm ' in line)
                if architecture == '121':
                    self.assertTrue(all('--compact-companions' in line for line in commands))
                    self.assertIn('--profile tp6-width384 --profile tp6-width256', glm)
                    self.assertNotIn('--profile tp3-', glm)
                else:
                    self.assertNotIn('--compact-companions', rules)

    def test_kimi_only_declares_qualified_roles(self):
        for architecture, layouts in (('120', ['rtx-tp1', 'rtx-tp2']),
                                      ('121', [f'tp{world}-rank{rank}' for world in (6, 7, 8) for rank in range(world)])):
            with self.subTest(architecture=architecture):
                result, rules = self.configure(f'-DCUTEAFD_CUDA_ARCHITECTURES={architecture}',
                                               '-DCUTEAFD_EXPERT_FAMILIES=kimik3:exl3-k23')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('--geometry kimik3', rules)
                self.assertIn('--require-layout ' + ','.join(layouts), rules)
                if architecture == '121':
                    self.assertIn('--profile tp6-width512', rules)
        result, _ = self.configure('-DCUTEAFD_EXPERT_FAMILIES=kimik3:exl3-k23',
                                   '-DCUTEAFD_GENERIC_SPARK_COUNTS=kimik3:exl3=4')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tile_override_reaches_export_and_is_a_build_dependency(self):
        """An A/B override is a dependency, not just a command-line detail.

        Make never restates a custom command's line, so a changed capacity/tile
        selection has to move a file the export depends on.
        """
        result, rules = self.configure('-DCUTEAFD_EXL3_TILES=tp3-width768=16+80:64,256,64,256')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('--tile tp3-width768=16+80:64,256,64,256', rules)
        for family in ('k23', 'k34'):
            stamp = f'exl3_dsv4p_{family}_config.stamp'
            self.assertIn(stamp, rules, f'{family} export must depend on its config stamp')

    def test_reconfiguring_a_tile_rewrites_the_config_stamp(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, build = Path(temporary), Path(temporary) / 'build'
            (root / 'CMakeLists.txt').write_text(harness())

            def stamps():
                return {path.name: path.read_text() for path in build.rglob('exl3_dsv4p_k*_config.stamp')}

            first = self.cmake(root, build, [])
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            before = stamps()
            self.assertEqual(sorted(before), ['exl3_dsv4p_k23_config.stamp',
                                              'exl3_dsv4p_k34_config.stamp'])
            # Reconfiguring with the same values must not churn the stamp, or every
            # build would pay for a full re-export.
            self.assertEqual(self.cmake(root, build, []).returncode, 0)
            self.assertEqual(stamps(), before)
            changed = self.cmake(root, build,
                                 ['-DCUTEAFD_EXL3_TILES=tp3-width768=all:128,128,128,128'])
            self.assertEqual(changed.returncode, 0, changed.stdout + changed.stderr)
            after = stamps()
            self.assertNotEqual(after, before, 'a tile change must invalidate the export')
            self.assertIn('tp3-width768=all:128,128,128,128', after['exl3_dsv4p_k23_config.stamp'])
            self.assertTrue(before['exl3_dsv4p_k23_config.stamp'].endswith('tiles=\n'),
                            'a default configuration records no tiles')
            # Capacities and layouts move the stamp for both families too.
            narrowed = self.cmake(root, build, ['-DCUTEAFD_EXL3_CAPACITIES=1;16;80',
                                                '-DCUTEAFD_EXL3_TILES=tp3-width768=all:128,128,128,128'])
            self.assertEqual(narrowed.returncode, 0, narrowed.stdout + narrowed.stderr)
            self.assertNotEqual(stamps(), after)

    def test_the_tile_examples_documented_in_cmake_configure(self):
        """Every tile example in the cache documentation must be a valid value.

        A stale example is a shipped knob that fails at configure time, so the
        examples are scraped from the file and driven through the real gate.
        """
        documented = documented_tile_examples()
        self.assertTrue(documented, 'exl3.cmake documents no tile example')
        for example in documented:
            example = example.rstrip(',').strip('()')
            with self.subTest(example=example):
                result, rules = self.configure(f'-DCUTEAFD_EXL3_TILES={example}')
                self.assertEqual(result.returncode, 0, result.stdout[-500:] + result.stderr[-500:])
                self.assertIn(f'--tile {example}', rules)

    def test_the_documented_tile_examples_parse_in_the_package_tool(self):
        """The CMake examples and the Python parser must agree on the grammar."""
        documented = documented_tile_examples()
        self.assertEqual(len(documented), 2, f'expected both documented examples, got {documented}')
        for example in documented:
            with self.subTest(example=example):
                parsed = package.tile_overrides([example], [1, 16, 80], 'spark', geometry='glm')
                self.assertEqual(list(parsed), ['tp3-width768'])
                self.assertIn(int(example.split(':')[0].split('=')[1].split('+')[0]
                                 if example.split(':')[0].split('=')[1] != 'all' else 1), [1, 16, 80])

    def test_malformed_tile_override_fails_configuration(self):
        for value in ('tp3-width768=16:64,256,64', 'tp3-width768:64,256,64,256',
                      'tp3 width768 all:64,256,64,256', 'nonsense'):
            with self.subTest(value=value):
                result, _ = self.configure(f'-DCUTEAFD_EXL3_TILES={value}')
                self.assertNotEqual(result.returncode, 0, value)
                self.assertIn('EXL3 tile override must be PROFILE=CAPACITIES', result.stderr)

    def test_opt_in_mul1_suffixes_package_stamp_build_dir_and_passes_codebook_only_there(self):
        families = (
            ('dsv4p', '23'), ('glm', '45'), ('glmf', '34'), ('qwen4', '45'),
            ('kimik3', '23'), ('step5', '46'), ('muse', '45'), ('ml4', '45'),
            ('inkling2', '45'),
        )
        entries = ';'.join(f'{geom}:exl3-k{tag}-mul1' for geom, tag in families)
        for architecture in ('120', '121'):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness(architecture))
                result = self.cmake(root, build, [f'-DCUTEAFD_EXPERT_FAMILIES={entries}'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                commands = [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line]
                self.assertEqual(len(commands), len(families))
                for geom, tag in families:
                    cmd = next(line for line in commands if f'--geometry {geom} ' in line)
                    self.assertIn('--codebook mul1', cmd)
                    self.assertIn(f'exl3_exports/{geom}-k{tag}-mul1', cmd)
                    self.assertIn(f'exl3-{geom}-k{tag}-mul1', cmd)
                    stamp = build / f'exl3_{geom}_k{tag}_mul1_config.stamp'
                    self.assertTrue(stamp.is_file(), f'missing {stamp.name}')
                    self.assertTrue(stamp.read_text().endswith('|codebook=mul1\n'))
                    self.assertFalse((build / f'exl3_{geom}_k{tag}_config.stamp').exists())

    def test_coexisting_mcg_and_mul1_keep_mcg_unchanged_and_reject_invalid_suffixes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, build = Path(temporary), Path(temporary) / 'build'
            (root / 'CMakeLists.txt').write_text(harness('120'))
            result = self.cmake(root, build, ['-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k34;glmf:exl3-k34-mul1'])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            rules = (build / 'build.ninja').read_text()
            commands = [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line]
            self.assertEqual(len(commands), 2)
            mcg_cmd = next(line for line in commands if 'exl3_exports/glmf-k34 ' in line)
            mul1_cmd = next(line for line in commands if 'exl3_exports/glmf-k34-mul1 ' in line)
            self.assertNotIn('--codebook', mcg_cmd)
            self.assertIn('--codebook mul1', mul1_cmd)
            self.assertTrue((build / 'exl3_glmf_k34_config.stamp').read_text().endswith('tiles=\n'))
            self.assertTrue((build / 'exl3_glmf_k34_mul1_config.stamp').read_text().endswith('|codebook=mul1\n'))
        for invalid in ('glmf:exl3-k34-mcg', 'glmf:exl3-k34-3inst', 'glmf:exl3-k34-mul2', 'hy4f:exl3-k45',
                        'glmf:exl3-k34-fitq', 'glm:exl3-k46-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)
                self.assertIn('EXL3 expert family', result.stderr)

    def test_hy4f_exl3_configures_mul1_only_on_sm120_and_sm121(self):
        for architecture, layouts in (
            ('120', ['rtx-tp1', 'rtx-tp2']),
            ('121', [f'tp{world}-rank{rank}' for world in range(1, 7) for rank in range(world)]),
        ):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness(architecture))
                result = self.cmake(root, build, ['-DCUTEAFD_EXPERT_FAMILIES=hy4f:exl3-k45-mul1'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                self.assertIn('--geometry hy4f', rules)
                self.assertIn('--codebook mul1', rules)
                self.assertIn('--require-layout ' + ','.join(layouts), rules)
                self.assertIn('exl3-hy4f-k45-mul1/manifest.json', rules)
                stamp = (build / 'exl3_hy4f_k45_mul1_config.stamp').read_text()
                self.assertTrue(stamp.endswith('|codebook=mul1\n'))

    def test_glmf_fitq_configures_coordinator_and_even_spark_layouts_without_compact_companions(self):
        for architecture, layouts in (
            ('120', ['rtx-tp1', 'rtx-tp2']),
            ('121', [f'tp{world}-rank{rank}' for world in (2, 4, 8) for rank in range(world)]),
        ):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness(architecture))
                result = self.cmake(root, build, ['-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k46-fitq'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                command = next(line for line in rules.splitlines() if 'package_exl3_aot.py build' in line)
                self.assertIn('--geometry glmf', command)
                self.assertIn('--bits 4 6 --codebook fitq', command)
                self.assertIn('--require-layout ' + ','.join(layouts), command)
                self.assertNotIn('--compact-companions', command)
                self.assertIn('exl3-glmf-k46-fitq/manifest.json', rules)
                stamp = (build / 'exl3_glmf_k46_fitq_config.stamp').read_text()
                self.assertTrue(stamp.endswith('|codebook=fitq\n'))
        # Explicit Spark counts: even worlds build exactly those layouts; an uneven world fails.
        for counts, layouts in (('glmf:exl3=4', [f'tp4-rank{rank}' for rank in range(4)]),
                                ('glmf=2;glmf=8', [f'tp{world}-rank{rank}' for world in (2, 8) for rank in range(world)])):
            with self.subTest(counts=counts), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(root, build, ['-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k46-fitq',
                                                  f'-DCUTEAFD_GENERIC_SPARK_COUNTS={counts}'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('--require-layout ' + ','.join(layouts), (build / 'build.ninja').read_text())
        for counts in ('glmf:exl3=3', 'glmf=4;glmf=6', '5'):
            with self.subTest(counts=counts), tempfile.TemporaryDirectory() as temporary:
                (Path(temporary) / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(Path(temporary), Path(temporary) / 'build', [
                    '-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k46-fitq', f'-DCUTEAFD_GENERIC_SPARK_COUNTS={counts}'])
                self.assertNotEqual(result.returncode, 0, counts)
                self.assertIn('unevenly; FITQ routed experts have no compact storage', ' '.join(result.stderr.split()))

    def test_qwen4moe_coordinator_configures_mcg_mul1_and_fitq_packages(self):
        # Qwen4-35B-A3B MC (1 RTX whole layer, 2 RTX TP2): four H128 blocks split evenly.
        # K4 (#610), K2/K3 (#619: MCG/MUL1 K2, FITQ SyAv t2/t3) and FITQ t2p5/t3 (#631: tag
        # 2p53, width keys 25 and 3 in that order) packages.
        entries = {'qwen4moe:exl3-k45': ('4 5', ''), 'qwen4moe:exl3-k45-mul1': ('4 5', '-mul1'),
                   'qwen4moe:exl3-k46-fitq': ('4 6', '-fitq'), 'qwen4moe:exl3-k23': ('2 3', ''),
                   'qwen4moe:exl3-k23-mul1': ('2 3', '-mul1'), 'qwen4moe:exl3-k23-fitq': ('2 3', '-fitq'),
                   'qwen4moe:exl3-k2p53-fitq': ('25 3', '-fitq'),
                   # #796: the FITQ Q pairs, width keys 1000 + 10v + K in K order.
                   'qwen4moe:exl3-k23q3-fitq': ('1032 1033', '-fitq'), 'qwen4moe:exl3-k23q2-fitq': ('1022 1023', '-fitq')}
        with tempfile.TemporaryDirectory() as temporary:
            root, build = Path(temporary), Path(temporary) / 'build'
            (root / 'CMakeLists.txt').write_text(harness('120'))
            result = self.cmake(root, build, ['-DCUTEAFD_EXPERT_FAMILIES=' + ';'.join(entries)])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            rules = (build / 'build.ninja').read_text()
            commands = [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line]
            self.assertEqual(len(commands), len(entries))
            for entry, (bits, suffix) in entries.items():
                tag = entry.split(':exl3-k')[1].split('-')[0]
                command = next(line for line in commands if f'exl3_exports/qwen4moe-k{tag}{suffix} ' in line)
                self.assertIn('--geometry qwen4moe', command)
                self.assertIn(f'--bits {bits}', command)
                self.assertIn('--require-layout rtx-tp1,rtx-tp2', command)
                self.assertEqual('--codebook' in command, bool(suffix))
                # Only the Q3 pair ships the Q codes' INT8 prefill (#830).
                self.assertEqual('--fitq-q-a8' in command, tag == '23q3', entry)
                self.assertIn(f'exl3-qwen4moe-k{tag}{suffix}/manifest.json', rules)
        for invalid in ('qwen4moe:exl3-k45-fitq', 'qwen4moe:exl3-k34-fitq', 'glmf:exl3-k23-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)
                self.assertIn('FITQ routed experts ship', ' '.join(result.stderr.split()))
        # The 2p53 tag is the FITQ t2p5/t3 package's alone; other spellings are not tags.
        for invalid in ('qwen4moe:exl3-k2p53', 'qwen4moe:exl3-k2p53-mul1', 'glmf:exl3-k2p53-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)
                self.assertIn('ship as qwen4moe:exl3-k2p53-fitq only', ' '.join(result.stderr.split()))
        # The 23q tags are the FITQ Q packages' alone.
        for invalid in ('qwen4moe:exl3-k23q3', 'qwen4moe:exl3-k23q2-mul1', 'glmf:exl3-k23q3-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)
                self.assertIn('ship as qwen4moe:exl3-k23q3-fitq or qwen4moe:exl3-k23q2-fitq only',
                              ' '.join(result.stderr.split()))
        for invalid in ('qwen4moe:exl3-k32p5-fitq', 'qwen4moe:exl3-k25-fitq', 'qwen4moe:exl3-k2.53-fitq',
                        'qwen4moe:exl3-k23q4-fitq', 'qwen4moe:exl3-k32q3-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)


if __name__ == '__main__':
    unittest.main()
