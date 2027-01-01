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

SLOT_M, SLOT_X = (package.FITQ_SLOT_TAGS[package.FITQ_SLOT_CLASSES[name]] for name in 'MX')
BITS_M, BITS_X = (' '.join(map(str, package.FITQ_SLOT_CLASSES[name])) for name in 'MX')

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

    def test_ernie_persistent_decode_scoped_to_sm120_mul1(self):
        for arch in ('120', '121'):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                build = root / 'build'
                (root / 'CMakeLists.txt').write_text(harness(arch))
                families = 'ernie55f:exl3-k45-mul1;hy4:exl3-k45-mul1'
                for mode in (None, 'OFF', 'ON'):
                    args = [f'-DCUTEAFD_EXPERT_FAMILIES={families}']
                    if mode:
                        args.append(f'-DCUTEAFD_ERNIE_PERSISTENT_DECODE={mode}')
                    result = self.cmake(root, build, args)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    rules = (build / 'build.ninja').read_text()
                    stamps = {p.name: p.read_text() for p in build.glob('exl3_*_config.stamp')}
                    self.assertEqual(len(stamps), 2)
                    enabled = mode == 'ON' and arch == '120'
                    commands = [line for line in rules.splitlines() if '--ernie-persistent-decode' in line]
                    self.assertEqual(len(commands), int(enabled))
                    if enabled:
                        self.assertIn('--role coordinator --geometry ernie55f', commands[0])
                    self.assertEqual({key for key, value in stamps.items() if '|ernie-persistent-decode' in value},
                                     {'exl3_ernie55f_k45_mul1_config.stamp'} if enabled else set())

    def test_native_fitq_tiers_select_fp32_in_build_and_stamp(self):
        for architecture in ('120', '121'):
            with self.subTest(arch=architecture), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'CMakeLists.txt').write_text(harness(architecture))
                build = root / 'build'
                families = [f'glmf:exl3-k{SLOT_M}-fitq', 'glmf:exl3-k34']
                config = ['-DCUTEAFD_EXPERT_FAMILIES=' + ';'.join(families)]
                result = self.cmake(root, build, config)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                self.assertIn(f'--bits {BITS_M} --codebook fitq', rules)
                self.assertNotIn('--fitq-srow-bytes', rules)
                name = package.package_name('glmf', list(package.FITQ_SLOT_CLASSES['M']), 'fitq')
                self.assertIn(name + '/manifest.json', rules)
                self.assertIn('|fitq_abi=1', (build / f'exl3_glmf_k{SLOT_M}_fitq_config.stamp').read_text())

    def test_fitq_int8_decode_is_an_option_of_slot_packages_by_role(self):
        families = ';'.join([
            'qwen4moe:exl3-k34',
            *(f'{family}:exl3-k{tag}-fitq' for family in ('nemochonk_nano', 'nemochonk_flash', 'qwen4moe', 'glmf', 'hy4f')
              for tag in (SLOT_M, SLOT_X)),
        ])
        def commands(arch, *options):
            with tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness(arch))
                result = self.cmake(root, build, [
                    f'-DCUTEAFD_EXPERT_FAMILIES={families}',
                    '-DCUTEAFD_ENABLE_NEMOCHONK_AOT=ON',
                    *options,
                ])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                repo = str(RULES.parents[2])
                stamps = {path.name: path.read_text().replace(temporary, '').replace(repo, '') for path in build.glob('exl3_*_config.stamp')}
                rules = (build / 'build.ninja').read_text().replace(temporary, '').replace(repo, '')
                return [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line], stamps
        for arch in ('120', '121'):
            with self.subTest(arch=arch):
                off = commands(arch, '-DCUTEAFD_FITQ_A8_DECODE=')
                self.assertFalse(any('a8-decode' in line for line in off[0] + list(off[1].values())))
                # Both classes of all five on both roles.
                every = ('qwen4moe', 'glmf', 'nemochonk_nano', 'nemochonk_flash', 'hy4f')
                for named in (every[:1], every[2:3], every[-1:], every):
                    on, stamps = commands(arch, f'-DCUTEAFD_FITQ_A8_DECODE={";".join(named)}')
                    asked = [line for line in on if '--fitq-a8-decode' in line]
                    tags = {(family, tag) for family in named for tag in (SLOT_M, SLOT_X)}
                    self.assertEqual(len(asked), len(tags))
                    self.assertEqual({name for name, text in stamps.items() if '|fitq-a8-decode' in text},
                                     {f'exl3_{family}_k{tag}_fitq_config.stamp' for family, tag in tags})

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

    def test_glmf_fitq_configures_coordinator_and_all_spark_layouts_without_compact_companions(self):
        all_spark = [f'tp{world}-rank{rank}' for world in range(1, 9) for rank in range(world)]
        for architecture, layouts in (
            ('120', ['rtx-tp1', 'rtx-tp2']),
            ('121', all_spark),
        ):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness(architecture))
                result = self.cmake(root, build, [f'-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k{SLOT_X}-fitq'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                command = next(line for line in rules.splitlines() if 'package_exl3_aot.py build' in line)
                self.assertIn('--geometry glmf', command)
                self.assertIn(f'--bits {BITS_X} --codebook fitq', command)
                self.assertIn('--require-layout ' + ','.join(layouts), command)
                self.assertNotIn('--compact-companions', command)
                self.assertIn(f'exl3-glmf-k{SLOT_X}-fitq/manifest.json', rules)
                stamp = (build / f'exl3_glmf_k{SLOT_X}_fitq_config.stamp').read_text()
                self.assertTrue(stamp.endswith('|codebook=fitq|fitq_abi=1\n'))
        # Explicit Spark counts: any world 1..8 configures its EP x TP profile cleanly; outside 1..8 fails.
        for counts, layouts, profiles in (
            ('glmf:exl3=4', [f'tp4-rank{rank}' for rank in range(4)], ['tp4-width512']),
            ('glmf=2;glmf=8', [f'tp{w}-rank{r}' for w in (2, 8) for r in range(w)], ['tp2-width1024', 'tp8-width256']),
            ('glmf:fitq=3;glmf:fitq=5;glmf:fitq=6;glmf:fitq=7',
             [f'tp{w}-rank{r}' for w in (3, 5, 6, 7) for r in range(w)],
             ['tp3-width2048', 'tp5-width2048', 'tp6-width1024', 'tp7-width2048']),
        ):
            with self.subTest(counts=counts), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(root, build, [f'-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k{SLOT_X}-fitq',
                                                  f'-DCUTEAFD_GENERIC_SPARK_COUNTS={counts}'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                ninja = (build / 'build.ninja').read_text()
                self.assertIn('--require-layout ' + ','.join(layouts), ninja)
                for profile in profiles:
                    self.assertIn(f'--profile {profile}', ninja)
        for counts in ('glmf:fitq=0', 'glmf:fitq=9'):
            with self.subTest(counts=counts), tempfile.TemporaryDirectory() as temporary:
                (Path(temporary) / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(Path(temporary), Path(temporary) / 'build', [
                    f'-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k{SLOT_X}-fitq', f'-DCUTEAFD_GENERIC_SPARK_COUNTS={counts}'])
                self.assertNotEqual(result.returncode, 0, counts)
                self.assertIn('FITQ 2.0 Spark layouts require 1..8 Sparks', ' '.join(result.stderr.split()))

    def test_fitq_counts_leave_the_other_packages_of_a_release_alone(self):
        # A release names every world of a family. Its compact-storage packages take them all, and
        # its FITQ package only its own entries.
        families = f'glmf:exl3-k34;glmf:exl3-k{SLOT_X}-fitq'
        shared = 'glmf=3;glmf=6;glmf:exl3=2;glmf:exl3=7;qwen4moe:fitq=1'

        def commands(families, counts):
            with tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(root, build, [f'-DCUTEAFD_EXPERT_FAMILIES={families}',
                                                  f'-DCUTEAFD_GENERIC_SPARK_COUNTS={counts}'])
                rules = (build / 'build.ninja').read_text() if not result.returncode else ''
                return result, [line.replace(temporary, '') for line in rules.splitlines()
                                if 'package_exl3_aot.py build' in line]

        _, (alone,) = commands('glmf:exl3-k34', shared)
        result, both = commands(families, shared + ';glmf:fitq=2;glmf:fitq=3;glmf:fitq=5')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        fitq, = [line for line in both if '--codebook fitq' in line]
        self.assertEqual([line for line in both if line != fitq], [alone])
        self.assertIn('--require-layout ' + ','.join(
            f'tp{world}-rank{rank}' for world in (2, 3, 5) for rank in range(world)), fitq)
        self.assertIn('--profile tp2-width1024 --profile tp3-width2048 --profile tp5-width2048', fitq)
        result, _ = commands(families, shared + ';glmf:fitq=9')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FITQ 2.0 Spark layouts require 1..8 Sparks', ' '.join(result.stderr.split()))

    def test_slot_packages_configure_by_class_where_a_loader_binds_them(self):
        # #1053, #1106, #1505: the tag names every code of the class; Spark defaults cover 1..8 via gcd(N, U).
        all_spark = ','.join(f'tp{w}-rank{r}' for w in range(1, 9) for r in range(w))
        for geometry, arch_layouts in (
            ('v41', (('120', 'rtx-tp1,rtx-tp2'),
                     ('121', ','.join(f'tp{w}-rank{r}' for w in range(2, 9) for r in range(w))))),
            ('qwen4moe', (('120', 'rtx-tp1,rtx-tp2'), ('121', all_spark))),
            ('glmf', (('120', 'rtx-tp1,rtx-tp2'), ('121', all_spark))),
            ('hy4f', (('120', 'rtx-tp1,rtx-tp2'), ('121', all_spark))),
            ('glm', (('120', 'rtx-tp1,rtx-tp2'), ('121', all_spark))),
        ):
            for architecture, layouts in arch_layouts:
                for slot_class, menu in package.FITQ_SLOT_CLASSES.items():
                    entry = f'{geometry}:exl3-k' + package.FITQ_SLOT_TAGS[menu] + '-fitq'
                    for a8_decode in (False, True):
                        with self.subTest(geometry=geometry, arch=architecture, codes=len(menu), a8_decode=a8_decode), \
                                tempfile.TemporaryDirectory() as temporary:
                            root, build = Path(temporary), Path(temporary) / 'build'
                            (root / 'CMakeLists.txt').write_text(harness(architecture))
                            result = self.cmake(root, build, [f'-DCUTEAFD_EXPERT_FAMILIES={entry}',
                                                              f'-DCUTEAFD_FITQ_A8_DECODE={geometry if a8_decode else ""}'])
                            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                            command, = [line for line in (build / 'build.ninja').read_text().splitlines()
                                        if 'package_exl3_aot.py build' in line]
                            self.assertIn(f'--bits {" ".join(map(str, menu))} --codebook fitq', command)
                            self.assertIn(f'--require-layout {layouts}', command)
                            self.assertEqual('--fitq-a8-decode' in command,
                                             geometry in ('glm', 'v41') or a8_decode)
                            if geometry == 'v41' and architecture == '121':
                                self.assertIn('--profile tp4-width640', command)
                                self.assertIn('--profile tp4-width512', command)
                                self.assertNotIn('--compact-companions', command)
                            self.assertEqual(slot_class == 'X', 10355 in menu)
                            self.assertIn(package.package_name(geometry, list(menu), 'fitq'), command)
        for family, tag, message in (
            ('kimik3', SLOT_M, 'expected a FITQ 2.0 slot class tag of kimik3'),
            ('glmf', 'fq1fq1p5', 'expected a FITQ 2.0 slot class tag'),
            # A tag of two codes names no package.
            ('glm', 'fq2fq3', 'expected a FITQ 2.0 slot class tag of glm'),
            ('qwen4moe', 'fq2fq3', 'expected a FITQ 2.0 slot class tag of qwen4moe'),
        ):
            result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={family}:exl3-k{tag}-fitq')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, ' '.join(result.stderr.split()))

    def test_qwen4moe_coordinator_configures_mcg_mul1_and_fitq_packages(self):
        # Qwen4-35B-A3B MC (1 RTX whole layer, 2 RTX TP2): four H128 blocks split evenly.
        entries = {"qwen4moe:exl3-k45": ("4 5", ""), "qwen4moe:exl3-k45-mul1": ("4 5", "-mul1"),
                   "qwen4moe:exl3-k23": ("2 3", ""), "qwen4moe:exl3-k23-mul1": ("2 3", "-mul1")}
        entries.update({f"qwen4moe:exl3-k{package.FITQ_SLOT_TAGS[menu]}-fitq": (" ".join(map(str, menu)), "-fitq")
                        for menu in package.FITQ_SLOT_CLASSES.values()})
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
                self.assertIn(f'exl3-qwen4moe-k{tag}{suffix}/manifest.json', rules)
        for invalid in ('qwen4moe:exl3-k45-fitq', 'qwen4moe:exl3-k34-fitq', 'glmf:exl3-k23-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)
                self.assertIn('FITQ routed experts ship', ' '.join(result.stderr.split()))
        for invalid in ('qwen4moe:exl3-k2p53', 'qwen4moe:exl3-k2p53-mul1', 'glmf:exl3-k2p53-fitq',
                        'v41_dspark:exl3-k2p53-mul1'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)
                self.assertIn('ship as v41:exl3-k2p53-mul1 only',
                              ' '.join(result.stderr.split()))
        for invalid in ('qwen4moe:exl3-k32p5-fitq', 'qwen4moe:exl3-k25-fitq', 'qwen4moe:exl3-k2.53-fitq',
                        'qwen4moe:exl3-k23q4-fitq', 'qwen4moe:exl3-k32q3-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure(f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)

    def test_mul1_decode_opt_in_only_affects_v41_backbone(self):
        for arch in ('120', '121'):
            with tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness(arch))
                for enabled in (False, True):
                    result = self.cmake(root, build, [
                        '-DCUTEAFD_EXPERT_FAMILIES=v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1',
                        *(['-DCUTEAFD_V41_MUL1_A8_DECODE=ON'] if enabled else [])])
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    commands = [line for line in (build / 'build.ninja').read_text().splitlines()
                                if 'package_exl3_aot.py build' in line]
                    self.assertTrue(commands)
                    for cmd in commands:
                        self.assertEqual('--mul1-a8-decode' in cmd, enabled and '--geometry v41 ' in cmd)
                    stamp = build / 'exl3_v41_k2p53_mul1_config.stamp'
                    self.assertEqual('|mul1-a8-decode' in stamp.read_text(), enabled)

    def test_v41_exl3_backbone_and_dspark_cmake_rules(self):
        # SM120 builds both exl3-v41-k2p53-mul1 and exl3-v41_dspark-k34-mul1.
        for arch in ('120', '120f'):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness(arch))
                result = self.cmake(root, build, [
                    '-DCUTEAFD_EXPERT_FAMILIES=v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1',
                ])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                commands = [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line]
                self.assertEqual(len(commands), 2)
                v41_cmd = next(line for line in commands if '--geometry v41 ' in line)
                self.assertIn('--bits 25 3', v41_cmd)
                self.assertIn('--codebook mul1', v41_cmd)
                self.assertIn('--require-layout rtx-tp1,rtx-tp2', v41_cmd)
                self.assertIn('exl3-v41-k2p53-mul1/manifest.json', rules)
                dspark_cmd = next(line for line in commands if '--geometry v41_dspark ' in line)
                self.assertIn('--bits 3 4', dspark_cmd)
                self.assertIn('--codebook mul1', dspark_cmd)
                self.assertIn('--require-layout rtx-tp1,rtx-tp2', dspark_cmd)
                self.assertIn('exl3-v41_dspark-k34-mul1/manifest.json', rules)
        # SM121 skips v41_dspark and builds v41 with compact companions across worlds 2..8.
        with tempfile.TemporaryDirectory() as temporary:
            root, build = Path(temporary), Path(temporary) / 'build'
            (root / 'CMakeLists.txt').write_text(harness('121'))
            result = self.cmake(root, build, [
                '-DCUTEAFD_EXPERT_FAMILIES=v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1',
            ])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            rules = (build / 'build.ninja').read_text()
            commands = [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line]
            self.assertEqual(len(commands), 1)
            self.assertIn('--geometry v41 ', commands[0])
            self.assertIn('--bits 25 3', commands[0])
            self.assertIn('--codebook mul1', commands[0])
            self.assertIn('--compact-companions', commands[0])
            self.assertIn('--profile tp2-width1152', commands[0])
            self.assertNotIn('v41_dspark', rules)
        # Explicit Spark count narrows v41:exl3 cleanly (Mia MIN = 2 Sparks -> tp2-width1152).
        with tempfile.TemporaryDirectory() as temporary:
            root, build = Path(temporary), Path(temporary) / 'build'
            (root / 'CMakeLists.txt').write_text(harness('121'))
            result = self.cmake(root, build, [
                '-DCUTEAFD_EXPERT_FAMILIES=v41:exl3-k2p53-mul1',
                '-DCUTEAFD_GENERIC_SPARK_COUNTS=v41:exl3=2',
            ])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            rules = (build / 'build.ninja').read_text()
            commands = [line for line in rules.splitlines() if 'package_exl3_aot.py build' in line]
            self.assertEqual(len(commands), 1)
            self.assertIn('--profile tp2-width1152', commands[0])
            self.assertIn('--require-layout tp2-rank0,tp2-rank1', commands[0])
            self.assertNotIn('--profile tp3-', commands[0])
        # The two-tier V4.1 and dSpark packages remain MUL1 only.
        for invalid in ('v41:exl3-k2p53', 'v41:exl3-k2p53-fitq', 'v41_dspark:exl3-k34', 'v41_dspark:exl3-k34-fitq'):
            with self.subTest(invalid=invalid):
                result, _ = self.configure('-DCUTEAFD_CUDA_ARCHITECTURES=120',
                                           f'-DCUTEAFD_EXPERT_FAMILIES={invalid}')
                self.assertNotEqual(result.returncode, 0, invalid)
                self.assertIn('requires -mul1', ' '.join(result.stderr.split()))

    def test_v41_dense_trellis_cmake_opt_in_is_coordinator_exl3_only(self):
        dsv4_cmake = RULES.with_name('dsv4_programs.cmake')
        cases = [
            ('coordinator_exl3', '120', 'v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1', True),
            ('coordinator_official', '120', '', False),
            ('spark_exl3', '121', 'v41:exl3-k2p53-mul1', False),
        ]
        for label, arch, families, expect_v41 in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                out = root / 'result.txt'
                (root / 'CMakeLists.txt').write_text(f'''
cmake_minimum_required(VERSION 3.24)
project(dsv4_v41_probe NONE)
set(CMAKE_CURRENT_SOURCE_DIR "{RULES.parents[2]}")
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES "{arch}")
set(CUTEAFD_ENABLE_V41_EXPERT_AOT ON)
set(CUTEAFD_ENABLE_EXL3_PACKAGES ON)
set(CUTEAFD_EXPERT_FAMILIES "{families}")
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_DSV4_DECODE_ROWS 64)
set(CUTEAFD_DSV4_PREFILL_ROWS 4096)
set(CUTEAFD_GLMF_WIDE_DECODE_ROWS 128)
set(CUTEAFD_DSV4_MAX_CONTEXT 1048576)
set(CUTEAFD_LIVE_ROW_FAMILIES "")
set(Python3_EXECUTABLE python3)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{dsv4_cmake}")
file(WRITE "{out}" "GEOM=${{CUTEAFD_PROGRAM_GEOMETRY}}\\nDENSE=${{CUTEAFD_DENSE_TRELLIS_FAMILIES}}\\n")
''')
                proc = self.cmake(root, build, [])
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                lines = dict(line.split('=', 1) for line in out.read_text().splitlines())
                if expect_v41:
                    self.assertIn('dense_trellis_k6', lines['GEOM'].split(','))
                    self.assertIn('v41', lines['DENSE'].split(';'))
                else:
                    self.assertNotIn('dense_trellis_k6', lines['GEOM'].split(','))
                    self.assertNotIn('v41', lines['DENSE'].split(';'))

    def test_dense_int8_decode_exports_come_with_qwen4_moe_only(self):
        dsv4_cmake = RULES.with_name('dsv4_programs.cmake')
        for family, option, expected in (('QWEN4_MOE', 'qwen4moe', True), ('QWEN4_MOE', '', False), ('GLMF', 'qwen4moe', False)):
            with self.subTest(family=family, option=option), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                out = root / 'result.txt'
                (root / 'CMakeLists.txt').write_text(f'''
cmake_minimum_required(VERSION 3.24)
project(dense_int8_decode_probe NONE)
set(CMAKE_CURRENT_SOURCE_DIR "{RULES.parents[2]}")
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES "120")
set(CUTEAFD_ENABLE_{family}_AOT ON)
set(CUTEAFD_ENABLE_EXL3_PACKAGES ON)
set(CUTEAFD_FITQ_A8_DECODE "{option}")
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_DSV4_DECODE_ROWS 64)
set(CUTEAFD_DSV4_PREFILL_ROWS 4096)
set(CUTEAFD_GLMF_WIDE_DECODE_ROWS 128)
set(CUTEAFD_DSV4_MAX_CONTEXT 1048576)
set(CUTEAFD_LIVE_ROW_FAMILIES "")
set(Python3_EXECUTABLE python3)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{dsv4_cmake}")
file(WRITE "{out}" "${{CUTEAFD_DENSE_TRELLIS_FAMILIES}}\\n${{CUTEAFD_DSV4_EXPORT_ARGS}}\\n")
''')
                proc = self.cmake(root, build, [])
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                families, args = out.read_text().splitlines()
                self.assertEqual(families.split(';'), [family.lower().replace('_', '')])
                self.assertEqual('--fitq-a8-decode' in args.split(';'), expected)

    def test_the_int8_decode_exports_are_on_by_default_for_every_fitq_family(self):
        lists = (RULES.parents[2] / 'CMakeLists.txt').read_text()
        block, = re.findall(r'^set\(CUTEAFD_FITQ_A8_DECODE .*?^endforeach\(\)\n', lists, flags=re.S | re.M)
        default_all = 'qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33;v41_fitq'
        for option, value in (([], default_all), (['-DCUTEAFD_FITQ_A8_DECODE='], ''), (['-DCUTEAFD_FITQ_A8_DECODE=ON'], None),
                              (['-DCUTEAFD_FITQ_A8_DECODE=qwen4moe;glmf'], 'qwen4moe;glmf'),
                              (['-DCUTEAFD_FITQ_A8_DECODE=qwen4moe;glm'], None)):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.24)\nproject(probe NONE)\n' + block
                                                     + 'file(WRITE "${CMAKE_BINARY_DIR}/value" "${CUTEAFD_FITQ_A8_DECODE}")\n')
                result = self.cmake(root, root / 'build', option)
                self.assertEqual(result.returncode == 0, value is not None, result.stderr)
                if value is not None:
                    self.assertEqual((root / 'build/value').read_text(), value)

    def test_extra_dense_fitq_codes_follow_supported_family_switches(self):
        lists = (RULES.parents[2] / 'CMakeLists.txt').read_text()
        block, = re.findall(r'^set\(CUTEAFD_FITQ_DENSE_CODES .*?^endif\(\)\n', lists, flags=re.S | re.M)
        dsv4_rules = RULES.parent / 'dsv4_programs.cmake'

        def configure(family, option):
            with tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(f'''
cmake_minimum_required(VERSION 3.24)
project(dense_codes_probe NONE)
set(CUTEAFD_LIVE_ROW_FAMILIES ling33)
set(CUTEAFD_ENABLE_{family}_AOT ON)
{block}
set(CMAKE_CURRENT_SOURCE_DIR "{RULES.parents[2]}")
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES "120")
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(Python3_EXECUTABLE python3)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{dsv4_rules}")
''')
                result = self.cmake(root, build, option)
                stamp = build / 'dsv4_programs.stamp'
                return result.returncode, ' '.join(result.stderr.split()), stamp.read_text() if stamp.is_file() else ''

        for family in ('HY4F', 'GLMF', 'GLM54', 'LING33', 'QWEN4_MOE', 'NEMOCHONK', 'MUSE_GLIMMER'):
            code, stderr, default = configure(family, [])
            self.assertEqual(code, 0, stderr)
            self.assertNotIn('--fitq-dense-codes', default)
            self.assertEqual(configure(family, ['-DCUTEAFD_FITQ_DENSE_CODES='])[2], default)
            all_codes = 'fq0p5;fq0p75;fq1;fq1p25;fq1p5;fq1p75;fq2;fq2p5;fq3;fq3p5;fq4;fq4p5;fq5;fq5p5'
            code, stderr, stamp = configure(family, [f'-DCUTEAFD_FITQ_DENSE_CODES={all_codes}'])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stamp.replace(';--fitq-dense-codes;' + all_codes.replace(';', ','), ''), default)
            self.assertNotEqual(stamp, default)
        for family, option, message in (('HY4F', 'fq5p5;fq0p25', 'names fq0p25; it takes fq0p5;fq0p75;fq1;fq1p25;fq1p5;fq1p75;fq2;fq2p5;fq3;fq3p5'),
                                        ('GLM54', 'fq6', 'names fq6'),
                                        # No dense family at all.
                                        ('DSV4', 'fq5', 'needs CUTEAFD_ENABLE_HY4F_AOT, CUTEAFD_ENABLE_GLMF_AOT, CUTEAFD_ENABLE_GLM54_AOT, CUTEAFD_ENABLE_LING33_AOT')):
            code, stderr, _ = configure(family, [f'-DCUTEAFD_FITQ_DENSE_CODES={option}'])
            self.assertNotEqual(code, 0)
            self.assertIn(message, stderr)

    def test_nemochonk_fitq2_opt_in_cmake_gate_and_even_spark_worlds(self):
        # SM120 coordinator refuses nemochonk_*:exl3-* unless CUTEAFD_ENABLE_NEMOCHONK_AOT=ON.
        for geom in ('nemochonk_flash', 'nemochonk_nano'):
            with self.subTest(gate_off=geom), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('120'))
                result = self.cmake(root, build, [
                    f'-DCUTEAFD_EXPERT_FAMILIES={geom}:exl3-k{SLOT_M}-fitq',
                ])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('CUTEAFD_ENABLE_NEMOCHONK_AOT=ON', ' '.join(result.stderr.split()))

        # SM120 coordinator with CUTEAFD_ENABLE_NEMOCHONK_AOT=ON configures FITQ 2.0 Format 3.
        for geom in ('nemochonk_flash', 'nemochonk_nano'):
            with self.subTest(sm120=geom), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('120'))
                result = self.cmake(root, build, [
                    '-DCUTEAFD_ENABLE_NEMOCHONK_AOT=ON',
                    f'-DCUTEAFD_EXPERT_FAMILIES={geom}:exl3-k{SLOT_M}-fitq',
                ])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                cmd = next(line for line in rules.splitlines() if 'package_exl3_aot.py build' in line)
                self.assertIn(f'--geometry {geom}', cmd)
                self.assertIn(f'--bits {BITS_M} --codebook fitq', cmd)
                self.assertIn('--require-layout rtx-tp1,rtx-tp2', cmd)
                self.assertIn(f'exl3-{geom}-k{SLOT_M}-fitq/manifest.json', rules)
                stamp = (build / f'exl3_{geom}_k{SLOT_M}_fitq_config.stamp').read_text()
                self.assertTrue(stamp.endswith('|codebook=fitq|fitq_abi=1\n'))

        # SM121 Spark covers 1..8 via gcd(N, U) by default, omits --compact-companions,
        # honors explicit odd/even worlds (e.g. 3 -> EP3xTP1 full width), and refuses out-of-range counts.
        for geom, odd_world, odd_width, narrow_world, narrow_width in (
            ('nemochonk_flash', 3, 7168, 2, 3584),
            ('nemochonk_nano', 3, 4096, 2, 2048),
        ):
            with self.subTest(sm121_default=geom), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(root, build, [
                    f'-DCUTEAFD_EXPERT_FAMILIES={geom}:exl3-k{SLOT_M}-fitq',
                ])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                cmd = next(line for line in rules.splitlines() if 'package_exl3_aot.py build' in line)
                expected_layouts = [f'tp{w}-rank{r}' for w in range(1, 9) for r in range(w)]
                self.assertIn('--require-layout ' + ','.join(expected_layouts), cmd)
                self.assertNotIn('--compact-companions', cmd)
                self.assertNotIn('--fitq-srow-bytes', cmd)

            with self.subTest(sm121_narrow=geom), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(root, build, [
                    f'-DCUTEAFD_EXPERT_FAMILIES={geom}:exl3-k{SLOT_M}-fitq',
                    f'-DCUTEAFD_GENERIC_SPARK_COUNTS={geom}:fitq={narrow_world};{geom}:fitq={odd_world}',
                ])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                cmd = next(line for line in rules.splitlines() if 'package_exl3_aot.py build' in line)
                self.assertIn(f'--profile tp{narrow_world}-width{narrow_width}', cmd)
                self.assertIn(f'--profile tp{odd_world}-width{odd_width}', cmd)
                self.assertIn(f'--require-layout tp{narrow_world}-rank0,tp{narrow_world}-rank1,tp{odd_world}-rank0,tp{odd_world}-rank1,tp{odd_world}-rank2', cmd)

            with self.subTest(sm121_bad=geom), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(harness('121'))
                result = self.cmake(root, build, [
                    f'-DCUTEAFD_EXPERT_FAMILIES={geom}:exl3-k{SLOT_M}-fitq',
                    f'-DCUTEAFD_GENERIC_SPARK_COUNTS={geom}:fitq=9',
                ])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('1..8 Sparks', ' '.join(result.stderr.split()))

    def test_muse_glimmer_aot_uses_fitq_abi(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, build = Path(temporary), Path(temporary) / 'build'
            (root / 'CMakeLists.txt').write_text(harness('120'))
            base = ['-DCUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON', f'-DCUTEAFD_EXPERT_FAMILIES=glmf:exl3-k{SLOT_X}-fitq']
            default = self.cmake(root, build, base)
            self.assertEqual(default.returncode, 0, default.stdout + default.stderr)
            self.assertIn('|fitq_abi=1', (build / f'exl3_glmf_k{SLOT_X}_fitq_config.stamp').read_text())

    def test_fitq_a8_decode_accepts_glimmer_dense_family_token(self):
        dsv4_rules = RULES.parent / 'dsv4_programs.cmake'
        script = f'''
cmake_minimum_required(VERSION 3.24)
project(dsv4_glimmer_a8 NONE)
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES 120 CACHE STRING "test architecture")
set(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT ON CACHE BOOL "")
set(CUTEAFD_ENABLE_QWEN4_MOE_AOT ON CACHE BOOL "")
set(CUTEAFD_ENABLE_DSV4_AOT ON CACHE BOOL "")
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF CACHE STRING "")
set(CUTEAFD_FITQ_A8_DECODE "qwen4moe;glimmer" CACHE STRING "")
set(Python3_EXECUTABLE python3)
set(CUTEAFD_SPARKINFER_EXPORT_INPUTS "")
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{RULES.parents[2]}")
include("{dsv4_rules}")
'''
        for raw, expect_flag, expect_fams in (
            ('', False, None),
            ('qwen4moe', True, 'qwen4moe'),
            ('glimmer', True, 'glimmer'),
            ('qwen4moe;glimmer', True, 'qwen4moe,glimmer'),
        ):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(script)
                result = self.cmake(root, build, [f'-DCUTEAFD_FITQ_A8_DECODE={raw}'])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                cmd = next(line for line in rules.splitlines()
                           if 'COMMAND =' in line and 'export_b12x_dsv4_aot.py' in line)
                self.assertEqual('--fitq-a8-decode' in cmd, expect_flag, cmd)
                if expect_fams is None:
                    self.assertNotIn('--fitq-a8-decode-families', cmd)
                else:
                    self.assertIn(f'--fitq-a8-decode-families {expect_fams}', cmd)
                stamp = (build / 'dsv4_programs.stamp').read_text()
                self.assertEqual('--fitq-a8-decode' in stamp, expect_flag, stamp)
                if expect_fams is None:
                    self.assertNotIn('--fitq-a8-decode-families', stamp)
                else:
                    self.assertIn(f'--fitq-a8-decode-families;{expect_fams}', stamp)

    def test_glm54_switch_builds_only_its_own_programs(self):
        dsv4_rules = RULES.parent / 'dsv4_programs.cmake'
        script = f'''
cmake_minimum_required(VERSION 3.24)
project(dsv4_glm54 NONE)
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES 120 CACHE STRING "test architecture")
set(CUTEAFD_GLM_GEOMETRIES "glm;glm2" CACHE STRING "")
set(CUTEAFD_CONTEXT_SPLIT_AOT ON CACHE STRING "")
set(CUTEAFD_FITQ_A8_DECODE "qwen4moe;glm54" CACHE STRING "")
set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;glm;glm54" CACHE STRING "")
file(GLOB CUTEAFD_LIVE_PROGRAM_MODULES "{RULES.parents[3]}/python/tools/aot/live_programs/*.py")
set(Python3_EXECUTABLE python3)
set(CUTEAFD_SPARKINFER_EXPORT_INPUTS "")
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{RULES.parents[2]}")
include("{dsv4_rules}")
'''

        def arguments(*switches, code=0):
            with tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(script)
                result = self.cmake(root, build, [f'-DCUTEAFD_ENABLE_{name}_AOT=ON' for name in switches]
                                    + ([] if code == 0 else ['-DCUTEAFD_CONTEXT_SPLIT_AOT=ONLY']))
                self.assertEqual(result.returncode != 0, code != 0, result.stdout + result.stderr)
                return result.stderr if code else (build / 'dsv4_programs.stamp').read_text()

        alone = arguments('GLM54')
        self.assertIn('--geometry;glm54,glm54_tp2,dense_trellis_k6,expert_reply;', alone)
        self.assertIn('--context-split;on', alone)
        self.assertIn('--live-rows;glm54;', alone)
        self.assertIn('--dense-trellis-families;glm54;', alone)
        self.assertIn('--fitq-a8-decode-families;glm54', alone)
        both = arguments('GLM', 'GLM54')
        self.assertEqual(both.count('dense_trellis_k6'), 1)
        self.assertIn('--dense-trellis-families;glm,glm54;', both)
        self.assertNotIn('glm54', arguments('GLM', 'GLMF'))
        self.assertIn('GLM 5.4 programs cannot be exported with context-split ONLY',
                      arguments('GLM', 'GLM54', code=1))

    def test_fitq_a8_decode_accepts_nemochonk_dense_and_variant_tokens(self):
        # CMakeLists.txt accepts nemochonk alongside nemochonk_nano/nemochonk_flash while keeping default qwen4moe.
        lists = (RULES.parents[2] / 'CMakeLists.txt').read_text()
        block, = re.findall(r'^set\(CUTEAFD_FITQ_A8_DECODE .*?^endforeach\(\)\n', lists, flags=re.S | re.M)
        for token in ('nemochonk', 'nemochonk_nano', 'nemochonk_flash', 'qwen4moe;nemochonk', 'hy4f'):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'CMakeLists.txt').write_text(
                    'cmake_minimum_required(VERSION 3.24)\nproject(probe NONE)\n' + block
                    + 'file(WRITE "${CMAKE_BINARY_DIR}/value" "${CUTEAFD_FITQ_A8_DECODE}")\n'
                )
                result = self.cmake(root, root / 'build', [f'-DCUTEAFD_FITQ_A8_DECODE={token}'])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((root / 'build/value').read_text(), token)

        # dsv4_programs.cmake activates dense --fitq-a8-decode-families nemochonk for any of
        # nemochonk, nemochonk_nano, or nemochonk_flash when CUTEAFD_ENABLE_NEMOCHONK_AOT=ON,
        # without adding --live-rows nemochonk on dense-only builds (Part 1 exports exact-row only).
        dsv4_rules = RULES.parent / 'dsv4_programs.cmake'
        script = f'''
cmake_minimum_required(VERSION 3.24)
project(dsv4_nemochonk_a8 NONE)
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES 120 CACHE STRING "test architecture")
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON CACHE BOOL "")
set(CUTEAFD_ENABLE_GLMF_AOT ON CACHE BOOL "")
set(CUTEAFD_ENABLE_HY4F_AOT ON CACHE BOOL "")
set(CUTEAFD_ENABLE_QWEN4_MOE_AOT ON CACHE BOOL "")
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF CACHE STRING "")
set(CUTEAFD_FITQ_A8_DECODE "qwen4moe" CACHE STRING "")
set(CUTEAFD_LIVE_ROW_FAMILIES "" CACHE STRING "")
set(Python3_EXECUTABLE python3)
set(CUTEAFD_SPARKINFER_EXPORT_INPUTS "")
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{RULES.parents[2]}")
include("{dsv4_rules}")
'''
        for raw, live_raw, expect_flag, expect_fams in (
            ('', '', False, None),
            ('qwen4moe', '', True, 'qwen4moe'),
            ('glmf', '', True, 'glmf'),
            ('hy4f', 'hy4f', True, 'hy4f'),
            ('qwen4moe;glmf;nemochonk', '', True, 'qwen4moe,glmf,nemochonk'),
            ('nemochonk', '', True, 'nemochonk'),
            ('nemochonk_nano', '', True, 'nemochonk'),
            ('nemochonk_flash', 'nemochonk', True, 'nemochonk'),
            ('qwen4moe;nemochonk_flash', 'nemochonk', True, 'qwen4moe,nemochonk'),
        ):
            with self.subTest(raw=raw, live_raw=live_raw), tempfile.TemporaryDirectory() as temporary:
                root, build = Path(temporary), Path(temporary) / 'build'
                (root / 'CMakeLists.txt').write_text(script)
                result = self.cmake(root, build, [
                    f'-DCUTEAFD_FITQ_A8_DECODE={raw}',
                    f'-DCUTEAFD_LIVE_ROW_FAMILIES={live_raw}',
                ])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rules = (build / 'build.ninja').read_text()
                cmd = next(line for line in rules.splitlines()
                           if 'COMMAND =' in line and 'export_b12x_dsv4_aot.py' in line)
                self.assertEqual('--fitq-a8-decode' in cmd, expect_flag, cmd)
                if expect_fams is None:
                    self.assertNotIn('--fitq-a8-decode-families', cmd)
                else:
                    self.assertIn(f'--fitq-a8-decode-families {expect_fams}', cmd)
                self.assertNotIn('--live-rows nemochonk', cmd)

    def test_fitq_ragged_cmake_option_validation_and_exl3_flag(self):
        # 1. CMakeLists.txt defaults CUTEAFD_FITQ_RAGGED to empty, accepts FITQ slot geometries,
        #    and fails closed on unknown tokens.
        lists = (RULES.parents[2] / 'CMakeLists.txt').read_text()
        block, = re.findall(r'^set\(CUTEAFD_FITQ_RAGGED .*?^endforeach\(\)\n', lists, flags=re.S | re.M)
        for token, ok in (
            ('', True),
            ('nemochonk_flash', True),
            ('nemochonk_nano;nemochonk_flash', True),
            ('glmf;qwen4moe', True),
            ('bogus_geom', False),
            ('nemochonk_flash;bogus_geom', False),
        ):
            with self.subTest(validate=token), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'CMakeLists.txt').write_text(
                    'cmake_minimum_required(VERSION 3.24)\nproject(probe NONE)\n' + block
                    + 'file(WRITE "${CMAKE_BINARY_DIR}/value" "${CUTEAFD_FITQ_RAGGED}")\n'
                )
                result = self.cmake(root, root / 'build', [f'-DCUTEAFD_FITQ_RAGGED={token}'])
                self.assertEqual(result.returncode == 0, ok, result.stderr)
                if ok:
                    self.assertEqual((root / 'build/value').read_text(), token)

        # 2. exl3.cmake emits --fitq-ragged and |fitq-ragged ONLY on matching -fitq targets.
        for architecture in ('120', '121'):
            for ragged_opt, expect_nemochonk, expect_glmf in (
                ('', False, False),
                ('nemochonk_flash', True, False),
                ('nemochonk_flash;glmf', True, True),
            ):
                with self.subTest(arch=architecture, ragged=ragged_opt), tempfile.TemporaryDirectory() as temporary:
                    root, build = Path(temporary), Path(temporary) / 'build'
                    (root / 'CMakeLists.txt').write_text(harness(architecture))
                    families = [
                        f'nemochonk_flash:exl3-k{SLOT_M}-fitq',
                        f'glmf:exl3-k{SLOT_M}-fitq',
                        'glmf:exl3-k34',
                    ]
                    result = self.cmake(root, build, [
                        '-DCUTEAFD_ENABLE_NEMOCHONK_AOT=ON',
                        '-DCUTEAFD_EXPERT_FAMILIES=' + ';'.join(families),
                        f'-DCUTEAFD_FITQ_RAGGED={ragged_opt}',
                    ])
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    rules = (build / 'build.ninja').read_text().splitlines()
                    nc_cmd = next(l for l in rules if 'COMMAND =' in l and '--geometry nemochonk_flash' in l)
                    glmf_fitq_cmd = next(
                        l for l in rules if 'COMMAND =' in l and '--geometry glmf' in l and '--codebook fitq' in l
                    )
                    glmf_plain_cmd = next(
                        l for l in rules if 'COMMAND =' in l and '--geometry glmf' in l and '--codebook fitq' not in l
                    )
                    self.assertEqual('--fitq-ragged' in nc_cmd, expect_nemochonk, nc_cmd)
                    self.assertEqual('--fitq-ragged' in glmf_fitq_cmd, expect_glmf, glmf_fitq_cmd)
                    self.assertNotIn('--fitq-ragged', glmf_plain_cmd)

                    nc_stamp = next(build.glob('exl3_nemochonk_flash*fitq*.stamp')).read_text()
                    glmf_stamp = next(build.glob('exl3_glmf*fitq*.stamp')).read_text()
                    self.assertEqual('|fitq-ragged' in nc_stamp, expect_nemochonk, nc_stamp)
                    self.assertEqual('|fitq-ragged' in glmf_stamp, expect_glmf, glmf_stamp)


if __name__ == '__main__':
    unittest.main()
