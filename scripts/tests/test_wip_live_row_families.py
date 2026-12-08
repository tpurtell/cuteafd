"""CUTEAFD_WIP_LIVE_ROW_FAMILIES: wip.sh forwarding, build and slot keys, CMake list (CPU only)."""
from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from test_exlr8_aot_scope import build_key_lines
from test_wip_family_aot import config_file, dry_run

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'scripts/build/build-wip-artifacts.sh'


def build_value(env):
    """build-wip-artifacts.sh's resolved CMake list for an environment (exit code, value or error)."""
    text = BUILD.read_text()
    start = text.index('live_row_families="${CUTEAFD_WIP_LIVE_ROW_FAMILIES-glmf,minimax,dsv4,glm,ml4,qwen4,qwen4moe}"')
    block = text[start:text.index('lfm3_aot=', start)]
    result = subprocess.run(['bash', '-c', block + 'printf "%s" "$live_row_families"'],
                            env={'PATH': '/usr/bin:/bin', **env}, capture_output=True, text=True)
    return result.returncode, result.stdout or result.stderr


def cmake_call():
    text = BUILD.read_text()
    cmake = text[text.index('\ncmake \\\n'):]
    return cmake[:cmake.index('\n', cmake.index('-DCUTEAFD_CUDA_ARCHITECTURES'))]


def test_default_is_the_qualified_families_and_always_explicit():
    assert build_value({}) == (0, 'glmf;minimax;dsv4;glm;ml4;qwen4;qwen4moe')
    # Explicit on every build, so a reused tree's CMake cache never keeps an earlier list.
    assert cmake_call().count('-DCUTEAFD_LIVE_ROW_FAMILIES="$live_row_families"') == 1
    # The CMake default the WIP default mirrors.
    assert 'set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;minimax;dsv4;glm;ml4;qwen4;qwen4moe" CACHE STRING' in (ROOT / 'native/CMakeLists.txt').read_text()


def test_set_list_reaches_cmake_with_commas_as_list_separators():
    assert build_value({'CUTEAFD_WIP_LIVE_ROW_FAMILIES': 'glmf,dsv4'}) == (0, 'glmf;dsv4')
    assert build_value({'CUTEAFD_WIP_LIVE_ROW_FAMILIES': 'glmf;dsv4'}) == (0, 'glmf;dsv4')
    assert build_value({'CUTEAFD_WIP_LIVE_ROW_FAMILIES': 'dsv4'}) == (0, 'dsv4')
    assert build_value({'CUTEAFD_WIP_LIVE_ROW_FAMILIES': ''}) == (0, '')


@pytest.mark.parametrize('value', ['glmf dsv4', 'glmf,', 'GLMF', 'glmf,,dsv4', '$(id)'])
def test_build_rejects_malformed_lists(value):
    code, message = build_value({'CUTEAFD_WIP_LIVE_ROW_FAMILIES': value})
    assert code == 2 and 'CUTEAFD_WIP_LIVE_ROW_FAMILIES must be a comma-separated list' in message


def test_slot_key_changes_only_when_set():
    base = {'PATH': '/usr/bin:/bin', 'CUTEAFD_WIP_GLMF_AOT': 'ON'}
    unset = build_key_lines(base)
    assert 'LIVE_ROW' not in unset
    on = build_key_lines({**base, 'CUTEAFD_WIP_LIVE_ROW_FAMILIES': 'glmf,dsv4'})
    assert on != unset and on.endswith('CUTEAFD_WIP_LIVE_ROW_FAMILIES=glmf,dsv4\n')
    assert build_key_lines({**base, 'CUTEAFD_WIP_LIVE_ROW_FAMILIES': 'glmf'}) not in (unset, on)


def test_wip_forwards_to_the_coordinator_leg_only_when_set():
    wip = (ROOT / 'wip.sh').read_text()
    coordinator = wip.split('build_coordinator() {', 1)[1].split('build_expert() (', 1)[0]
    expert = wip.split('build_expert() (', 1)[1].split('\n)\n', 1)[0]
    assert coordinator.count('${wip_live_row_env[@]+"${wip_live_row_env[@]}"}') == 1
    assert 'LIVE_ROW' not in expert
    assert 'wip_live_row_env=()\nif [[ -v CUTEAFD_WIP_LIVE_ROW_FAMILIES ]]; then' in wip
    # The native cache key takes every forwarded CUTEAFD_WIP_* and does not exclude this one.
    build = BUILD.read_text()
    block = build[build.index('wip_native_key() {'):build.index('\n}\n', build.index('wip_native_key() {'))]
    assert "grep -E '^CUTEAFD_WIP_[A-Z0-9_]+='" in block and 'LIVE_ROW' not in block


def test_wip_dry_run_reports_validates_and_documents(tmp_path):
    path = config_file(tmp_path, 'glm5', 'GLM-5.3-FP8', 4)
    assert 'Live-row families: <default glmf,minimax,dsv4,glm,ml4,qwen4,qwen4moe>' in dry_run(tmp_path, path)
    assert 'Live-row families: glmf,dsv4' in dry_run(tmp_path, path, {'CUTEAFD_WIP_LIVE_ROW_FAMILIES': 'glmf,dsv4'})
    with pytest.raises(AssertionError, match='CUTEAFD_WIP_LIVE_ROW_FAMILIES must be a comma-separated list'):
        dry_run(tmp_path, path, {'CUTEAFD_WIP_LIVE_ROW_FAMILIES': 'glmf dsv4'})
    assert 'CUTEAFD_WIP_LIVE_ROW_FAMILIES=glmf,dsv4 (comma-separated)' in (ROOT / 'wip.sh').read_text()
