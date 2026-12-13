"""Cargo's linker script: LLD from the toolchain, then PATH, else a message and cc."""
import os
from pathlib import Path
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / '.cargo/link-with-lld.sh'


def tool(path, text='#!/bin/sh\nexit 0\n'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def link(tmp_path, *args):
    """Run the script with a cc that prints its arguments; only tmp_path's tools are on PATH."""
    tool(tmp_path / 'bin/cc', '#!/bin/sh\nprintf "%s\\n" "$@"\n')
    result = subprocess.run(['/bin/sh', str(SCRIPT), *args], capture_output=True, text=True, check=True,
                            env={'PATH': f'{tmp_path}/toolchain:{tmp_path}/bin'})
    return result.stdout.splitlines(), result.stderr


def test_cargo_uses_the_script_on_linux():
    config = tomllib.loads((ROOT / '.cargo/config.toml').read_text())
    assert config == {'target': {'cfg(target_os = "linux")': {'linker': '.cargo/link-with-lld.sh'}}}
    assert os.access(SCRIPT, os.X_OK)


def test_the_toolchains_lld_comes_first(tmp_path):
    tool(tmp_path / 'toolchain/rust-lld')
    tool(tmp_path / 'toolchain/gcc-ld/ld.lld')
    tool(tmp_path / 'bin/ld.lld')
    assert link(tmp_path, 'a b.o', '-o', 'x') == (
        ['-fuse-ld=lld', f'-B{tmp_path}/toolchain/gcc-ld', 'a b.o', '-o', 'x'], '')


def test_lld_on_path_is_used_when_the_toolchain_has_none(tmp_path):
    tool(tmp_path / 'bin/ld.lld')
    assert link(tmp_path, 'a.o') == (['-fuse-ld=lld', 'a.o'], '')


def test_a_linker_the_toolchain_chose_is_left_alone(tmp_path):
    tool(tmp_path / 'bin/ld.lld')
    assert link(tmp_path, 'a.o', '-fuse-ld=lld', '-B/x') == (['a.o', '-fuse-ld=lld', '-B/x'], '')


def test_a_missing_lld_is_reported_and_still_links(tmp_path):
    arguments, message = link(tmp_path, 'a.o')
    assert arguments == ['a.o'] and 'no LLD' in message
