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


def link(tmp_path, *args, toolchain_dir='toolchain', cc_text='#!/bin/sh\nprintf "%s\\n" "$@"\n', check=True):
    """Run the script with a fake cc; only tmp_path's tools are on PATH."""
    tool(tmp_path / 'bin/cc', cc_text)
    result = subprocess.run(['/bin/sh', str(SCRIPT), *args], capture_output=True, text=True, check=check,
                            env={'PATH': f'{tmp_path}/{toolchain_dir}:{tmp_path}/bin'})
    return result


def link_args(tmp_path, *args, toolchain_dir='toolchain'):
    result = link(tmp_path, *args, toolchain_dir=toolchain_dir)
    return result.stdout.splitlines(), result.stderr


def test_cargo_uses_the_script_on_linux():
    config = tomllib.loads((ROOT / '.cargo/config.toml').read_text())
    assert config == {'target': {'cfg(target_os = "linux")': {'linker': '.cargo/link-with-lld.sh'}}}
    assert os.access(SCRIPT, os.X_OK)


def test_the_toolchains_lld_comes_first(tmp_path):
    tool(tmp_path / 'toolchain/rust-lld')
    tool(tmp_path / 'toolchain/gcc-ld/ld.lld')
    tool(tmp_path / 'bin/ld.lld')
    assert link_args(tmp_path, 'a b.o', '-o', 'x') == (
        ['-fuse-ld=lld', f'-B{tmp_path}/toolchain/gcc-ld', 'a b.o', '-o', 'x'], '')


def test_toolchain_path_and_flags_with_spaces_stay_intact(tmp_path):
    tool(tmp_path / 'rust toolchain/rust-lld')
    tool(tmp_path / 'rust toolchain/gcc-ld/ld.lld')
    assert link_args(tmp_path, '-Wl,-rpath,/dir with space', 'my obj.o', '-o', 'out bin',
                     toolchain_dir='rust toolchain') == (
        ['-fuse-ld=lld', f'-B{tmp_path}/rust toolchain/gcc-ld',
         '-Wl,-rpath,/dir with space', 'my obj.o', '-o', 'out bin'], '')


def test_lld_on_path_is_used_when_the_toolchain_has_none(tmp_path):
    tool(tmp_path / 'bin/ld.lld')
    assert link_args(tmp_path, 'a.o') == (['-fuse-ld=lld', 'a.o'], '')


def test_rust_lld_without_gcc_ld_file_falls_through_to_path_lld(tmp_path):
    tool(tmp_path / 'toolchain/rust-lld')
    (tmp_path / 'toolchain/gcc-ld/ld.lld').mkdir(parents=True)
    tool(tmp_path / 'bin/ld.lld')
    assert link_args(tmp_path, 'a.o') == (['-fuse-ld=lld', 'a.o'], '')


def test_a_linker_the_toolchain_chose_is_left_alone(tmp_path):
    tool(tmp_path / 'bin/ld.lld')
    assert link_args(tmp_path, 'a.o', '-fuse-ld=lld', '-B/x') == (['a.o', '-fuse-ld=lld', '-B/x'], '')


def test_explicit_ld_path_or_bfd_is_left_alone_without_warning(tmp_path):
    assert link_args(tmp_path, 'a.o', '-fuse-ld=bfd') == (['a.o', '-fuse-ld=bfd'], '')
    assert link_args(tmp_path, 'a.o', '--ld-path=/usr/bin/ld.mold') == (
        ['a.o', '--ld-path=/usr/bin/ld.mold'], '')


def test_a_missing_lld_is_reported_and_still_links(tmp_path):
    arguments, message = link_args(tmp_path, 'a.o')
    assert arguments == ['a.o'] and 'no LLD' in message


def test_cc_exit_code_is_propagated(tmp_path):
    tool(tmp_path / 'bin/ld.lld')
    lld_res = link(tmp_path, 'a.o', cc_text='#!/bin/sh\nexit 17\n', check=False)
    assert lld_res.returncode == 17 and lld_res.stderr == ''
    (tmp_path / 'bin/ld.lld').unlink()
    fallback_res = link(tmp_path, 'a.o', cc_text='#!/bin/sh\nexit 23\n', check=False)
    assert fallback_res.returncode == 23 and 'no LLD' in fallback_res.stderr
