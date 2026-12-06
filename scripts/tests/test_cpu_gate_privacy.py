"""cpu-gate's inherited settings and shared output (#122). Every value here is made up.

Most tests run the real gate in a throwaway repository with fake settings. A leak test
first runs an unprotected copy and fails unless that copy leaks: pytest shortens long
values, so finding nothing in the protected copy proves nothing alone. Checks report
only where a value was found, never the value.
"""
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/lib'))
import gate_privacy as privacy  # noqa: E402

LOADER = importlib.machinery.SourceFileLoader('cpu_gate_privacy_subject', str(ROOT / 'scripts/dev/cpu-gate'))
SPEC = importlib.util.spec_from_loader('cpu_gate_privacy_subject', LOADER)
gate = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(gate)

# First in the environment, so a shortened dict still shows the first one.
FAKE_SETTINGS = {
    'AAA_FIRST_TOKEN': 'FAKE_SECRET_VALUE_122',
    'FAVOURITE_COLOUR': 'fakeharmless122',
    'SERVICE_URL': 'https://user:fakeurlpass122@host.invalid/path',
    'TWO_LINES': 'fakeline122a\nfakeline122b',
    'ODD_CHARACTERS': 'fakeodd122 "q" $x|`é%',
    'TOOL_KEY_FILE': '/nonexistent/fakefile122',
    'HTTPS_PROXY': 'http://user:fakeproxy122@proxy.invalid:1',
    'SSH_AUTH_SOCK': '/nonexistent/fakeagent122',
    'GIT_ASKPASS': '/nonexistent/fakeaskpass122',
    'BASH_ENV': '/nonexistent/fakebashenv122',
    'ENV': '/nonexistent/fakeenv122',
    'PYTEST_ADDOPTS': '--showlocals',
    'PYTHONSTARTUP': '/nonexistent/fakestartup122',
    'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/nonexistent/fakebus122',
    # Shares a listed name's prefix, and a "already cleaned" marker set in advance.
    'CUTEAFD_KACHE_EXTRA': 'fakeprefix122',
    'CUTEAFD_GATE_CLEAN_ENV': 'fakemarker122',
}
NEEDLES = ('FAKE_SECRET_VALUE_122', 'fakeharmless122', 'fakeurlpass122', 'fakeline122a', 'fakeline122b', 'fakeodd122',
           'fakefile122', 'fakeproxy122', 'fakeagent122', 'fakeaskpass122', 'fakebashenv122', 'fakeenv122',
           'fakestartup122', 'fakebus122', 'fakeprefix122', 'fakemarker122')
FIRST = NEEDLES[:1]
LEASE = {'PEERSWARM_HOST_ROLE': 'worker', 'PEERSWARM_LOCKS_HELD': 'maxq', 'PEERSWARM_REMOTE_FENCE_ID': '990122:990123',
         'PEERSWARM_REMOTE_HOST': 'fakeworker122', 'PEERSWARM_REMOTE_CLAIM_DIR': '/nonexistent/fakeclaim122'}
LEASE_NEEDLES = ('990122:990123', 'fakeworker122', 'fakeclaim122')
OWN = 'OWN_MADE_' + str(122)  # a value the unsafe probe makes itself

# What removing both layers of environment cleaning looks like.
UNPROTECTED = (('    restart_clean()\n    try:', '    try:'),
               ('    return privacy.select(os.environ, *receivers)', '    return dict(os.environ)'))

PROBE = '''
import os, subprocess, sys
import pytest

OWN = '_'.join(('OWN', 'MADE', '122'))

def start_launcher(command, env):
    return subprocess.run(command, env=env, check=True, timeout=1)

def check_arguments(env):
    assert not env

def test_fine(): pass
def test_launch_fails_to_start(): start_launcher(['/nonexistent/launcher'], dict(os.environ))
def test_launch_times_out(): start_launcher([sys.executable, '-c', 'import time; time.sleep(9)'], dict(os.environ))
def test_assertion_prints_arguments(): check_arguments(dict(os.environ))
def test_child_without_env_prints_settings():
    subprocess.run([sys.executable, '-c', 'import os; print(dict(os.environ))'])
    assert False
def gate_process():
    # Only this throwaway repository's own gate, found by its exact path. Never look above
    # it: the processes there are real and hold real settings.
    subject, pid = os.path.join(os.getcwd(), 'scripts/dev/cpu-gate').encode(), os.getppid()
    for _ in range(6):
        with open(f'/proc/{pid}/cmdline', 'rb') as stream:
            if subject in stream.read().split(bytes(1)):
                return pid
        with open(f'/proc/{pid}/stat') as stream:
            pid = int(stream.read().rpartition(')')[2].split()[1])
        if pid <= 1:
            return None
def test_gate_process_settings():
    pid = gate_process()
    print('found the gate' if pid else 'no gate')
    if pid:
        with open(f'/proc/{pid}/environ', 'rb') as stream:
            print(stream.read())
    assert False
def test_undecodable():
    os.write(1, b'\\xff\\xfe undecodable')
    assert False
def test_own_value():
    print(OWN)
    print('FAILED ' + OWN)
    assert OWN == 'x', OWN + '\\nsecond line'

@pytest.fixture
def broken(): raise RuntimeError(OWN + repr(dict(os.environ)))
def test_setup_fails(broken): pass

@pytest.mark.parametrize('value', [1, 2, 3], ids=['plain', OWN + ' | `a` - b', OWN + ' | `a` - c'])
def test_case(value): assert value == 1
'''
CRASH = 'import os\ndef test_fine(): pass\ndef test_crash(): print(dict(os.environ), flush=True); os.abort()\n'
# Written past pytest's capture, which would be lost when the gate stops the run.
HANG = ('import os, time\ndef test_hang(capfd):\n    with capfd.disabled():\n'
        '        os.write(2, repr(dict(os.environ)).encode())\n    time.sleep(60)\n')

FAKE_PEERSWARM = '''#!/usr/bin/env python3
"""Stands in for `peerswarm resource exec`: adds lease settings and a job limit, like the real one."""
import os, sys
if sys.argv[1:] == ['--version']:
    sys.exit(print('peerswarm fake'))
command = sys.argv[sys.argv.index('--') + 1:]
env = dict(os.environ, PEERSWARM_LOCKS_HELD='build', PEERSWARM_BORROWED_LOCKS='build',
           CUTEAFD_HW_LOCKS_HELD='build', PEERSWARM_RESOURCE_TICKET='7')
limit = LIMIT
if limit is not None:
    env['CARGO_BUILD_JOBS'] = limit
os.execvpe(command[0], command, env)
'''
BUILD_RS = '''
fn main() {
    // Outside the package, so that writing it does not make Cargo run this script again.
    println!("cargo:rerun-if-changed=build.rs");
    let path = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../build-settings.txt");
    std::fs::write(path, format!("{:?}", std::env::vars_os().collect::<Vec<_>>())).unwrap();
    println!("cargo:warning={:?}", std::env::vars_os().collect::<Vec<_>>());
}
'''
RUST_TEST = '''
#[test]
fn probe_prints_settings() {
    println!("{:?}", std::env::vars_os().collect::<Vec<_>>());
    panic!("{:?}", std::env::vars_os().collect::<Vec<_>>());
}
#[test]
fn probe_fine() {}
'''

# A launcher that fails like a planner, and a Rust test that puts its stderr in its panic
# (budget_cli.rs does this with run-family's launchers). It makes its value itself.
LAUNCHER = '''
import os, sys
own = '_'.join(('OWN', 'MADE', '122'))
sys.stderr.write(f'stale placement inputs: {own}\\nerror: {own}\\n{dict(os.environ)}\\n')
sys.exit(1)
'''
LAUNCHER_TEST_ID = 'installed_launcher_and_direct_config_resolver_parity'
LAUNCHER_TEST = f'''
#[test]
fn {LAUNCHER_TEST_ID}() {{
    let launcher = concat!(env!("CARGO_MANIFEST_DIR"), "/launcher.py");
    let done = std::process::Command::new(std::env::var_os("CUTEAFD_TEST_PYTHON").unwrap())
        .arg(launcher).output().unwrap();
    assert!(done.status.success(), "launch failed: {{}}", String::from_utf8_lossy(&done.stderr));
}}
#[test]
fn installed_launcher_fine() {{}}
'''
PUBLICATIONS = '''
STORES = {'all': 'placement-inputs', 'v4': 'v4-placement-inputs'}
FINGERPRINT = ()
def checkout_fingerprints(root): return {'all': {}, 'v4': {}}
def inputs_key(fingerprint): return '0' * 64
def recorded_fingerprint(publication): return None
def resolve(store, fingerprint): return None, None
def differing(expected, recorded): return []
'''
PLANNER_TEXT_COPIED = (
    ('reasons = [code for code, pattern in PLACEMENT_INPUT_REASONS if pattern.search(text)]',
     'reasons = [found for _, pattern in PLACEMENT_INPUT_REASONS for found in pattern.findall(text)]'),)
COMPILE_TEXT_COPIED = (
    ("    found = RUSTC_ERROR.findall(path.read_text(errors='replace'))\n",
     "    return '; '.join(line for line in path.read_text().splitlines() if line.startswith('error'))\n"
     "    found = []\n"),)


# The real paths.rs, checked like Fixture::build_for_tests() checks it: this test program
# must be inside an allowed build folder.
FOLDER_TEST = '''
#![allow(dead_code)]
mod paths;
#[test]
fn folder_agreement() {
    let allowed: Vec<_> = paths::allowed_build_roots().iter().map(|p| p.display().to_string()).collect();
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../folders.txt");
    std::fs::write(out, format!("{}\\n{}", paths::builds_root().unwrap().display(), allowed.join("\\n"))).unwrap();
    let program = std::env::current_exe().unwrap();
    assert!(allowed.iter().any(|root| program.starts_with(root)), "test program outside the allowed build folders");
}
'''

# Uses the launcher library's real cuteafd_cache_root, copied without peerswarm.sh as the
# run-family tests copy it. Refuses to delete anything outside the new test folder.
FAKE_LAUNCHER = '''
sandbox="$(realpath "$1")"
source "$2/release-common.sh" || exit 8
layout="$(cuteafd_cache_root)/wip-run/fake-slot"
for path in "$layout" "$layout.tmp"; do
  case "$(realpath -m "$path")" in "$sandbox"/*) ;; *) echo "refused: outside the test folder" >&2; exit 9 ;; esac
done
rm -rf "$layout.tmp" "$layout" && mkdir -p "$layout" && echo staged >"$layout/staged"
'''
LAUNCHER_HOME_TEST = '''
#[test]
fn launcher_keeps_its_private_home() {
    let probe = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let sandbox = probe.join("../../..").canonicalize().unwrap();
    let done = std::process::Command::new("bash").args(["--noprofile", "--norc"])
        .arg(probe.join("launch.sh")).arg(&sandbox).arg(sandbox.join("launcher-lib"))
        .env("HOME", sandbox.join("launch-home")).output().unwrap();
    assert!(done.status.success(), "launcher exit {:?}", done.status.code());
}
'''
CACHE_ROOT_PASSED_ON = (("           'CUTEAFD_BUILD_ROOT': str(builds)}\n",
                         "           'CUTEAFD_BUILD_ROOT': str(builds),\n"
                         "           'CUTEAFD_CACHE_ROOT': os.environ['CUTEAFD_CACHE_ROOT']}\n"),)
BUILD_ROOT_NOT_SET = (("'CARGO_NET_OFFLINE': 'true',\n           'CUTEAFD_BUILD_ROOT': str(builds)}\n",
                       "'CARGO_NET_OFFLINE': 'true'}\n"),)
PATHS_CHECKOUT_FILTER = '.filter(|probe| probe.join("peerswarm.toml").is_file())'
REFUSING_CHECKER = '''
import sys
if any('unsafe-fs' in path for path in sys.argv[1:]):
    sys.exit(f'unsafe build filesystem: {sys.argv[1:]}')
'''


def _write(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


@pytest.fixture(autouse=True)
def task_folders_in_tmp_path(tmp_path, monkeypatch):
    """In-process tests use tmp_path as the task folder, which must be in the gate's build folder."""
    monkeypatch.setattr(gate, 'BUILDS', tmp_path)


class Sandbox:
    """A throwaway repository holding the real gate, with stubs for what is not under test."""

    def __init__(self, root, probe=PROBE, changes=(), limit=None, rust=False, addopts=''):
        self.root, self.repo, self.builds = root, root / 'repo', root / 'builds'
        self.folders = {'CUTEAFD_CACHE_ROOT': str(root / 'caches'), 'CUTEAFD_BUILD_ROOT': str(self.builds)}
        for relative in ('scripts/dev/cpu-gate', 'scripts/dev/gate-requirements.txt', 'scripts/lib/cuteafd_paths.py',
                         'scripts/lib/gate_privacy.py', 'scripts/hw/peerswarm_resource.py',
                         'scripts/build/compiler-cache.sh', 'rust/.config/nextest.toml'):
            (self.repo / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, self.repo / relative)
        for old, new in changes:
            subject = self.repo / 'scripts/dev/cpu-gate'
            text = subject.read_text()
            assert text.count(old) == 1, 'the protection to remove is not in cpu-gate exactly once'
            subject.write_text(text.replace(old, new))
        for stub in ('assert-build-filesystem.py', 'verify-sparkinfer-source.py'):
            _write(self.repo / 'scripts/build' / stub, '')
        _write(self.repo / 'peerswarm.toml', '')
        _write(self.repo / 'scripts/lib/placement_publications.py', PUBLICATIONS)
        _write(self.repo / 'pytest.ini', f'[pytest]\naddopts = {addopts}\n')
        _write(self.repo / 'scripts/tests/test_probe.py', probe)
        if rust:
            _write(self.repo / 'rust/Cargo.toml', '[workspace]\nmembers = ["probe"]\nresolver = "2"\n')
            _write(self.repo / 'rust/Cargo.lock', 'version = 3\n\n[[package]]\nname = "probe"\nversion = "0.1.0"\n')
            _write(self.repo / 'rust/probe/Cargo.toml', '[package]\nname = "probe"\nversion = "0.1.0"\nedition = "2021"\n')
            _write(self.repo / 'rust/probe/build.rs', BUILD_RS)
            _write(self.repo / 'rust/probe/src/lib.rs', RUST_TEST)
        for directory in ('home', 'caches', 'state', 'cargo-home'):
            (root / directory).mkdir(parents=True)
        (root / 'caches/gate-venv').symlink_to(sys.prefix)
        _write(root / 'peerswarm-fake', FAKE_PEERSWARM.replace('LIMIT', repr(limit)), 0o755)
        for command in (['init', '-q'], ['add', '.'],
                        ['-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-qm', 'probe']):
            subprocess.run(['git', '-C', str(self.repo), *command], check=True, capture_output=True, env=self.settings({}))

    def settings(self, extra):
        # The unprotected copies add no system folders, and the tool check would stop them.
        path = os.pathsep.join((os.environ['PATH'], *privacy.SYSTEM_BINS))
        return {**extra, 'PATH': path, 'HOME': str(self.root / 'home'),
                **self.folders, 'CARGO_HOME': str(self.root / 'cargo-home'), 'CUTEAFD_BUILD_CACHES': 'off',
                'PEERSWARM_BIN': str(self.root / 'peerswarm-fake'), 'PEERSWARM_STATE_DIR': str(self.root / 'state')}

    def run(self, *arguments, extra=FAKE_SETTINGS, jobs=2, planners=False):
        """Run the gate and collect every place its output can go."""
        command = [sys.executable, str(self.repo / 'scripts/dev/cpu-gate'), '--task', 't', '--jobs', str(jobs),
                   *([] if planners else ['--skip-live-planners']), *arguments]
        done = subprocess.run(command, env=self.settings(extra), capture_output=True, timeout=240, cwd=self.repo)
        task = self.builds / 't'
        self.shared = {'stdout': done.stdout, 'stderr (job log)': done.stderr}
        for name in ('cpu-gate.json', 'cpu-gate.md'):
            if (task / name).is_file():
                self.shared[name] = (task / name).read_bytes()
        self.raw_files = sorted(path for path in task.rglob('*') if path.is_file()
                                and any(part.startswith('private-') for part in path.parts))
        self.raw = {str(path.relative_to(task)): path.read_bytes() for path in self.raw_files}
        self.record = json.loads(self.shared['cpu-gate.json']) if 'cpu-gate.json' in self.shared else None
        self.code = done.returncode
        return self


def found_in(outputs, needles=NEEDLES):
    """Names of the outputs that hold any needle; never the needle."""
    return sorted(name for name, data in outputs.items() if any(needle.encode() in data for needle in needles))


def check_private(sandbox):
    wrong = [path.name for path in sandbox.raw_files if stat.S_IMODE(path.stat().st_mode) != 0o600]
    assert sandbox.raw_files and not wrong, f'raw logs that are not 0600: {wrong}'
    folders = {parent for path in sandbox.raw_files for parent in path.parents if parent.name.startswith('private-')}
    assert all(stat.S_IMODE(folder.stat().st_mode) == 0o700 for folder in folders), 'a private folder is not 0700'


def check_clean(sandbox):
    leaked = found_in({**sandbox.shared, **sandbox.raw}, NEEDLES + LEASE_NEEDLES)
    assert not leaked, f'outputs that hold a fake setting: {leaked}'
    check_private(sandbox)


def _tests(sandbox, *names):
    return {f'scripts/tests/test_probe.py::{name}' for name in names}


@pytest.mark.parametrize('jobs', [1, 2])
def test_script_failures_never_hold_inherited_settings(tmp_path, jobs):
    """Launch failure with pytest's normal output, arguments, a child given no env, the gate's own /proc entry."""
    target = 'scripts/tests/test_probe.py'
    control = Sandbox(tmp_path / 'control', changes=UNPROTECTED).run('--scripts', target, jobs=jobs)
    raw = {name: data for name, data in control.raw.items() if name.endswith('pytest.log')}
    assert found_in(raw, FIRST), 'the unprotected copy did not leak, so this test proves nothing'
    subject = Sandbox(tmp_path / 'subject').run('--scripts', target, jobs=jobs)
    check_clean(subject)
    assert not found_in(subject.shared, (OWN,)), 'a value the test made reached shared output'
    assert found_in(subject.raw, (OWN,)), 'the private log lost the test output'
    assert found_in(subject.raw, ('found the gate',)), 'the probe never read the gate process'
    # Nothing is hidden: the same counts, and every failure by name.
    suite = subject.record['suites'][0]
    assert subject.code == 1 and subject.record['verdict'] == 'failed'
    assert (suite['exit'], suite['passed'], suite['failed']) == (1, 2, 10)
    shown = set(suite['failing'])
    assert _tests(subject, 'test_launch_fails_to_start', 'test_launch_times_out', 'test_assertion_prints_arguments',
                  'test_child_without_env_prints_settings', 'test_gate_process_settings', 'test_undecodable',
                  'test_own_value', 'test_setup_fails', 'test_case[case 2]', 'test_case[case 3]') <= shown
    # The line the probe printed to look like a failure is listed too, without its text.
    assert len(shown) == 11 and suite['ids_certain'] is False
    assert b'withheld #1' in subject.shared['cpu-gate.md'] and b'Private logs: ' in subject.shared['cpu-gate.md']


@pytest.mark.parametrize('addopts', ['--showlocals', '-l --tb=long', '--showlocals --full-trace'])
def test_timeout_with_local_variables_shown(tmp_path, addopts):
    target = 'scripts/tests/test_probe.py::test_launch_times_out'
    control = Sandbox(tmp_path / 'control', changes=UNPROTECTED, addopts=addopts).run('--scripts', target)
    assert found_in(control.raw, FIRST), 'the unprotected copy did not leak, so this test proves nothing'
    subject = Sandbox(tmp_path / 'subject', addopts=addopts).run('--scripts', target)
    check_clean(subject)
    assert subject.code == 1 and subject.record['suites'][0]['failed'] == 1


@pytest.mark.parametrize('probe, arguments, status', [(CRASH, (), 1), (HANG, ('--scripts-timeout', '8'), 124)])
def test_crash_and_gate_timeout_still_fail_safely(tmp_path, probe, arguments, status):
    target = ('--scripts', 'scripts/tests/test_probe.py', *arguments)
    control = Sandbox(tmp_path / 'control', probe=probe, changes=UNPROTECTED).run(*target)
    subject = Sandbox(tmp_path / 'subject', probe=probe).run(*target)
    if status == 124:  # a crashed worker's captured output is lost, so only the hang can leak here
        assert found_in(control.raw, FIRST), 'the unprotected copy did not leak, so this test proves nothing'
    check_clean(subject)
    suite = subject.record['suites'][0]
    assert subject.code == 1 and suite['status'] == 'failed' and suite['exit'] == status
    if status == 1:
        assert suite['failing'] == ['scripts/tests/test_probe.py::test_crash']
    else:
        assert suite['error'] == 'timed out after 8 s'


@pytest.mark.parametrize('limit, expected', [('8', '8'), (None, '16')])
def test_rust_failure_build_script_lease_and_job_limit(tmp_path, limit, expected):
    """Cargo, build scripts and Rust tests get no lease or unlisted setting. The gate asks for 16 jobs."""
    extra = {**FAKE_SETTINGS, **LEASE, 'CUTEAFD_TEST_THREAD_CAP': '16'}
    control = Sandbox(tmp_path / 'control', rust=True, changes=UNPROTECTED).run('--cargo', 'probe', extra=extra, jobs=16)
    assert found_in(control.raw, FIRST), 'the unprotected copy did not leak, so this test proves nothing'
    subject = Sandbox(tmp_path / 'subject', rust=True, limit=limit).run('--cargo', 'probe', extra=extra, jobs=16)
    check_clean(subject)
    built = (subject.repo / 'build-settings.txt').read_text()
    assert not found_in({'build script': built.encode()}, NEEDLES + LEASE_NEEDLES)
    for name in (*privacy.LOCK_NAMES, 'PEERSWARM_BORROWED_LOCKS', 'PEERSWARM_ROOT', 'PEERSWARM_BIN'):
        assert f'"{name}"' not in built, f'the build script was given {name}'
    assert f'("CARGO_BUILD_JOBS", "{expected}")' in built, "Cargo did not get the lock's job limit"
    assert '("CARGO_NET_OFFLINE", "true")' in built and '("GIT_CONFIG_NOSYSTEM", "1")' in built
    assert any('cargo-fetch.log' in name for name in subject.raw), 'dependencies were not fetched first'
    suite = subject.record['suites'][0]
    assert subject.code == 1 and suite['build_complete'] and (suite['passed'], suite['failed']) == (1, 1)
    assert [name.split('::')[-1] for name in suite['failing']] == ['probe_prints_settings']


def test_invalid_job_limit_from_the_lock_stops_the_build(tmp_path):
    subject = Sandbox(tmp_path, rust=True, limit='fakeharmless122').run('--cargo', 'probe')
    check_clean(subject)
    assert subject.code == 1 and not (subject.repo / 'build-settings.txt').exists()
    assert 'invalid-setting: CARGO_BUILD_JOBS' in subject.record['suites'][0]['error']


def test_launcher_error_through_a_rust_test_never_reaches_shared_output(tmp_path):
    def run(name, changes=()):
        sandbox = Sandbox(tmp_path / name, rust=True, changes=changes)
        _write(sandbox.repo / 'rust/probe/launcher.py', LAUNCHER)
        _write(sandbox.repo / 'rust/probe/src/lib.rs', LAUNCHER_TEST)
        return sandbox.run('--cargo', 'installed_launcher', planners=True)

    control = run('control', PLANNER_TEXT_COPIED)
    assert found_in(control.shared, (OWN,)) == ['cpu-gate.json', 'cpu-gate.md', 'stdout'], \
        'the unprotected copy did not share the launcher text, so this test proves nothing'
    subject = run('subject')
    leaked = found_in(subject.shared, (OWN,))
    assert not leaked, f'outputs that hold the launcher text: {leaked}'
    check_clean(subject)
    assert found_in(subject.raw, (OWN,)), 'the private log lost the launcher text'
    suite = subject.record['suites'][0]
    assert subject.code == 1 and suite['failing'] == [LAUNCHER_TEST_ID] and (suite['passed'], suite['failed']) == (1, 1)
    assert suite['error'] == '1 failed; placement inputs: stale-placement-inputs'


def test_compile_errors_are_shown_as_codes(tmp_path):
    def run(name, changes=()):
        sandbox = Sandbox(tmp_path / name, rust=True, changes=changes)
        _write(sandbox.repo / 'rust/probe/src/lib.rs', 'pub fn f() { fakeharmless122(); }\n')
        return sandbox.run('--cargo', 'probe')

    assert found_in(run('control', COMPILE_TEXT_COPIED).shared), \
        'the unprotected copy did not share the compile error, so this test proves nothing'
    subject = run('subject')
    assert not found_in(subject.shared) and found_in(subject.raw, ('fakeharmless122',))
    assert 'E0425' in subject.record['suites'][0]['error'] and subject.code == 1
    check_private(subject)


@pytest.mark.parametrize('flag', [(), (gate.CLEAN_FLAG,)])
def test_the_restart_cannot_be_skipped(tmp_path, flag):
    """Neither a marker setting nor the internal argument lets unlisted settings through."""
    subject = Sandbox(tmp_path)
    command = [sys.executable, str(subject.repo / 'scripts/dev/cpu-gate'), *flag,
               '--task', 't', '--scripts', 'scripts/tests/test_probe.py::test_gate_process_settings']
    done = subprocess.run(command, env=subject.settings(FAKE_SETTINGS), capture_output=True, timeout=120)
    outputs = {'stdout': done.stdout, 'stderr': done.stderr}
    outputs.update((path.name, path.read_bytes()) for path in subject.builds.rglob('*.log'))
    assert not found_in(outputs)
    if flag:
        assert done.returncode == gate.BAD_SETTING_EXIT and b'unlisted-settings' in done.stderr
        assert not subject.builds.exists(), 'the gate started work'
    else:
        assert done.returncode == 1 and (subject.builds / 't/cpu-gate.json').is_file()


def _folder_choices(root):
    """name: (the caller's settings, the build folder the gate must choose)."""
    default = root / 'home/Developer/cuteafd/peerswarm.state/caches'
    build, cache, swarm = root / 'a/builds', root / 'b', root / 'c'
    names = ('CUTEAFD_BUILD_ROOT', 'CUTEAFD_CACHE_ROOT', 'PEERSWARM_CACHES')
    every = dict(zip(names, map(str, (build, cache, swarm))))
    return {
        'build': ({names[0]: str(build)}, build),
        'cache': ({names[1]: str(cache)}, cache / 'builds'),
        'peerswarm': ({names[2]: str(swarm)}, swarm / 'builds'),
        'cache over peerswarm': ({names[1]: str(cache), names[2]: str(swarm)}, cache / 'builds'),
        'all three': (every, build),
        'tilde build': ({names[0]: '~/t'}, root / 'home/t'),
        'tilde cache': ({names[1]: '~/u'}, root / 'home/u/builds'),
        'link': ({names[0]: str(root / 'link')}, root / 'real'),
        'default, checkout outside HOME': ({}, default / 'builds'),
        'other source': ({}, default / 'builds'),
    }


def _run_folder_choice(root, name, changes=()):
    sandbox = Sandbox(root, rust=True, changes=changes)
    for path in ('a', 'b', 'c', 'real', 'home/u', 'home/Developer/cuteafd/peerswarm.state/caches'):
        (root / path).mkdir(parents=True)
        if path in ('b', 'c', 'home/u') or path.endswith('caches'):
            (root / path / 'gate-venv').symlink_to(sys.prefix)
    (root / 'link').symlink_to(root / 'real')
    # A real gate's TMPDIR is inside the main checkout's peerswarm.state, so the real
    # paths.rs would find that checkout above this folder and choose as the gate does. The
    # control then cannot fail (#2125). Here nothing above the test's own folder is a
    # checkout, for the control and the protected gate alike, wherever pytest runs.
    paths = (ROOT / 'rust/crates/cuteafd-core/src/paths.rs').read_text()
    assert paths.count(PATHS_CHECKOUT_FILTER) == 1, 'the line to bound in paths.rs is not there exactly once'
    _write(sandbox.repo / 'rust/probe/src/paths.rs', paths.replace(
        PATHS_CHECKOUT_FILTER, PATHS_CHECKOUT_FILTER[:-1] + f' && probe.starts_with({json.dumps(str(root.resolve()))}))'))
    _write(sandbox.repo / 'rust/probe/src/lib.rs', FOLDER_TEST)
    sandbox.folders, sandbox.builds = _folder_choices(root)[name]
    source, arguments = sandbox.repo, ()
    if name == 'other source':  # inside HOME, so Rust alone would choose this checkout's own caches
        source = root / 'home/other'
        shutil.copytree(sandbox.repo, source)
        arguments = ('--source', str(source))
    sandbox.run('--cargo', 'folder_agreement', *arguments, extra={})
    found = source / 'folders.txt'
    return sandbox, found.read_text().splitlines() if found.exists() else []


@pytest.mark.parametrize('name', list(_folder_choices(Path('/'))))
def test_rust_tests_use_exactly_the_gates_build_folder(tmp_path, name):
    subject, folders = _run_folder_choice(tmp_path, name)
    expected = str(subject.builds.resolve())
    assert folders == [expected, expected], 'Rust and the gate use different build folders'
    assert subject.code == 0 and subject.record['suites'][0]['passed'] == 1


@pytest.mark.parametrize('name', ['build', 'cache', 'other source'])
def test_without_the_gates_build_folder_rust_refuses_its_own_test_program(tmp_path, name):
    control, folders = _run_folder_choice(tmp_path, name, BUILD_ROOT_NOT_SET)
    assert control.code == 1 and (not folders or folders[0] != str(control.builds.resolve()))
    assert found_in(control.raw, ('test program outside the allowed build folders',))


def _snapshot(folder):
    """Every path under folder with its type, mode, size, change time and content."""
    seen = {}
    for path in sorted(folder.rglob('*')):
        info = path.lstat()
        seen[str(path.relative_to(folder))] = (info.st_mode, info.st_size, info.st_mtime_ns, info.st_ino,
                                               path.read_bytes() if stat.S_ISREG(info.st_mode) else None)
    return seen


def test_a_launcher_started_by_a_rust_test_stays_in_its_private_home(tmp_path):
    """Passing CUTEAFD_CACHE_ROOT on would let it replace folders in the gate's cache. Fake folders only."""
    def run(name, changes=()):
        sandbox = Sandbox(tmp_path / name, rust=True, changes=changes)
        root = sandbox.root
        for library in ('release-common.sh', 'cdi-gpus.sh'):
            (root / 'launcher-lib').mkdir(exist_ok=True)
            shutil.copy2(ROOT / 'scripts/lib' / library, root / 'launcher-lib' / library)
        home_cache = root / 'launch-home/Developer/cuteafd/peerswarm.state/caches'
        for cache, owner in ((home_cache, 'home'), (root / 'caches', 'gate')):
            _write(cache / 'wip-run/fake-slot' / f'{owner}-marker', owner)
            _write(cache / 'run-config' / f'{owner}-marker', owner)
        _write(sandbox.repo / 'rust/probe/launch.sh', FAKE_LAUNCHER)
        _write(sandbox.repo / 'rust/probe/src/lib.rs', LAUNCHER_HOME_TEST)
        before = _snapshot(root / 'caches')
        sandbox.run('--cargo', 'launcher_keeps')
        return sandbox, home_cache / 'wip-run/fake-slot', _snapshot(root / 'caches') == before

    control, home_slot, unchanged = run('control', CACHE_ROOT_PASSED_ON)
    assert control.code == 0 and not unchanged and (control.root / 'caches/wip-run/fake-slot/staged').is_file() \
        and (home_slot / 'home-marker').is_file(), \
        'the unprotected copy did not move the launcher into the gate cache, so this test proves nothing'
    subject, home_slot, unchanged = run('subject')
    assert unchanged, "the launcher changed the gate's cache"
    assert subject.code == 0 and (home_slot / 'staged').is_file() and not (home_slot / 'home-marker').exists(), \
        'the launcher did not use its private HOME'


@pytest.mark.parametrize('where', ['direct', 'through a link', 'lenient source checker'])
def test_an_unsafe_build_folder_is_refused_before_anything_is_created(tmp_path, where):
    sandbox = Sandbox(tmp_path)
    (tmp_path / 'unsafe-fs').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'unsafe-fs')
    arguments = []
    if where == 'lenient source checker':  # the tested checkout's own (empty) checker allows everything
        shutil.copytree(sandbox.repo, tmp_path / 'other')
        arguments = ['--source', str(tmp_path / 'other')]
    _write(sandbox.repo / 'scripts/build/assert-build-filesystem.py', REFUSING_CHECKER)
    sandbox.folders = {**sandbox.folders,
                       'CUTEAFD_BUILD_ROOT': str(tmp_path / ('link' if where == 'through a link' else 'unsafe-fs') / 'builds')}
    done = subprocess.run([sys.executable, str(sandbox.repo / 'scripts/dev/cpu-gate'), '--task', 't',
                           '--scripts', 'scripts/tests/test_probe.py', *arguments],
                          env=sandbox.settings({}), capture_output=True, timeout=60)
    assert done.returncode == 1 and b'unsafe-build-root' in done.stderr
    assert b'unsafe-fs' not in done.stdout + done.stderr, 'the refusal shows the path'
    assert not list((tmp_path / 'unsafe-fs').iterdir()), 'the gate created something in the unsafe folder'


def test_the_real_checker_still_refuses_mnt_scratch():
    with pytest.raises(SystemExit) as refused:  # decided from the path alone, nothing there is opened
        gate.assert_build_filesystem(Path('/mnt/scratch/gate-test/builds'))
    assert 'unsafe-build-root' in str(refused.value) and '/mnt' not in str(refused.value)


def test_a_changed_or_mismatched_build_folder_stops_the_gate(tmp_path, monkeypatch):
    for name in ('one', 'two', 'outside'):
        (tmp_path / name / 't').mkdir(parents=True)
    link = tmp_path / 'link'
    link.symlink_to(tmp_path / 'one')
    monkeypatch.setattr(gate, 'BUILDS', link)
    monkeypatch.setattr(gate, 'assert_build_filesystem', lambda path: None)
    builds = gate.build_folder(link / 't')
    assert builds == tmp_path / 'one' and gate.build_folder(link / 't', {'CUTEAFD_BUILD_ROOT': str(builds)}) == builds
    identity = privacy.folder_identity(builds)  # what build_folder() recorded: checked at the end
    command = privacy.keep_only(sys.executable, {'CUTEAFD_BUILD_ROOT': str(builds)}, ['true'], identity)
    env = {'CUTEAFD_BUILD_ROOT': str(builds), 'PATH': os.environ['PATH']}
    assert subprocess.run(command, env=env).returncode == 0

    def refused(reason, *args):
        with pytest.raises(SystemExit, match=reason) as error:
            gate.build_folder(*args)
        assert str(tmp_path) not in str(error.value), 'the error shows a path'
    refused('build-root-mismatch', link / 't', {'CUTEAFD_BUILD_ROOT': str(link)})  # the caller's own value
    (tmp_path / 'one/linked').symlink_to(tmp_path / 'outside')
    refused('build-root-mismatch', link / 'linked')
    link.rename(tmp_path / 'old-link')
    link.symlink_to(tmp_path / 'two')
    refused('build-root-changed', link / 't')
    # Replaced while waiting for the build lock: the wrapper checks again before Cargo starts.
    (tmp_path / 'one').rename(tmp_path / 'moved')
    (tmp_path / 'one').mkdir()
    done = subprocess.run(command, env=env, capture_output=True)
    assert done.returncode == privacy.CHANGED_FOLDER_EXIT and str(tmp_path).encode() not in done.stderr
    # Without the identity that passed the check, Cargo never starts, in an unchanged folder either.
    assert gate.checked_identity() == identity
    env['CUTEAFD_BUILD_ROOT'] = str(tmp_path / 'two')
    unchecked = privacy.keep_only(sys.executable, env, ['true'])
    assert subprocess.run(unchecked, env=env, capture_output=True).returncode == privacy.CHANGED_FOLDER_EXIT
    assert subprocess.run(privacy.keep_only(sys.executable, env, ['true'], privacy.folder_identity(tmp_path / 'two')),
                          env=env).returncode == 0


def test_folder_settings_accept_only_tilde_home_and_unused_names(tmp_path):
    (tmp_path / 'home').mkdir()
    (tmp_path / 'file').write_text('')
    (tmp_path / 'dangling').symlink_to(tmp_path / 'missing')
    env = {'PATH': os.environ['PATH'], 'HOME': str(tmp_path / 'home')}
    for name in privacy.PATH_LOOKUP:
        assert privacy.select({**env, name: '~'}, privacy.GATE)[name] == env['HOME']
        for bad in ('~root', '~root/x', '~/../x', str(tmp_path / 'file'), f'{tmp_path}/file/', str(tmp_path / 'dangling')):
            with pytest.raises(privacy.BadSetting):
                privacy.select({**env, name: bad}, privacy.GATE)
    chosen = privacy.select({**env, 'CUTEAFD_BUILD_ROOT': '~/new'}, *privacy.RECEIVERS)
    assert chosen['CUTEAFD_BUILD_ROOT'] == f'{env["HOME"]}/new' and privacy.select(chosen, *privacy.RECEIVERS) == chosen


def test_unexpected_compiler_cache_output_is_kept_only_in_the_private_log(tmp_path, monkeypatch, capfd):
    _write(tmp_path / 'scripts/build/compiler-cache.sh', f'cuteafd_compiler_cache_setup() {{ PATH="{tmp_path}/bin:$PATH"; }}\n')
    _write(tmp_path / 'bin/python3', f'#!/bin/sh\necho {OWN}\n', 0o755)
    monkeypatch.setattr(gate, 'HELPER_LOGS', tmp_path / 'logs/private-test')
    gate.compiler_cache_env(tmp_path, tmp_path / 'build', {'PATH': os.environ['PATH'], 'HOME': str(tmp_path)})
    out, err = capfd.readouterr()
    assert OWN not in out + err and 'setup unavailable (ValueError)' in err
    logs = list((tmp_path / 'logs/private-test').glob('compiler-cache-*.log'))
    assert len(logs) == 1 and OWN in logs[0].read_text() and stat.S_IMODE(logs[0].stat().st_mode) == 0o600


TOOLS_PROBE = '''
import os, shutil, subprocess
# Runs while pytest collects, before conftest.py's fixtures could remove a setting.
NAMES = sorted(name for name in os.environ if name.startswith('PEERSWARM_') or name in (
    'CUTEAFD_CACHE_ROOT', 'CUTEAFD_BUILD_ROOT', 'CUTEAFD_LOCK_DIR', 'CARGO_HOME', 'CARGO_TARGET_DIR', 'HF_HOME'))
assert subprocess.run(['ldconfig', '-p'], capture_output=True).returncode == 0

def test_tools_and_no_live_settings():
    assert NAMES == []
    assert subprocess.run(['peerswarm', '--version'], capture_output=True, text=True).stdout == 'peerswarm fake\\n'
    assert os.listdir(os.path.dirname(shutil.which('peerswarm'))) == ['peerswarm']
'''


def _tool_folder(root, *without):
    """A PATH folder that has links only to the tools the gate needs."""
    folder = root / 'tools'
    folder.mkdir()
    for name in {*gate.SCRIPT_TOOLS, *gate.TOOLCHAIN, 'python3', 'git', 'bash', 'nice'} - set(without):
        found = shutil.which(name, path=os.pathsep.join((os.environ['PATH'], *privacy.SYSTEM_BINS)))
        assert found, f'this test needs {name}'
        (folder / name).symlink_to(found)
    return folder


def test_script_tests_get_system_tools_and_only_the_checked_peerswarm(tmp_path):
    """A new worktree with no peerswarm build, a short PATH without it and without /usr/sbin."""
    subject = Sandbox(tmp_path / 'subject', probe=TOOLS_PROBE)
    tools = _tool_folder(tmp_path, 'ldconfig')
    settings = subject.settings
    subject.settings = lambda extra: {**settings(extra), 'PATH': str(tools)}
    subject.run('--scripts', 'scripts/tests/test_probe.py')
    suite = subject.record['suites'][0]
    assert (subject.code, suite['passed'], suite['failed'], suite['skipped']) == (0, 1, 0, 0), 'a tool or setting is wrong'


# Not node or cmake: the gate also looks in Homebrew's folder.
@pytest.mark.parametrize('missing', ['peerswarm', 'ldconfig', 'bwrap'])
def test_a_missing_tool_stops_the_gate_before_any_test(tmp_path, monkeypatch, missing):
    sandbox = Sandbox(tmp_path / 'subject', probe=TOOLS_PROBE)
    library = sandbox.repo / 'scripts/lib/gate_privacy.py'
    text = library.read_text()
    assert text.count("SYSTEM_BINS = ('/usr/bin', '/bin', '/usr/sbin', '/sbin')") == 1
    library.write_text(text.replace("SYSTEM_BINS = ('/usr/bin', '/bin', '/usr/sbin', '/sbin')", 'SYSTEM_BINS = ()'))
    env = {**sandbox.settings(FAKE_SETTINGS), 'PATH': str(_tool_folder(tmp_path, missing))}
    if missing == 'peerswarm':
        del env['PEERSWARM_BIN']
    done = subprocess.run([sys.executable, str(sandbox.repo / 'scripts/dev/cpu-gate'), '--task', 't',
                           '--scripts', 'scripts/tests/test_probe.py'], env=env, capture_output=True, timeout=60)
    assert not sandbox.builds.exists(), 'the gate started work'
    assert f'missing-tool: {missing} (' in done.stderr.decode() and done.returncode == 1
    assert not found_in({'stdout': done.stdout, 'stderr': done.stderr})


def test_the_peerswarm_guard_starts_nothing_without_private_test_state(tmp_path):
    """Fake roots only. The fake program records every start, so `not started` is proven."""
    private, live, outside = tmp_path / 'private', tmp_path / 'live', tmp_path / 'outside'
    for folder in (private / 'state', live / 'peerswarm.state/work', live / 'home', outside, tmp_path / 'bin'):
        folder.mkdir(parents=True)
    _write(live / 'peerswarm.toml', '')
    _write(live / 'peerswarm.state/work/peerswarm.db', 'live')
    _write(private / 'file', '')
    (private / 'link').symlink_to(live / 'peerswarm.state')
    _write(live / 'program', f'#!/bin/sh\necho started >>{tmp_path}/started\n', 0o755)
    subprocess.run(['git', 'init', '-q', str(live)], check=True)
    guard = privacy.write_peerswarm_guard(tmp_path / 'bin', live / 'program', private, sys.executable)
    assert stat.S_IMODE(guard.stat().st_mode) == 0o700
    before = _snapshot(live)

    def start(*args, state=None):
        # Everything that could lead to the fake live root: HOME, the current folder, Git and --root.
        env = {'PATH': os.environ['PATH'], 'HOME': str(live / 'home'), 'PEERSWARM_ROOT': str(live)}
        if state is not None:
            env['PEERSWARM_STATE_DIR'] = str(state)
        (tmp_path / 'started').write_text('')
        done = subprocess.run([str(guard), *args], env=env, cwd=live, capture_output=True)
        return done.returncode, bool((tmp_path / 'started').read_text())

    status, refused = ('--root', str(live), '--json', 'resource', 'status'), (privacy.PEERSWARM_REFUSED_EXIT, False)
    assert start('--version') == (0, True)
    for state in (private / 'state', private / 'new/state'):
        for command in (status, ('resource', 'hold', '--locks', 'x'), ('resource', 'pick', '--pool', 'p'),
                        ('resource', 'exec', '--locks', 'x', '--', 'tool', '--container', 'y')):
            assert start(*command, state=state) == (0, True), 'an allowed command was refused'
    for state in (None, '', 'state', '~/state', live / 'peerswarm.state', outside, private, private / 'link',
                  private / 'link/new', private / 'file', f'{private}/../outside', f'{private}-other'):
        assert start(*status, state=state) == refused, 'peerswarm started without private state'
    for command in ((), ('job', 'run'), ('--root', str(live), 'mail', 'send'), ('resource', 'reap'), ('resource',),
                    ('--json', 'gc'), ('--version', 'job'), ('--root',)):
        assert start(*command, state=private / 'state') == refused, 'another command was started'
    for option in (('--container', 'c'), ('--container=c',)):
        assert start('resource', 'hold', '--locks', 'x', *option, state=private / 'state') == refused, \
            '--container was started'
    assert _snapshot(live) == before, 'the fake live root changed'


def test_collection_cannot_start_peerswarm(tmp_path):
    """No private state folder exists while pytest collects. The fake program records every start."""
    probe = ("import subprocess\nCODE = subprocess.run(['peerswarm', 'resource', 'status']).returncode\n"
             "def test_refused(): assert CODE == 97\n")
    subject = Sandbox(tmp_path, probe=probe)
    _write(tmp_path / 'peerswarm-fake', f'#!/bin/sh\n[ "$1" = --version ] && echo peerswarm && exit 0\n'
           f'echo started >>{tmp_path}/started\n', 0o755)
    subject.run('--scripts', 'scripts/tests/test_probe.py')
    assert not (tmp_path / 'started').exists(), 'collection started peerswarm'
    assert subject.code == 0 and subject.record['suites'][0]['passed'] == 1


def test_a_filtered_rust_test_never_reads_current_with_another_key(tmp_path):
    def run(name, changes=()):
        sandbox = Sandbox(tmp_path / name, rust=True, changes=changes)
        shutil.copy2(ROOT / 'rust/crates/cuteafd-core/src/paths.rs', sandbox.repo / 'rust/probe/src/paths.rs')
        _write(sandbox.repo / 'rust/probe/src/lib.rs', '#![allow(dead_code)]\nmod paths;\n#[test]\nfn reads_the_set() {\n'
               '    assert!(std::fs::read(paths::placement_inputs_manifest().unwrap()).is_ok(), "no placement set");\n}\n')
        # PUBLICATIONS matches no set, so this one's key is wrong.
        _write(sandbox.builds / 'placement-inputs/current/share/PROGRAMS.json', '{}')
        return sandbox.run('--cargo', 'reads_the_set')

    control = run('control', (("env[variable] = entry.get('path') or NO_MATCHING_INPUTS[kind]",
                               "env.update({variable: entry['path']} if entry.get('path') else {})"),))
    assert control.code == 0, 'the unprotected copy did not read current, so this test proves nothing'
    subject = run('subject')
    assert subject.code == 1 and subject.record['suites'][0]['failed'] == 1, 'the test read a set with another key'
    assert found_in(subject.raw, ('no placement set',))


def test_an_unusable_peerswarm_stops_the_gate_without_sharing_its_output(tmp_path):
    sandbox = Sandbox(tmp_path)
    _write(tmp_path / 'peerswarm-fake', f'#!/bin/sh\necho {OWN}; echo {OWN} >&2; exit 3\n', 0o755)
    done = subprocess.run([sys.executable, str(sandbox.repo / 'scripts/dev/cpu-gate'), '--task', 't',
                           '--scripts', 'scripts/tests/test_probe.py'], env=sandbox.settings({}), capture_output=True, timeout=60)
    assert done.returncode == 1 and b'unusable-tool: peerswarm' in done.stderr and not sandbox.builds.exists()
    assert not found_in({'stdout': done.stdout, 'stderr': done.stderr}, (OWN,))


def test_the_restart_happens_once_and_keeps_the_process(tmp_path):
    subject = Sandbox(tmp_path, changes=(
        ('    os.execve(python, [', "    log(f'restart from {os.getpid()}')\n    os.execve(python, ["),
        ("def entry():\n    restart_clean()\n", "def entry():\n    restart_clean()\n    log(f'running as {os.getpid()}')\n    return 43\n")))
    process = subprocess.Popen([sys.executable, str(subject.repo / 'scripts/dev/cpu-gate'), '--task', 't'],
                               env=subject.settings(FAKE_SETTINGS), stderr=subprocess.PIPE)
    _, errors = process.communicate(timeout=60)
    assert process.returncode == 43
    assert errors.decode().splitlines() == [f'cpu-gate: restart from {process.pid}', f'cpu-gate: running as {process.pid}']


# Settings that choose what is tested or how it is built: a bad value must stop the gate.
BAD_VALUES = {
    'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': '/nonexistent/fakeharmless122/PROGRAMS.json',
    'CUTEAFD_V4_PLACEMENT_INPUTS': '/nonexistent/fakeharmless122',
    'CUTEAFD_DEPLOYMENT_TEST_HF_HOME': '/nonexistent/fakeharmless122',
    'HF_HOME': 'https://user:fakeurlpass122@host.invalid/hf',
    'CUTEAFD_TEST_JOBS': 'fakeharmless122',
    'CUTEAFD_TEST_THREAD_CAP': '0',
    'CUTEAFD_KACHE': '/nonexistent/fakeharmless122',
    'CUTEAFD_KACHE_CACHE_DIR': '/nonexistent/fakeharmless122/store',
    'CUTEAFD_KACHE_REMOTE': 'https://user:fakeurlpass122@host.invalid/kache',
    'CUTEAFD_KACHE_MAX_SIZE': 'fakeharmless122',
    'CUTEAFD_KACHE_TIMEOUT_SECONDS': 'fakeharmless122',
    'CUTEAFD_BUILD_CACHES': 'fakeharmless122',
    'RUSTC_WRAPPER': '/nonexistent/fakeharmless122',
    'CMAKE_C_COMPILER_LAUNCHER': '/nonexistent/fakeharmless122',
    'CARGO_HOME': '/nonexistent/fakeharmless122/cargo',
    'RUSTUP_HOME': '/nonexistent/fakeharmless122',
    'CUTEAFD_CACHE_ROOT': '/nonexistent/fakeharmless122/caches',
    'PEERSWARM_REMOTE_FENCE_ID': 'fakeharmless122',
}


@pytest.mark.parametrize('name', sorted(BAD_VALUES))
def test_a_listed_but_invalid_setting_stops_the_gate(tmp_path, name):
    (tmp_path / 'home').mkdir()
    env = {'PATH': os.environ['PATH'], 'HOME': str(tmp_path / 'home'), name: BAD_VALUES[name]}
    with pytest.raises(privacy.BadSetting) as refused:
        privacy.select(env, *privacy.RECEIVERS)
    assert refused.value.args == (name,), 'the refusal must hold the name only'


@pytest.mark.parametrize('name', ['CUTEAFD_DEPLOYMENT_TEST_PROGRAMS', 'CUTEAFD_V4_PLACEMENT_INPUTS'])
def test_a_mistyped_placement_path_never_tests_the_published_set(tmp_path, name):
    sandbox = Sandbox(tmp_path)
    done = subprocess.run([sys.executable, str(sandbox.repo / 'scripts/dev/cpu-gate'), '--task', 't'],
                          env=sandbox.settings({name: BAD_VALUES[name]}), capture_output=True, timeout=60)
    assert done.returncode == gate.BAD_SETTING_EXIT
    assert f'invalid-setting: {name} (value withheld)' in done.stderr.decode()
    assert not found_in({'stdout': done.stdout, 'stderr': done.stderr})
    assert not sandbox.builds.exists(), 'the gate started work'


def test_help_says_what_every_caller_setting_accepts():
    text = gate.__doc__.split('What each listed setting accepts.', 1)[1]
    text = text.replace('CMAKE_{C,CXX,CUDA}_COMPILER_LAUNCHER', ' '.join(
        f'CMAKE_{language}_COMPILER_LAUNCHER' for language in ('C', 'CXX', 'CUDA')))
    words = set(privacy.SourceNames.WORD.findall(text))
    caller = {name for name, rule in privacy.SETTINGS.items() if rule[0] != privacy.LOCK}
    missing = {'PATH', 'HOME', 'PEERSWARM_STATE_DIR', 'CARGO_BUILD_JOBS', *caller} - words
    assert not missing, f'the help does not cover: {sorted(missing)}'


def test_listed_settings_reach_only_their_receivers(tmp_path):
    home, tool = tmp_path / 'home', tmp_path / 'tool'
    home.mkdir()
    _write(tool, '#!/bin/sh\n', 0o755)
    _write(tmp_path / 'PROGRAMS.json', '{}')
    env = {**FAKE_SETTINGS, **LEASE, 'PATH': f'/nonexistent:{tmp_path}:relative', 'HOME': str(home),
           'PEERSWARM_ROOT': str(tmp_path), 'PEERSWARM_BIN': str(tool), 'CUTEAFD_CACHE_ROOT': str(tmp_path),
           'CUTEAFD_KACHE': 'tool', 'CUTEAFD_KACHE_REMOTE': '/nonexistent/remote', 'HF_HOME': str(home),
           'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': str(tmp_path / 'PROGRAMS.json'),
           'RUSTC_WRAPPER': '/gone/scripts/build/compiler-cache.sh', 'CUTEAFD_KACHE_MAX_SIZE': '200GiB'}
    plain = privacy.select(env)
    assert set(plain) == {'PATH', 'HOME', 'USER', 'LOGNAME', *privacy.CHILD_DEFAULTS}
    assert plain['PATH'].split(os.pathsep)[0] == str(tmp_path) and plain['HOME'] == str(home)
    assert set(plain['PATH'].split(os.pathsep)[1:]) <= set(privacy.SYSTEM_BINS)
    cargo = privacy.select(env, privacy.BUILD, privacy.RUST)
    # An unavailable remote is left for compiler-cache.sh, which warns and goes on. Another
    # build's managed wrapper is dropped, so it cannot turn kache off.
    assert set(cargo) - set(plain) == {'CUTEAFD_KACHE', 'CUTEAFD_KACHE_REMOTE', 'CUTEAFD_KACHE_MAX_SIZE', 'HF_HOME',
                                       'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'}
    assert set(privacy.select(env, privacy.LOCK)) - set(plain) == set(LEASE)
    # An empty value keeps its meaning (build-cache-plan.py sets these two).
    empty = {'PATH': str(tmp_path), 'HOME': str(home), 'CUTEAFD_KACHE': '', 'CUTEAFD_KACHE_REMOTE': ''}
    chosen = privacy.select(empty, privacy.BUILD)
    assert chosen['CUTEAFD_KACHE'] == chosen['CUTEAFD_KACHE_REMOTE'] == ''
    # The restart compares its settings with the same choice, so choosing again changes nothing.
    everything = privacy.select(env, *privacy.RECEIVERS)
    assert privacy.select(everything, *privacy.RECEIVERS) == everything


@pytest.mark.parametrize('body, reason', [
    ('echo "$AAA_FIRST_TOKEN"; env; env >&2; return 0', None),
    ('env; env >&2; exit 3', 'setup failed'),
    ('env; env >&2; sleep 60', 'setup timed out'),
    ('env; env >&2; printf "\\377\\376"; printf "\\377" >&2; exit 4', 'setup failed'),
    ('python3() { :; }; exec env', 'setup unavailable'),
])
def test_compiler_cache_setup_never_shares_what_it_prints(tmp_path, monkeypatch, capfd, body, reason):
    _write(tmp_path / 'scripts/build/compiler-cache.sh', f'cuteafd_compiler_cache_setup() {{ {body}; }}\n')
    monkeypatch.setattr(gate, 'HELPER_LOGS', tmp_path / 'logs/private-test')
    real_run = subprocess.run

    def short(command, **kwargs):
        return real_run(command, **{**kwargs, 'timeout': min(kwargs.get('timeout', 2), 2)})
    monkeypatch.setattr(gate.subprocess, 'run', short)
    env = {**FAKE_SETTINGS, 'PATH': os.environ['PATH'], 'HOME': str(tmp_path), 'CUTEAFD_CACHE_ROOT': str(tmp_path)}
    env.pop('BASH_ENV')
    result = gate.compiler_cache_env(tmp_path, tmp_path / 'build', env)
    out, err = capfd.readouterr()
    assert not found_in({'stdout': out.encode(), 'stderr': err.encode()}), 'setup output was shared'
    assert 'using plain compilers' in err and (reason is None or reason in err)
    assert not result.get('CUTEAFD_KACHE_ACTIVE')
    logs = list((tmp_path / 'logs/private-test').glob('*.log'))
    assert logs and all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in logs)


def test_kache_receipt_holds_no_tool_text(tmp_path, monkeypatch):
    warned = tmp_path / 'compiler-cache/warned'  # where the gate's own run folder has it
    _write(warned / 'first-failure', FAKE_SETTINGS['AAA_FIRST_TOKEN'])
    _write(warned / 'timeouts/1', FAKE_SETTINGS['FAVOURITE_COLOUR'])
    text = json.dumps({'summary': {'local_hits': 2, 'misses': 1, 'fakeharmless122': 'fakeharmless122'}})
    monkeypatch.setattr(gate.subprocess, 'run', lambda command, **k: SimpleNamespace(
        returncode=0, stdout=text if '--json' in command else f'{command[0]} 1.99.1 (abcdef123 2026) fakeharmless122\n'))
    receipt = gate.compiler_cache_receipt({'CUTEAFD_KACHE_ACTIVE': '/kache', 'CUTEAFD_KACHE_WARNING_DIR': str(warned),
                                           'RUSTFLAGS': 'fakeharmless122'}, tmp_path / 'target', tmp_path)
    assert not found_in({'receipt': json.dumps(receipt).encode()})
    assert (receipt['mode'], receipt['invocation_timeouts'], receipt['hits'], receipt['misses']) == ('fallback', 1, 2, 1)
    assert receipt['rustc'] == '1.99.1 (abcdef123)'


@pytest.mark.parametrize('nextest', [False, True])
@pytest.mark.parametrize('text, code', [
    ('stale V4 placement inputs: {} regenerate inputs', 'stale-v4-placement-inputs'),
    ('missing live V4 inputs at {}', 'missing-live-v4-inputs'),
    ('required installed PROGRAMS.json missing: {}', 'missing-programs-manifest'),
    ('required PROGRAMS: {}', 'missing-programs-manifest'),
    ('missing placement provenance {}', 'missing-placement-provenance'),
    ('missing placement input {}', 'missing-placement-input'),
    ('stale placement inputs: {}', 'stale-placement-inputs'),
])
@pytest.mark.parametrize('kind', ['LIVE_PLANNERS', 'INSTALLED_PLANNERS', 'MERGE_INSTALLED_PLANNERS'])
def test_planner_failure_text_becomes_a_code(tmp_path, monkeypatch, nextest, text, code, kind):
    test_id = getattr(gate, kind)[0]
    secret = f"{FAKE_SETTINGS['AAA_FIRST_TOKEN']} {FAKE_SETTINGS['SERVICE_URL']}"
    failed = f'test {test_id} ... FAILED\nError: {text.format(secret)}\ntest result: FAILED. 8 passed; 1 failed; 0 ignored\n'
    outputs = iter([(0, '{"reason":"build-finished","success":true}\n'), (101, failed),
                    (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])

    def run_logged(cmd, path, env, cwd, timeout):
        status, output = next(outputs)
        Path(path).write_text(output)
        return status, 1.
    for name, value in {'run_logged': run_logged, 'compiler_cache_env': lambda source, root, env: dict(env),
                        'nextest_for': lambda env: '/nextest' if nextest else None, 'checked': lambda cmd, **k: '',
                        'python_for': lambda source: Path('/python'), 'validate_full_test_ids': lambda *a: {},
                        'prepare_nextest_reuse': lambda source, root, args, env, nextest: dict(
                            cargo_metadata=gate.private_logs(root) / 'nextest-cargo-metadata.json',
                            binaries_metadata=gate.private_logs(root) / 'nextest-binaries-metadata.json',
                            nextest_meta_s=0,
                        ),
                        'parse_nextest': lambda report: ([(8, 1, 0)], [test_id])}.items():
        monkeypatch.setattr(gate, name, value)
    monkeypatch.setattr(gate.HWLOCK, 'peerswarm_bin', lambda: '/peerswarm')
    args = SimpleNamespace(cargo_build_timeout=9, cargo_timeout=9, skip_live_planners=False, full=True)
    result = gate.cargo(ROOT, tmp_path, args, {'HOME': str(tmp_path)})
    assert result['error'] == f'1 failed; placement inputs: {code}'
    verdict, shown = gate.publish(dict(task='t', verdict='failed', status='failed', head='a' * 40, dirty=False,
                                       suites=[result]), tmp_path)
    shared = {'md': shown.encode(), 'json': (tmp_path / 'cpu-gate.json').read_bytes()}
    assert not found_in(shared) and verdict == 'failed' and test_id in shown and code in shown


def test_nextest_report_is_private_and_its_text_is_not_shared(tmp_path, monkeypatch):
    """nextest writes its own JUnit file, with failure output, using the normal umask."""
    secret, test_id = FAKE_SETTINGS['AAA_FIRST_TOKEN'], gate.MERGE_INSTALLED_PLANNERS[0]
    report = gate.private_logs(tmp_path) / 'nextest/cpu-gate/junit.xml'

    def run_logged(cmd, path, env, cwd, timeout):
        if 'nextest' in cmd:
            _write(report, f'<testsuites><testsuite><testcase name="ok"/><testcase name="{test_id}">'
                           f'<failure message="{secret}">{secret}</failure></testcase></testsuite></testsuites>')
        Path(path).write_text('{"reason":"build-finished","success":true}\n' if '--no-run' in cmd else
                              'test result: ok. 1 passed; 0 failed; 0 ignored\n')
        return 100 if 'nextest' in cmd else 0, 1.
    for name, value in {'run_logged': run_logged, 'compiler_cache_env': lambda source, root, env: dict(env),
                        'nextest_for': lambda env: '/nextest', 'checked': lambda cmd, **k: '',
                        'python_for': lambda source: Path('/python'), 'validate_full_test_ids': lambda *a: {},
                        'prepare_nextest_reuse': lambda source, root, args, env, nextest: dict(
                            cargo_metadata=gate.private_logs(root) / 'nextest-cargo-metadata.json',
                            binaries_metadata=gate.private_logs(root) / 'nextest-binaries-metadata.json',
                            nextest_meta_s=0,
                        )}.items():
        monkeypatch.setattr(gate, name, value)
    monkeypatch.setattr(gate.HWLOCK, 'peerswarm_bin', lambda: '/peerswarm')
    args = SimpleNamespace(cargo_build_timeout=9, cargo_timeout=9, skip_live_planners=False)
    result = gate.cargo(ROOT, tmp_path, args, {'HOME': str(tmp_path)})
    assert result['failing'] == [test_id] and result['status'] == 'failed'
    assert stat.S_IMODE(report.stat().st_mode) == 0o600, 'the JUnit report is not 0600'
    _, text = gate.publish(dict(task='t', verdict='failed', status='failed', head='a' * 40, dirty=False,
                                suites=[result]), tmp_path)
    shared = {'md': text.encode(), 'json': (tmp_path / 'cpu-gate.json').read_bytes()}
    assert not found_in(shared), 'the JUnit report text was shared'


def test_failed_helpers_and_uncaught_errors_share_no_text(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(gate, 'HELPER_LOGS', tmp_path / 'logs/private-test')
    secret = FAKE_SETTINGS['AAA_FIRST_TOKEN']
    noisy = f'import sys,time; print({secret!r}, flush=True); print({secret!r}, file=sys.stderr, flush=True); '
    for tail, options in (('sys.exit(3)', {}), ('time.sleep(9)', {'timeout': 1}),
                          ('sys.stderr.buffer.write(bytes([255])); sys.exit(1)', {})):
        with pytest.raises(SystemExit) as stopped:
            gate.checked([sys.executable, '-I', '-c', noisy + tail], **options)
        # The command's own arguments are the caller's; here they hold the fake, so check the output part.
        assert 'private log' in str(stopped.value).rsplit('(', 1)[1]
        assert secret not in str(stopped.value).rsplit('(', 1)[1]
    assert len(list((tmp_path / 'logs/private-test').glob('helper-*.log'))) == 3
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(gate, 'placement_inputs', lambda *a: ({}, None))
    monkeypatch.setattr(gate, 'script_tools', lambda path: Path('/checked/peerswarm'))
    monkeypatch.setattr(gate, 'resolved_child_tools', lambda env: (env['PATH'], {}))
    monkeypatch.setattr(gate, 'toolchain_path', lambda env: (env['PATH'], None))
    monkeypatch.setattr(gate.shutil, 'which', lambda *a, **k: '/tool')
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'boom', '--scripts'])

    def lease():
        raise RuntimeError(f'peerswarm resource hold failed: {secret}')  # quotes the helper's stderr
    monkeypatch.setattr(gate, 'gate_lease', lease)
    assert gate.main() == 1
    out, err = capfd.readouterr()
    task = tmp_path / 'builds/boom'
    shared = {'stdout': out.encode(), 'stderr': err.encode(),
              **{name: (task / name).read_bytes() for name in ('cpu-gate.json', 'cpu-gate.md')}}
    assert not found_in(shared), 'an uncaught error was shared'
    assert b'internal error (RuntimeError; private log ' in shared['cpu-gate.json']


def test_with_no_safe_summary_the_gate_fails_and_names_the_private_log(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'HELPER_LOGS', tmp_path / 'logs/private-test')

    def broken(record):
        raise ValueError(FAKE_SETTINGS['AAA_FIRST_TOKEN'])
    monkeypatch.setattr(gate, 'publishable', broken)
    verdict, text = gate.publish(dict(task='t', verdict='pass', suites=[]), tmp_path)
    payload = (tmp_path / 'cpu-gate.json').read_bytes()
    assert verdict == 'failed' and not found_in({'text': text.encode(), 'json': payload})
    assert 'no safe summary (ValueError; private log ' in text


def test_receipts_hold_only_listed_fields_and_checked_names(tmp_path):
    secret = FAKE_SETTINGS['AAA_FIRST_TOKEN'] + '|`x`\n# heading'
    suite = dict(suite='scripts', status='failed', passed=1, failed=2, failing=[secret, secret + '2'], exit=1,
                 cases={}, free_text=secret, deployment_test_programs=f'/elsewhere/{secret}',
                 placement_inputs={'all': dict(path=f'/elsewhere/{secret}', how='explicit', key='k' * 16)})
    record = dict(task='t', verdict='failed', status='failed', head=secret, dirty=False, suites=[suite],
                  new_failing={'scripts': [secret + '2']}, free_text=secret,
                  scratch=[dict(name=secret, bytes=1), dict(name='pytest:' + secret, bytes=2)])
    # An empty repository, so that no fake value counts as a word from its source.
    subprocess.run(['git', 'init', '-q', str(tmp_path / 'empty')], check=True)
    record['source'] = str(tmp_path / 'empty')
    verdict, text = gate.publish(record, tmp_path)
    payload = (tmp_path / 'cpu-gate.json').read_text()
    assert not found_in({'md': text.encode(), 'json': payload.encode()})
    saved = json.loads(payload)
    assert saved['suites'][0]['failing'] == ['[withheld #1]', '[withheld #2]']
    assert saved['new_failing'] == {'scripts': ['[withheld #2]']}, 'the two failures must stay distinct'
    assert saved['head'] == 'unknown' and {entry['name'] for entry in saved['scratch']} == {'other', 'pytest:other'}


def test_pytest_summary_and_bench_labels_accept_only_their_own_words():
    assert gate.PYTEST_SUMMARY.findall('= 1 failed, 2 passed, 3 warnings in 100.02s (0:01:40) =') == ['1 failed, 2 passed, 3 warnings']
    assert not gate.PYTEST_SUMMARY.findall('fakeharmless122 1 passed in 1.00s')
    # Every word the pinned pytest can write (KNOWN_TYPES, one and many), and no other.
    every = ('1 failed, 2 passed, 3 skipped, 4 deselected, 5 xfailed, 6 xpassed, 7 warnings, 8 errors, '
             '9 subtests passed, 1 subtests failed, 2 subtests skipped')
    for summary in (every, '1 passed, 1 warning, 1 error, 1 subtests passed', 'no tests ran'):
        assert gate.PYTEST_SUMMARY.findall(f'{summary} in 0.01s') == [summary]
    assert set(gate.PYTEST_COUNT.findall(every)) == {
        ('1', 'failed'), ('2', 'passed'), ('3', 'skipped'), ('4', 'deselected'), ('5', 'xfailed'), ('6', 'xpassed'),
        ('7', 'warnings'), ('8', 'errors'), ('9', 'subtests passed'), ('1', 'subtests failed'), ('2', 'subtests skipped')}
    for unknown in ('2 passed, 1 rerun', '2 passed, 1 subtest passed', '2 passed, 1 subtests fakeharmless122',
                    '2 passed, 3 subtests', '2 passed fakeharmless122', '2 passed, 1 SUBPASSED'):
        assert not gate.PYTEST_SUMMARY.findall(f'{unknown} in 0.01s'), unknown
        assert gate.PYTEST_SUMMARY_SHAPE.search(f'{unknown} in 0.01s'), unknown
    assert gate.BENCH_VALUE.findall('round 1.5 us, fakeharmless122 2 us') == [('round', '1.5')]


def test_cases_match_only_one_collected_id():
    ids = ['m.py::t[a - b]', 'm.py::t[a - b - c]', 'm.py::t[x]', 'm.py::u[x]']
    lines = ['m.py::t[a - b - c] - assert 0', 'm.py::u[x]', 'm.py::missing[x] - boom', 'm.py::t[a - b]']
    matched, cases = privacy.match_cases(lines, ids)
    assert matched == {lines[0]: ids[1], lines[1]: ids[3], lines[3]: ids[0]}
    assert cases == {ids[0]: 1, ids[1]: 2, ids[2]: 3, ids[3]: 1}


@pytest.mark.parametrize('certain, code', [(True, 0), (False, 1)])
def test_base_comparison_uses_full_ids_and_fails_when_they_are_uncertain(tmp_path, monkeypatch, certain, code):
    def side(head, ids, sure=True):
        return dict(head=head, dirty=False, moved=False, status='failed', suites=[
            dict(suite='scripts', status='failed', passed=5, failed=len(ids), failing=ids, exit=1, ids_certain=sure)])
    shared = f'm.py::t[{OWN} a]'
    sides = [side('a' * 40, [shared], certain), side('b' * 40, [shared])]
    monkeypatch.setattr(gate, 'gate', lambda *a, **k: sides.pop(0))
    monkeypatch.setattr(gate, 'checked', lambda *a, **k: '')
    args = SimpleNamespace(task='t', source=ROOT, base='base', skip_live_planners=False, scripts=True)
    assert gate.run_gate(args, tmp_path) == code
    # Another case of the same test is new, even though both names are withheld.
    sides[:] = [side('a' * 40, [f'm.py::t[{OWN} b]']), side('b' * 40, [shared])]
    assert gate.run_gate(args, tmp_path) == 1
    assert len(json.loads((tmp_path / 'cpu-gate.json').read_text())['new_failing']['scripts']) == 1


def test_private_files_are_new_and_the_umask_is_unchanged(tmp_path):
    before = os.umask(0o022)
    os.umask(before)
    folder = privacy.private_directory(tmp_path / 'logs/private-x')
    with privacy.create_private(folder / 'a.log') as output:
        output.write('\udcff')
    assert stat.S_IMODE((folder / 'a.log').stat().st_mode) == 0o600 and stat.S_IMODE(folder.stat().st_mode) == 0o700
    with pytest.raises(FileExistsError):
        privacy.create_private(folder / 'a.log')
    (folder / 'link.log').symlink_to(folder / 'target')
    with pytest.raises(FileExistsError):
        privacy.create_private(folder / 'link.log')
    (tmp_path / 'open').mkdir(mode=0o755)
    with pytest.raises(PermissionError):
        privacy.private_directory(tmp_path / 'open')
    after = os.umask(before)
    os.umask(before)
    assert after == before


# ---- Review #450 and gate #2125 ----

def _rust_steps(monkeypatch, tmp_path, on_command, nextest=True, after=lambda number: None):
    """cargo() and benches() with fake commands; on_command(number, cmd) runs as each one starts, after(number) as it ends."""
    (tmp_path / 'one/t').mkdir(parents=True)
    link = tmp_path / 'link'
    link.symlink_to(tmp_path / 'one')
    started = []
    listed = ''.join(f'{name}: test\n' for name in {*gate.FULL_TESTS, *gate.MERGE_INSTALLED_PLANNERS})

    def run_logged(cmd, path, env, cwd, timeout, stderr_path=None):
        on_command(len(started), cmd)
        started.append(cmd)
        if stderr_path is not None:
            Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
            Path(stderr_path).write_text('')
        Path(path).write_text('{"reason":"build-finished","success":true}\n' if '--no-run' in cmd else
                              '{}' if ('metadata' in cmd or '--list-type' in cmd) else
                              listed if '--list' in cmd else 'test result: ok. 1 passed; 0 failed; 0 ignored\n')
        after(len(started) - 1)
        return 0, 1.
    for name, value in {'BUILDS': link, 'run_logged': run_logged, 'assert_build_filesystem': lambda path: None,
                        'compiler_cache_env': lambda source, root, env: dict(env),
                        'compiler_cache_receipt': lambda env, target, run: {},
                        'nextest_for': lambda env: '/nextest' if nextest else None,
                        'python_for': lambda source: Path('/python'),
                        'parse_nextest': lambda report: ([(1, 0, 0)], [])}.items():
        monkeypatch.setattr(gate, name, value)
    monkeypatch.setattr(gate.HWLOCK, 'peerswarm_bin', lambda: '/peerswarm')
    return link, started


RUST_COMMANDS = ('build', *('slow build',) * len(dict.fromkeys(crate for crate, _ in gate.SLOW_TESTS)),
                 'test list', 'nextest cargo metadata', 'nextest binaries metadata',
                 'tests', 'doc tests', *('slow test',) * len(gate.SLOW_TESTS))


@pytest.mark.parametrize('swapped_before', range(1, len(RUST_COMMANDS) + 1))
def test_the_build_folder_is_checked_before_every_cargo_command_that_can_compile(tmp_path, monkeypatch, swapped_before):
    """The folder is replaced while one command runs. The next one must not start (review #450)."""
    def swap(number):
        if number == swapped_before - 1:  # after this command's own check: seen before the next one
            shutil.copytree(tmp_path / 'one', tmp_path / 'two')  # the same files in another folder
            link.unlink()
            link.symlink_to(tmp_path / 'two')
    link, started = _rust_steps(monkeypatch, tmp_path, lambda number, cmd: None, after=swap)
    args = SimpleNamespace(cargo_build_timeout=9, cargo_timeout=9, skip_live_planners=False, slow=True)
    if swapped_before == len(RUST_COMMANDS):
        # The stated limit: nothing checks after the last command has started.
        assert gate.cargo(ROOT, link / 't', args, {'HOME': str(tmp_path)})['status'] == 'pass'
        assert len(started) == len(RUST_COMMANDS)
        return
    with pytest.raises(SystemExit, match='build-root-changed') as stopped:
        gate.cargo(ROOT, link / 't', args, {'HOME': str(tmp_path)})
    assert len(started) == swapped_before, f'{RUST_COMMANDS[swapped_before]} started in a changed build folder'
    assert str(tmp_path) not in str(stopped.value)


@pytest.mark.parametrize('swapped_before', [1, 2])
def test_the_build_folder_is_checked_before_each_bench_command(tmp_path, monkeypatch, swapped_before):
    def swap(number):
        if number == swapped_before - 1:
            shutil.copytree(tmp_path / 'one', tmp_path / 'two')
            link.unlink()
            link.symlink_to(tmp_path / 'two')
    link, started = _rust_steps(monkeypatch, tmp_path, lambda number, cmd: None, after=swap)
    args = SimpleNamespace(cargo_build_timeout=9, cargo_timeout=9)
    if swapped_before == 2 * len(gate.BENCHES):
        assert gate.benches(ROOT, link / 't', args, {'HOME': str(tmp_path)})['status'] == 'pass'
        return
    with pytest.raises(SystemExit, match='build-root-changed'):
        gate.benches(ROOT, link / 't', args, {'HOME': str(tmp_path)})
    assert len(started) == swapped_before, 'a bench command started in a changed build folder'


@pytest.mark.parametrize('suite', ['cargo', 'benches'])
def test_cargo_starts_only_in_the_folder_whose_filesystem_was_checked(tmp_path, monkeypatch, suite):
    """Replaced at the same path after the check and before the wrapper is made: a new
    identity taken then would accept the replacement (review #450)."""
    codes = []

    def start_wrapper(number, cmd):
        if '--no-run' in cmd:  # what `peerswarm resource exec` would start once the lock is granted
            wrapper = cmd[cmd.index(sys.executable):cmd.index('cargo')] + ['true']
            codes.append(subprocess.run(wrapper, env={'CUTEAFD_BUILD_ROOT': str(tmp_path / 'one'),
                                                      'PATH': os.environ['PATH']}, capture_output=True).returncode)
    link, started = _rust_steps(monkeypatch, tmp_path, start_wrapper)
    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', lambda locks, command, **k: ['/peerswarm', '--', *command])
    real_log, swapped = gate.log, []

    def log(message):  # runs between the folder check and the wrapper's construction
        if 'compiling' in message and not swapped:
            (tmp_path / 'one').rename(tmp_path / 'moved')
            (tmp_path / 'one/t').mkdir(parents=True)
            swapped.append(True)
        real_log(message)
    monkeypatch.setattr(gate, 'log', log)
    args = SimpleNamespace(cargo_build_timeout=9, cargo_timeout=9, skip_live_planners=False)
    env = {'HOME': str(tmp_path), 'CUTEAFD_BUILD_ROOT': str(tmp_path / 'one')}
    try:
        getattr(gate, suite)(ROOT, link / 't', args, env)
    except SystemExit:
        pass  # a later check may also stop the gate; the wrapper's answer is what matters
    assert swapped and codes[:1] == [privacy.CHANGED_FOLDER_EXIT], 'Cargo would start in a folder that was never checked'


def test_a_folder_replaced_during_the_filesystem_check_is_not_recorded_as_checked(tmp_path, monkeypatch):
    (tmp_path / 'one/t').mkdir(parents=True)
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'one')

    def check(path):
        if (tmp_path / 'one').exists() and not (tmp_path / 'moved').exists():
            (tmp_path / 'one').rename(tmp_path / 'moved')
            (tmp_path / 'one/t').mkdir(parents=True)
    monkeypatch.setattr(gate, 'assert_build_filesystem', check)
    with pytest.raises(SystemExit, match='build-root-changed'):
        gate.build_folder(tmp_path / 'one/t')
    assert str(tmp_path / 'one') not in gate.BUILD_FOLDERS, 'the replacement was recorded as the checked folder'


def test_two_runs_of_one_task_have_their_own_nextest_config_and_report(tmp_path, monkeypatch):
    """Focused runs take no gate lease, so two can overlap. The second starts while the first's
    nextest is about to read its config (review #450)."""
    results, arguments = {}, SimpleNamespace(cargo_build_timeout=9, cargo_timeout=9, skip_live_planners=True,
                                             cargo_filter='some_test')

    def fake_nextest(number, cmd):
        if 'nextest' not in cmd or 'run' not in cmd:
            return
        run = gate.RUN_ID
        if run == 'first':  # the other run does everything before this nextest reads its config
            monkeypatch.setattr(gate, 'RUN_ID', 'second')
            results['second'] = gate.cargo(ROOT, link / 't', arguments, {'HOME': str(tmp_path)})
            monkeypatch.setattr(gate, 'RUN_ID', 'first')
        import tomllib
        config = tomllib.loads(Path(cmd[cmd.index('--config-file') + 1]).read_text())
        _write(Path(config['store']['dir']) / 'cpu-gate/junit.xml',
               f'<testsuites><testsuite><testcase name="{run}"/></testsuite></testsuites>')
    link, started = _rust_steps(monkeypatch, tmp_path, fake_nextest)
    monkeypatch.setattr(gate, 'parse_nextest', PARSE_NEXTEST)
    monkeypatch.setattr(gate, 'RUN_ID', 'first')
    results['first'] = gate.cargo(ROOT, link / 't', arguments, {'HOME': str(tmp_path)})
    nextest_runs = [cmd for cmd in started if 'nextest' in cmd and 'run' in cmd]
    configs = [cmd[cmd.index('--config-file') + 1] for cmd in nextest_runs]
    cargo_metas = [cmd[cmd.index('--cargo-metadata') + 1] for cmd in nextest_runs]
    bin_metas = [cmd[cmd.index('--binaries-metadata') + 1] for cmd in nextest_runs]
    assert len(set(configs)) == 2, 'both runs use one nextest config'
    assert len(set(cargo_metas)) == 2 and len(set(bin_metas)) == 2, 'both runs share nextest metadata'
    for run in ('first', 'second'):
        assert results[run]['status'] == 'pass', f'the {run} run lost its report to the other run'
        assert f'private-{run}/' in next(config for config in configs if f'private-{run}/' in config)
        assert f'private-{run}/' in next(meta for meta in cargo_metas if f'private-{run}/' in meta)
        assert f'private-{run}/' in next(meta for meta in bin_metas if f'private-{run}/' in meta)
        report = (link / f't/logs/private-{run}/nextest/cpu-gate/junit.xml').read_text()
        assert f'name="{run}"' in report, f"the {run} run's report holds the other run's results"


PARSE_NEXTEST = gate.parse_nextest


def test_fetch_and_offline_builds_use_the_same_target_rules(tmp_path, monkeypatch):
    """A fetch limited to the host target can miss what a configured build.target needs offline (review #450)."""
    calls = []

    def run_logged(cmd, path, env, cwd, timeout):
        calls.append((cmd, cwd))
        return 0, 1.
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: pytest.fail('asked rustc for a target'))
    args = SimpleNamespace(cargo_build_timeout=9)
    assert gate.fetch_dependencies(tmp_path, tmp_path, args, {'HOME': str(tmp_path)}) is None
    (cmd, cwd), = calls
    assert cmd[cmd.index('cargo'):] == ['cargo', 'fetch', '--locked'] and cwd == tmp_path / 'rust'
    assert not any(part.startswith('--target') for part in cmd), 'the fetch names a target that the build may not use'
    # No Cargo command of the gate names one either, so both follow the same configuration.
    source = (ROOT / 'scripts/dev/cpu-gate').read_text()
    assert "'--target'" not in source and 'CARGO_BUILD_TARGET' not in source


RUSTUP_PROBE = '#!/bin/sh\nenv >>"{record}"\n[ "$1" = which ] && echo "{cargo}"\n'


def test_the_rustup_probe_gets_only_the_settings_it_needs(tmp_path, monkeypatch):
    """Every caller passes the gate's whole environment (review #450)."""
    record, home = tmp_path / 'record', tmp_path / 'home'
    cargo = tmp_path / 'toolchains/1.99.1/bin/cargo'
    for tool in (cargo, cargo.with_name('rustc')):
        _write(tool, '#!/bin/sh\n', 0o755)
    for root in (tmp_path / 'opt-rustup', home / '.rustup'):
        _write(root / 'bin/rustup', RUSTUP_PROBE.format(record=record, cargo=cargo), 0o755)
    (tmp_path / 'cargo-home').mkdir()
    env = {**FAKE_SETTINGS, **LEASE, 'PATH': '/usr/bin:/bin', 'HOME': str(home), 'CARGO_HOME': str(tmp_path / 'cargo-home'),
           'RUSTUP_HOME': str(home / '.rustup'), 'CUTEAFD_CACHE_ROOT': str(tmp_path / 'fakecache122'),
           'PEERSWARM_CACHES': str(tmp_path / 'fakecache122'), 'PEERSWARM_ROOT': str(tmp_path / 'fakeroot122'),
           'PEERSWARM_STATE_DIR': str(tmp_path / 'fakestate122'), 'CUTEAFD_BUILD_ROOT': str(tmp_path / 'fakebuild122'),
           'HF_HOME': str(tmp_path / 'fakehf122')}
    needles = NEEDLES + LEASE_NEEDLES + ('fakecache122', 'fakeroot122', 'fakestate122', 'fakebuild122', 'fakehf122')
    subprocess.run([str(home / '.rustup/bin/rustup'), 'which', 'cargo'], env=env, check=True, capture_output=True)
    assert found_in({'probe': record.read_bytes()}, needles), 'the fake rustup records nothing, so this test proves nothing'
    allowed = {'PATH', 'HOME', 'USER', 'LOGNAME', *privacy.CHILD_DEFAULTS, 'RUSTUP_HOME', 'CARGO_HOME', 'PWD', 'SHLVL', '_',
               'OLDPWD'}
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'opt-rustup')
    probe = gate.rustup_toolchain_bin  # toolchain_bins() uses its default root, /opt/rustup: point that here
    monkeypatch.setattr(gate, 'rustup_toolchain_bin',
                        lambda root=None, env=None: probe(root=root or tmp_path / 'opt-rustup', env=env))
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    callers = {
        'direct': lambda: probe(root=home / '.rustup', env=env),
        'resolved_child_tools': lambda: gate.resolved_child_tools(env),
        'toolchain_path': lambda: gate.toolchain_path({**env, 'PATH': '/nonexistent'}),
    }
    for caller, call in callers.items():
        record.write_text('')
        call()
        seen = record.read_text()
        assert seen, f'{caller} did not start rustup'
        assert not found_in({caller: seen.encode()}, needles), f'{caller} gave rustup a gate-only or unlisted setting'
        names = {line.split('=', 1)[0] for line in seen.splitlines() if '=' in line}
        assert names <= allowed, f'{caller} gave rustup: {sorted(names - allowed)}'
        assert f'CARGO_HOME={tmp_path}/cargo-home' in seen and 'RUSTUP_HOME=' in seen
    # The same answer as before: the toolchain that rustup names, nothing installed or chosen by the gate.
    record.write_text('')
    assert probe(root=home / '.rustup', env=env) == cargo.parent
    assert record.read_text().count('RUSTUP_HOME=') == 1 and 'RUSTUP_TOOLCHAIN' not in record.read_text()


CHECKOUT_PEERSWARM = '#!/bin/sh\necho started >>"{started}"\n[ "$1" = --version ] && echo "peerswarm checkout"\nexit 0\n'
PEERSWARM_BIN_UNCHECKED = (("HWLOCK.peerswarm_bin = peerswarm_program  # exec_argv() and hold() look it up in the module\n", ''),)


def test_a_custom_peerswarm_never_falls_back_to_the_checkouts_scheduler(tmp_path):
    """A bare name passed the check, but the lock client does not look on PATH (review #450)."""
    def run(name, changes=()):
        sandbox = Sandbox(tmp_path / name, probe='def test_fine(): pass\n', changes=changes)
        started = sandbox.root / 'started'
        _write(sandbox.repo / 'peerswarm/target/release/peerswarm', CHECKOUT_PEERSWARM.format(started=started), 0o755)
        _write(sandbox.root / 'bin/peerswarm-custom', FAKE_PEERSWARM.replace('LIMIT', 'None'), 0o755)
        if changes:  # the old check: a name found on PATH is enough
            library = sandbox.repo / 'scripts/lib/gate_privacy.py'
            text = library.read_text().replace("'PEERSWARM_BIN': (GATE, _program,", "'PEERSWARM_BIN': (GATE, _executable,")
            assert text.count("'PEERSWARM_BIN': (GATE, _executable,") == 1
            library.write_text(text)
        env = sandbox.settings({})
        env.update(PEERSWARM_BIN='peerswarm-custom', PATH=os.pathsep.join((str(sandbox.root / 'bin'), env['PATH'])))
        done = subprocess.run([sys.executable, str(sandbox.repo / 'scripts/dev/cpu-gate'), '--task', 't',
                               '--scripts', 'scripts/tests/test_probe.py'], env=env, capture_output=True, timeout=120,
                              cwd=sandbox.root)
        return done, started.exists()

    _, started = run('control', PEERSWARM_BIN_UNCHECKED)
    assert started, "the unprotected copy did not start the checkout's scheduler, so this test proves nothing"
    done, started = run('subject')
    assert not started, "the checkout's scheduler was started instead of the custom one"
    assert done.returncode == gate.BAD_SETTING_EXIT and b'invalid-setting: PEERSWARM_BIN (value withheld)' in done.stderr


def test_a_checked_peerswarm_is_the_program_that_runs_or_the_gate_stops(tmp_path, monkeypatch):
    home, custom = tmp_path / 'home', tmp_path / 'bin/peerswarm-custom'
    home.mkdir()
    _write(custom, '#!/bin/sh\n', 0o755)
    _write(tmp_path / 'checkout/peerswarm.toml', '')
    _write(tmp_path / 'checkout/peerswarm/target/release/peerswarm', '#!/bin/sh\n', 0o755)
    env = {'PATH': f'{tmp_path}/bin:/usr/bin:/bin', 'HOME': str(home)}
    for bad in ('peerswarm-custom', 'bin/peerswarm-custom', './peerswarm-custom', str(tmp_path / 'bin'),
                str(tmp_path / 'missing')):
        with pytest.raises(privacy.BadSetting):
            privacy.select({**env, 'PEERSWARM_BIN': bad}, privacy.GATE)
    assert privacy.select({**env, 'PEERSWARM_BIN': str(custom)}, privacy.GATE)['PEERSWARM_BIN'] == str(custom)
    monkeypatch.setenv('PEERSWARM_ROOT', str(tmp_path / 'checkout'))
    monkeypatch.setenv('PEERSWARM_BIN', str(custom))
    assert gate.HWLOCK.exec_argv(['build'], ['true'])[0] == str(custom) == gate.HWLOCK.peerswarm_bin()
    custom.chmod(0o644)  # unusable after it was checked
    assert gate._FIND_PEERSWARM() == str(tmp_path / 'checkout/peerswarm/target/release/peerswarm'), \
        'the lock client alone does not fall back, so this test proves nothing'
    for use in (lambda: gate.HWLOCK.exec_argv(['build'], ['true']), lambda: gate.script_tools(env['PATH']),
                lambda: gate.HWLOCK.hold(['cpu-gate']).__enter__()):
        with pytest.raises(SystemExit, match='unusable-tool: PEERSWARM_BIN') as stopped:
            use()
        assert str(tmp_path) not in str(stopped.value)
    # An empty value is refused too (review #462): it would quietly run the normal program.
    with pytest.raises(privacy.BadSetting) as refused:
        privacy.select({**env, 'PEERSWARM_BIN': ''}, privacy.GATE)
    assert refused.value.args == ('PEERSWARM_BIN',)
    monkeypatch.setenv('PEERSWARM_BIN', '')
    with pytest.raises(SystemExit, match='unusable-tool: PEERSWARM_BIN'):
        gate.HWLOCK.peerswarm_bin()
    monkeypatch.delenv('PEERSWARM_BIN')
    assert gate.HWLOCK.peerswarm_bin() == str(tmp_path / 'checkout/peerswarm/target/release/peerswarm')


OLD_HELPER = '''cuteafd_compiler_cache_setup() {
  mkdir -p "$1/compiler-cache"
  export CUTEAFD_KACHE_ACTIVE="$FAKE_KACHE" CUTEAFD_KACHE_MODE=enabled
  export KACHE_CONFIG="$HOME/$AAA_FIRST_TOKEN/compiler-cache/config.toml"
  export CUTEAFD_KACHE_WARNING_DIR="$HOME/$AAA_FIRST_TOKEN/compiler-cache/warned"
  mkdir -p "$CUTEAFD_KACHE_WARNING_DIR" && echo x >"$CUTEAFD_KACHE_WARNING_DIR/first-failure"
}
'''


def test_the_cache_receipt_never_publishes_a_source_checkouts_own_paths(tmp_path, monkeypatch):
    """An older --source checkout's helper builds its paths from run-time data (review #450)."""
    _write(tmp_path / 'source/scripts/build/compiler-cache.sh', OLD_HELPER)
    _write(tmp_path / 'kache', f'#!/bin/sh\necho started >>{tmp_path}/kache-started\n', 0o755)
    monkeypatch.setattr(gate, 'HELPER_LOGS', tmp_path / 'logs/private-test')
    run, target = tmp_path / 'head/compiler-cache-runs/run', tmp_path / 'head/target'
    env = gate.compiler_cache_env(tmp_path / 'source', run, {
        'PATH': os.environ['PATH'], 'HOME': str(tmp_path), 'CUTEAFD_CACHE_ROOT': str(tmp_path),
        'FAKE_KACHE': str(tmp_path / 'kache'), 'AAA_FIRST_TOKEN': FAKE_SETTINGS['AAA_FIRST_TOKEN']})
    assert found_in({'helper': json.dumps(env).encode()}, FIRST), \
        'the helper handed back no run-time text, so this test proves nothing'
    receipt = gate.compiler_cache_receipt(env, target, run)
    suite = dict(suite='cargo', status='pass', passed=1, failed=0, failing=[], compiler_cache=receipt)
    _, text = gate.publish(dict(task='t', verdict='pass', status='pass', head='a' * 40, dirty=False, suites=[suite]), tmp_path)
    shared = {'receipt': json.dumps(receipt).encode(), 'md': text.encode(), 'json': (tmp_path / 'cpu-gate.json').read_bytes()}
    assert not found_in(shared, FIRST), "the helper's own path was published"
    assert (receipt['mode'], receipt['paths_error']) == ('unverified', gate.CACHE_PATHS_UNVERIFIED)
    assert 'fallback_record' not in receipt and receipt['event_root'] == '(withheld)'
    assert not (tmp_path / 'kache-started').exists(), 'statistics were read from a folder the gate did not check'
    # The gate's own places are shown as before.
    own = gate.compiler_cache_receipt({'KACHE_CONFIG': str(run / 'compiler-cache/config.toml'),
                                       'CUTEAFD_KACHE_WARNING_DIR': str(run / 'compiler-cache/warned')}, target, run)
    assert own['event_root'] == str(run) and own['mode'] == 'plain' and 'paths_error' not in own


FAILING_KACHE = '''#!/bin/sh
[ "$1" = --version ] && exit 0
stat -c %a "{run}" >>"{seen}"
exit {code}
'''


@pytest.mark.parametrize('suite', ['cargo', 'benches'])
@pytest.mark.parametrize('code, record', [(1, 'warned/first-failure'), (124, 'warned/timeouts/*')])
def test_compiler_cache_records_with_full_arguments_stay_private(tmp_path, monkeypatch, suite, code, record):
    """compiler-cache.sh writes `$*` with the normal umask (review #450). Its folder is 0700 first."""
    previous = os.umask(0o022)
    try:
        folders = []
        real = gate.compiler_cache_env

        def recorded(source, root, env):
            folders.append(root)
            _write(tmp_path / 'kache', FAILING_KACHE.format(run=root, seen=tmp_path / 'seen', code=code), 0o755)
            return real(source, root, {**env, 'PATH': os.environ['PATH'], 'CUTEAFD_KACHE': str(tmp_path / 'kache'),
                                       'CUTEAFD_KACHE_CACHE_DIR': str(tmp_path / 'store')})
        link, started = _rust_steps(monkeypatch, tmp_path, lambda number, cmd: None, nextest=False)
        monkeypatch.setattr(gate, 'compiler_cache_env', recorded)
        monkeypatch.setattr(gate, 'HELPER_LOGS', tmp_path / 'logs/private-test')
        captured = []
        run_logged = gate.run_logged
        monkeypatch.setattr(gate, 'run_logged', lambda cmd, path, env, *a: (captured.append(env), run_logged(cmd, path, env, *a))[1])
        args = SimpleNamespace(cargo_build_timeout=9, cargo_timeout=9, skip_live_planners=True, cargo_filter='some_test')
        getattr(gate, suite)(ROOT, link / 't', args, {'HOME': str(tmp_path)})
        (run,), env = folders, captured[0]
        assert env.get('CUTEAFD_KACHE_ACTIVE') == str(tmp_path / 'kache'), 'kache is off, so this test proves nothing'
        # One compiler call through the real wrapper, as Cargo makes it.
        done = subprocess.run([env['RUSTC_WRAPPER'], 'true', '--cfg', FAKE_SETTINGS['AAA_FIRST_TOKEN']],
                              env={name: value for name, value in env.items() if not name.startswith('PEERSWARM_')},
                              capture_output=True, timeout=60)
        assert done.returncode == 0
        records = list((run / 'compiler-cache').glob(record))
        assert records and found_in({'record': records[0].read_bytes()}, FIRST), \
            'the wrapper wrote no arguments, so this test proves nothing'
        assert run.parent == link / 't/compiler-cache-runs'
        info = run.stat()
        assert stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.getuid(), \
            "another user can reach the compiler cache's records"
        assert (tmp_path / 'seen').read_text().split() == ['700'], 'the folder was not private before the first record'
    finally:
        os.umask(previous)


NO_KEY = PUBLICATIONS.replace("def checkout_fingerprints(root): return {'all': {}, 'v4': {}}",
                              "def checkout_fingerprints(root): raise ValueError('an older checkout')")
INHERITED_SET_KEPT = (("        if entry:\n            if entry.get('matches') is False:\n                entry = {}\n",
                       "        if entry and not env.get(variable):\n"),)


def test_an_inherited_set_that_was_never_checked_is_not_used(tmp_path):
    """No key can be computed (an older --source checkout), so the inherited set cannot be checked (review #450)."""
    def run(name, changes=()):
        sandbox = Sandbox(tmp_path / name, rust=True, changes=changes)
        assert NO_KEY != PUBLICATIONS
        _write(sandbox.repo / 'scripts/lib/placement_publications.py', NO_KEY)
        shutil.copy2(ROOT / 'rust/crates/cuteafd-core/src/paths.rs', sandbox.repo / 'rust/probe/src/paths.rs')
        _write(sandbox.repo / 'rust/probe/src/lib.rs', '#![allow(dead_code)]\nmod paths;\n#[test]\nfn reads_the_set() {\n'
               '    assert!(std::fs::read(paths::placement_inputs_manifest().unwrap()).is_ok(), "no placement set");\n}\n')
        inherited = sandbox.root / 'inherited/share/PROGRAMS.json'
        _write(inherited, '{}')
        return sandbox.run('--cargo', 'reads_the_set', extra={'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': str(inherited)})

    control = run('control', INHERITED_SET_KEPT)
    assert control.code == 0, 'the unprotected copy did not read the inherited set, so this test proves nothing'
    subject = run('subject')
    assert subject.code == 1 and subject.record['suites'][0]['failed'] == 1, 'the test read a set that was never checked'
    assert found_in(subject.raw, ('no placement set',))
    assert subject.record['placement_inputs']['all'] == {'key': 'unknown', 'how': None, 'path': None}


ID_PROBE = '''
import pytest
@pytest.mark.parametrize('value', VALUES, ids=IDS)
def test_case(value): assert value != FAILS
'''
PREFIX_TRUSTED = (("    ids, cases = privacy.match_cases(lines, [*unreadable, *collected])\n",
                   "    ids, cases = {line: line.split(' - ', 1)[0] for line in lines}, {name: 1 for name in collected}\n"),)


@pytest.mark.parametrize('ids', [['foo', 'foo] - old', 'foo] - new'], ['foo] - old', 'foo] - new'],
                                 ['a | `b` - c', 'a | `b` - d'], ['x - y] - z', 'x - y]  - z']])
def test_a_new_failure_is_never_hidden_as_a_known_one(tmp_path, ids):
    """`t[foo] - old]` fails in the base and `t[foo] - new]` here: cut at ` - `, both look like `t[foo]` (review #450)."""
    def run(name, changes=()):
        sandbox = Sandbox(tmp_path / name, probe='def test_fine(): pass\n', changes=changes)

        def commit(fails):
            probe = ID_PROBE.replace('VALUES', repr(list(range(len(ids))))).replace('IDS', repr(ids))
            _write(sandbox.repo / 'scripts/tests/test_probe.py', 'def test_fine(): pass\n' + probe.replace('FAILS', str(fails)))
            for command in (['add', '.'], ['-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-qm', 'x']):
                subprocess.run(['git', '-C', str(sandbox.repo), *command], check=True, capture_output=True,
                               env=sandbox.settings({}))
        commit(len(ids) - 2)  # the base: the case before last fails
        commit(len(ids) - 1)  # here: the last case fails instead
        return sandbox.run('--scripts', 'scripts/tests/test_probe.py', '--base', 'HEAD~1', extra={})

    control = run('control', PREFIX_TRUSTED)
    assert control.record['base']['suites'][0]['failed'] == control.record['suites'][0]['failed'] == 1
    assert control.code == 0 and control.record['verdict'] == 'pass', \
        'the unprotected copy did not hide the new failure, so this test proves nothing'
    subject = run('subject')
    assert subject.code == 1 and subject.record['verdict'] == 'failed', 'a new failure was hidden as a known one'
    suite = subject.record['suites'][0]
    if suite['ids_certain']:  # exact ids: the new one is named by its place, never by its text
        assert subject.record['new_failing'] == {'scripts': [f'scripts/tests/test_probe.py::test_case[case {len(ids)}]']}
    else:
        assert ids[0] == 'foo', 'only the id that fits two listed tests may be uncertain'
    shared = b''.join(subject.shared.values())
    assert b'old]' not in shared and b'new]' not in shared and b'`b`' not in shared, 'a parameter was shared'


def test_ids_come_from_collection_and_an_ambiguous_line_is_uncertain(tmp_path, monkeypatch):
    module = 'scripts/tests/test_cpu_gate_privacy.py'
    listed = [f'{module}::t[foo]', f'{module}::t[foo] - old]', f'{module}::t[bar] - x]', f'{module}::u']
    (tmp_path / 'logs').mkdir()

    ending = ['4 tests collected in 0.01s']
    status = [0]

    def run_logged(cmd, path, env, cwd, timeout):
        assert '--collect-only' in cmd and cmd[-1] == module
        Path(path).write_text('\n'.join([*listed, *ending]) + '\n')
        return status[0], 1.
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    args = SimpleNamespace(scripts_timeout=9)

    def ids(*lines):
        return gate.pytest_ids(ROOT, tmp_path, args, {}, sys.executable, list(lines))
    cases = dict(zip(listed, (1, 2, 3, 1)))
    assert ids(f'{module}::t[bar] - x] - assert 0', f'{module}::u') == (sorted([listed[2], listed[3]]), cases, True)
    # A file fails without a test only when this collection itself could not read it (review #462).
    assert ids(f'{module} - ImportError')[2] is False, 'a file that collects was taken as a collection error'
    # A collection that stopped, was cut, or disagrees with its own last line is not used at all.
    for ending[:] in ([], ['3 tests collected in 0.01s'], ['4 tests collected, 1 error in 0.01s'],
                      ['no tests collected in 0.01s'], ['4 tests collected (1 deselected) in 0.01s']):
        assert ids(f'{module}::u') == ([f'{module}::u'], {}, False), f'an incomplete collection was used: {ending}'
    ending[:] = ['4/5 tests collected (1 deselected) in 0.01s']
    assert ids(f'{module}::u')[2] is True
    status[0] = 124
    assert ids(f'{module}::u')[2] is False
    status[0] = 0
    ending.append('timeout after collection')
    assert ids(f'{module}::u')[2] is False
    listed[:], ending[:] = [], [f'ERROR {module} - ImportError', 'no tests collected, 1 error in 0.01s']
    status[0] = 2
    assert ids(f'{module} - ImportError') == ([module], {}, True)
    status[0] = 0
    listed[:], ending[:] = [f'{module}::t[foo]', f'{module}::t[foo] - old]', f'{module}::t[bar] - x]', f'{module}::u'], \
        ['4 tests collected in 0.01s']
    # Fits two listed tests: kept whole and uncertain, never cut to the shorter id.
    line = f'{module}::t[foo] - old]'
    assert ids(line) == ([line], cases, False)
    # Not listed, or not a tracked file: uncertain too.
    for line in (f'{module}::gone - boom', 'scripts/tests/not_tracked.py::t', 'scripts/tests/not_tracked.py - boom'):
        assert ids(line)[2] is False, line


def test_real_collection_error_with_detail_is_certain(tmp_path):
    sandbox = Sandbox(tmp_path, probe='raise RuntimeError("fake collection failure")\n')
    sandbox.run('--scripts', 'scripts/tests/test_probe.py', extra={}, jobs=1)
    suite = sandbox.record['suites'][0]
    assert sandbox.code == 1
    assert suite['failed'] == 1 and suite['ids_certain'] is True
    assert suite['failing'] == ['scripts/tests/test_probe.py']


SUBTESTS_PROBE = '''
def test_plain(): pass
def test_with_subtests(subtests):
    for number in range(3):
        with subtests.test(number=number):
            assert number != FAILS
'''


@pytest.mark.parametrize('fails, code', [(-1, 0), (1, 1)])
def test_a_real_run_with_subtests_is_counted_by_its_tests(tmp_path, fails, code):
    """#2125 ended `..., 286 subtests passed`, and the gate recorded 0/0/0 and no summary."""
    subject = Sandbox(tmp_path, probe=SUBTESTS_PROBE.replace('FAILS', str(fails)))
    subject.run('--scripts', 'scripts/tests/test_probe.py', extra={})
    suite = subject.record['suites'][0]
    assert found_in(subject.raw, ('subtests passed in ',)), 'pytest wrote no subtest count, so this test proves nothing'
    assert (subject.code, suite.get('error')) == (code, None if code == 0 else '2 failed'), 'the summary was not accepted'
    if code == 0:
        assert (suite['status'], suite['passed'], suite['failed'], suite['subtests']) == ('pass', 2, 0, {'passed': 3})
    else:
        # pytest 9.1.1 counts the failed subtest and the test that holds it as `failed`.
        assert (suite['status'], suite['exit'], suite['passed'], suite['subtests']) == ('failed', 1, 1, {'passed': 2})
        assert suite['failed'] == 2 and suite['failing'] == ['scripts/tests/test_probe.py::test_with_subtests']


@pytest.mark.parametrize('summary, exit_code, status, error', [
    ('7883 passed, 55 skipped, 3 warnings, 286 subtests passed', 0, 'pass', None),
    ('1 passed, 1 subtests passed', 0, 'pass', None),
    ('5 passed, 2 subtests passed, 1 subtests failed', 0, 'failed', '0 failed, 1 subtests failed'),
    ('5 passed, 2 subtests skipped', 0, 'pass', None),
    ('286 subtests passed', 0, 'failed', 'no pytest summary parsed (nothing ran?)'),
    ('5 passed, 1 rerun', 0, 'failed', 'unknown-pytest-summary'),
    ('5 passed, 286 subtests fakeharmless122', 0, 'failed', 'unknown-pytest-summary'),
    ('1 failed, 7883 passed, 55 skipped, 3 warnings, 286 subtests passed', 1, 'failed', '1 failed'),
    ('5 passed, 1 error, 2 xfailed, 1 xpassed, 4 deselected', 1, 'failed', '1 failed'),
])
def test_subtest_counts_are_never_test_counts_and_unknown_words_fail(tmp_path, monkeypatch, summary, exit_code, status, error):
    (tmp_path / 'logs').mkdir()
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/python'))
    monkeypatch.setattr(gate, 'script_tools', lambda path: Path('/checked/peerswarm'))
    monkeypatch.setattr(gate, 'run_logged', lambda cmd, path, *a: (Path(path).write_text(f'{summary} in 9.00s\n'), (exit_code, 1.))[1])
    result = gate.scripts(ROOT, tmp_path, SimpleNamespace(scripts_timeout=9), {'PATH': os.environ['PATH']})
    assert result['status'] == status and (error is None or result['error'].startswith(error)), result.get('error')
    counted = dict(gate.PYTEST_COUNT.findall(summary)) if gate.PYTEST_SUMMARY.findall(f'{summary} in 9.00s') else {}
    by_word = {word: int(count) for count, word in gate.PYTEST_COUNT.findall(summary)} if counted else {}
    assert result['passed'] == by_word.get('passed', 0), 'subtests were added to the tests that passed'
    assert result['skipped'] == by_word.get('skipped', 0) and result['failed'] == by_word.get('failed', 0) + by_word.get('error', 0)
    assert result.get('subtests', {}) == {word.split()[1]: count for word, count in by_word.items() if word.startswith('subtests')}
    _, text = gate.publish(dict(task='t', verdict=status, status=status, head='a' * 40, dirty=False, suites=[result]), tmp_path)
    assert not found_in({'md': text.encode(), 'json': (tmp_path / 'cpu-gate.json').read_bytes()})


# ---- Launch scripts started by Rust tests (settings only; this is not a launcher sandbox) ----
LIVE_ROOT_SETTINGS = ('CUTEAFD_BUILD_ROOT', 'CUTEAFD_CACHE_ROOT', 'PEERSWARM_CACHES', 'PEERSWARM_ROOT',
                      'PEERSWARM_STATE_DIR', 'PEERSWARM_BIN')
PROCESS_HELPERS = 'rust/crates/cuteafd-loader/src/plan/testing/process.rs'


def test_a_process_started_by_a_rust_test_inherits_no_live_root(tmp_path):
    """The real helper file, built alone. Its own test holds all six made-up settings, starts `sh` through the
    helpers, and checks that process, a process it starts, and a marker file in each outside folder."""
    sandbox = Sandbox(tmp_path, rust=True)
    shutil.copy2(ROOT / PROCESS_HELPERS, sandbox.repo / 'rust/probe/src/process.rs')
    _write(sandbox.repo / 'rust/probe/src/lib.rs', 'pub mod process;\n')
    sandbox.run('--cargo', 'live_root', '--keep', extra={})
    reached = [name for name in LIVE_ROOT_SETTINGS
               if found_in(sandbox.raw, (f'inherited {name}', f'the outside folder of {name} changed'))]
    assert not reached, f'a started process was given: {reached}'
    assert not found_in(sandbox.raw, ('is not the private folder', 'is not 0700', 'so this proves nothing'))
    # The probe keeps answers only, in 0600 files in a 0700 folder that is gone when its test ends (review #462).
    assert not found_in(sandbox.raw, ('is not 0600', 'holds more than fixed answers', 'a new private folder',
                                      'the probe folder is open to others'))
    assert (sandbox.builds / 't/head/tmp').is_dir() and list((sandbox.builds / 't/head/tmp').glob('run-*')) \
        and not list((sandbox.builds / 't/head/tmp').rglob('live-root-probe-*')), \
        'the probe left its folder behind'
    suite = sandbox.record['suites'][0]
    assert (sandbox.code, suite['passed'], suite['failed'], suite['ignored']) == (0, 1, 0, 1)


def test_rust_tests_start_launchers_only_through_the_helpers():
    names = (ROOT / PROCESS_HELPERS).read_text().split('LIVE_ROOT_SETTINGS: [&str; 6] = [', 1)[1].split('];', 1)[0]
    assert tuple(name.strip().strip('"') for name in names.replace('\n', ' ').split(',')) == LIVE_ROOT_SETTINGS
    budget = (ROOT / 'rust/crates/cuteafd-daemon/tests/budget_cli.rs').read_text()
    topology = (ROOT / 'rust/crates/cuteafd-daemon/src/shared/spark_topology.rs').read_text()
    testing = (ROOT / 'rust/crates/cuteafd-loader/src/plan/testing.rs').read_text()
    # Every process of these tests starts through test_process(); every one that imports the launch helper
    # also gets a private HOME and TMPDIR.
    for name, source in (('budget_cli.rs', budget), ('spark_topology.rs', topology), ('testing.rs', testing)):
        assert 'Command::new' not in source, f'{name} starts a process outside the helpers'
    assert 'let mut command = process::test_process(binary);' in testing.split('pub fn plan_command', 1)[1].split('}', 1)[0]
    assert 'SimulatedHost::raptor().launcher_command(binary, private.path())' in budget
    assert 'process::launcher_process(binary, private)' in testing.split('pub fn launcher_command', 1)[1].split('}', 1)[0]
    for name, source in (('budget_cli.rs', budget), ('spark_topology.rs', topology)):
        starts = source.count("sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))")
        private = source.count('launcher_command(interpreter, &private)') + source.count('launcher_process(&python, private.path())')
        assert starts == private and starts, f'{name}: {starts} launcher starts, {private} with a private HOME and TMPDIR'


def test_only_the_last_pytest_summary_counts(tmp_path, monkeypatch):
    """A known summary printed earlier never stands in for an unknown last one (review #462)."""
    (tmp_path / 'logs').mkdir()
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/python'))
    monkeypatch.setattr(gate, 'script_tools', lambda path: Path('/checked/peerswarm'))

    def result(text):
        monkeypatch.setattr(gate, 'run_logged', lambda cmd, path, *a: (Path(path).write_text(text), (0, 1.))[1])
        return gate.scripts(ROOT, tmp_path, SimpleNamespace(scripts_timeout=9), {'PATH': os.environ['PATH']})
    hidden = result('9 passed in 1.00s\n5 passed, 1 rerun in 9.00s\n')
    assert (hidden['status'], hidden['passed']) == ('failed', 0) and hidden['error'].startswith('unknown-pytest-summary')
    shown = result('5 passed, 1 rerun in 1.00s\n9 passed in 9.00s\n')  # a test printed the first line
    assert (shown['status'], shown['passed'], shown['summary']) == ('pass', 9, '9 passed')
