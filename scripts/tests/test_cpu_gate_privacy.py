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
def test_launch_times_out(): start_launcher([sys.executable, '-c', 'import time; time.sleep(600)'], dict(os.environ))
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
                         'scripts/lib/placement_parity_receipt.py', 'scripts/lib/placement_groups/__init__.py',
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
        _write(self.repo / '.gitignore', '__pycache__/\n')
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
        commit = ['-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-qm']
        for command in (['init', '-q'], ['add', '.'], [*commit, 'probe'],
                        ['update-ref', gate.parity.ORIGIN, 'HEAD'], [*commit, 'unrelated', '--allow-empty']):
            subprocess.run(['git', '-C', str(self.repo), *command], check=True, capture_output=True, env=self.settings({}))

        self.merge_base = subprocess.check_output(
            ['git', '-C', str(self.repo), 'merge-base', 'origin/dev', 'HEAD'], text=True).strip()

    def settings(self, extra):
        # The unprotected copies add no system folders, and the tool check would stop them.
        path = os.pathsep.join((os.environ['PATH'], *privacy.SYSTEM_BINS))
        return {**extra, 'PATH': path, 'HOME': str(self.root / 'home'),
                **self.folders, 'CARGO_HOME': str(self.root / 'cargo-home'), 'CUTEAFD_BUILD_CACHES': 'off',
                'PEERSWARM_BIN': str(self.root / 'peerswarm-fake'), 'PEERSWARM_STATE_DIR': str(self.root / 'state')}

    def run(self, *arguments, extra=FAKE_SETTINGS, jobs=2, planners=False):
        """Run the gate and collect every place its output can go."""
        command = [sys.executable, str(self.repo / 'scripts/dev/cpu-gate'), '--task', 't', '--jobs', str(jobs),
                   '--placement-merge-base', self.merge_base,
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


CANARY_PROBE = '''
import os
import pytest

OWN = '_'.join(('OWN', 'MADE', '122'))

def test_fine(): pass
def test_assertion_prints_settings(): assert not dict(os.environ)
def test_own_value():
    print(OWN)
    print('FAILED ' + OWN)
    assert OWN == 'x', OWN + '\\nsecond line'

@pytest.mark.parametrize('value', [1, 2], ids=['plain', OWN + ' | `a` - b'])
def test_case(value): assert value == 1
'''


def test_synced_worker_cli_preserves_raptor_base_across_clean_restart(tmp_path):
    # Run the real gate parser and privacy restart as a worker with no remote
    # tracking branch. The dispatcher supplied the merge base before sync.
    worker = Sandbox(tmp_path, changes=(('import placement_parity_receipt as parity  # noqa: E402',
                                        'import placement_parity_receipt as parity\nparity.coordinator = lambda: False'),))
    subprocess.run(['git', '-C', str(worker.repo), 'update-ref', '-d', gate.parity.ORIGIN], check=True)
    worker.run('--scripts', 'scripts/tests/test_probe.py::test_fine', jobs=1)
    assert worker.code == 0 and worker.record['verdict'] == 'pass'
    assert worker.record['suites'][0]['passed'] == 1
    check_clean(worker)


def test_failed_suite_private_vs_shared_output_canary(tmp_path):
    """End-to-end failed-suite canary: unprotected control leaks, protected gate keeps secrets and raw text private."""
    from concurrent.futures import ThreadPoolExecutor

    target = 'scripts/tests/test_probe.py'
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_control = pool.submit(
            lambda: Sandbox(tmp_path / 'control', probe=CANARY_PROBE, changes=UNPROTECTED).run('--scripts', target, jobs=1)
        )
        f_subject = pool.submit(
            lambda: Sandbox(tmp_path / 'subject', probe=CANARY_PROBE).run('--scripts', target, jobs=1)
        )
        control, subject = f_control.result(), f_subject.result()
    raw = {name: data for name, data in control.raw.items() if name.endswith('pytest.log')}
    assert found_in(raw, FIRST), 'the unprotected copy did not leak, so this test proves nothing'
    check_clean(subject)
    assert not found_in(subject.shared, (OWN,)), 'a value the test made reached shared output'
    assert found_in(subject.raw, (OWN,)), 'the private log lost the test output'
    suite = subject.record['suites'][0]
    assert subject.code == 1 and subject.record['verdict'] == 'failed'
    assert (suite['exit'], suite['passed'], suite['failed']) == (1, 2, 3)
    shown = set(suite['failing'])
    assert _tests(subject, 'test_assertion_prints_settings', 'test_own_value', 'test_case[case 2]') <= shown
    assert len(shown) == 4 and suite['ids_certain'] is False
    assert b'withheld #1' in subject.shared['cpu-gate.md'] and b'Private logs: ' in subject.shared['cpu-gate.md']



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


def _snapshot(folder):
    """Every path under folder with its type, mode, size, change time and content."""
    seen = {}
    for path in sorted(folder.rglob('*')):
        info = path.lstat()
        seen[str(path.relative_to(folder))] = (info.st_mode, info.st_size, info.st_mtime_ns, info.st_ino,
                                               path.read_bytes() if stat.S_ISREG(info.st_mode) else None)
    return seen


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


# Not node or cmake: the gate also looks in Homebrew's folder.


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
        env = {'PATH': os.environ['PATH'], 'HOME': str(live / 'home'), 'PEERSWARM_ROOT': str(live)}
        if state is not None:
            env['PEERSWARM_STATE_DIR'] = str(state)
        (tmp_path / 'started').write_text('')
        done = subprocess.run([str(guard), *args], env=env, cwd=live, capture_output=True)
        return done.returncode, bool((tmp_path / 'started').read_text())

    status, refused = ('--root', str(live), '--json', 'resource', 'status'), (privacy.PEERSWARM_REFUSED_EXIT, False)
    assert start('--version') == (0, True)
    for state in (private / 'state', private / 'new/state'):
        for command in (status, ('resource', 'pick', '--pool', 'p'), ('resource', 'pool-mode', 'enable')):
            assert start(*command, state=state) == (0, True), 'an allowed command was refused'
    for state in (None, '', 'state', '~/state', live / 'peerswarm.state', outside, private, private / 'link',
                  private / 'link/new', private / 'file', f'{private}/../outside', f'{private}-other'):
        assert start(*status, state=state) == refused, 'peerswarm started without private state'
        assert start('resource', 'pool-mode', 'enable', state=state) == refused, \
            'pool-mode started without private state'
        assert start('resource', 'drop', '1', '--locks', 'x', state=state) == refused, \
            'drop started without private state'
    for command in ((), ('job', 'run'), ('--root', str(live), 'mail', 'send'), ('resource', 'reap'), ('resource',),
                    ('--json', 'gc'), ('--version', 'job'), ('--root',),
                    ('resource', 'drop', '1', '--locks', 'x')):
        assert start(*command, state=private / 'state') == refused, 'another command was started'
    for option in (('--container', 'c'), ('--container=c',)):
        assert start('resource', 'hold', '--locks', 'x', *option, state=private / 'state') == refused, \
            '--container was started'
        assert start('resource', 'exec', '--locks', 'x', *option, '--', 'true', state=private / 'state') == refused, \
            'exec --container was started'
    assert _snapshot(live) == before, 'the fake live root changed'


def test_the_peerswarm_guard_confines_commands_that_give_up_a_lock(tmp_path):
    """`resource exec`, `hold` and `drop` are allowed only when docker resolves strictly inside
    PRIVATE (never host/outside docker) and ssh (if on PATH) does as well. Only drop may have --container."""
    private, live, outside = tmp_path / 'private', tmp_path / 'live', tmp_path / 'outside'
    sibling = tmp_path / 'private-other'
    for folder in (private / 'state', private / 'stub-bin', private / 'only-docker', private / 'bad-bin',
                   private / 'empty', live / 'peerswarm.state/work', live / 'home', outside, sibling,
                   tmp_path / 'bin'):
        folder.mkdir(parents=True)
    _write(live / 'peerswarm.toml', '')
    _write(live / 'peerswarm.state/work/peerswarm.db', 'live')
    _write(live / 'program', f'#!/bin/sh\necho started >>{tmp_path}/started\n', 0o755)
    _write(outside / 'docker', '#!/bin/sh\nexit 0\n', 0o755)
    _write(outside / 'ssh', '#!/bin/sh\nexit 0\n', 0o755)
    _write(sibling / 'docker', '#!/bin/sh\nexit 0\n', 0o755)
    _write(sibling / 'ssh', '#!/bin/sh\nexit 0\n', 0o755)
    _write(private / 'stub-bin/docker', '#!/bin/sh\nexit 0\n', 0o755)
    _write(private / 'stub-bin/ssh', '#!/bin/sh\nexit 0\n', 0o755)
    _write(private / 'only-docker/docker', '#!/bin/sh\nexit 0\n', 0o755)
    (private / 'bad-bin/docker').symlink_to(outside / 'docker')
    (private / 'bad-bin/ssh').symlink_to(outside / 'ssh')
    _write(private / 'nonexec/docker', '#!/bin/sh\nexit 0\n', 0o644)
    (private / 'link').symlink_to(live / 'peerswarm.state')
    guard = privacy.write_peerswarm_guard(tmp_path / 'bin', live / 'program', private, sys.executable)
    before = _snapshot(live)
    refused = (privacy.PEERSWARM_REFUSED_EXIT, False)

    def start(*args, path, state=private / 'state'):
        env = {'HOME': str(live / 'home'), 'PEERSWARM_ROOT': str(live)}
        if path is not None:
            env['PATH'] = path
        if state is not None:
            env['PEERSWARM_STATE_DIR'] = str(state)
        (tmp_path / 'started').write_text('')
        done = subprocess.run([str(guard), *args], env=env, cwd=live, capture_output=True)
        return done.returncode, bool((tmp_path / 'started').read_text())

    root, locks = ('--root', str(live)), ('--locks', 'moa')
    for command in (
        # Everything after exec's `--` belongs to the started command.
        (*root, 'resource', 'exec', *locks, '--', 'tool', 'resource', 'status', '--container', 'foo'),
        (*root, 'resource', 'hold', *locks),
        *((*root, 'resource', 'drop', '1', *locks, *option, '--json')
          for option in ((), ('--container', 'foo'), ('--container=foo',))),
    ):
        # Unconfined docker (unset PATH, host PATH, outside/sibling dir, empty PATH/dir, escaping symlink, non-exec) -> refused.
        for bad_path in (
            None,
            os.environ['PATH'],
            str(outside),
            str(sibling),
            '',
            str(private / 'empty'),
            str(private / 'bad-bin'),
            f"{private / 'nonexec'}:{outside}",
        ):
            assert start(*command, path=bad_path) == refused, f'{command}: unconfined docker on PATH={bad_path!r}'
        # Private docker with unconfined ssh on PATH -> refused (a remote lock is checked over ssh!).
        for bad_ssh_path in (
            f"{private / 'only-docker'}:{outside}",
            f"{private / 'only-docker'}:{sibling}",
            f"{private / 'only-docker'}:{private / 'bad-bin'}",
        ):
            assert start(*command, path=bad_ssh_path) == refused, f'{command}: unconfined ssh on PATH={bad_ssh_path!r}'
        # Private docker with no ssh on PATH, or private docker + private ssh ahead of outside/host PATH -> allowed.
        for good_path in (
            str(private / 'only-docker'),
            str(private / 'stub-bin'),
            f"{private / 'stub-bin'}:{outside}:{os.environ['PATH']}",
        ):
            assert start(*command, path=good_path) == (0, True), f'{command} refused on PATH={good_path!r}'
        # Even with confined stubs, missing/unsafe PEERSWARM_STATE_DIR is refused.
        for bad_state in (None, '', outside, private / 'link'):
            assert start(*command, path=str(private / 'stub-bin'), state=bad_state) == refused
    # exec and hold --container remain refused even when both docker and ssh are private stubs.
    for option in (('--container', 'foo'), ('--container=foo',)):
        for command in (('exec', *locks, *option, '--', 'true'), ('hold', *locks, *option)):
            assert start('resource', *command, path=str(private / 'stub-bin')) == refused, f'{command} was started'
    # status gives up no lock, whatever words follow.
    assert start('resource', 'status', '--', 'exec', 'hold', 'drop', path=os.environ['PATH']) == (0, True)

    # Trailing `-- --container` on drop is still checked and refused when docker is unconfined.
    assert start('resource', 'drop', '1', '--locks', 'moa', '--', '--container', 'foo',
                 path=str(outside)) == refused
    assert _snapshot(live) == before, 'the fake live root changed'

    # hold and drop see only PATH's private folders, so without the stand-ins there is no docker. exec keeps PATH.
    _write(live / 'program', f'#!/bin/sh\n/bin/rm -r {private}/stub-bin\n'
                             f'echo "$PATH $(command -v docker)" >{tmp_path}/started\n', 0o755)
    for command, kept in (('hold', False), ('drop', False), ('exec', True)):
        for tool in ('docker', 'ssh'):
            _write(private / 'stub-bin' / tool, '#!/bin/sh\nexit 0\n', 0o755)
        path = f"{private / 'stub-bin'}:{outside}:{private / 'empty'}:{os.environ['PATH']}"
        assert start('resource', command, *locks, path=path) == (0, True)
        seen = f'{path} {outside}/docker' if kept else f"{private / 'stub-bin'}:{private / 'empty'} "
        assert (tmp_path / 'started').read_text() == seen + '\n', command
    # docker directly in PRIVATE stays found. Through a link from outside it would be gone, or another one.
    (private / 'docker').symlink_to(private / 'only-docker/docker')
    (outside / 'link').mkdir()
    (outside / 'link/docker').symlink_to(private / 'docker')
    (private / 'bad-docker').mkdir()
    (private / 'bad-docker/docker').symlink_to(outside / 'docker')
    _write(live / 'program', f'#!/bin/sh\necho "$PATH $(command -v docker)" >{tmp_path}/started\n', 0o755)
    for command in ('hold', 'drop'):
        assert start('resource', command, *locks, path=f"{private}:{outside / 'link'}") == (0, True), command
        assert (tmp_path / 'started').read_text() == f'{private} {private}/docker\n', command
        for path in (outside / 'link', f"{outside / 'link'}:{private / 'empty'}", f"{outside / 'link'}:{private / 'bad-docker'}"):
            assert start('resource', command, *locks, path=str(path)) == refused, f'{command} started on PATH={path}'


def test_select_accepts_concrete_pool_locks_and_strips_pool_env_vars(tmp_path):
    (tmp_path / 'home').mkdir()
    env = {
        'PATH': os.environ['PATH'],
        'HOME': str(tmp_path / 'home'),
        'PEERSWARM_LOCKS_HELD': 'gpu0,moa,rhea',
        'CUTEAFD_HW_LOCKS_HELD': 'gpu0,moa,rhea',
        'PEERSWARM_SPARK_HOSTS': 'moa,rhea',
        'PEERSWARM_GPU_DEVICES': '0',
        'PEERSWARM_GPU_LOCKS': 'gpu0',
    }
    lock_env = privacy.select(env, privacy.LOCK)
    assert lock_env['PEERSWARM_LOCKS_HELD'] == 'gpu0,moa,rhea'
    assert lock_env['CUTEAFD_HW_LOCKS_HELD'] == 'gpu0,moa,rhea'
    for key in ('PEERSWARM_SPARK_HOSTS', 'PEERSWARM_GPU_DEVICES', 'PEERSWARM_GPU_LOCKS'):
        assert key not in lock_env
    build_env = privacy.select(env, privacy.BUILD)
    for key in ('PEERSWARM_LOCKS_HELD', 'CUTEAFD_HW_LOCKS_HELD',
                'PEERSWARM_SPARK_HOSTS', 'PEERSWARM_GPU_DEVICES', 'PEERSWARM_GPU_LOCKS'):
        assert key not in build_env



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
    'RUSTUP_TOOLCHAIN': '../fakeharmless122',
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
           'RUSTUP_TOOLCHAIN': '1.98.1',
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
                                       'RUSTUP_TOOLCHAIN', 'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'}
    assert set(privacy.select(env, privacy.LOCK)) - set(plain) == set(LEASE)
    # An empty value keeps its meaning (build-cache-plan.py sets these two).
    empty = {'PATH': str(tmp_path), 'HOME': str(home), 'CUTEAFD_KACHE': '', 'CUTEAFD_KACHE_REMOTE': ''}
    chosen = privacy.select(empty, privacy.BUILD)
    assert chosen['CUTEAFD_KACHE'] == chosen['CUTEAFD_KACHE_REMOTE'] == ''
    # The restart compares its settings with the same choice, so choosing again changes nothing.
    everything = privacy.select(env, *privacy.RECEIVERS)
    assert privacy.select(everything, *privacy.RECEIVERS) == everything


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
    for name, value in {'run_logged': run_logged, 'compiler_cache_env': lambda source, root, env, **k: dict(env),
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
    for name, value in {'run_logged': run_logged, 'compiler_cache_env': lambda source, root, env, **k: dict(env),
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
                        'compiler_cache_env': lambda source, root, env, **k: dict(env),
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
    # resolve_rust_toolchain probes rustup and rustc with the same privacy-filtered environment
    # and never copies raw rustc stdout or mismatched RUSTUP_TOOLCHAIN values into shared output.
    tc_source = tmp_path / 'tc-source'
    _write(tc_source / 'rust/rust-toolchain.toml', '[toolchain]\nchannel = "1.99.1"\n')
    _write(cargo.parent / 'rustc',
           f'#!/bin/sh\nenv >>"{record}"\n'
           f'echo "rustc 1.99.1 (deadbeef 2026-01-01) {FAKE_SETTINGS["AAA_FIRST_TOKEN"]}"\n', 0o755)
    for root in (tmp_path / 'opt-rustup', home / '.rustup'):
        _write(root / 'bin/rustup',
               f'#!/bin/sh\nenv >>"{record}"\n'
               f'if [ "$1" = toolchain ]; then echo "1.99.1-x86_64-unknown-linux-gnu"; exit 0; fi\n'
               f'if [ "$1" = which ]; then echo "{cargo}"; exit 0; fi\n'
               f'exit 1\n', 0o755)
    record.write_text('')
    resolved_env, _, provenance = gate.resolve_rust_toolchain(tc_source, env)
    seen = record.read_text()
    assert seen and resolved_env['RUSTUP_TOOLCHAIN'] == '1.99.1'
    assert provenance == {
        'pinned_rustc': '1.99.1',
        'used_rustc': '1.99.1 (deadbeef)',
        'matches_pin': True,
    }
    assert not found_in({'resolve_rust_toolchain': seen.encode()}, needles)
    assert not found_in({'provenance': json.dumps(provenance).encode()}, needles)
    names = {line.split('=', 1)[0] for line in seen.splitlines() if '=' in line}
    assert names <= (allowed | {'RUSTUP_TOOLCHAIN'})

    # Mismatched RUSTUP_TOOLCHAIN fails closed without echoing the caller's value.
    with pytest.raises(SystemExit) as refused:
        gate.resolve_rust_toolchain(tc_source, {**env, 'RUSTUP_TOOLCHAIN': 'fakeharmless122'})
    assert 'rust-toolchain-mismatch' in str(refused.value)
    assert 'fakeharmless122' not in str(refused.value)

    # publishable() sanitizes rust_toolchain provenance fields against untrusted text.
    dirty_record = dict(
        task='t', verdict='pass', status='pass', head='a' * 40, dirty=False, source=str(ROOT), suites=[],
        rust_toolchain={
            'pinned_rustc': '../fakeharmless122',
            'used_rustc': f'1.100.1 (20ddd0171) {FAKE_SETTINGS["AAA_FIRST_TOKEN"]}',
            'matches_pin': 'not-a-bool',
            'extra': FAKE_SETTINGS['AAA_FIRST_TOKEN'],
        },
    )
    sanitized = gate.publishable(dirty_record)
    assert sanitized['rust_toolchain'] == {'pinned_rustc': None, 'used_rustc': None, 'matches_pin': None}
    assert not found_in({'receipt': json.dumps(sanitized).encode()}, needles)


CHECKOUT_PEERSWARM = '#!/bin/sh\necho started >>"{started}"\n[ "$1" = --version ] && echo "peerswarm checkout"\nexit 0\n'
PEERSWARM_BIN_UNCHECKED = (("HWLOCK.peerswarm_bin = peerswarm_program  # exec_argv() and hold() look it up in the module\n", ''),)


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


def test_compiler_cache_wrappers_root_must_be_private_and_old_helper_stays_compatible(tmp_path, monkeypatch, capsys):
    """Non-private or symlinked compiler-cache-wrappers falls back fail-soft; legacy 1-arg helpers keep working."""
    monkeypatch.setattr(gate, 'HELPER_LOGS', tmp_path / 'logs/private-test')
    kache = _write(tmp_path / 'kache', '#!/bin/sh\n[ "$1" = --version ] && exit 0\nexit 1\n', 0o755)
    base_env, _ = gate.scrub_compiler_cache_env(os.environ)
    base_env.update(HOME=str(tmp_path), CUTEAFD_KACHE=str(kache),
                    CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'cache'))

    # 1. Symlinked wrapper_root is refused fail-soft before writing anything through it.
    outside = tmp_path / 'outside'
    outside.mkdir(mode=0o700)
    symlink_wrappers = tmp_path / 'head/compiler-cache-wrappers'
    symlink_wrappers.parent.mkdir(parents=True)
    symlink_wrappers.symlink_to(outside)
    fallback = gate.compiler_cache_env(ROOT, tmp_path / 'head/compiler-cache-runs/r1', base_env,
                                       wrapper_root=symlink_wrappers)
    assert not fallback.get('CUTEAFD_KACHE_ACTIVE') and not fallback.get('RUSTC_WRAPPER')
    assert list(outside.iterdir()) == []
    assert 'using plain compilers' in capsys.readouterr().err

    # 2. Group/other-accessible wrapper_root is refused fail-soft.
    broad_wrappers = tmp_path / 'head2/compiler-cache-wrappers'
    broad_wrappers.mkdir(parents=True)
    broad_wrappers.chmod(0o755)
    fallback2 = gate.compiler_cache_env(ROOT, tmp_path / 'head2/compiler-cache-runs/r1', base_env,
                                        wrapper_root=broad_wrappers)
    assert not fallback2.get('CUTEAFD_KACHE_ACTIVE') and not fallback2.get('RUSTC_WRAPPER')
    assert 'using plain compilers' in capsys.readouterr().err

    # 3. Legacy 1-arg compiler-cache.sh (e.g. pre-fix --base checkout) still works with wrapper_root passed.
    old_source = tmp_path / 'old-source'
    _write(old_source / 'scripts/build/compiler-cache.sh',
           'cuteafd_compiler_cache_setup() {\n'
           '  mkdir -p "$1/compiler-cache"\n'
           '  export CUTEAFD_KACHE_ACTIVE="$CUTEAFD_KACHE" CUTEAFD_KACHE_MODE=enabled\n'
           '  export KACHE_CONFIG="$1/compiler-cache/config.toml"\n'
           '  export CUTEAFD_KACHE_WARNING_DIR="$1/compiler-cache/warned"\n'
           '}\n')
    legacy_run = tmp_path / 'head3/compiler-cache-runs/r1'
    legacy_wrappers = tmp_path / 'head3/compiler-cache-wrappers'
    legacy_env = gate.compiler_cache_env(old_source, legacy_run, base_env, wrapper_root=legacy_wrappers)
    assert legacy_env['CUTEAFD_KACHE_ACTIVE'] == str(kache)
    assert stat.S_IMODE(legacy_wrappers.stat().st_mode) == 0o700
    assert stat.S_IMODE(legacy_run.stat().st_mode) == 0o700
    receipt = gate.compiler_cache_receipt(legacy_env, tmp_path / 'head3/target', legacy_run)
    assert receipt['mode'] == 'kache' and receipt['event_root'] == str(legacy_run)


FAILING_KACHE = '''#!/bin/sh
[ "$1" = --version ] && exit 0
stat -c %a "{run}" >>"{seen}"
exit {code}
'''


NO_KEY = PUBLICATIONS.replace("def checkout_fingerprints(root): return {'all': {}, 'v4': {}}",
                              "def checkout_fingerprints(root): raise ValueError('an older checkout')")
INHERITED_SET_KEPT = (("        if entry:\n            if entry.get('matches') is False:\n                entry = {}\n",
                       "        if entry and not env.get(variable):\n"),)


ID_PROBE = '''
import pytest
@pytest.mark.parametrize('value', VALUES, ids=IDS)
def test_case(value): assert value != FAILS
'''
PREFIX_TRUSTED = (("    ids, cases = privacy.match_cases(lines, [*unreadable, *collected])\n",
                   "    ids, cases = {line: line.split(' - ', 1)[0] for line in lines}, {name: 1 for name in collected}\n"),)


SUBTESTS_PROBE = '''
def test_plain(): pass
def test_with_subtests(subtests):
    for number in range(3):
        with subtests.test(number=number):
            assert number != FAILS
'''


# ---- Launch scripts started by Rust tests (settings only; this is not a launcher sandbox) ----
LIVE_ROOT_SETTINGS = ('CUTEAFD_BUILD_ROOT', 'CUTEAFD_CACHE_ROOT', 'PEERSWARM_CACHES', 'PEERSWARM_ROOT',
                      'PEERSWARM_STATE_DIR', 'PEERSWARM_BIN')
PROCESS_HELPERS = 'rust/crates/cuteafd-loader-placement/src/plan/testing/process.rs'


def test_rust_tests_start_launchers_only_through_the_helpers():
    names = (ROOT / PROCESS_HELPERS).read_text().split('LIVE_ROOT_SETTINGS: [&str; 6] = [', 1)[1].split('];', 1)[0]
    assert tuple(name.strip().strip('"') for name in names.replace('\n', ' ').split(',')) == LIVE_ROOT_SETTINGS
    budget = (ROOT / 'rust/crates/cuteafd-daemon/tests/budget_cli.rs').read_text()
    topology = (
        (ROOT / 'rust/crates/cuteafd-daemon-shared/src/shared/spark_topology.rs').read_text()
        + '\n'
        + (ROOT / 'rust/crates/cuteafd-daemon/src/shared/spark_topology/tests.rs').read_text()
    )
    testing = (
        (ROOT / 'rust/crates/cuteafd-loader-plan/src/plan/testing.rs').read_text()
        + '\n'
        + (ROOT / 'rust/crates/cuteafd-loader-placement/src/plan/testing.rs').read_text()
        + '\n'
        + (ROOT / 'rust/crates/cuteafd-loader/src/plan/testing.rs').read_text()
    )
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


