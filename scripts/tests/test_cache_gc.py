"""scripts/dev/cache-gc: idle selection and the mount/process/lock safety rules."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/dev/cache-gc'
AGENT_SCRIPT = ROOT / 'scripts/lib/cache_gc_host_agent.py'
_SCRIPTS_LIB = str(ROOT / 'scripts/lib')
if _SCRIPTS_LIB not in sys.path:
    sys.path.insert(0, _SCRIPTS_LIB)
import cache_gc_host_agent as gc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

NOW = time.time()
OLD = NOW - 30 * 86400


def make(path, age=OLD, size=16):
    """A file at path (parents created), with every created entry back-dated to age."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x' * size)
    return touch(path, age)


def touch(path, age):
    os.utime(path, (age, age), follow_symlinks=False)
    return path


def backdate(root, age=OLD):
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            touch(Path(directory) / name, age)
    touch(root, age)


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / 'cuteafd'
    make(root / 'builds/idle/target/debug/big.rlib')
    make(root / 'builds/fresh/target/debug/big.rlib')
    make(root / 'builds/fresh/STATUS.md', age=NOW)  # one fresh file keeps the whole task
    make(root / 'builds/active/STATUS.md', age=NOW)
    make(root / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob')
    make(root / 'builds/active/head/target-cpu-gate/debug/deps/a.rlib')
    make(root / 'builds/active/base/tmp/old')
    make(root / 'builds/compiler-cache/kache/x86_64/blob')
    make(root / 'builds/codex-runs/brief.md')
    make(root / 'wip-run/slot/serve-default/bin/cuteafd')
    make(root / 'wip-run/inst/slot/serve-x/lib/libcuteafd_native.so')
    make(root / 'wip-run/slot2.tmp/raw/cuteafd')
    make(root / 'wip-run/live/serve-default/bin/cuteafd', age=NOW)
    for store in ('bench/bench.sqlite', 'fidelity/rows/a.json', 'console/secret', 'instances/default/usage/usage.sqlite',
                  'jit/abc/x86_64/triton/k', 'kache/x86_64/b', 'sccache/x86_64/c', 'cargo-home/x86_64/registry/r',
                  'hwq/q', 'tools/x86_64/kache', 'wip-slots/s.json', 'run-config/a.config'):
        make(root / store)
    make(root / 'gpu1.lock', size=0)
    backdate(root / 'builds/idle')
    for path in (root / 'builds/active/head', root / 'builds/active/base', root / 'builds/active/head/tmp',
                 root / 'builds/active/head/target-cpu-gate'):
        backdate(path)
    for path in (root / 'wip-run/slot', root / 'wip-run/inst', root / 'wip-run/slot2.tmp'):
        backdate(path)
    return root


def chosen(root, env=None, days=gc.DEFAULT_DAYS):
    selected, kept = gc.plan(root, days, NOW, env or gc.Environment())
    return {str(c.path.relative_to(root)) for c in selected}, {str(c.path.relative_to(root)): c.reason for c in kept}


def test_selects_only_idle_scratch_and_never_shared_stores(cache):
    selected, kept = chosen(cache)
    assert selected == {'builds/idle', 'builds/active/head/tmp', 'builds/active/head/target-cpu-gate',
                        'builds/active/base/tmp', 'wip-run/slot/serve-default', 'wip-run/inst/slot/serve-x',
                        'wip-run/slot2.tmp'}
    assert kept == {}
    # Fresh anywhere inside keeps the entry; shared stores are never even candidates.
    assert not any(p.startswith(('builds/fresh', 'builds/compiler-cache', 'builds/codex-runs', 'wip-run/live'))
                   for p in selected)
    roots = {str(c.path.relative_to(cache)).split('/')[0] for c in gc.candidates(cache)}
    assert roots == {'builds', 'wip-run'}


def test_days_threshold(cache):
    selected, _ = chosen(cache, days=60)
    assert selected == set()


def _no_docker_inspector(root, *, docker_bin='docker'):
    return [], [], []


def test_target_dir_mtime_bump_does_not_refresh_nonempty_target_but_non_target_and_empty_stay_protected(cache):
    # #805 R2-I1: kache target-cleanup unlinking stale files bumps directory st_mtime inside ANCHORED Cargo
    # target*/ subtrees (containing CACHEDIR.TAG or .rustc_info.json directly in the target*/ root); that
    # dir-only bump must NOT falsely reset the grace timer while files are old, whereas:
    #   - directory st_mtime OUTSIDE anchored Cargo target*/ (including non-Cargo target-* dirs such as
    #     builds/spec-draft/target-model/layers holding 30-day-old files with fresh dir mtimes)
    #   - symlink or directory CACHEDIR.TAG decoys (not regular files)
    #   - brand-new EMPTY target*/ directories (no marker files)
    # MUST stay protected in BOTH scan() and scan_fd().
    # Anchor builds/idle/target with CACHEDIR.TAG and standalone target-cpu-gate with .rustc_info.json.
    make(cache / 'builds/idle/target/CACHEDIR.TAG', age=OLD)
    make(cache / 'builds/active/head/target-cpu-gate/.rustc_info.json', age=OLD)
    backdate(cache / 'builds/idle', age=OLD)
    backdate(cache / 'builds/active/head/target-cpu-gate', age=OLD)
    touch(cache / 'builds/idle/target/debug', NOW)
    touch(cache / 'builds/idle/target', NOW)
    # Standalone Cargo target-cpu-gate dir (.rustc_info.json) bumped inside itself while files are old -> selectable.
    touch(cache / 'builds/active/head/target-cpu-gate/debug/deps', NOW)
    touch(cache / 'builds/active/head/target-cpu-gate', NOW)

    # Anchored Cargo target-kache/ variants: one with CACHEDIR.TAG, one with .rustc_info.json -> BOTH reclaimable.
    for slug, marker in (('anchored-tag', 'CACHEDIR.TAG'), ('anchored-rustc-info', '.rustc_info.json')):
        bdir = cache / 'builds' / slug
        make(bdir / 'target-kache' / marker, age=OLD)
        make(bdir / 'target-kache/debug/deps/old.rlib', age=OLD)
        backdate(bdir, age=OLD)
        touch(bdir / 'target-kache/debug/deps', NOW)
        touch(bdir / 'target-kache', NOW)

    # R2-I1 regression: non-Cargo builds/spec-draft/target-model/layers (fresh dirs + 30-day-old file,
    # NO CACHEDIR.TAG and NO .rustc_info.json) MUST stay protected in BOTH scan() and scan_fd()!
    spec_layers = cache / 'builds/spec-draft/target-model/layers'
    make(spec_layers / 'weights.safetensors', age=OLD)
    backdate(cache / 'builds/spec-draft', age=OLD)
    touch(spec_layers, NOW)
    touch(cache / 'builds/spec-draft/target-model', NOW)

    # Non-Cargo target-sym-marker with symlink CACHEDIR.TAG decoy (no symlink escape) -> PROTECTED.
    sym_decoy_target = cache / 'builds/spec-sym-decoy/target-model'
    make(sym_decoy_target / 'layers/old.bin', age=OLD)
    backdate(cache / 'builds/spec-sym-decoy', age=OLD)
    sym_marker = sym_decoy_target / 'CACHEDIR.TAG'
    sym_marker.symlink_to(cache / 'builds/idle/target/CACHEDIR.TAG')
    touch(sym_marker, OLD)
    touch(sym_decoy_target / 'layers', NOW)
    touch(sym_decoy_target, NOW)

    # Brand-new directory populated with old-mtime files outside target*/ (cp -p / hardlink) -> PROTECTED.
    seeded = cache / 'builds/seeded-from-old/assets'
    make(seeded / 'preserved.bin', age=OLD)
    touch(seeded, NOW)
    touch(cache / 'builds/seeded-from-old', NOW)

    # Old build root whose non-target* subdir has fresh dir mtime with old files -> PROTECTED.
    sub_fresh = cache / 'builds/old-root-fresh-sub/assets'
    make(sub_fresh / 'hardlinked.bin', age=OLD)
    backdate(cache / 'builds/old-root-fresh-sub', age=OLD)
    touch(sub_fresh, NOW)

    # Brand-new EMPTY target-kache inside an older non-empty build (no marker files) -> PROTECTED.
    make(cache / 'builds/old-with-empty-target/README.md', age=OLD)
    backdate(cache / 'builds/old-with-empty-target', age=OLD)
    empty_tk = cache / 'builds/old-with-empty-target/target-kache/debug'
    empty_tk.mkdir(parents=True)
    touch(empty_tk, NOW)
    touch(cache / 'builds/old-with-empty-target/target-kache', NOW)
    touch(cache / 'builds/old-with-empty-target', OLD)

    # Brand-new EMPTY standalone target-cpu-gate-kache (no marker files) -> PROTECTED.
    standalone_empty_tk = cache / 'builds/active/head/target-cpu-gate-kache'
    standalone_empty_tk.mkdir(parents=True)
    touch(standalone_empty_tk, NOW)

    # Freshly created empty non-target directory tree -> PROTECTED.
    fresh_empty = cache / 'builds/empty-fresh/sub'
    fresh_empty.mkdir(parents=True)
    touch(fresh_empty, NOW)
    touch(cache / 'builds/empty-fresh', NOW)

    # Old empty directory tree -> selectable.
    old_empty = cache / 'builds/empty-old/sub'
    old_empty.mkdir(parents=True)
    backdate(cache / 'builds/empty-old', age=OLD)

    selected, _ = chosen(cache)
    assert 'builds/idle' in selected
    assert 'builds/active/head/target-cpu-gate' in selected
    assert 'builds/anchored-tag' in selected
    assert 'builds/anchored-rustc-info' in selected
    assert 'builds/empty-old' in selected
    assert 'builds/spec-draft' not in selected
    assert 'builds/spec-sym-decoy' not in selected
    assert 'builds/seeded-from-old' not in selected
    assert 'builds/old-root-fresh-sub' not in selected
    assert 'builds/old-with-empty-target' not in selected
    assert 'builds/active/head/target-cpu-gate-kache' not in selected
    assert 'builds/empty-fresh' not in selected

    # Direct scan() and scan_fd() parity on builds/spec-draft, builds/spec-draft/target-model,
    # builds/spec-sym-decoy, and both anchored Cargo target-kache/ variants!
    cutoff = NOW - 86400
    for probe_path, expect_recent in (
        (cache / 'builds/spec-draft', True),
        (cache / 'builds/spec-draft/target-model', True),
        (cache / 'builds/spec-sym-decoy', True),
        (cache / 'builds/anchored-tag', False),
        (cache / 'builds/anchored-tag/target-kache', False),
        (cache / 'builds/anchored-rustc-info', False),
        (cache / 'builds/anchored-rustc-info/target-kache', False),
    ):
        cand_path = gc.Candidate(probe_path, 'build')
        gc.scan(cand_path, cutoff)
        assert (cand_path.newest >= cutoff) is expect_recent, (probe_path, 'scan', cand_path.newest)
        fd = os.open(probe_path, gc._DIR_OPEN_FLAGS)
        try:
            cand_fd = gc.Candidate(probe_path, 'build')
            gc.scan_fd(cand_fd, cutoff, target_fd=fd, target_stat=os.fstat(fd))
        finally:
            os.close(fd)
        assert (cand_fd.newest >= cutoff) is expect_recent, (probe_path, 'scan_fd', cand_fd.newest)

    # Fresh dir mtime on the build root itself (outside target/) -> PROTECTED.
    touch(cache / 'builds/idle', NOW)
    selected, _ = chosen(cache)
    assert 'builds/idle' not in selected
    touch(cache / 'builds/idle', OLD)

    # Freshly modified regular file inside builds/idle/target -> PROTECTED.
    touch(cache / 'builds/idle/target/debug/big.rlib', NOW)
    selected, _ = chosen(cache)
    assert 'builds/idle' not in selected

    # Backdate regular file again and add a fresh symlink (even dangling) inside target/ -> PROTECTED.
    backdate(cache / 'builds/idle', age=OLD)
    fresh_link = cache / 'builds/idle/target/latest-link'
    fresh_link.symlink_to('/nonexistent/target')
    touch(fresh_link, NOW)
    selected, _ = chosen(cache)
    assert 'builds/idle' not in selected

    # Old symlink inside anchored target/ + fresh target/ dir mtime bump -> selectable.
    touch(fresh_link, OLD)
    touch(cache / 'builds/idle/target', NOW)
    selected, _ = chosen(cache)
    assert 'builds/idle' in selected


@pytest.mark.parametrize('mount, protected', [
    ('builds/idle', 'builds/idle'),                       # is the mount source
    ('builds/idle/target', 'builds/idle'),                # contains the mount source
    ('builds', 'builds/idle'),                            # inside a running broad mount source
    ('.', 'builds/idle'),                                 # cache root running broad mount
    ('..', 'builds/idle'),                                # ancestor running broad mount
    ('builds/active', 'builds/active/head/tmp'),          # inside a specific subdir mount source
    ('builds/active/head/tmp/pytest', 'builds/active/head/tmp'),
])
def test_container_mount_sources_are_never_deleted(cache, mount, protected):
    env = gc.Environment(mounts=[gc.real(cache / mount)])
    selected, kept = chosen(cache, env)
    assert protected not in selected
    assert 'mounted by a Docker container' in kept[protected]


@pytest.mark.parametrize('broad_rel', ['builds', '.', '..'])
def test_stopped_broad_container_mounts_relax_while_running_broad_mounts_protect(cache, broad_rel):
    # #805: Broad mounts (caches/builds, caches, ancestor) relax ONLY for STOPPED containers
    # (Environment.stopped_mounts); active mounts (Environment.mounts) ALWAYS keep blanket protection.
    broad_path = gc.real(cache / broad_rel)

    env_running = gc.Environment(mounts=[broad_path])
    selected_run, kept_run = chosen(cache, env_running)
    assert 'builds/idle' not in selected_run
    assert 'mounted by a Docker container' in kept_run['builds/idle']

    env_stopped = gc.Environment(stopped_mounts=[broad_path])
    selected_stop, kept_stop = chosen(cache, env_stopped)
    assert 'builds/idle' in selected_stop
    assert 'builds/idle' not in kept_stop

    # Specific subdir mount on a stopped container alongside the broad mount stays 100% protected.
    env_stopped_both = gc.Environment(stopped_mounts=[broad_path, gc.real(cache / 'builds/idle/target')])
    selected2, kept2 = chosen(cache, env_stopped_both)
    assert 'builds/idle' not in selected2
    assert 'mounted by a Docker container' in kept2['builds/idle']


def _write_json_fake_docker(tmp_path, containers):
    bin_dir = tmp_path / 'json_docker_bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_file = tmp_path / 'json_docker_state.json'
    state_file.write_text(json.dumps(containers), encoding='utf-8')
    docker = bin_dir / 'docker'
    docker.write_text(
        f'#!{sys.executable}\n'
        'import json, sys\n'
        f'containers = json.loads(open({str(state_file)!r}, encoding="utf-8").read())\n'
        'cmd = sys.argv[1] if len(sys.argv) > 1 else ""\n'
        'if cmd == "ps":\n'
        '    for c in containers:\n'
        '        print(c["Id"])\n'
        '    sys.exit(0)\n'
        'if cmd == "inspect":\n'
        '    print(json.dumps(containers))\n'
        '    sys.exit(0)\n'
        'sys.exit(1)\n',
        encoding='utf-8',
    )
    docker.chmod(0o755)
    return bin_dir, docker


def _make_single_host_container(
    cid, name, *, running, mounts, cmd=None, env=None, working_dir='',
    paused=False, restarting=False, status=None,
):
    effective_status = (
        status
        if status is not None
        else ('running' if running else ('paused' if paused else ('restarting' if restarting else 'exited')))
    )
    return {
        'Id': cid,
        'Name': '/' + name.lstrip('/'),
        'Created': '2026-12-08T00:00:00Z',
        'State': {
            'Status': effective_status,
            'Running': running,
            'Paused': paused,
            'Restarting': restarting,
            'StartedAt': '2026-12-08T00:00:00Z',
            'FinishedAt': '0001-01-01T00:00:00Z' if (running or effective_status == 'created') else '2026-12-08T01:00:00Z',
        },
        'Config': {
            'Entrypoint': ['/usr/local/bin/entrypoint'],
            'Cmd': cmd if cmd is not None else ['sleep', 'infinity'],
            'Env': env or [],
            'WorkingDir': working_dir,
        },
        'Mounts': [{'Type': 'bind', 'Source': str(src), 'Destination': dst} for src, dst in mounts],
    }


def test_single_host_running_broad_mount_protects_workdir_relative_env_exec_and_cache_root(cache, tmp_path):
    """#805 B1/B2/I2: Single-host scheduled path (`cache-gc --days 1`) MUST keep blanket protection for
    RUNNING broad-mount containers (WorkingDir, relative args, env-computed paths, docker exec, paused,
    and stopped-listed-before-running dedupe), even when all files are old."""
    for name in ('live-via-workdir', 'live-rel', 'live-exec-only'):
        make(cache / f'builds/{name}/target/debug/x.rlib', age=OLD)
        backdate(cache / f'builds/{name}', age=OLD)

    # Case 1: Running containers mounting caches/builds using WorkingDir, relative args, or sleep+exec,
    # plus a STOPPED broad-mount container listed FIRST to verify dedupe never masks the running one.
    containers_builds = [
        _make_single_host_container(
            '0' * 64, 'stopped-broad-first', running=False,
            mounts=[(cache / 'builds', '/opt/cuteafd-target')],
            cmd=['sleep', '1'],
        ),
        _make_single_host_container(
            '1' * 64, 'running-workdir', running=True,
            mounts=[(cache / 'builds', '/opt/cuteafd-target')],
            working_dir='/opt/cuteafd-target/live-via-workdir',
            cmd=['cargo', 'test'],
        ),
        _make_single_host_container(
            '2' * 64, 'running-rel', running=True,
            mounts=[(cache / 'builds', '/opt/cuteafd-target')],
            working_dir='/opt/cuteafd-target',
            cmd=['python3', 'run.py', '--out', 'live-rel/out'],
        ),
        _make_single_host_container(
            '3' * 64, 'running-exec-only', running=True,
            mounts=[(cache / 'builds', '/opt/cuteafd-target')],
            cmd=['sleep', 'infinity'],
        ),
    ]
    bin_dir, _ = _write_json_fake_docker(tmp_path / 'case1', containers_builds)
    res = run_script(cache, '--days', '1', path=f'{bin_dir}:{os.environ["PATH"]}')
    assert res.returncode == 0, res.stderr
    for survived in ('builds/idle', 'builds/live-via-workdir', 'builds/live-rel', 'builds/live-exec-only'):
        assert (cache / survived).exists(), f'{survived} was wrongly deleted under running broad mount'

    # Case 2: Running container mounting whole cache_root (/caches) with env-computed path protects
    # BOTH builds/* AND wip-run/* under single-host `cache-gc --days 1`.
    make(cache / 'wip-run/live-env-slot/serve-default/bin/cuteafd', age=OLD)
    backdate(cache / 'wip-run/live-env-slot', age=OLD)
    containers_root = [
        _make_single_host_container(
            '4' * 64, 'running-cache-root', running=True,
            mounts=[(cache, '/caches')],
            env=['CUTEAFD_CACHE_ROOT=/caches'],
            cmd=['sh', '-c', 'cd "$CUTEAFD_CACHE_ROOT/wip-run/$SLUG" && sleep infinity'],
        ),
    ]
    bin_dir2, _ = _write_json_fake_docker(tmp_path / 'case2', containers_root)
    res2 = run_script(cache, '--days', '1', path=f'{bin_dir2}:{os.environ["PATH"]}')
    assert res2.returncode == 0, res2.stderr
    assert (cache / 'builds/idle').exists()
    assert (cache / 'wip-run/live-env-slot/serve-default/bin/cuteafd').exists()

    # Case 3: Paused, restarting, or created container with broad mount also fails closed (blanket-protected).
    for label, flags in (
        ('paused', {'paused': True}),
        ('restarting', {'restarting': True}),
        ('created', {'status': 'created'}),
    ):
        c_state = _make_single_host_container(
            '5' * 64, f'{label}-broad', running=False,
            mounts=[(cache / 'builds', '/opt/cuteafd-target')],
            **flags,
        )
        _, dk_bin = _write_json_fake_docker(tmp_path / f'case3_{label}', [c_state])
        env_state, _, _ = gc.gather(cache, docker_bin=str(dk_bin))
        selected_s, kept_s = chosen(cache, env_state)
        assert 'builds/idle' not in selected_s
        assert 'mounted by a Docker container' in kept_s['builds/idle']


def test_single_host_collect_rechecks_docker_and_proc_before_each_delete(tmp_path, monkeypatch, capsys):
    """#805 R2-I2 + R2-N1 + R2-N2: Single-host collect() MUST recheck Docker and candidate-scoped /proc
    immediately before EVERY deletion (well under 60s), and gather()/collect() accept an explicit
    docker_inspector seam without production monkeypatch checks."""
    # Case 1: Stopped broad-mount container transitions to RUNNING mid-collect() (< 1s after gather())
    # right after aaa_first is deleted -> bbb_started_broad MUST be kept!
    root1 = tmp_path / 'race_docker_start'
    for slug in ('aaa_first', 'bbb_started_broad'):
        make(root1 / f'builds/{slug}/target/a.rlib', age=OLD)
        backdate(root1 / f'builds/{slug}', age=OLD)

    state_file_1 = tmp_path / 'dk_race1/json_docker_state.json'
    c_stopped_broad = _make_single_host_container(
        '1' * 64, 'stopped-then-started', running=False,
        mounts=[(root1 / 'builds', '/opt/cuteafd-target')],
        cmd=['sleep', 'infinity'],
    )
    _, dk_bin_1 = _write_json_fake_docker(tmp_path / 'dk_race1', [c_stopped_broad])
    assert state_file_1.is_file()

    real_remove_opened = gc._remove_opened_entry

    def start_broad_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first':
            c_running = _make_single_host_container(
                '1' * 64, 'stopped-then-started', running=True,
                mounts=[(root1 / 'builds', '/opt/cuteafd-target')],
                cmd=['sleep', 'infinity'],
            )
            state_file_1.write_text(json.dumps([c_running]), encoding='utf-8')

    args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
    fds_before = len(os.listdir('/proc/self/fd'))
    with monkeypatch.context() as mp:
        mp.setattr(gc, '_remove_opened_entry', start_broad_after_first)
        assert gc.collect(root1, args, docker_bin=str(dk_bin_1)) == 0
    assert len(os.listdir('/proc/self/fd')) == fds_before
    out1 = capsys.readouterr().out
    assert not (root1 / 'builds/aaa_first').exists()
    assert (root1 / 'builds/bbb_started_broad/target/a.rlib').is_file()
    assert 'mounted by a Docker container' in out1

    # Case 2: Mid-collect() (well under 60s):
    #   - a new running container mounts bbb_mounted_mid
    #   - a new host process chdirs into ccc_proc_cwd_mid
    #   - a new host process opens a file inside ddd_proc_fd_mid
    #   - a new `created` broad-mount container appears right before eee_created_broad
    # All four MUST survive while aaa_first IS deleted!
    root2 = tmp_path / 'race_docker_and_proc'
    for slug in ('aaa_first', 'bbb_mounted_mid', 'ccc_proc_cwd_mid', 'ddd_proc_fd_mid', 'eee_created_broad'):
        make(root2 / f'builds/{slug}/blob', age=OLD)
        backdate(root2 / f'builds/{slug}', age=OLD)

    state_file_2 = tmp_path / 'dk_race2/json_docker_state.json'
    _, dk_bin_2 = _write_json_fake_docker(tmp_path / 'dk_race2', [])
    procs: list[subprocess.Popen] = []

    def spawn_ready(script: str, *extra_args: str, cwd: Path | None = None) -> subprocess.Popen:
        ready = tmp_path / f'ready_{len(procs)}'
        p = subprocess.Popen(
            [sys.executable, '-c', script, str(ready), *extra_args],
            cwd=str(cwd) if cwd is not None else None,
        )
        procs.append(p)
        deadline = time.monotonic() + 15.0
        while not ready.exists():
            assert time.monotonic() < deadline and p.poll() is None
            time.sleep(0.02)
        return p

    recheck_calls = {'n': 0}

    def inject_races_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first':
            c_new_mount = _make_single_host_container(
                '2' * 64, 'mid-mounted-slot', running=True,
                mounts=[(root2 / 'builds/bbb_mounted_mid', '/slot')],
                cmd=['sleep', 'infinity'],
            )
            state_file_2.write_text(json.dumps([c_new_mount]), encoding='utf-8')
            spawn_ready(
                'import pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text("ok"); time.sleep(60)',
                cwd=root2 / 'builds/ccc_proc_cwd_mid',
            )
            spawn_ready(
                'import pathlib, sys, time; f = open(sys.argv[2], "rb"); '
                'pathlib.Path(sys.argv[1]).write_text("ok"); time.sleep(60)',
                str(root2 / 'builds/ddd_proc_fd_mid/blob'),
            )

    def inject_created_on_fifth_inspect(root_arg, *, docker_bin='docker'):
        recheck_calls['n'] += 1
        # Call 1 = gather(), Call 2 = aaa_first, Call 3 = bbb_mounted_mid, Call 4 = ccc_proc_cwd_mid,
        # Call 5 = ddd_proc_fd_mid, Call 6 = eee_created_broad -> add `created` broad-mount container!
        if recheck_calls['n'] == 6:
            c_created = _make_single_host_container(
                '3' * 64, 'mid-created-broad', running=False, status='created',
                mounts=[(root2 / 'builds', '/opt/cuteafd-target')],
                cmd=['sleep', 'infinity'],
            )
            state_file_2.write_text(json.dumps([c_created]), encoding='utf-8')
        return gc._gather_single_host_docker(root_arg, docker_bin=docker_bin)

    fds_before_2 = len(os.listdir('/proc/self/fd'))
    try:
        with monkeypatch.context() as mp:
            mp.setattr(gc, '_remove_opened_entry', inject_races_after_first)
            rc2 = gc.collect(
                root2, args, docker_bin=str(dk_bin_2),
                docker_inspector=inject_created_on_fifth_inspect,
            )
        assert rc2 == 0
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=5)
    assert len(os.listdir('/proc/self/fd')) == fds_before_2
    out2 = capsys.readouterr().out
    assert not (root2 / 'builds/aaa_first').exists()
    assert (root2 / 'builds/bbb_mounted_mid/blob').is_file()
    assert (root2 / 'builds/ccc_proc_cwd_mid/blob').is_file()
    assert (root2 / 'builds/ddd_proc_fd_mid/blob').is_file()
    assert (root2 / 'builds/eee_created_broad/blob').is_file()
    assert 'bbb_mounted_mid: mounted by a Docker container' in out2
    assert 'ccc_proc_cwd_mid: in use by a process' in out2
    assert 'ddd_proc_fd_mid: in use by a process' in out2
    assert 'eee_created_broad: mounted by a Docker container' in out2

    # Case 3 (R2-N2): Explicit docker_inspector seam in gather() works without monkeypatching globals.
    seen_calls: list[tuple[Path, str]] = []

    def custom_inspector(r, *, docker_bin='docker'):
        seen_calls.append((Path(r), docker_bin))
        return [gc.real(root2 / 'builds/bbb_mounted_mid')], [], []

    env_custom, _, _ = gc.gather(root2, docker_bin='custom-dk', docker_inspector=custom_inspector)
    assert seen_calls == [(root2, 'custom-dk')]
    assert env_custom is not None and env_custom.mounts == [gc.real(root2 / 'builds/bbb_mounted_mid')]


def test_single_host_stopped_broad_mount_relaxes_unrelated_while_keeping_refs_and_specific_mounts(cache, tmp_path):
    """#805 B1/N3: A STOPPED container with a broad mount in single-host `cache-gc --days 1` does NOT
    blanket-protect unrelated idle builds, while keeping WorkingDir, relative args, env, `/` dst,
    nested broad mounts, and specific mounts protected."""
    for name in ('stopped-wd', 'stopped-rel', 'stopped-env', 'stopped-root-dst', 'stopped-spec'):
        make(cache / f'builds/{name}/target/debug/a.rlib', age=OLD)
        backdate(cache / f'builds/{name}', age=OLD)

    containers = [
        _make_single_host_container(
            'a' * 64, 'stopped-broad-wd-rel-env', running=False,
            mounts=[
                (cache.parent, '/workspace'),
                (cache / 'builds', '/workspace/opt/cuteafd-target/'),
                (cache / 'builds/stopped-spec/target', '/spec/target'),
            ],
            working_dir='/workspace/opt/cuteafd-target',
            cmd=['python3', 'run.py', '--out=stopped-rel/out'],
            env=['CARGO_TARGET_DIR=/workspace/opt/cuteafd-target/stopped-env'],
        ),
        _make_single_host_container(
            'b' * 64, 'stopped-broad-wd-only', running=False,
            mounts=[(cache / 'builds', '/opt/cuteafd-target')],
            working_dir='/opt/cuteafd-target/stopped-wd',
            cmd=['cargo', 'test'],
        ),
        _make_single_host_container(
            'c' * 64, 'stopped-broad-root-dst', running=False,
            mounts=[(cache / 'builds', '/')],
            working_dir='/stopped-root-dst',
            cmd=['cargo', 'test'],
        ),
    ]
    bin_dir, _ = _write_json_fake_docker(tmp_path / 'stopped_sh', containers)
    res = run_script(cache, '--days', '1', path=f'{bin_dir}:{os.environ["PATH"]}')
    assert res.returncode == 0, res.stderr
    assert not (cache / 'builds/idle').exists()
    for kept_name in ('stopped-wd', 'stopped-rel', 'stopped-env', 'stopped-root-dst', 'stopped-spec'):
        assert (cache / f'builds/{kept_name}/target/debug/a.rlib').exists(), kept_name


def test_unrelated_mount_does_not_protect(cache):
    env = gc.Environment(mounts=[gc.real(cache / 'builds/idle-not')], busy=[gc.real(cache / 'builds/idler')])
    selected, _ = chosen(cache, env)
    assert 'builds/idle' in selected  # path-component match, not string prefix


def test_process_cwd_or_open_file_protects(cache):
    env = gc.Environment(busy=[gc.real(cache / 'builds/idle/target/debug')])
    selected, kept = chosen(cache, env)
    assert 'builds/idle' not in selected and 'in use by a process' in kept['builds/idle']


def test_held_lock_inside_protects(cache):
    inode = (cache / 'builds/idle/target/debug/big.rlib').stat().st_ino
    selected, kept = chosen(cache, gc.Environment(held_inodes={inode}))
    assert 'builds/idle' not in selected and 'locked file' in kept['builds/idle']


def test_held_flock_is_found_in_proc_locks(cache):
    path = cache / 'builds/idle/target/debug/big.rlib'
    with open(path) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        assert path.stat().st_ino in gc.held_lock_inodes()


def test_unreadable_or_foreign_directories_are_kept(cache):
    locked = cache / 'builds/idle/target'
    locked.chmod(0o000)
    try:
        selected, kept = chosen(cache)
    finally:
        locked.chmod(0o755)
    if os.getuid() == 0:
        pytest.skip('root reads everything')
    assert 'builds/idle' not in selected and 'unreadable' in kept['builds/idle']


def test_remove_handles_read_only_directories(tmp_path):
    tree = tmp_path / 'tree'
    make(tree / 'a/b/c')
    (tree / 'a/b').chmod(0o500)
    (tree / 'a').chmod(0o500)
    gc.remove(tree)
    assert not tree.exists()


def run_script(cache, *args, path=None):
    env = {**minimal_env(), 'PATH': path if path is not None else os.environ['PATH']}
    return subprocess.run([sys.executable, str(SCRIPT), '--root', str(cache), '--no-docker-prune', '--no-placement-prune', *args],
                          capture_output=True, text=True, env=env, timeout=120)


def fake_docker(tmp_path, mounts, fail=False):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    docker = bin_dir / 'docker'
    lines = '\n'.join(str(m) for m in mounts)
    docker.write_text('#!/bin/sh\n' + ('exit 1\n' if fail else '') +
                      f'case "$1" in ps) echo abc ;; inspect) printf "%s\\n" "{lines}" ;; esac\n')
    docker.chmod(0o755)
    return f'{bin_dir}:{os.environ["PATH"]}'


def test_run_deletes_idle_keeps_mounted_and_logs_one_line(cache, tmp_path):
    result = run_script(cache, path=fake_docker(tmp_path, [cache / 'wip-run/slot/serve-default']))
    assert result.returncode == 0, result.stderr
    assert not (cache / 'builds/idle').exists()
    assert not (cache / 'builds/active/head/tmp').exists()
    assert (cache / 'builds/active/STATUS.md').exists() and (cache / 'builds/fresh').exists()
    assert (cache / 'wip-run/slot/serve-default/bin/cuteafd').exists()  # mounted by a container
    assert not (cache / 'wip-run/inst').exists()  # emptied, then pruned
    for store in ('bench', 'fidelity', 'console', 'instances', 'jit', 'kache', 'sccache', 'cargo-home', 'hwq',
                  'tools', 'wip-slots', 'run-config', 'gpu1.lock', 'builds/compiler-cache', 'builds/codex-runs'):
        assert (cache / store).exists(), store
    log = (cache / 'cache-gc.log').read_text().splitlines()
    assert len(log) == 1 and 'deleted 6/6' in log[0] and 'freed' in log[0] and '(df)' in log[0]
    assert 'kept 1' in log[0]


def test_docker_mounts_lists_again_when_a_container_vanishes(tmp_path):
    """#585: "no such object" for a listed container means list again; with any other error it is a failure."""
    docker = tmp_path / 'docker'
    (tmp_path / 'kept').mkdir()

    def run(extra=''):
        (tmp_path / 'calls').write_text('')
        docker.write_text(f"""#!/bin/sh
if [ "$1" = ps ]; then
    echo x >> {tmp_path}/calls
    echo aaa
    [ "$(wc -l < {tmp_path}/calls)" -gt 1 ] || echo bbb
    exit 0
fi
echo {tmp_path}/kept
case "$*" in *bbb*) echo "error: no such object: bbb" >&2; {extra} exit 1 ;; esac
""")
        docker.chmod(0o755)
        return gc.docker_mounts(str(docker)), len((tmp_path / 'calls').read_text().split())

    assert run() == ([tmp_path / 'kept'], 2)
    assert run('echo "Error response from daemon: server error" >&2;') == (None, 1)


def test_docker_failure_aborts_without_deleting(cache, tmp_path):
    result = run_script(cache, path=fake_docker(tmp_path, [], fail=True))
    assert result.returncode == 2
    assert 'deleting nothing' in result.stderr
    assert (cache / 'builds/idle').exists()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=0/0' in log_lines[0]


def write_pins(cache, pins, schema=1):
    payload = {'schema': schema, 'pins': pins}
    (cache / gc.PINS_FILE).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def utc_today():
    return dt.datetime.now(dt.timezone.utc).date()


def test_active_evidence_pins_protect_builds_wip_run_and_nested_candidates(cache, tmp_path):
    today = utc_today()
    expires_today = today.isoformat()
    expires_future = (today + dt.timedelta(days=14)).isoformat()
    end_today = f'{(today + dt.timedelta(days=gc.PIN_GRACE_DAYS + 1)).isoformat()}T00:00:00Z'
    end_future = f'{(today + dt.timedelta(days=14 + gc.PIN_GRACE_DAYS + 1)).isoformat()}T00:00:00Z'
    # Empty pinned directory under wip-run must also survive prune_empty.
    empty_pinned = cache / 'wip-run/pinned-empty/slot'
    empty_pinned.mkdir(parents=True)
    backdate(cache / 'wip-run/pinned-empty')
    write_pins(cache, [
        {'path': 'builds/idle/target', 'owner': 'agy', 'expires': expires_today, 'reason': 'Item #94 exact-day pin'},
        {'path': 'builds/active', 'owner': 'claude', 'expires': expires_future, 'reason': 'Keep active cpu-gate scratch'},
        {'path': 'wip-run/slot/serve-default', 'owner': 'codex', 'expires': expires_future, 'reason': 'Staged wip evidence'},
        {'path': 'wip-run/pinned-empty/slot', 'owner': 'agy', 'expires': expires_future, 'reason': 'Empty pinned slot'},
    ])
    result = run_script(cache, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert (cache / 'builds/idle/target/debug/big.rlib').exists()
    assert (cache / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob').exists()
    assert (cache / 'builds/active/head/target-cpu-gate/debug/deps/a.rlib').exists()
    assert (cache / 'builds/active/base/tmp/old').exists()
    assert (cache / 'wip-run/slot/serve-default/bin/cuteafd').exists()
    assert empty_pinned.exists()
    # Unpinned idle wip-run entries are still deleted normally.
    assert not (cache / 'wip-run/inst').exists()
    assert not (cache / 'wip-run/slot2.tmp').exists()
    assert f'pinned by agy until {expires_today} (active, protected until {end_today}): Item #94 exact-day pin' in result.stdout
    assert f'pinned by claude until {expires_future} (active, protected until {end_future}): Keep active cpu-gate scratch' in result.stdout
    assert f'pinned by codex until {expires_future} (active, protected until {end_future}): Staged wip evidence' in result.stdout
    # Visibility: manifest path, resolved path, owner, expiry, and UTC protection end are logged.
    assert f'evidence pin manifest: {cache / gc.PINS_FILE} (found;' in result.stderr
    assert f'resolved={gc.real(cache / "builds/idle/target")}' in result.stderr
    assert f'protection_ends_utc={end_today}' in result.stderr
    assert (cache / gc.PINS_FILE).exists()


def test_unrelated_pin_name_prefix_does_not_protect(cache):
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [
        {'path': 'builds/idle-other', 'owner': 'agy', 'expires': future, 'reason': 'Different dir'},
    ])
    active, expired = gc.load_pins(cache)
    assert len(active) == 1 and not expired
    selected, kept = chosen(cache, gc.Environment(pins=active))
    assert 'builds/idle' in selected and 'builds/idle' not in kept


_VALID_FUTURE = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=10)).isoformat()
_TOO_FAR_FUTURE = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=gc.PIN_MAX_TTL_DAYS + 1)).isoformat()


def test_escaping_symlink_pin_and_manifest_symlink_fail_closed(cache, tmp_path):
    env_path = fake_docker(tmp_path, [])
    outside = tmp_path / 'outside'
    outside.mkdir()
    escape = cache / 'builds/escape'
    escape.symlink_to(outside)
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [{'path': 'builds/escape', 'owner': 'agy', 'expires': future, 'reason': 'symlink escape'}])
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'escapes builds/ via symlink' in result.stderr
    assert (cache / 'builds/idle').exists()

    # Symlink pointing back to builds/ itself must also fail closed (cannot disable GC globally).
    escape.unlink()
    escape.symlink_to(cache / 'builds')
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'escapes builds/ via symlink' in result.stderr
    assert (cache / 'builds/idle').exists()

    # Manifest file itself as a symlink escaping cache root must fail closed.
    escape.unlink()
    outside_pins = outside / 'pins.json'
    outside_pins.write_text(json.dumps({'schema': 1, 'pins': []}), encoding='utf-8')
    (cache / gc.PINS_FILE).unlink()
    (cache / gc.PINS_FILE).symlink_to(outside_pins)
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'symlink escapes cache root' in result.stderr
    assert (cache / 'builds/idle').exists()


def test_single_file_pin_does_not_protect_sibling_cpu_gate_scratch(cache):
    # NIT 3: pinning builds/active/STATUS.md protects builds/active as a task, NOT sibling builds/active/head/tmp.
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [
        {'path': 'builds/active/STATUS.md', 'owner': 'agy', 'expires': future, 'reason': 'Single file pin'},
    ])
    active, _ = gc.load_pins(cache)
    selected, _ = chosen(cache, gc.Environment(pins=active))
    assert 'builds/active' not in selected
    assert 'builds/active/head/tmp' in selected


def test_utc_expiry_warning_grace_boundaries_and_max_ttl(cache, monkeypatch):
    # Fixed expires=2026-12-10 -> warning starts 2026-12-04 00:00:00Z,
    # grace runs 2026-12-11..2026-12-17 23:59:59Z, protection ends at 2026-12-18T00:00:00Z.
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Boundary test'},
    ])
    # Max TTL: 91 days ahead rejected; 90 days ahead accepted.
    with pytest.raises(gc.PinError, match='exceeds maximum TTL of 90 days'):
        gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 9, 10, 23, 59, 59, tzinfo=dt.timezone.utc))
    m_90 = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 9, 11, 0, 0, 0, tzinfo=dt.timezone.utc))
    assert m_90.pins[0].status == 'active' and m_90.pins[0].protecting

    # (a) Just before and just after start of 7-day pre-expiry warning window.
    m_before_warn = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 3, 23, 59, 59, tzinfo=dt.timezone.utc))
    assert m_before_warn.pins[0].status == 'active' and m_before_warn.pins[0].protecting
    lines_before = []
    gc.report_pins(m_before_warn, emit=lines_before.append)
    assert not any('WARNING:' in line for line in lines_before)

    m_warn_start = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 4, 0, 0, 0, tzinfo=dt.timezone.utc))
    assert m_warn_start.pins[0].status == 'expiring_soon' and m_warn_start.pins[0].protecting
    lines_warn = []
    gc.report_pins(m_warn_start, emit=lines_warn.append)
    assert any('WARNING: evidence pin [expiring_soon, 6d until expiry]' in line for line in lines_warn)

    # (b) Last second of expires date vs midnight UTC start of 7-day grace window.
    m_exp_last = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 10, 23, 59, 59, tzinfo=dt.timezone.utc))
    assert m_exp_last.pins[0].status == 'expiring_soon' and m_exp_last.pins[0].protecting

    m_grace_start = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 11, 0, 0, 0, tzinfo=dt.timezone.utc))
    assert m_grace_start.pins[0].status == 'grace' and m_grace_start.pins[0].protecting
    assert m_grace_start.pins[0].protection_ends_utc == '2026-12-18T00:00:00Z'
    assert m_grace_start.pins[0].protected_through_utc == '2026-12-17T23:59:59Z'

    # (c) Last second of 7th grace day (23:59:59Z still protected) vs next second (00:00:00Z unprotected).
    t_grace_last = dt.datetime(2026, 12, 17, 23, 59, 59, tzinfo=dt.timezone.utc)
    t_expired = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)
    backdate(cache / 'builds/idle', age=t_grace_last.timestamp() - 30 * 86400)

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()

    assert gc.collect(cache, args, now_utc=t_grace_last) == 0
    assert (cache / 'builds/idle').exists()  # still protected at 2026-12-17T23:59:59Z

    assert gc.collect(cache, args, now_utc=t_expired) == 0
    assert not (cache / 'builds/idle').exists()  # unprotected at 2026-12-18T00:00:00Z


def test_utc_expiry_ignores_asia_shanghai_local_date_rollover(cache):
    # I4: under TZ=Asia/Shanghai (UTC+8), 2026-12-17T20:17:00Z is 2026-12-18 04:17:00+08:00 local time.
    # Local date has already crossed past grace end (12-18), but UTC is still 12-17 -> MUST remain protected!
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'UTC+8 timezone test'},
    ])
    probe = f"""
import datetime as dt, importlib.machinery, importlib.util, sys
from pathlib import Path

loader = importlib.machinery.SourceFileLoader('cache_gc_tz', {str(AGENT_SCRIPT)!r})
spec = importlib.util.spec_from_loader('cache_gc_tz', loader)
mod = importlib.util.module_from_spec(spec)
sys.modules['cache_gc_tz'] = mod
loader.exec_module(mod)

root = Path({str(cache)!r})
# 2026-12-10T20:17:00Z == 2026-12-11T04:17:00+08:00 local (still expiry day in UTC!)
t_exp_local_rollover = dt.datetime(2026, 12, 10, 20, 17, 0, tzinfo=dt.timezone.utc)
assert dt.datetime.fromtimestamp(t_exp_local_rollover.timestamp()).date() == dt.date(2026, 12, 11)
m1 = mod.load_pin_manifest(root, now_utc=t_exp_local_rollover)
assert m1.pins[0].status == 'expiring_soon' and m1.pins[0].protecting

# 2026-12-17T20:17:00Z == 2026-12-18T04:17:00+08:00 local (local past grace, UTC still grace day 7!)
t_grace_local_rollover = dt.datetime(2026, 12, 17, 20, 17, 0, tzinfo=dt.timezone.utc)
assert dt.datetime.fromtimestamp(t_grace_local_rollover.timestamp()).date() == dt.date(2026, 12, 18)
m2 = mod.load_pin_manifest(root, now_utc=t_grace_local_rollover)
assert m2.pins[0].status == 'grace' and m2.pins[0].protecting

# 2026-12-18T00:00:00Z == 2026-12-18T08:00:00+08:00 local (UTC protection ended!)
t_utc_end = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)
m3 = mod.load_pin_manifest(root, now_utc=t_utc_end)
assert m3.pins[0].status == 'expired' and not m3.pins[0].protecting
print('TZ_OK')
"""
    result = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True, text=True, env={**minimal_env(), 'TZ': 'Asia/Shanghai'}, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert 'TZ_OK' in result.stdout


def test_mid_run_manifest_reread_honors_new_pin_and_aborts_on_corruption(tmp_path, monkeypatch):
    # N1 & N9: manifest is reread immediately before each deletion (without waiting 60s).
    # Case 1: a new pin is added after the 1st deletion -> 2nd candidate is kept!
    root1 = tmp_path / 'midrun_pin'
    make(root1 / 'builds/aaa/blob', size=4096)
    make(root1 / 'builds/bbb/blob', size=4096)
    backdate(root1 / 'builds/aaa')
    backdate(root1 / 'builds/bbb')
    future = (utc_today() + dt.timedelta(days=10)).isoformat()

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    real_remove = gc.remove

    def add_pin_after_first(path):
        real_remove(path)
        if path.name == 'aaa':
            write_pins(root1, [{'path': 'builds/bbb', 'owner': 'agy', 'expires': future, 'reason': 'Added mid-run'}])

    monkeypatch.setattr(gc, 'remove', add_pin_after_first)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root1, args) == 0
    assert not (root1 / 'builds/aaa').exists()
    assert (root1 / 'builds/bbb/blob').is_file()

    # Case 2: manifest becomes malformed after the 1st deletion -> stops with exit 2 and logs ABORTED!
    root2 = tmp_path / 'midrun_corrupt'
    make(root2 / 'builds/aaa/blob', size=4096)
    make(root2 / 'builds/bbb/blob', size=4096)
    backdate(root2 / 'builds/aaa')
    backdate(root2 / 'builds/bbb')

    def corrupt_after_first(path):
        real_remove(path)
        if path.name == 'aaa':
            (root2 / gc.PINS_FILE).write_text('{corrupt mid-run', encoding='utf-8')

    monkeypatch.setattr(gc, 'remove', corrupt_after_first)
    assert gc.collect(root2, args) == 2
    assert not (root2 / 'builds/aaa').exists()
    assert (root2 / 'builds/bbb/blob').is_file()
    log_lines = (root2 / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=1/2' in log_lines[0]
    assert 'deleted_allocated=' in log_lines[0]


def test_no_manifest_docker_failure_skips_placement_cleanup_and_bad_manifest_stops_placement_cleanup(cache, tmp_path):
    # NIT 5 & NIT 8: run cache-gc WITH placement cleanup enabled (no --no-placement-prune).
    sentinel = tmp_path / 'gh_invoked'
    bin_dir = tmp_path / 'bin_sentinel'
    bin_dir.mkdir()
    (bin_dir / 'gh').write_text(f'#!/bin/sh\ntouch {str(sentinel)!r}\necho \'{{"data":{{"repository":{{"pullRequests":{{"pageInfo":{{"hasNextPage":false}},"nodes":[]}}}}}}}}\'\n')
    (bin_dir / 'gh').chmod(0o755)
    (bin_dir / 'docker').write_text('#!/bin/sh\nexit 1\n')
    (bin_dir / 'docker').chmod(0o755)
    env_fail_docker = {**minimal_env(), 'PATH': f'{bin_dir}:{os.environ["PATH"]}'}

    # NIT 5: with NO manifest and Docker failing at startup, placement cleanup is skipped.
    res_docker = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--no-docker-prune'],
        capture_output=True, text=True, env=env_fail_docker, timeout=120,
    )
    assert res_docker.returncode == 2
    assert not sentinel.exists()
    assert (cache / 'builds/idle').exists()

    # NIT 8: with working Docker, placement cleanup ON, and a BAD manifest, placement cleanup is skipped.
    (bin_dir / 'docker').write_text('#!/bin/sh\ncase "$1" in ps) ;; esac\n')
    (bin_dir / 'docker').chmod(0o755)
    (cache / gc.PINS_FILE).write_text('{bad manifest', encoding='utf-8')
    res_bad = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--no-docker-prune'],
        capture_output=True, text=True, env=env_fail_docker, timeout=120,
    )
    assert res_bad.returncode == 2
    assert 'invalid evidence pin manifest' in res_bad.stderr
    assert not sentinel.exists()
    assert (cache / 'builds/idle').exists()


def test_expired_pin_skips_symlink_resolution_while_grace_enforces_it(cache, tmp_path, monkeypatch, capsys):
    # Review #292 I1: repointed/broken escaping symlinks on an old pin MUST still fail closed
    # during the 7-day grace window, and MUST NOT halt GC once fully expired past grace.
    outside = tmp_path / 'outside'
    outside.mkdir()
    (cache / 'builds/repointed').symlink_to(outside)
    (cache / 'builds/broken_escape').symlink_to(outside / 'missing_target')
    (cache / 'builds/top_loop').symlink_to(cache / 'builds')
    write_pins(cache, [
        {'path': 'builds/repointed', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Repointed old link'},
        {'path': 'builds/broken_escape', 'owner': 'claude', 'expires': '2026-12-10', 'reason': 'Broken old link'},
        {'path': 'builds/top_loop', 'owner': 'codex', 'expires': '2026-12-10', 'reason': 'Loop to builds/'},
    ])
    t_grace_last = dt.datetime(2026, 12, 17, 23, 59, 59, tzinfo=dt.timezone.utc)
    t_expired = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)
    backdate(cache / 'builds/idle', age=t_grace_last.timestamp() - 30 * 86400)

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()

    # Inside grace window (last second): escaping symlink MUST fail closed with exit 2.
    assert gc.collect(cache, args, now_utc=t_grace_last) == 2
    assert (cache / 'builds/idle').exists()
    captured = capsys.readouterr()
    assert 'escapes builds/ via symlink' in captured.err
    assert 'ABORTED exit=2' in (cache / 'cache-gc.log').read_text(encoding='utf-8')

    # Past grace window (next second): expired pins skip symlink resolution, ask operator to remove them,
    # and normal cleanup proceeds.
    assert gc.check_pins(cache, now_utc=t_expired) == 0
    check_out = capsys.readouterr().out
    assert 'please remove expired entry from evidence-pins.json' in check_out

    assert gc.collect(cache, args, now_utc=t_expired) == 0
    run_err = capsys.readouterr().err
    assert 'please remove expired entry from evidence-pins.json' in run_err
    assert not (cache / 'builds/idle').exists()

    # Syntax errors on expired pins MUST still fail closed even past grace.
    write_pins(cache, [
        {'path': 'builds/../escape', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Bad expired syntax'},
    ])
    with pytest.raises(gc.PinError, match='traversal segments'):
        gc.load_pin_manifest(cache, now_utc=t_expired)


def test_expired_vs_grace_escaping_symlink_under_asia_shanghai_both_scripts(cache, tmp_path):
    # Review #292 I1 under TZ=Asia/Shanghai (UTC+8) for BOTH cache-gc and prune-placement-inputs.
    outside = tmp_path / 'outside'
    outside.mkdir()
    store = cache / 'builds/placement-inputs'
    store.mkdir(parents=True)
    pub = store / ('a' * 40)
    pub.mkdir()
    (pub / 'INPUTS.json').write_text(json.dumps({'schema': 1, 'engine_commit': 'a' * 40, 'files': {}}))
    (store / 'repointed').symlink_to(outside)
    (store / 'broken_escape').symlink_to(outside / 'missing')
    write_pins(cache, [
        {'path': 'builds/placement-inputs/repointed', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Repointed link'},
        {'path': 'builds/placement-inputs/broken_escape', 'owner': 'claude', 'expires': '2026-12-10', 'reason': 'Broken link'},
    ])
    prune_script = ROOT / 'scripts/dev/prune-placement-inputs'
    probe = f"""
import datetime as dt, importlib.machinery, importlib.util, os, sys
from pathlib import Path

def load(name, path):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod

gc_mod = load('cache_gc_r3_tz', {str(AGENT_SCRIPT)!r})
prune_mod = load('prune_r3_tz', {str(prune_script)!r})
root = Path({str(cache)!r})

# 2026-12-17T20:17:00Z == 2026-12-18 04:17+08 local -> STILL grace day 7 in UTC!
t_grace = dt.datetime(2026, 12, 17, 20, 17, 0, tzinfo=dt.timezone.utc)
assert dt.datetime.fromtimestamp(t_grace.timestamp()).date() == dt.date(2026, 12, 18)

# 2026-12-18T00:00:00Z == 2026-12-18 08:00+08 local -> EXPIRED in UTC!
t_expired = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)

# Fake Docker/PRs/proc for both modules.
gc_mod._gather_single_host_docker = lambda root, *, docker_bin='docker': ([], [], [])
gc_mod.process_paths = lambda r, ignore_own_cmdline=False: ([], 0)
gc_mod.held_lock_inodes = lambda: set()
prune_mod.GC.PLACEMENT_MIGRATION_FREEZE = False  # exercise legacy grace logic
prune_mod.open_pr_commits = lambda repository=prune_mod.REPOSITORY: {{}}
prune_mod.GC.docker_mounts = lambda: []
prune_mod.GC.process_paths = lambda r, ignore_own_cmdline=False: ([], 0)
prune_mod.GC.held_lock_inodes = lambda: set()

gc_args = type('Args', (), {{'days': 7.0, 'dry_run': False, 'no_docker_prune': True}})()
prune_args = type('Args', (), {{'delete': True, 'keep_newest': 0, 'verbose': True}})()

# Grace window under UTC+8: BOTH cache-gc and prune-placement-inputs MUST fail closed exit 2.
assert gc_mod.collect(root, gc_args, now_utc=t_grace) == 2
assert prune_mod.run(root, prune_args, now_utc=t_grace) == 2
assert (root / 'builds/idle').exists()
assert (root / 'builds/placement-inputs' / ('a' * 40)).is_dir()

# Past grace window under UTC+8: BOTH succeed (exit 0) and clean up unpinned idle/unreferenced dirs.
for dirpath, dirs, files in os.walk(root / 'builds/idle'):
    for name in dirs + files:
        os.utime(Path(dirpath) / name, (t_expired.timestamp() - 30 * 86400,) * 2, follow_symlinks=False)
os.utime(root / 'builds/idle', (t_expired.timestamp() - 30 * 86400,) * 2, follow_symlinks=False)

assert gc_mod.collect(root, gc_args, now_utc=t_expired) == 0
assert not (root / 'builds/idle').exists()
assert prune_mod.run(root, prune_args, now_utc=t_expired) == 0
assert not (root / 'builds/placement-inputs' / ('a' * 40)).exists()
print('BOTH_SCRIPTS_TZ_OK')
"""
    result = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True, text=True, env={**minimal_env(), 'TZ': 'Asia/Shanghai'}, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert 'BOTH_SCRIPTS_TZ_OK' in result.stdout


def test_mid_run_abort_preserves_error_count_and_prints_kept_entries(tmp_path, monkeypatch, capsys):
    # Review #292 NIT 1 & NIT 3: shared abort_run logs errors=N and prints already-collected kept lines.
    root = tmp_path / 'midrun_abort_errors'
    make(root / 'builds/aaa_pinned/blob', size=4096)
    make(root / 'builds/bbb_fail/blob', size=4096)
    make(root / 'builds/ccc_later/blob', size=4096)
    for name in ('aaa_pinned', 'bbb_fail', 'ccc_later'):
        backdate(root / 'builds' / name)
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(root, [
        {'path': 'builds/aaa_pinned', 'owner': 'agy', 'expires': future, 'reason': 'Pinned before abort'},
    ])

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    def fail_then_corrupt(path):
        if path.name == 'bbb_fail':
            (root / gc.PINS_FILE).write_text('{corrupt after oserror', encoding='utf-8')
            raise OSError('simulated delete failure')
        raise AssertionError(f'unexpected delete of {path}')

    monkeypatch.setattr(gc, 'remove', fail_then_corrupt)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root, args) == 2
    out = capsys.readouterr().out
    assert 'kept     build' in out and 'Pinned before abort' in out
    assert 'ABORTED exit=2' in out and 'errors=1' in out
    log_lines = (root / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=0/2' in log_lines[0] and 'errors=1' in log_lines[0]
    assert (root / 'builds/ccc_later/blob').is_file()


@pytest.mark.parametrize('bad_date', [
    '2026-12-05\n',
    '٢٠٢٦-١٢-٠٥',
])
def test_pin_date_regex_rejects_trailing_newline_and_unicode_digits_with_format_error(cache, bad_date):
    # Review #292 NIT 4: fullmatch ASCII date regex rejects trailing newline & non-ASCII digits
    # with the exact "must be YYYY-MM-DD" format error message.
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': bad_date, 'reason': 'Strict date regex'},
    ])
    with pytest.raises(gc.PinError, match='must be YYYY-MM-DD'):
        gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 1, 0, 0, 0, tzinfo=dt.timezone.utc))


def test_permission_error_and_eio_across_all_pin_commands_and_mid_run_reread(cache, tmp_path, monkeypatch, capsys):
    # Review #310 I1 + #2724: PermissionError (0o000 dir) and EIO on pin target stat fail closed
    # with exit 2 naming the pin across cache-gc, --check-pins, and mid-run reread (never treated as missing).
    import errno
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': future, 'reason': 'EIO target stat'},
    ])
    orig_stat = os.stat
    target_real = gc.real(cache / 'builds/idle')

    def fail_eio(path, *args, **kwargs):
        if Path(path) == target_real:
            raise OSError(errno.EIO, 'Input/output error', str(path))
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', fail_eio)
    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.check_pins(cache) == 2
    assert "pins[0].path cannot stat 'builds/idle'" in capsys.readouterr().err
    assert gc.collect(cache, args) == 2
    monkeypatch.setattr(os, 'stat', orig_stat)
    assert (cache / 'builds/idle').exists()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and "pins[0].path cannot stat 'builds/idle'" in log_lines[0]

    # (b) Mid-run reread OSError (EIO) after deleting 1st candidate keeps 2nd and logs deleted & kept counts.
    root_mid = tmp_path / 'midrun_eio'
    make(root_mid / 'builds/aaa_kept/blob', size=4096)
    make(root_mid / 'builds/bbb_first/blob', size=4096)
    make(root_mid / 'builds/ccc_second/blob', size=4096)
    for name in ('aaa_kept', 'bbb_first', 'ccc_second'):
        backdate(root_mid / 'builds' / name)
    write_pins(root_mid, [
        {'path': 'builds/aaa_kept', 'owner': 'agy', 'expires': future, 'reason': 'Kept before mid-run EIO'},
    ])
    kept_real = gc.real(root_mid / 'builds/aaa_kept')
    reread_state = {'trigger_eio': False}
    real_remove = gc.remove

    def trigger_eio_after_first(path):
        real_remove(path)
        if path.name == 'bbb_first':
            reread_state['trigger_eio'] = True

    def fail_midrun_eio(path, *args, **kwargs):
        if reread_state['trigger_eio'] and Path(path) == kept_real:
            raise OSError(errno.EIO, 'Simulated mid-run EIO', str(path))
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr(gc, 'remove', trigger_eio_after_first)
    monkeypatch.setattr(os, 'stat', fail_midrun_eio)
    assert gc.collect(root_mid, args) == 2
    monkeypatch.setattr(os, 'stat', orig_stat)
    monkeypatch.setattr(gc, 'remove', real_remove)
    mid_out = capsys.readouterr().out
    assert 'kept     build' in mid_out and 'Kept before mid-run EIO' in mid_out
    assert not (root_mid / 'builds/bbb_first').exists()
    assert (root_mid / 'builds/ccc_second/blob').is_file()
    mid_log = (root_mid / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(mid_log) == 1
    assert 'ABORTED exit=2' in mid_log[0] and 'deleted=1/2' in mid_log[0] and 'kept=1' in mid_log[0] and 'errors=0' in mid_log[0]

    # (c) Real 0o000 unsearchable parent directory via real cache-gc and --check-pins subprocesses (when non-root).
    if os.geteuid() != 0:
        locked = cache / 'builds/locked_dir'
        (locked / 'secret').mkdir(parents=True)
        holder = cache / 'builds/holder_locked'
        holder.mkdir(parents=True)
        (holder / 'link').symlink_to('../locked_dir/secret')
        write_pins(cache, [
            {'path': 'builds/holder_locked/link', 'owner': 'agy', 'expires': future, 'reason': '000 dir target'},
        ])
        (cache / 'cache-gc.log').unlink()
        env_path = fake_docker(tmp_path, [])
        locked.chmod(0o000)
        try:
            chk = subprocess.run(
                [sys.executable, str(SCRIPT), '--check-pins', '--root', str(cache)],
                capture_output=True, text=True, env={**minimal_env(), 'PATH': env_path}, timeout=120,
            )
            res = run_script(cache, path=env_path)
        finally:
            locked.chmod(0o755)
        assert chk.returncode == 2
        assert "pins[0].path cannot stat 'builds/holder_locked/link'" in chk.stderr
        assert 'Traceback' not in chk.stderr
        assert res.returncode == 2
        assert "pins[0].path cannot stat 'builds/holder_locked/link'" in res.stderr
        assert 'Traceback' not in res.stderr
        assert (cache / 'builds/idle').exists()
        sub_log = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
        assert len(sub_log) == 1 and 'ABORTED exit=2' in sub_log[0]


def test_explicit_today_and_utc_midnight_single_clock_boundaries(cache):
    # Review #310 NIT 1 + #2724: explicit today= and single UTC clock keep manifest.now_utc.date(),
    # status, days_left, and grace day counters consistent across every midnight UTC transition.
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Single clock test'},
    ])
    # Explicit today= path (now_utc omitted AND mismatched now_utc overridden cleanly).
    for explicit_day, expected_status, expected_snippet in [
        (dt.date(2026, 12, 9), 'expiring_soon', 'expiring_soon, 1d until expiry'),
        (dt.date(2026, 12, 10), 'expiring_soon', 'expiring_soon, 0d until expiry'),
        (dt.date(2026, 12, 11), 'grace', 'grace, day 1/7'),
        (dt.date(2026, 12, 17), 'grace', 'grace, day 7/7'),
        (dt.date(2026, 12, 18), 'expired', 'expired evidence pin (not protecting)'),
    ]:
        manifest = gc.load_pin_manifest(cache, today=explicit_day)
        assert manifest.now_utc.date() == explicit_day
        assert manifest.pins[0].status == expected_status
        lines = []
        gc.report_pins(manifest, emit=lines.append)
        assert any(expected_snippet in line for line in lines), (explicit_day, lines)

    # Just before and after midnight UTC transitions via single now_utc clock.
    for instant, expected_status, expected_snippet in [
        (dt.datetime(2026, 12, 9, 23, 59, 59, tzinfo=dt.timezone.utc), 'expiring_soon', 'expiring_soon, 1d until expiry'),
        (dt.datetime(2026, 12, 10, 0, 0, 0, tzinfo=dt.timezone.utc), 'expiring_soon', 'expiring_soon, 0d until expiry'),
        (dt.datetime(2026, 12, 10, 23, 59, 59, tzinfo=dt.timezone.utc), 'expiring_soon', 'expiring_soon, 0d until expiry'),
        (dt.datetime(2026, 12, 11, 0, 0, 0, tzinfo=dt.timezone.utc), 'grace', 'grace, day 1/7'),
        (dt.datetime(2026, 12, 17, 23, 59, 59, tzinfo=dt.timezone.utc), 'grace', 'grace, day 7/7'),
        (dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc), 'expired', 'expired evidence pin (not protecting)'),
    ]:
        manifest = gc.load_pin_manifest(cache, now_utc=instant)
        assert manifest.now_utc.date() == instant.date()
        assert manifest.pins[0].status == expected_status
        lines = []
        gc.report_pins(manifest, emit=lines.append)
        assert any(expected_snippet in line for line in lines), (instant, lines)


def test_mid_run_toctou_symlink_swap_and_remove_containment_refuse_escape(tmp_path, monkeypatch, capsys):
    # Defense-in-depth: even if builds/X/head or a scratch dir is swapped to a symlink
    # AFTER plan() chose it and BEFORE collect() removes it, containment blocks removal.
    import shutil

    root = tmp_path / 'cache'
    outside = tmp_path / 'outside_toctou'
    make(outside / 'tmp/precious')
    make(outside / 'target-cpu-gate/precious')
    backdate(outside)

    make(root / 'builds/aaa_first/blob')
    backdate(root / 'builds/aaa_first')
    make(root / 'builds/bbb_task/STATUS.md', age=NOW)
    make(root / 'builds/bbb_task/head/tmp/old')
    make(root / 'builds/bbb_task/base/target-cpu-gate/old')
    backdate(root / 'builds/bbb_task/head')
    backdate(root / 'builds/bbb_task/base')

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_remove = gc.remove
    removed_paths = []

    def swap_after_first(path):
        removed_paths.append(path)
        real_remove(path)
        if path.name == 'aaa_first':
            shutil.rmtree(root / 'builds/bbb_task/head')
            (root / 'builds/bbb_task/head').symlink_to(outside)
            shutil.rmtree(root / 'builds/bbb_task/base/target-cpu-gate')
            (root / 'builds/bbb_task/base/target-cpu-gate').symlink_to(outside / 'target-cpu-gate')

    monkeypatch.setattr(gc, 'remove', swap_after_first)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root, args) == 0
    out = capsys.readouterr().out
    assert removed_paths == [root / 'builds/aaa_first']
    assert 'refusing symlink traversal' in out
    assert 'refusing symlink target' in out
    assert (outside / 'tmp/precious').is_file()
    assert (outside / 'target-cpu-gate/precious').is_file()

    # Direct remove(..., root=root) also enforces containment and refuses symlink/outside targets.
    monkeypatch.setattr(gc, 'remove', real_remove)
    make(root / 'builds/compiler-cache/keep')
    for forbidden in (
        root / 'builds/bbb_task/head/tmp',
        root / 'builds/bbb_task/base/target-cpu-gate',
        outside / 'tmp',
        root / 'builds',
        root / 'builds/compiler-cache',
    ):
        with pytest.raises(PermissionError):
            gc.remove(forbidden, root=root)
    assert (outside / 'tmp/precious').is_file()
    assert (outside / 'target-cpu-gate/precious').is_file()
    assert (root / 'builds/compiler-cache/keep').is_file()


def test_post_validation_toctou_swap_inside_remove_blocked_by_dir_fd(tmp_path, monkeypatch, capsys):
    # Review #494 I1: symlink replacement AFTER _containment_error() validation passes
    # (on ancestor head, on target-cpu-gate itself, and on a nested subdir during removal)
    # is rejected atomically by O_NOFOLLOW + dir_fd without touching external targets or leaking fds.
    import shutil

    root = tmp_path / 'cache'
    outside = tmp_path / 'outside_post_val'
    make(outside / 'tmp/precious')
    make(outside / 'target-cpu-gate/precious')
    make(outside / 'sub/precious')
    backdate(outside)

    make(root / 'builds/task_head_swap/STATUS.md', age=NOW)
    make(root / 'builds/task_head_swap/head/tmp/old')
    backdate(root / 'builds/task_head_swap/head')

    make(root / 'builds/task_target_swap/STATUS.md', age=NOW)
    make(root / 'builds/task_target_swap/base/target-cpu-gate/old')
    backdate(root / 'builds/task_target_swap/base')

    make(root / 'builds/task_subdir_swap/STATUS.md', age=NOW)
    make(root / 'builds/task_subdir_swap/head/target-cpu-gate-release/sub/old')
    backdate(root / 'builds/task_subdir_swap/head')

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_open = os.open
    swapped = {'head': False, 'target': False, 'sub': False}

    def swap_on_dir_fd_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get('dir_fd')
        if dir_fd is not None and (flags & os.O_NOFOLLOW):
            if path == 'head' and not swapped['head']:
                parent_path = Path(os.readlink(f'/proc/self/fd/{dir_fd}'))
                if parent_path == gc.real(root / 'builds/task_head_swap'):
                    swapped['head'] = True
                    shutil.rmtree(root / 'builds/task_head_swap/head')
                    (root / 'builds/task_head_swap/head').symlink_to(outside)
            elif path == 'target-cpu-gate' and not swapped['target']:
                parent_path = Path(os.readlink(f'/proc/self/fd/{dir_fd}'))
                if parent_path == gc.real(root / 'builds/task_target_swap/base'):
                    swapped['target'] = True
                    shutil.rmtree(root / 'builds/task_target_swap/base/target-cpu-gate')
                    (root / 'builds/task_target_swap/base/target-cpu-gate').symlink_to(outside / 'target-cpu-gate')
            elif path == 'sub' and not swapped['sub']:
                parent_path = Path(os.readlink(f'/proc/self/fd/{dir_fd}'))
                if parent_path == gc.real(root / 'builds/task_subdir_swap/head/target-cpu-gate-release'):
                    swapped['sub'] = True
                    shutil.rmtree(root / 'builds/task_subdir_swap/head/target-cpu-gate-release/sub')
                    (root / 'builds/task_subdir_swap/head/target-cpu-gate-release/sub').symlink_to(outside / 'sub')
        return real_open(path, flags, *args, **kwargs)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(os, 'open', swap_on_dir_fd_open)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(os, 'open', real_open)
    fds_after = len(os.listdir('/proc/self/fd'))

    err = capsys.readouterr().err
    assert swapped == {'head': True, 'target': True, 'sub': True}
    assert rc == 1
    assert 'refusing symlink' in err
    assert (outside / 'tmp/precious').is_file()
    assert (outside / 'target-cpu-gate/precious').is_file()
    assert (outside / 'sub/precious').is_file()
    assert fds_after == fds_before


def test_prune_empty_toctou_symlink_swap_on_wip_run_and_child_blocked_by_dir_fd(tmp_path, monkeypatch):
    # Review #494 I2: replacing wip-run or a child dir with a symlink right before opening
    # is rejected atomically by O_NOFOLLOW + dir_fd; outside empty dirs stay untouched.
    import shutil

    # (a) wip-run itself replaced by symlink right before O_NOFOLLOW open in both collect() and prune_empty().
    root_a = tmp_path / 'cache_a'
    outside_wip = tmp_path / 'outside_wip_empty'
    (outside_wip / 'old_parent/old_child').mkdir(parents=True)
    backdate(outside_wip)
    (root_a / 'wip-run').mkdir(parents=True)
    backdate(root_a / 'wip-run')

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_open = os.open
    swapped_top = {'done': False}

    def swap_wip_run_on_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get('dir_fd')
        if dir_fd is not None and (flags & os.O_NOFOLLOW) and path == 'wip-run' and not swapped_top['done']:
            swapped_top['done'] = True
            shutil.rmtree(root_a / 'wip-run')
            (root_a / 'wip-run').symlink_to(outside_wip)
        return real_open(path, flags, *args, **kwargs)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(os, 'open', swap_wip_run_on_open)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root_a, args) == 0
    monkeypatch.setattr(os, 'open', real_open)
    assert swapped_top['done']
    assert (outside_wip / 'old_parent/old_child').is_dir()
    assert (root_a / 'wip-run').is_symlink()

    # Direct prune_empty() with root= also refuses the symlinked wip-run without adopting its target.
    assert gc.prune_empty(root_a / 'wip-run', NOW, root=root_a) == 0
    assert (outside_wip / 'old_parent/old_child').is_dir()

    # (b) Child directory under wip-run swapped to symlink between lstat() and O_NOFOLLOW open().
    root_b = tmp_path / 'cache_b'
    outside_child = tmp_path / 'outside_child_empty'
    (outside_child / 'empty_nested').mkdir(parents=True)
    backdate(outside_child)
    (root_b / 'wip-run/slot_swap/nested').mkdir(parents=True)
    (root_b / 'wip-run/slot_real/empty_real').mkdir(parents=True)
    backdate(root_b / 'wip-run')

    swapped_child = {'done': False}

    def swap_child_on_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get('dir_fd')
        if dir_fd is not None and (flags & os.O_NOFOLLOW) and path == 'slot_swap' and not swapped_child['done']:
            swapped_child['done'] = True
            shutil.rmtree(root_b / 'wip-run/slot_swap')
            (root_b / 'wip-run/slot_swap').symlink_to(outside_child)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', swap_child_on_open)
    removed = gc.prune_empty(root_b / 'wip-run', NOW, root=root_b)
    monkeypatch.setattr(os, 'open', real_open)
    fds_after = len(os.listdir('/proc/self/fd'))

    assert swapped_child['done']
    assert removed == 2  # empty_real and slot_real
    assert not (root_b / 'wip-run/slot_real').exists()
    assert (root_b / 'wip-run/slot_swap').is_symlink()
    assert (outside_child / 'empty_nested').is_dir()
    assert fds_after == fds_before


def test_prune_empty_refuses_refreshed_dir_and_replaced_inode_and_binds_emptied_to_inode(tmp_path, monkeypatch):
    # Review #502 I1: prune_empty rechecks post-recursion mtime and named entry inode identity
    # while child_fd is open, and binds emptied allowance to exact parent (st_dev, st_ino).
    root = tmp_path / 'cache'
    (root / 'wip-run/refreshed_slot').mkdir(parents=True)
    (root / 'wip-run/replaced_slot').mkdir(parents=True)
    (root / 'wip-run/emptied_replaced_slot').mkdir(parents=True)
    backdate(root / 'wip-run')

    orig_emptied_stat = (root / 'wip-run/emptied_replaced_slot').lstat()
    orig_emptied_inode = (orig_emptied_stat.st_dev, orig_emptied_stat.st_ino)
    # Replace emptied_replaced_slot with a fresh empty directory at the same name (new inode).
    (root / 'wip-run/emptied_replaced_slot').rename(tmp_path / 'old_emptied_slot')
    (root / 'wip-run/emptied_replaced_slot').mkdir()

    real_listdir = os.listdir
    hooks = {'refreshed': False, 'replaced': False}

    def hook_listdir(fd_or_path):
        result = real_listdir(fd_or_path)
        if isinstance(fd_or_path, int):
            target = Path(os.readlink(f'/proc/self/fd/{fd_or_path}'))
            if target == gc.real(root / 'wip-run/refreshed_slot') and not hooks['refreshed']:
                hooks['refreshed'] = True
                touch(root / 'wip-run/refreshed_slot', NOW)
            elif target == gc.real(root / 'wip-run/replaced_slot') and not hooks['replaced']:
                hooks['replaced'] = True
                (root / 'wip-run/replaced_slot').rename(tmp_path / 'old_replaced_slot')
                (root / 'wip-run/replaced_slot').mkdir()
        return result

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(os, 'listdir', hook_listdir)
    removed = gc.prune_empty(root / 'wip-run', NOW - 7 * 86400, root=root, emptied_inodes={orig_emptied_inode})
    monkeypatch.setattr(os, 'listdir', real_listdir)
    fds_after = len(os.listdir('/proc/self/fd'))

    assert hooks == {'refreshed': True, 'replaced': True}
    assert removed == 0
    assert (root / 'wip-run/refreshed_slot').is_dir()
    assert (root / 'wip-run/replaced_slot').is_dir()
    assert (root / 'wip-run/emptied_replaced_slot').is_dir()
    assert fds_after == fds_before


def test_search_only_0300_ancestor_and_owned_unreadable_dir_removal(tmp_path, monkeypatch):
    # Review #502 I2: non-enumerated ancestors open with O_PATH (search-only, works on 0300),
    # and owned unreadable directories (0000/0300) are repaired descriptor-bound via O_PATH + /proc/self/fd.
    if os.geteuid() == 0:
        pytest.skip('root bypasses 0300/0000 mode checks')

    root = tmp_path / 'cache'
    make(root / 'builds/task_0300/STATUS.md', age=NOW)
    make(root / 'builds/task_0300/head/tmp/old_blob')
    backdate(root / 'builds/task_0300/head')

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    head_dir = root / 'builds/task_0300/head'
    head_dir.chmod(0o300)
    fds_before = len(os.listdir('/proc/self/fd'))
    try:
        args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
        assert gc.collect(root, args) == 0
        assert not (head_dir / 'tmp').exists()
        assert (root / 'builds/task_0300/STATUS.md').is_file()
    finally:
        head_dir.chmod(0o755)

    # Owned 0000 target containing a 0300 subdir is repaired and removed descriptor-bound.
    unreadable = root / 'builds/owned_0000'
    make(unreadable / 'sub_0300/leaf')
    (unreadable / 'sub_0300').chmod(0o300)
    unreadable.chmod(0o000)
    try:
        gc.remove(unreadable, root=root)
        assert not unreadable.exists()
    finally:
        if unreadable.exists():
            unreadable.chmod(0o755)
            if (unreadable / 'sub_0300').exists():
                (unreadable / 'sub_0300').chmod(0o755)
    assert len(os.listdir('/proc/self/fd')) == fds_before


def test_collect_candidate_replaced_with_new_real_dir_refuses_final_rmdir(tmp_path, monkeypatch, capsys):
    # Review #502 I3: collect() opens target_fd before scan_fd/protection and refuses final rmdir()
    # when the directory name is replaced by a different real directory (new inode) before removal completes.
    root = tmp_path / 'cache'
    make(root / 'builds/task_swap_real/STATUS.md', age=NOW)
    make(root / 'builds/task_swap_real/head/tmp/old_blob')
    backdate(root / 'builds/task_swap_real/head')

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_clear = gc._clear_dir_fd
    swapped = {'done': False}

    def clear_then_replace(dir_fd, me):
        real_clear(dir_fd, me)
        if not swapped['done']:
            swapped['done'] = True
            (root / 'builds/task_swap_real/head/tmp').rename(tmp_path / 'detached_old_tmp')
            make(root / 'builds/task_swap_real/head/tmp/fresh_launcher_file', age=NOW)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_clear_dir_fd', clear_then_replace)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(gc, '_clear_dir_fd', real_clear)
    fds_after = len(os.listdir('/proc/self/fd'))

    err = capsys.readouterr().err
    assert swapped['done']
    assert rc == 1
    assert 'entry replaced during removal' in err
    assert (root / 'builds/task_swap_real/head/tmp/fresh_launcher_file').is_file()
    assert fds_after == fds_before


def test_collect_root_replaced_mid_run_aborts_fail_closed(tmp_path, monkeypatch, capsys):
    # Review #502 I4: if root is renamed/replaced during collection, collect() fails closed with
    # exit 2 instead of reading a replacement manifest and deleting pinned evidence from the original root.
    root = tmp_path / 'cache'
    replacement = tmp_path / 'replacement_cache'
    replacement.mkdir()

    make(root / 'builds/aaa_first/blob')
    make(root / 'builds/bbb_pinned/blob')
    backdate(root / 'builds/aaa_first')
    backdate(root / 'builds/bbb_pinned')
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(root, [
        {'path': 'builds/bbb_pinned', 'owner': 'agy', 'expires': future, 'reason': 'Pinned in original root'},
    ])
    # Also make a second unpinned candidate so the loop reaches a reread after aaa_first.
    make(root / 'builds/ccc_after_swap/blob')
    backdate(root / 'builds/ccc_after_swap')

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_remove_opened = gc._remove_opened_entry
    moved_root = tmp_path / 'moved_original_cache'
    swapped = {'done': False}

    def swap_root_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first' and not swapped['done']:
            swapped['done'] = True
            root.rename(moved_root)
            replacement.rename(root)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', swap_root_after_first)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
    fds_after = len(os.listdir('/proc/self/fd'))

    err = capsys.readouterr().err
    assert swapped['done']
    assert rc == 2
    assert 'cache root was replaced or moved during run' in err
    assert not (moved_root / 'builds/aaa_first').exists()
    assert (moved_root / 'builds/bbb_pinned/blob').is_file()
    assert (moved_root / 'builds/ccc_after_swap/blob').is_file()
    assert fds_after == fds_before


def _spawn_flock_holder(lock_specs, ready_path):
    """Spawn a subprocess holding flocks specified as [(path, 'EX'|'SH'), ...] until killed."""
    payload = [(str(p), mode) for p, mode in lock_specs]
    proc = subprocess.Popen(
        [sys.executable, '-c',
         'import fcntl, json, os, pathlib, sys, time\n'
         'fds = []\n'
         'for path, mode in json.loads(sys.argv[1]):\n'
         '    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)\n'
         '    op = (fcntl.LOCK_EX if mode == "EX" else fcntl.LOCK_SH) | fcntl.LOCK_NB\n'
         '    fcntl.flock(fd, op)\n'
         '    fds.append(fd)\n'
         'pathlib.Path(sys.argv[2]).write_text("ready")\n'
         'time.sleep(600)\n',
         json.dumps(payload), str(ready_path)],
    )
    deadline = time.monotonic() + 120
    while not ready_path.exists():
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.02)
    return proc


def test_cache_gc_rechecks_flock_and_mtime_after_locking_on_race(tmp_path, monkeypatch, capsys):
    """If a target is locked or refreshed+released between plan() and collect() deletion, collect() keeps it."""
    old_36h = NOW - 1.5 * 86400

    # Case A: target becomes locked AFTER plan() chose it -> collect() gets BlockingIOError and keeps it.
    root_a = tmp_path / 'race_locked'
    make(root_a / 'builds/aaa_first/blob', age=old_36h)
    backdate(root_a / 'builds/aaa_first', age=old_36h)
    make(root_a / 'builds/bbb_active/STATUS.md', age=NOW)
    target_a = root_a / 'builds/bbb_active/head/target-cpu-gate-kache'
    lock_a = root_a / 'builds/bbb_active/head/.target-cpu-gate-kache.lock'
    make(target_a / 'debug/a.rlib', age=old_36h)
    backdate(target_a, age=old_36h)
    make(lock_a, age=old_36h, size=0)

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    held_fd = {'fd': None}
    real_remove_opened = gc._remove_opened_entry

    def lock_target_a_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first':
            fd = os.open(lock_a, os.O_RDWR | os.O_CLOEXEC)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held_fd['fd'] = fd

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', lock_target_a_after_first)
    args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
    try:
        assert gc.collect(root_a, args) == 0
    finally:
        monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
        if held_fd['fd'] is not None:
            os.close(held_fd['fd'])
    assert len(os.listdir('/proc/self/fd')) == fds_before
    assert not (root_a / 'builds/aaa_first').exists()
    assert (target_a / 'debug/a.rlib').is_file()
    assert 'locked by active cpu-gate (.target-cpu-gate-kache.lock)' in capsys.readouterr().out

    # Case B: retry locked, refreshed file mtime, and released lock AFTER plan() -> post-lock scan_fd sees 'used again'.
    root_b = tmp_path / 'race_refreshed'
    make(root_b / 'builds/aaa_first/blob', age=old_36h)
    backdate(root_b / 'builds/aaa_first', age=old_36h)
    make(root_b / 'builds/bbb_active/STATUS.md', age=NOW)
    target_b = root_b / 'builds/bbb_active/head/target-cpu-gate-kache'
    lock_b = root_b / 'builds/bbb_active/head/.target-cpu-gate-kache.lock'
    make(target_b / 'debug/b.rlib', age=old_36h)
    backdate(target_b, age=old_36h)
    make(lock_b, age=old_36h, size=0)

    def refresh_and_unlock_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first':
            fd = os.open(lock_b, os.O_RDWR | os.O_CLOEXEC)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                touch(target_b / 'debug/b.rlib', time.time())
            finally:
                os.close(fd)

    fds_before_b = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', refresh_and_unlock_after_first)
    try:
        assert gc.collect(root_b, args) == 0
    finally:
        monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
    assert len(os.listdir('/proc/self/fd')) == fds_before_b
    assert not (root_b / 'builds/aaa_first').exists()
    assert (target_b / 'debug/b.rlib').is_file()
    assert 'used again' in capsys.readouterr().out


def test_flock_rdwr_open_ro_fallback_and_fail_closed_on_ebadf_eopnotsupp(tmp_path, monkeypatch, capsys):
    """cache-gc opens lock files O_RDWR (for Linux NFS LOCK_EX), falls back to O_RDONLY on EACCES/EROFS,
    preserves EISDIR non-regular detection, and fails closed with a protection reason on EBADF/EOPNOTSUPP/ENOSYS."""
    import errno as _errno

    assert (gc._LOCK_OPEN_FLAGS & os.O_RDWR) == os.O_RDWR
    assert (gc._LOCK_OPEN_FLAGS & os.O_NOFOLLOW) == os.O_NOFOLLOW

    old_36h = NOW - 1.5 * 86400

    # 1. Directory planted at a lock path returns 'non-regular lock file' under O_RDWR (EISDIR) in both probe and acquire.
    dir_root = tmp_path / 'dir_lock'
    make(dir_root / 'builds/active/STATUS.md', age=NOW)
    dir_target = dir_root / 'builds/active/head/target-cpu-gate-kache'
    make(dir_target / 'debug/a.rlib', age=old_36h)
    backdate(dir_target, age=old_36h)
    bad_lock_dir = dir_root / 'builds/active/head/.target-cpu-gate-kache.lock'
    bad_lock_dir.mkdir()
    backdate(bad_lock_dir, age=old_36h)

    selected_dir, kept_dir = chosen(dir_root, gc.Environment(held_inodes=set()))
    assert selected_dir == set()
    assert 'non-regular lock file' in kept_dir['builds/active/head/target-cpu-gate-kache']
    head_fd = os.open(dir_root / 'builds/active/head', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        fd, created, reason = gc._acquire_flock_at(head_fd, '.target-cpu-gate-kache.lock', create_if_missing=True)
        assert fd is None and created is None and 'non-regular lock file' in reason
    finally:
        os.close(head_fd)

    # 2. Simulated EBADF / EOPNOTSUPP / ENOSYS on fcntl.flock fails closed in plan(), --dry-run, and live collect().
    root = tmp_path / 'nfs_errs'
    task_whole = root / 'builds/whole-idle'
    make(task_whole / 'head/target-cpu-gate-kache/debug/a.rlib', age=old_36h)
    make(task_whole / '.cpu-gate.lock', age=old_36h, size=0)
    make(task_whole / 'head/.target-cpu-gate-kache.lock', age=old_36h, size=0)
    backdate(task_whole, age=old_36h)

    task_nested = root / 'builds/active-nested'
    make(task_nested / 'STATUS.md', age=NOW)
    nested_target = task_nested / 'head/target-cpu-gate-kache'
    make(nested_target / 'debug/b.rlib', age=old_36h)
    make(task_nested / 'head/.target-cpu-gate-kache.lock', age=old_36h, size=0)
    backdate(nested_target, age=old_36h)
    nested_tmp = task_nested / 'head/tmp'
    make(nested_tmp / 'run-old/data', age=old_36h)
    make(task_nested / 'head/.tmp.lock', age=old_36h, size=0)
    backdate(nested_tmp, age=old_36h)

    monkeypatch.setattr(gc, '_gather_single_host_docker', _no_docker_inspector)
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    for err_no in (_errno.EBADF, _errno.EOPNOTSUPP, _errno.ENOSYS):
        def fail_flock(fd, op, _err=err_no):
            raise OSError(_err, os.strerror(_err))

        # 2a. plan() and collect(--dry-run) fail closed via _probe_flock_at without crashing or leaking fds.
        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(fcntl, 'flock', fail_flock)
            selected, kept = chosen(root, gc.Environment(held_inodes=set()))
            assert selected == set()
            for rel in (
                'builds/whole-idle',
                'builds/active-nested/head/target-cpu-gate-kache',
                'builds/active-nested/head/tmp',
            ):
                assert rel in kept and 'cannot probe lock file' in kept[rel]

            dry_args = type('Args', (), {'days': 1.0, 'dry_run': True, 'no_docker_prune': True})()
            assert gc.collect(root, dry_args) == 0
        assert len(os.listdir('/proc/self/fd')) == fds_before
        dry_out = capsys.readouterr().out
        assert not any(line.startswith('would delete ') for line in dry_out.splitlines())
        assert 'would delete 0 ' in dry_out
        assert 'cannot probe lock file' in dry_out

        # 2b. Live collect() when plan() already chose candidates fails closed via _acquire_flock_at:
        #     zero deletions, zero crashes, zero fd leaks.
        fds_before = len(os.listdir('/proc/self/fd'))
        real_flock = fcntl.flock
        in_live_phase = {'active': False}
        real_open_cand = gc._open_candidate_fd

        def wrap_open_cand(*a, **k):
            in_live_phase['active'] = True
            try:
                return real_open_cand(*a, **k)
            finally:
                in_live_phase['active'] = False

        def fail_live_flock(fd, op, _err=err_no):
            if in_live_phase['active']:
                raise OSError(_err, os.strerror(_err))
            return real_flock(fd, op)

        with monkeypatch.context() as mp:
            mp.setattr(gc, '_open_candidate_fd', wrap_open_cand)
            mp.setattr(fcntl, 'flock', fail_live_flock)
            live_args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
            assert gc.collect(root, live_args) == 0
        assert len(os.listdir('/proc/self/fd')) == fds_before
        live_out = capsys.readouterr().out
        assert 'deleted 0/' in live_out
        assert 'cannot lock file' in live_out
        assert (task_whole / 'head/target-cpu-gate-kache/debug/a.rlib').is_file()
        assert (nested_target / 'debug/b.rlib').is_file()
        assert (nested_tmp / 'run-old/data').is_file()

    # 3. EACCES / EROFS fallback from O_RDWR to O_RDONLY:
    #    - on NFS where O_RDONLY + LOCK_EX raises EBADF -> fails closed cleanly in both probe and acquire;
    #    - on local FS where O_RDONLY + LOCK_EX works -> probes unlocked cleanly and still detects live locks.
    real_open = os.open
    real_flock = fcntl.flock
    for open_err in (_errno.EACCES, _errno.EROFS):
        ro_fds = set()

        accmode = os.O_RDONLY | os.O_WRONLY | os.O_RDWR

        def ro_fallback_open(path, flags, *args, **kwargs):
            if isinstance(path, str) and path.endswith('.lock') and (flags & accmode) == os.O_RDWR and not (flags & os.O_CREAT):
                raise OSError(open_err, os.strerror(open_err))
            fd = real_open(path, flags, *args, **kwargs)
            if isinstance(path, str) and path.endswith('.lock') and (flags & accmode) == os.O_RDONLY:
                ro_fds.add(fd)
            return fd

        def nfs_ebadf_on_ro(fd, op):
            if fd in ro_fds and (op & fcntl.LOCK_EX):
                raise OSError(_errno.EBADF, os.strerror(_errno.EBADF))
            return real_flock(fd, op)

        # 3a. NFS-like RO fallback -> EBADF -> fail closed in both _probe_flock_at and _acquire_flock_at.
        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(os, 'open', ro_fallback_open)
            mp.setattr(fcntl, 'flock', nfs_ebadf_on_ro)
            selected, kept = chosen(root, gc.Environment(held_inodes=set()))
            assert selected == set()
            assert 'cannot probe lock file' in kept['builds/whole-idle']
            assert 'cannot probe lock file' in kept['builds/active-nested/head/target-cpu-gate-kache']

            head_fd = real_open(task_nested / 'head', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                fd, created, reason = gc._acquire_flock_at(head_fd, '.target-cpu-gate-kache.lock', create_if_missing=True)
                assert fd is None and created is None and 'cannot lock file' in reason
            finally:
                os.close(head_fd)
        assert len(os.listdir('/proc/self/fd')) == fds_before
        assert ro_fds  # proved O_RDONLY fallback actually executed

        # 3b. Local-FS RO fallback -> O_RDONLY succeeds and flock(LOCK_EX) works for unlocked files.
        ro_fds.clear()
        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(os, 'open', ro_fallback_open)
            selected, kept = chosen(root, gc.Environment(held_inodes=set()))
            assert selected == {
                'builds/whole-idle',
                'builds/active-nested/head/target-cpu-gate-kache',
                'builds/active-nested/head/tmp',
            }
            assert kept == {}
        assert len(os.listdir('/proc/self/fd')) == fds_before
        assert ro_fds


def _release_wip_tree_digest(tree: Path) -> str:
    common = ROOT / 'scripts/lib/release-common.sh'
    res = subprocess.run(
        ['bash', '-c', 'set -euo pipefail; source "$1"; release_wip_tree_digest "$2"', 'test', str(common), str(tree)],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def test_single_host_prune_empty_preserves_empty_dirs_inside_kept_wip_layouts(tmp_path, monkeypatch):
    """#585/#18798 regression: removing an expired wip-run layout must NEVER descend into or delete
    empty directories (`share/V41_EXPERT_WORKSPACES`, `share/bin-variants`, `share/lib-variants`)
    inside kept/surviving wip-run layouts or unrelated subtrees, keeping release_wip_tree_digest intact."""
    root = tmp_path / 'caches'
    # 1. Shared parent `wip-run/inst-shared/run-a/` with BOTH an expired removable layout and a kept layout
    #    whose empty `share/V41_EXPERT_WORKSPACES`, `share/bin-variants`, `share/lib-variants` have old mtime.
    expired_sibling = root / 'wip-run/inst-shared/run-a/serve-expired'
    make(expired_sibling / 'bin/cuteafd')
    backdate(expired_sibling)

    kept_mounted = root / 'wip-run/inst-shared/run-a/serve-kept'
    make(kept_mounted / 'bin/cuteafd')
    (kept_mounted / 'share/V41_EXPERT_WORKSPACES').mkdir(parents=True)
    (kept_mounted / 'share/bin-variants').mkdir(parents=True)
    (kept_mounted / 'share/lib-variants').mkdir(parents=True)
    backdate(kept_mounted)

    # 2. Another kept layout under a separate subtree (recent mtime on binary, old mtime on empty share subdirs).
    kept_recent = root / 'wip-run/inst-other/run-b/serve-recent'
    make(kept_recent / 'bin/cuteafd', age=NOW)
    (kept_recent / 'share/V41_EXPERT_WORKSPACES').mkdir(parents=True)
    (kept_recent / 'share/bin-variants').mkdir(parents=True)
    backdate(kept_recent / 'share')

    # 3. Standalone expired layout whose parent chain (`inst-emptied/run-empty`) SHOULD be pruned once emptied.
    expired_solo = root / 'wip-run/inst-emptied/run-empty/serve-solo'
    make(expired_solo / 'bin/cuteafd')
    backdate(root / 'wip-run/inst-emptied')

    # 4. Unrelated aged empty dir + `.tmp` staging dir (must not be deleted by collect() or entered by prune_empty).
    unrelated_empty = root / 'wip-run/unrelated-empty/sub'
    unrelated_empty.mkdir(parents=True)
    backdate(root / 'wip-run/unrelated-empty')
    staging_tmp = root / 'wip-run/inst-staging/live.tmp/share/V41_EXPERT_WORKSPACES'
    staging_tmp.mkdir(parents=True)
    touch(root / 'wip-run/inst-staging/live.tmp', NOW)
    backdate(root / 'wip-run/inst-staging/live.tmp/share')

    digest_mounted_before = _release_wip_tree_digest(kept_mounted)
    digest_recent_before = _release_wip_tree_digest(kept_recent)

    monkeypatch.setattr(
        gc, '_gather_single_host_docker',
        lambda root, *, docker_bin='docker': ([gc.real(kept_mounted)], [], []),
    )
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    seen_protected: list[Path] = []
    real_prune_empty = gc.prune_empty

    def _spy_prune_empty(*args, **kwargs):
        seen_protected.extend(kwargs.get('protected_paths') or ())
        return real_prune_empty(*args, **kwargs)

    monkeypatch.setattr(gc, 'prune_empty', _spy_prune_empty)

    args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    assert rc == 0
    # Review #1902 N4: grace-window layouts (not just `kept`) must also appear in protected_paths!
    assert kept_recent in seen_protected, seen_protected
    assert kept_mounted in seen_protected, seen_protected

    # Expired layouts are removed; solo emptied ancestor chain is pruned; shared ancestor stays.
    assert not expired_sibling.exists()
    assert not expired_solo.exists()
    assert not (root / 'wip-run/inst-emptied').exists()
    assert (root / 'wip-run/inst-shared/run-a').is_dir()

    # Kept layouts' internal empty directories and tree digests are 100% intact!
    for empty_sub in (
        kept_mounted / 'share/V41_EXPERT_WORKSPACES',
        kept_mounted / 'share/bin-variants',
        kept_mounted / 'share/lib-variants',
        kept_recent / 'share/V41_EXPERT_WORKSPACES',
        kept_recent / 'share/bin-variants',
        staging_tmp,
    ):
        assert empty_sub.is_dir(), f'empty layout subdir unexpectedly pruned: {empty_sub}'
    assert _release_wip_tree_digest(kept_mounted) == digest_mounted_before
    assert _release_wip_tree_digest(kept_recent) == digest_recent_before
    # Unrelated empty dir not in emptied ancestor chain is left untouched by collect().
    assert unrelated_empty.is_dir()

    # Direct prune_empty(..., only_emptied=False) ALSO refuses to enter staged layouts or *.tmp dirs!
    removed_direct = gc.prune_empty(root / 'wip-run', NOW, root=root)
    assert removed_direct == 2  # only unrelated-empty/sub and unrelated-empty
    assert (kept_mounted / 'share/V41_EXPERT_WORKSPACES').is_dir()
    assert (kept_mounted / 'share/bin-variants').is_dir()
    assert (kept_mounted / 'share/lib-variants').is_dir()
    assert (kept_recent / 'share/V41_EXPERT_WORKSPACES').is_dir()
    assert (kept_recent / 'share/bin-variants').is_dir()
    assert staging_tmp.is_dir()
    assert _release_wip_tree_digest(kept_mounted) == digest_mounted_before
    assert _release_wip_tree_digest(kept_recent) == digest_recent_before


@pytest.mark.parametrize('pending', [False, True])
def test_migration_freeze_covers_subtrees_and_external_evidence(cache, tmp_path, pending):
    builds = cache / 'builds'
    for store in gc.PLACEMENT_ROOTS:
        path = builds / store / 'head/tmp'
        if store == 'placement-sets':
            path = builds / store / 'staging/active'
        make(path / 'data')
        backdate(builds / store)
        for multi in (False, True):
            with pytest.raises(PermissionError, match='hard_protected'):
                gc._relative_candidate_parts(path, cache, allow_multihost_roots=multi)

    fork = make(builds / 'fork-ffffffff/pin')
    backdate(fork.parent)
    key = 'd' * 32
    metadata = make(builds / 'placement-sets/sets' / ('.pending-x' if pending else key) / 'SET.json')
    metadata.write_text(json.dumps({
        'schema': 1, 'required_features': [], 'set_xxh128': key, 'revision': 'f' * 40,
    }))
    writer = make(metadata.parent.parent / f'.{key}.lock')
    abandoned = metadata.parent.parent / '.pending-abandoned'
    abandoned.mkdir()
    make(metadata.parent.parent / '.pending-partial/SET.json')
    backdate(builds / 'placement-sets')
    result = run_script(cache, path=fake_docker(tmp_path, []))
    assert '.pending-abandoned age=' in result.stderr
    assert '.pending-partial age=' in result.stderr
    assert 'frozen placement allocated=' in result.stderr
    assert result.returncode == 0, result.stderr
    assert not (builds / 'idle').exists()
    assert writer.is_file() and abandoned.is_dir() and metadata.is_file() and fork.is_file()
    for store in gc.PLACEMENT_ROOTS:
        assert list((builds / store).rglob('data'))


@pytest.mark.parametrize('content', [b'{}', b'{"schema":2}', b'{"schema":1,"schema":2}', None])
@pytest.mark.parametrize('name', ['c' * 32, '.pending-x'])
def test_unknown_set_evidence_aborts_before_sweeping(cache, tmp_path, content, name):
    metadata = cache / 'builds/placement-sets/sets' / name / 'SET.json'
    metadata.parent.mkdir(parents=True)
    if content is None:
        metadata.symlink_to(tmp_path / 'missing')
    else:
        metadata.write_bytes(content)
    result = run_script(cache, path=fake_docker(tmp_path, []))
    assert result.returncode == 2, result.stderr
    assert 'frozen placement references' in result.stderr
    assert metadata.parent.is_dir() and (cache / 'builds/idle').exists()


@pytest.mark.parametrize('content', [b'', b'{"schema":', b'{"name":"\xe2'])
def test_only_pending_marker_can_be_incomplete(cache, content):
    builds = cache / 'builds'
    pending = builds / 'placement-sets/sets/.pending-x'
    make(pending / 'SET.json').write_bytes(content)
    warnings = []
    assert gc._sealed_set_references(builds, warnings.append) == set()
    assert len(warnings) == 1 and '.pending-x age=' in warnings[0]
    pending.rename(pending.with_name('a' * 32))
    with pytest.raises(gc.LivenessError):
        gc._sealed_set_references(builds)


def test_pending_rename_before_open_rechecks_sealed_identity(cache, monkeypatch):
    builds = cache / 'builds'
    pending = builds / 'placement-sets/sets/.pending-x'
    key = 'a' * 32
    make(pending / 'SET.json').write_text(json.dumps({
        'schema': 1, 'required_features': [], 'set_xxh128': key, 'revision': 'f' * 40,
    }))
    original = os.open

    def publish(path, *args, **kwargs):
        if path == pending:
            pending.rename(pending.with_name(key))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'open', publish)
    revisions = gc._sealed_set_references(builds)
    assert revisions == {'f' * 40}
    assert not pending.exists()


@pytest.mark.parametrize('free', [9, 10])
def test_frozen_usage_warns_below_ten_percent(cache, monkeypatch, free):
    usage = gc.shutil.disk_usage(cache)
    monkeypatch.setattr(gc.shutil, 'disk_usage', lambda _: usage._replace(total=100, free=free))
    warnings = []
    assert f'free={free}.0%' in gc._frozen_usage(cache, warnings.append)
    assert bool(warnings) == (free < 10)


def test_parity_dependencies_outlive_current_and_sealed_sets(cache, monkeypatch):
    spec = json.loads(gc.parity_manifest_text())
    builds = cache / 'builds'
    fork = 'fork-' + spec['revision'][:8]
    make(builds / fork / 'pin')
    monkeypatch.setattr(gc, 'parity_manifest_text', lambda: json.dumps(spec))
    backdate(builds)
    selected, kept = chosen(cache)
    assert 'builds/idle' in selected
    assert 'sparkinfer' in kept['builds/' + fork]


def test_single_host_cron_mode_never_touches_commit_scoped_source_checkouts(tmp_path):
    """Review #3045 Finding 4: single-host cron mode (`cache-gc --days 1`) never reads the job DB
    and must NEVER inspect or delete nested `builds/<task>/source-<arm>-<12-hex>` checkouts."""
    root = tmp_path / 'caches'
    repo = tmp_path / 'repo'
    repo.mkdir()
    git_env = {**minimal_env(), 'GIT_TERMINAL_PROMPT': '0'}
    for cmd in (
        ['git', '-C', str(repo), 'init', '-b', 'main'],
        ['git', '-C', str(repo), 'config', 'user.email', 'test@example.com'],
        ['git', '-C', str(repo), 'config', 'user.name', 'Test'],
    ):
        subprocess.run(cmd, check=True, capture_output=True, env=git_env)
    (repo / 'README.md').write_text('hello\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(repo), 'add', 'README.md'], check=True, capture_output=True, env=git_env)
    subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'init'], check=True, capture_output=True, env=git_env)
    sha = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, env=git_env).strip()

    task_dir = root / 'builds' / 'my-task-834'
    task_dir.mkdir(parents=True)
    checkout = task_dir / f'source-base-{sha[:12]}'
    subprocess.run(
        ['git', '-C', str(repo), 'worktree', 'add', '--detach', str(checkout), sha],
        check=True, capture_output=True, env=git_env,
    )
    # Backdate checkout past 24h (>26h) while keeping task_dir fresh so only nested checkout deletion could hit it.
    backdate(checkout, age=NOW - 30 * 3600)
    make(task_dir / 'fresh-marker.txt', age=NOW)

    env_path = fake_docker(tmp_path, [])
    dry = run_script(root, '--days', '1', '--dry-run', path=env_path)
    assert dry.returncode == 0, dry.stderr
    assert checkout.name not in dry.stdout
    assert checkout.name not in dry.stderr
    assert checkout.exists()

    live = run_script(root, '--days', '1', path=env_path)
    assert live.returncode == 0, live.stderr
    assert checkout.name not in live.stdout
    assert checkout.exists()
    assert (checkout / 'README.md').is_file()


def test_sparknest_legacy_preview_only(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'cache'
    wip = root / 'builds/wip-task'
    make(wip / 'slots/old/spark-nest.json')
    backdate(wip)
    _, docker = _write_json_fake_docker(tmp_path / 'docker', [])
    (root / 'builds/.cuteafd-coordinator-wip-task.lock').touch()
    nest = tmp_path / 'nest/wip'
    target = nest / 'task/old'
    target.mkdir(parents=True)
    (target / 'fp.tar.zst').touch()
    (wip / 'slots/old/spark-nest.json').unlink()
    backdate(wip)
    monkeypatch.setattr(gc, '_NEST_WIP', nest)
    monkeypatch.setattr(gc, '_nest_wip_authority', lambda path: path == root)
    monkeypatch.setattr(gc.os.path, 'ismount', lambda p: p == tmp_path)
    args = type('Args', (), {'days': 1.0, 'dry_run': True, 'no_docker_prune': True})()
    assert gc.collect(root, args, docker_bin=str(docker)) == 0
    assert str(target) in capsys.readouterr().out and wip.exists()
    args.dry_run = False
    assert gc.collect(root, args, docker_bin=str(docker)) == 0
    assert target.is_dir() and not wip.exists()


@pytest.mark.parametrize('argv', [
    [b'ssh-agent', b'tmux'],
    [b'/usr/bin/ssh-agent', b'tmux'],
    [b'/bin/ssh-agent', b'/usr/bin/tmux'],
    [b'ssh-agent', b'-t', b'3600', b'tmux'],
    [b'ssh-agent', b'-a', b'/tmp/agent.sock', b'-TU', b'--', b'tmux'],
    [b'ssh-agent', b'tmux', b'-u'],
    [b'ssh-agent', b'tmux', b'-2', b'-L', b'dev'],
    [b'ssh-agent', b'tmux', b'new'],
    [b'ssh-agent', b'tmux', b'new', b'-s', b'work'],
    [b'ssh-agent', b'tmux', b'new-session', b'-A', b'-s', b'work'],
    [b'ssh-agent', b'tmux', b'attach'],
    [b'ssh-agent', b'tmux', b'attach', b'-t', b'work'],
    [b'ssh-agent', b'tmux', b'attach-session', b'-d', b'-t', b'work'],
    [b'ssh-agent', b'tmux', b'a', b'-t', b'work'],
    [b'ssh-agent', b'tmux', b'at', b'-t', b'work'],
    [b'/usr/bin/ssh-agent', b'-D'],
    [b'/usr/bin/ssh-agent', b'-D', b'-a', b'/run/user/1000/gcr/.ssh'],
    [b'ssh-agent', b'-s'],
    [b'ssh-agent'],
    [b'/usr/bin/ssh-agent'],
])
def test_ssh_agent_known_non_dumpable_infra_proc_allows_daemon_and_tmux_wrappers(tmp_path, argv):
    proc_root = tmp_path / 'proc'
    pdir = proc_root / '432685'
    pdir.mkdir(parents=True)
    assert gc._known_non_dumpable_infra_proc(pdir, 'ssh-agent', argv, proc_root, {}) is True


@pytest.mark.parametrize('comm,argv', [
    ('ssh-agent', [b'ssh-agent', b'sh']),
    ('ssh-agent', [b'ssh-agent', b'sh', b'-c', b'cargo build']),
    ('ssh-agent', [b'ssh-agent', b'bash', b'-c', b'sleep 60']),
    ('ssh-agent', [b'ssh-agent', b'python3', b'scripts/build/wip.sh']),
    ('ssh-agent', [b'/usr/bin/ssh-agent', b'python3', b'-c', b'import time; time.sleep(60)']),
    ('ssh-agent', [b'/tmp/evil-ssh-agent']),
    ('ssh-agent', [b'/tmp/evil-ssh-agent', b'tmux']),
    ('ssh-agent', [b'ssh-agent', b'/tmp/evil-tmux']),
    ('ssh-agent', [b'ssh-agent', b'-D', b'tmux']),
    ('ssh-agent', [b'ssh-agent', b'-D', b'bash', b'-c', b'evil']),
    ('ssh-agent', [b'ssh-agent', b'-k']),
    ('ssh-agent', [b'ssh-agent', b'-t']),
    ('ssh-agent', [b'ssh-agent', b'--']),
    ('ssh-agent', [b'ssh-agent', b'tmux', b'--']),
    ('ssh-agent', [b'ssh-agent', b'tmux', b'-c', b'cargo build']),
    ('ssh-agent', [b'ssh-agent', b'tmux', b'run-shell', b'cargo build']),
    ('ssh-agent', [b'ssh-agent', b'tmux', b'new', b'-s', b'work', b'bash', b'-c', b'cargo build']),
    ('ssh-agent', [b'ssh-agent', b'tmux', b'new', b'-s']),
    ('ssh-agent', [b'ssh-agent', b'tmux', b'-L']),
    ('python3', [b'ssh-agent', b'tmux']),
])
def test_ssh_agent_known_non_dumpable_infra_proc_rejects_spoofed_commands(tmp_path, comm, argv):
    proc_root = tmp_path / 'proc'
    pdir = proc_root / '432699'
    pdir.mkdir(parents=True)
    assert gc._known_non_dumpable_infra_proc(pdir, comm, argv, proc_root, {}) is False


def test_scan_and_target_check_allow_setgid_ssh_agent_tmux_and_reject_spoofed(tmp_path, monkeypatch):
    """#1642 regression: unreadable setgid `ssh-agent tmux` / `/usr/bin/ssh-agent tmux` wrappers
    settle cleanly in both `_scan_processes_detailed` and `_proc_check_target`, while spoofed
    `ssh-agent sh` / `ssh-agent python3` remain fail-closed unknown unreadable processes."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable proc permissions require non-root euid')

    cache_root = tmp_path / 'caches'
    target_dir = cache_root / 'builds/idle'
    target_dir.mkdir(parents=True)
    proc_root = tmp_path / 'proc'
    my_uid, my_gid = os.getuid(), os.getgid()
    created: list[Path] = []

    def add_unreadable_proc(pid: int, cmdline: bytes, *, with_setgid_status: bool = True) -> None:
        pdir = proc_root / str(pid)
        pdir.mkdir(parents=True)
        (pdir / 'comm').write_text('ssh-agent\n', encoding='utf-8')
        (pdir / 'cmdline').write_bytes(cmdline)
        (pdir / 'stat').write_text(
            f'{pid} (ssh-agent) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100\n', encoding='utf-8',
        )
        (pdir / 'cgroup').write_text('0::/user.slice/user-1000.slice/session-5.scope\n', encoding='utf-8')
        (pdir / 'maps').write_bytes(b'')
        (pdir / 'environ').write_bytes(b'')
        if with_setgid_status:
            (pdir / 'status').write_text(
                f'Name:\tssh-agent\nState:\tS (sleeping)\nPPid:\t1\n'
                f'Uid:\t{my_uid}\t{my_uid}\t{my_uid}\t{my_uid}\n'
                f'Gid:\t{my_gid}\t{my_gid}\t102\t{my_gid}\n'
                f'CapPrm:\t0000000000000000\n',
                encoding='utf-8',
            )
        (pdir / 'fd').mkdir()
        for link_name in ('cwd', 'root', 'exe'):
            (pdir / link_name).symlink_to(Path('/tmp'))
        os.chmod(pdir / 'environ', 0o000)
        os.chmod(pdir / 'fd', 0o000)
        created.append(pdir)

    try:
        add_unreadable_proc(432685, b'ssh-agent\x00tmux\x00', with_setgid_status=True)
        add_unreadable_proc(432686, b'/usr/bin/ssh-agent\x00tmux\x00', with_setgid_status=False)
        add_unreadable_proc(432687, b'ssh-agent\x00-t\x003600\x00tmux\x00attach\x00-t\x00dev\x00', with_setgid_status=True)
        add_unreadable_proc(432690, b'ssh-agent\x00sh\x00-c\x00cargo build\x00', with_setgid_status=True)
        add_unreadable_proc(432691, b'ssh-agent\x00python3\x00scripts/build/wip.sh\x00', with_setgid_status=False)

        with monkeypatch.context() as mp:
            mp.setattr(gc.time, 'sleep', lambda _s: None)
            _, _, scan_unknown = gc._scan_processes_detailed(cache_root, proc_root=proc_root)
            _, tgt_unknown = gc._proc_check_target(target_dir, cache_root=cache_root, proc_root=proc_root)
        assert sorted(p['pid'] for p in scan_unknown) == [432690, 432691], scan_unknown
        assert sorted(p['pid'] for p in tgt_unknown) == [432690, 432691], tgt_unknown
    finally:
        for pdir in created:
            for child, mode in ((pdir / 'environ', 0o600), (pdir / 'fd', 0o700)):
                try:
                    os.chmod(child, mode)
                except OSError:
                    pass
