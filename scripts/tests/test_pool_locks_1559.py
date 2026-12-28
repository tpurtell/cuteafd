"""Unit and live-binary integration tests for #1559 counted pool locks (`sparks:N` / `gpu:N`)."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from hermetic_env import minimal_env  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _load_mod(name: str, rel: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_pool_workspace(tmp_path: Path) -> Path:
    """Create a private peerswarm workspace with allocatable `gpu` and `sparks` pools."""
    ws_root = tmp_path / 'pool-ws'
    ws_root.mkdir(parents=True, exist_ok=True)
    (ws_root / 'peerswarm.toml').write_text(
        """
[project]
name = "pool-locks-1559-test"
integration_branch = "dev"
state_dir = "peerswarm.state"
master = "agy"

[peers.agy]
cli = "agy"
vendor = "google"
model = "gemini-4-neon-xhigh"

[resources]
order = ["gpu0", "gpu1", "ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "kakapo", "cassowary", "kakapo-gpu", "cassowary-gpu"]
compat_env_prefix = "CUTEAFD_HW"

[resources.definitions.gpu0]
capacity = 1
device_id = "0"

[resources.definitions.gpu1]
capacity = 1
device_id = "1"

[resources.definitions.ostrich]
capacity = 1
ssh_host = "ostrich"

[resources.definitions.dodo]
capacity = 1
ssh_host = "dodo"

[resources.definitions.emu]
capacity = 1
ssh_host = "emu"

[resources.definitions.kiwi]
capacity = 1
ssh_host = "kiwi"

[resources.definitions.rhea]
capacity = 1
ssh_host = "rhea"

[resources.definitions.moa]
capacity = 1
ssh_host = "moa"

[resources.definitions.kakapo]
capacity = 3
ssh_host = "kakapo"

[resources.definitions.cassowary]
capacity = 3
ssh_host = "cassowary"

[resources.definitions.kakapo-gpu]
capacity = 1
ssh_host = "kakapo"

[resources.definitions.cassowary-gpu]
capacity = 1
ssh_host = "cassowary"

[resources.pools.gpu]
allocatable = true
members = ["gpu0", "gpu1"]
export_env = "PEERSWARM_GPU_DEVICES"
export_locks_env = "PEERSWARM_GPU_LOCKS"

[resources.pools.sparks]
allocatable = true
members = ["moa", "rhea", "kiwi", "emu", "dodo", "ostrich"]
export_env = "PEERSWARM_SPARK_HOSTS"
exclusive_members = true
legacy_bare_members = ["ostrich", "dodo", "emu", "kiwi"]
""".lstrip(),
        encoding='utf-8',
    )
    return ws_root


def _make_spark_config(path: Path) -> Path:
    path.write_text(
        '\n'.join([
            'WIP_BUILD_SEED=kakapo',
            'SPARK_0_HOST=ostrich', 'SPARK_0_LANE_A=10.55.0.1',
            'SPARK_1_HOST=dodo', 'SPARK_1_LANE_A=10.55.0.2',
            'SPARK_2_HOST=emu', 'SPARK_2_LANE_A=10.55.0.3',
            'SPARK_3_HOST=kiwi', 'SPARK_3_LANE_A=10.55.0.4',
            'SPARK_4_HOST=rhea', 'SPARK_4_LANE_A=10.55.0.5',
            'SPARK_5_HOST=moa', 'SPARK_5_LANE_A=10.55.0.6',
        ]) + '\n',
        encoding='utf-8',
    )
    return path


def _make_fake_model(tmp_path: Path) -> Path:
    snap = tmp_path / 'model-snap'
    snap.mkdir(parents=True, exist_ok=True)
    (snap / 'config.json').write_text(json.dumps({'vocab_size': 32000}), encoding='utf-8')
    return snap


# ---------------------------------------------------------------------------
# 1. scripts/hw/peerswarm_resource.py counted pool helpers + live binary test
# ---------------------------------------------------------------------------

def test_locks_cover_layout_and_require_held_locks_counted_pools():
    ps = _load_mod('ps_1559_unit', 'scripts/hw/peerswarm_resource.py')

    # Counted spark_count and gpu_count checks.
    assert ps.locks_cover_layout(['gpu0', 'moa', 'rhea'], gpu_count=1, spark_count=2) == []
    assert ps.locks_cover_layout(['gpu0', 'moa'], gpu_count=1, spark_count=2) == ['sparks:2']
    assert ps.locks_cover_layout(['moa', 'rhea'], gpu_count=1, spark_count=2) == ['gpu:1']
    # LAN seeds never satisfy serving Spark pool count.
    assert ps.locks_cover_layout(['gpu0', 'kakapo', 'moa'], gpu_count=1, spark_count=2) == ['sparks:2']
    # Legacy bare `sparks` covers up to 4 fabric sparks, never 5.
    assert ps.locks_cover_layout(['gpu0', 'sparks'], spark_count=4) == []
    assert ps.locks_cover_layout(['gpu0', 'sparks'], spark_count=5) == ['sparks:5']

    # Counted specs in extra_locks (including mixed pinned + counted!).
    assert ps.locks_cover_layout(['gpu1', 'emu', 'kiwi'], extra_locks=['gpu:1', 'sparks:2']) == []
    assert ps.locks_cover_layout(['gpu1', 'ostrich'], extra_locks=['ostrich', 'sparks:1']) == ['sparks:1']
    assert ps.locks_cover_layout(['gpu1', 'ostrich', 'moa'], extra_locks=['ostrich', 'sparks:1']) == []
    assert ps.locks_cover_layout(['gpu0'], extra_locks=['gpu0', 'gpu:1']) == ['gpu:1']
    assert ps.locks_cover_layout(['gpu0', 'gpu1'], extra_locks=['gpu0', 'gpu:1']) == []

    # Review #5344 F1: keyword `spark_count` / `gpu_count` use the exact same additive accounting
    # as `<pool>:<N>` tokens: pinned members cannot double-count toward counted slots, and
    # multiple/mixed counted specs sum across the pool.
    assert ps.locks_cover_layout(['ostrich'], spark_hosts=['ostrich'], spark_count=1) == ['sparks:1']
    assert ps.locks_cover_layout(['ostrich', 'dodo'], spark_hosts=['ostrich'], spark_count=1) == []
    assert ps.locks_cover_layout(['gpu0'], gpus=[0], gpu_count=1) == ['gpu:1']
    assert ps.locks_cover_layout(['gpu0', 'gpu1'], gpus=[0], gpu_count=1) == []
    assert ps.locks_cover_layout(['ostrich', 'dodo', 'emu'], extra_locks=['sparks:2'], spark_count=2) == ['sparks:4']
    assert ps.locks_cover_layout(['ostrich', 'dodo', 'emu', 'kiwi'], extra_locks=['sparks:2'], spark_count=2) == []
    assert ps.locks_cover_layout(['ostrich', 'dodo'], extra_locks=['sparks:1', 'sparks:2']) == ['sparks:3']
    assert ps.locks_cover_layout(['ostrich', 'dodo', 'emu'], extra_locks=['sparks:1', 'sparks:2']) == []

    # Invalid counts fail closed.
    for bad in (0, -1, 9, True, False):
        with pytest.raises(ValueError):
            ps.locks_cover_layout(['moa'], spark_count=bad)
    for bad in (0, -1, 3, True, False):
        with pytest.raises(ValueError):
            ps.locks_cover_layout(['gpu0'], gpu_count=bad)

    # require_held_locks verifies lease and returns concrete granted hosts & GPUs.
    env_ok = {
        'PEERSWARM_LOCKS_HELD': 'gpu1,moa,rhea',
        'PEERSWARM_SPARK_HOSTS': 'moa,rhea',
        'PEERSWARM_GPU_DEVICES': '1',
    }
    res = ps.require_held_locks(['gpu:1', 'sparks:2'], env=env_ok)
    assert res['spark_hosts'] == ['moa', 'rhea']
    assert res['gpu_devices'] == [1]
    assert set(res['held']) == {'gpu1', 'moa', 'rhea'}

    # Additive checks via require_held_locks (Review #5344 F1).
    with pytest.raises(ValueError, match='sparks:1'):
        ps.require_held_locks(spark_hosts=['ostrich'], spark_count=1, env={'PEERSWARM_LOCKS_HELD': 'ostrich'})
    assert ps.require_held_locks(
        spark_hosts=['ostrich'], spark_count=1, env={'PEERSWARM_LOCKS_HELD': 'ostrich,dodo'}
    )['spark_hosts'] == ['ostrich', 'dodo']
    with pytest.raises(ValueError, match='gpu:1'):
        ps.require_held_locks(gpus=[0], gpu_count=1, env={'PEERSWARM_LOCKS_HELD': 'gpu0'})
    assert ps.require_held_locks(
        gpus=[0], gpu_count=1, env={'PEERSWARM_LOCKS_HELD': 'gpu0,gpu1'}
    )['gpu_devices'] == [0, 1]
    with pytest.raises(ValueError, match='sparks:4'):
        ps.require_held_locks(['sparks:2'], spark_count=2, env={'PEERSWARM_LOCKS_HELD': 'ostrich,dodo,emu'})
    assert len(ps.require_held_locks(
        ['sparks:2'], spark_count=2, env={'PEERSWARM_LOCKS_HELD': 'ostrich,dodo,emu,kiwi'}
    )['spark_hosts']) == 4

    with pytest.raises(ValueError, match='sparks:3'):
        ps.require_held_locks(['gpu:1', 'sparks:3'], env=env_ok)
    with pytest.raises(ValueError, match='held: none'):
        ps.require_held_locks(['sparks:1'], env={})


def test_granted_spark_hosts_and_gpu_devices_fail_closed(monkeypatch):
    ps = _load_mod('ps_1559_grant', 'scripts/hw/peerswarm_resource.py')
    # Seed outer env with stale values to verify grant parsers NEVER leak outer env!
    monkeypatch.setenv('PEERSWARM_SPARK_HOSTS', 'ostrich,dodo')
    monkeypatch.setenv('PEERSWARM_GPU_DEVICES', '0')

    v30 = {
        'ticket_seq': 501,
        'granted_locks': ['gpu1', 'kiwi', 'emu'],
        'pool_grants': {'gpu': ['gpu1'], 'sparks': ['kiwi', 'emu']},
        'env': {
            'PEERSWARM_GPU_DEVICES': '1',
            'PEERSWARM_GPU_LOCKS': 'gpu1',
            'PEERSWARM_SPARK_HOSTS': 'kiwi,emu',
        },
    }
    assert ps.granted_spark_hosts(v30, expected_count=2) == ['kiwi', 'emu']
    assert ps.granted_gpu_devices(v30, expected_count=1) == [1]

    # Count mismatches fail closed.
    with pytest.raises(ValueError, match='expected 3 granted Spark'):
        ps.granted_spark_hosts(v30, expected_count=3)
    with pytest.raises(ValueError, match='expected 2 granted GPU'):
        ps.granted_gpu_devices(v30, expected_count=2)

    # Host claimed in env/pool_grants but NOT backed by concrete granted_locks fails closed.
    unbacked = {
        'ticket_seq': 502,
        'granted_locks': ['gpu1', 'kiwi'],
        'env': {'PEERSWARM_SPARK_HOSTS': 'kiwi,emu'},
    }
    with pytest.raises(ValueError, match='not backed by granted locks'):
        ps.granted_spark_hosts(unbacked, expected_count=2)

    # Non-concrete pool token inside granted_locks fails closed.
    with pytest.raises(ValueError, match='must be concrete'):
        ps.granted_spark_hosts({'ticket_seq': 503, 'granted_locks': ['sparks:2']})

    # Duplicate Spark host or GPU index in env fails closed.
    dup_spark = {
        'ticket_seq': 504,
        'granted_locks': ['kiwi'],
        'env': {'PEERSWARM_SPARK_HOSTS': 'kiwi,kiwi'},
    }
    with pytest.raises(ValueError, match='duplicate Spark hosts'):
        ps.granted_spark_hosts(dup_spark)

    dup_gpu = {
        'ticket_seq': 505,
        'granted_locks': ['gpu0'],
        'env': {'PEERSWARM_GPU_DEVICES': '0,0'},
    }
    with pytest.raises(ValueError, match='duplicate granted GPU'):
        ps.granted_gpu_devices(dup_gpu)


def test_live_peerswarm_counted_pool_hold_and_exec(tmp_path, monkeypatch):
    """Real `peerswarm` binary integration: enable pool-mode in isolated temp workspace,
    acquire `gpu:1,sparks:2` via hold(), and run a concurrent sibling `gpu:1,sparks:2` exec."""
    ps = _load_mod('ps_1559_live', 'scripts/hw/peerswarm_resource.py')
    ps_bin = ps.peerswarm_bin()
    ws_root = _write_pool_workspace(tmp_path)
    state_dir = tmp_path / 'ps-pool-state'
    monkeypatch.setenv('PEERSWARM_BIN', ps_bin)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('PEERSWARM_STATE_DIR', str(state_dir))
    monkeypatch.delenv('PEERSWARM_HOST_ROLE', raising=False)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    for k in ps.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)

    base_env = {
        **minimal_env(),
        'PEERSWARM_ROOT': str(ws_root),
        'PEERSWARM_STATE_DIR': str(state_dir),
    }
    base_env.pop('CUDA_VISIBLE_DEVICES', None)
    enable = subprocess.run(
        [ps_bin, '--root', str(ws_root), 'resource', 'pool-mode', 'enable'],
        env=base_env,
        capture_output=True,
        text=True,
    )
    if enable.returncode != 0 and 'unrecognized subcommand' in (enable.stderr or ''):
        pytest.skip('live peerswarm binary predates pool-mode')
    assert enable.returncode == 0, f'pool-mode enable failed: {enable.stderr}'

    with ps.hold(['gpu:1', 'sparks:2'], wait=10, owner='pytest-pool-a') as grant_a:
        sparks_a = ps.granted_spark_hosts(grant_a, expected_count=2)
        gpus_a = ps.granted_gpu_devices(grant_a, expected_count=1)
        assert sparks_a == ['moa', 'rhea']
        assert gpus_a == [0]
        assert os.environ['PEERSWARM_SPARK_HOSTS'] == 'moa,rhea'
        assert os.environ['PEERSWARM_GPU_DEVICES'] == '0'
        assert os.environ['PEERSWARM_GPU_LOCKS'] == 'gpu0'
        assert set(os.environ['PEERSWARM_LOCKS_HELD'].split(',')) == {'gpu0', 'moa', 'rhea'}
        assert 'CUDA_VISIBLE_DEVICES' not in os.environ

        checked = ps.require_held_locks(['gpu:1', 'sparks:2'])
        assert checked['spark_hosts'] == ['moa', 'rhea']
        assert checked['gpu_devices'] == [0]

        # Concurrent sibling requesting gpu:1,sparks:2 gets the remaining free GPU & Sparks!
        probe_cmd = (
            'printf "%s|%s|%s|%s|%s" '
            '"$PEERSWARM_LOCKS_HELD" "$PEERSWARM_SPARK_HOSTS" '
            '"$PEERSWARM_GPU_DEVICES" "$PEERSWARM_GPU_LOCKS" '
            '"${CUDA_VISIBLE_DEVICES:-UNSET}"'
        )
        argv_b = ps.exec_argv(['gpu:1', 'sparks:2'], ['bash', '-c', probe_cmd], wait=5, owner='pytest-pool-b')
        res_b = subprocess.run(argv_b, env=base_env, capture_output=True, text=True, check=True)
        locks_b, sparks_b, gpu_dev_b, gpu_lock_b, cuda_vis_b = res_b.stdout.strip().split('|')
        assert set(locks_b.split(',')) == {'gpu1', 'kiwi', 'emu'}
        assert sparks_b == 'kiwi,emu'
        assert gpu_dev_b == '1'
        assert gpu_lock_b == 'gpu1'
        assert cuda_vis_b == 'UNSET'
        assert set(sparks_a).isdisjoint(set(sparks_b.split(',')))

        # Third request needing gpu:1 while both gpu0 and gpu1 are held? Only gpu0 is held now
        # (sibling B exited), so requesting sparks:5 must time out with exit 75 (only 4 free!).
        argv_c = ps.exec_argv(['sparks:5'], ['true'], wait=1, owner='pytest-pool-c')
        res_c = subprocess.run(argv_c, env=base_env, capture_output=True, text=True)
        assert res_c.returncode == 75

    # After hold() exits, env is cleanly restored and require_held_locks fails closed.
    for k in ps.PROPAGATED_ENV_KEYS:
        assert k not in os.environ
    with pytest.raises(ValueError, match='sparks:1'):
        ps.require_held_locks(['sparks:1'])


# ---------------------------------------------------------------------------
# 2. scripts/bench/golden-run.py counted pool locks & explicit pinned hosts
# ---------------------------------------------------------------------------

def test_golden_run_parse_specs_and_fail_closed_validation(tmp_path, monkeypatch):
    gr = _load_mod('gr_1559_parse', 'scripts/bench/golden-run.py')
    ws_root = _write_pool_workspace(tmp_path)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))

    # Valid counted Spark specs.
    assert gr.parse_spark_spec('2') == {'mode': 'pool', 'count': 2, 'hosts': None, 'lock_spec': 'sparks:2'}
    assert gr.parse_spark_spec('4') == {'mode': 'pool', 'count': 4, 'hosts': None, 'lock_spec': 'sparks:4'}
    assert gr.parse_spark_spec('6') == {'mode': 'pool', 'count': 6, 'hosts': None, 'lock_spec': 'sparks:6'}
    assert gr.parse_spark_spec('sparks:2') == {'mode': 'pool', 'count': 2, 'hosts': None, 'lock_spec': 'sparks:2'}
    assert gr.parse_spark_spec('sparks:4') == {'mode': 'pool', 'count': 4, 'hosts': None, 'lock_spec': 'sparks:4'}

    # Valid explicit pinned Spark host lists.
    assert gr.parse_spark_spec('ostrich,emu') == {
        'mode': 'pinned', 'count': 2, 'hosts': ['ostrich', 'emu'], 'lock_spec': None,
    }
    assert gr.parse_spark_spec('moa') == {'mode': 'pinned', 'count': 1, 'hosts': ['moa'], 'lock_spec': None}

    # Invalid Spark specs MUST fail closed.
    for bad in (
        '', '0', '-1', '-4', '02', '+2', '7', '8', '9',
        'sparks:0', 'sparks:-1', 'sparks:02', 'sparks:7', 'sparks:9', 'sparks:abc',
        'gpu:1', 'gpu:2', 'kakapo', 'cassowary', 'raptor', 'ostrich,ostrich', 'bogus',
    ):
        with pytest.raises(ValueError):
            gr.parse_spark_spec(bad)

    # --spark-hosts allows explicit hosts and sparks:N, rejects bare integer.
    assert gr.parse_spark_spec('sparks:2', flag='--spark-hosts', allow_bare_count=False)['lock_spec'] == 'sparks:2'
    with pytest.raises(ValueError):
        gr.parse_spark_spec('2', flag='--spark-hosts', allow_bare_count=False)

    # GPU specs: explicit indices preserved AND counted gpu:N supported.
    assert gr.parse_gpu_spec('0') == {'mode': 'pinned', 'count': 1, 'gpus': [0], 'lock_spec': None}
    assert gr.parse_gpu_spec('1') == {'mode': 'pinned', 'count': 1, 'gpus': [1], 'lock_spec': None}
    assert gr.parse_gpu_spec('0,1') == {'mode': 'pinned', 'count': 2, 'gpus': [0, 1], 'lock_spec': None}
    assert gr.parse_gpu_spec('gpu:1') == {'mode': 'pool', 'count': 1, 'gpus': None, 'lock_spec': 'gpu:1'}
    assert gr.parse_gpu_spec('gpu:2') == {'mode': 'pool', 'count': 2, 'gpus': None, 'lock_spec': 'gpu:2'}
    for bad in ('', 'gpu:0', 'gpu:3', 'gpu:-1', 'gpu:01', 'sparks:1', '2', '-1'):
        with pytest.raises(ValueError):
            gr.parse_gpu_spec(bad)

    # locks_for emits counted pool locks (never hardcoded hostnames) for counted specs,
    # and concrete host locks for pinned hosts when peerswarm.toml defines them.
    assert gr.locks_for([0], spark_count=2) == ['gpu0', 'sparks:2']
    assert gr.locks_for(gpu_count=1, spark_count=4) == ['sparks:4', 'gpu:1']
    assert gr.locks_for([0], ['ostrich', 'emu']) == ['ostrich', 'emu', 'gpu0']

    # sm121_locks supports sparks:1 alongside explicit hosts, rejecting sparks:2 / gpu:1.
    assert gr.sm121_locks('sparks:1') == ['sparks:1']
    assert gr.sm121_locks('kakapo') == ['kakapo', 'kakapo-gpu']
    assert gr.sm121_locks('rhea') == ['rhea']
    for bad in ('sparks:0', 'sparks:2', 'gpu:1', 'bogus'):
        with pytest.raises(ValueError):
            gr.sm121_locks(bad)


def _setup_golden_run_harness(tmp_path: Path, monkeypatch, *, grant_payload, enclosing_env=None):
    gr = _load_mod('gr_1559_e2e', 'scripts/bench/golden-run.py')
    ws_root = _write_pool_workspace(tmp_path)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(tmp_path / 'caches'))
    monkeypatch.setenv('CUTEAFD_NAMESPACE_ROOT', str(tmp_path / 'no-nest'))
    for k in gr.hwlock.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    if enclosing_env:
        for k, v in enclosing_env.items():
            monkeypatch.setenv(k, v)

    snap = _make_fake_model(tmp_path)
    cfg = _make_spark_config(tmp_path / 'sparks.config')

    slot_dir = tmp_path / 'fake-slot'
    (slot_dir / 'workspace/.cuteafd-wip').mkdir(parents=True)
    (slot_dir / 'workspace/docker').mkdir(parents=True)
    (slot_dir / 'workspace/third_party/sparkinfer').mkdir(parents=True)
    (slot_dir / 'workspace/.cuteafd-wip/cuteafd').write_text('')
    (slot_dir / 'workspace/.cuteafd-wip/libcuteafd_native.so').write_text('')
    (slot_dir / 'workspace/.cuteafd-wip/PROGRAMS.json').write_text('{}')
    (slot_dir / 'workspace/docker/release-entrypoint.sh').write_text('')

    events = {
        'hold_calls': [],
        'check_sparks_calls': [],
        'start_workers_calls': [],
        'docker_cmds': [],
    }

    def fake_verify_slot(arm):
        return {
            'instance': arm['instance'],
            'slot': arm['slot'],
            'root': str(slot_dir),
            'seal_sha256': 'a' * 64,
            'artifact_manifest_sha256': 'b' * 64,
            'artifacts': {'cuteafd': '1', 'libcuteafd_native.so': '2', 'PROGRAMS.json': '3'},
            'packages': {},
            'image': 'dev:test',
            'image_id': 'sha256:' + 'c' * 64,
            'source_commit': 'deadbeef',
            'source_dirty': False,
            'sparkinfer_revision': '0' * 40,
            'wip_root': None,
            'source_manifest_sha256': 'd' * 64,
        }

    def fake_check_sparks(state, arm, coord, at_grant=True):
        hosts = list(state['sparks']['hosts'])
        events['check_sparks_calls'].append((at_grant, hosts))
        return {
            h: {
                'root': str(slot_dir),
                'seal_sha256': 'e' * 64,
                'source_manifest_sha256': coord['source_manifest_sha256'],
                'artifact_manifest_sha256': 'f' * 64,
                'artifacts': {'cuteafd': '1', 'libcuteafd_native.so': '2'},
                'image_id': 'sha256:' + '1' * 64,
                'image': 'spark-dev:test',
                'hub': str(tmp_path),
                'snapshot': str(snap),
                'serving_args': [],
                'packages': {},
                'variants': {},
            }
            for h in hosts
        }

    @contextlib.contextmanager
    def fake_hold(locks, *args, **kwargs):
        events['hold_calls'].append(list(locks))
        if isinstance(grant_payload, BaseException):
            raise grant_payload
        yield grant_payload

    def fake_start_workers(state, arm, records, out_dir, *, worker_cids=None):
        events['start_workers_calls'].append(
            (list(state['sparks']['hosts']), state['sparks']['peers_csv'], list(state['gpus']))
        )
        return {}

    class _FakePowerSampler:
        def __init__(self, *_a, **_kw): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def summary(self): return {}

    def fake_popen(cmd, stdout, **kwargs):
        events['docker_cmds'].append(list(cmd))
        stdout.write('ok\n')
        return SimpleNamespace(pid=99999, wait=lambda timeout=None: 0, poll=lambda: 0)

    monkeypatch.setattr(gr, 'verify_slot', fake_verify_slot)
    monkeypatch.setattr(gr, 'verify_sparkinfer', lambda _slot: None)
    monkeypatch.setattr(gr, 'image_record', lambda img: {'id': img, 'tags': []})
    monkeypatch.setattr(gr, 'container_exists', lambda _n: False)
    monkeypatch.setattr(gr, 'serving_args', lambda: ['--user', '1000:1000'])
    monkeypatch.setattr(gr, 'check_sparks', fake_check_sparks)
    monkeypatch.setattr(gr, 'ensure_rtx_power_mode', lambda _st: None)
    monkeypatch.setattr(gr, 'governor_summary', lambda: None)
    monkeypatch.setattr(gr, 'PowerSampler', _FakePowerSampler)
    monkeypatch.setattr(gr, 'start_workers', fake_start_workers)
    monkeypatch.setattr(gr, 'stop_workers', lambda *_a, **_kw: [])
    monkeypatch.setattr(gr, 'remove_container', lambda _n: None)
    monkeypatch.setattr(gr.cards, 'cdi_gpu_args', lambda gpus: [f'--device=nvidia.com/gpu={g}' for g in gpus])
    monkeypatch.setattr(gr.spark_plan, 'rank_limits', lambda _repo, hosts, _pol, _mem: ([], [100 << 30] * len(hosts)))
    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold)
    monkeypatch.setattr(gr.subprocess, 'Popen', fake_popen)

    return gr, snap, cfg, events


def test_golden_run_counted_sparks_and_gpus_acquire_pool_and_bind_grant(tmp_path, monkeypatch, capsys):
    grant = {
        'ticket_seq': 701,
        'granted_locks': ['gpu1', 'kiwi', 'emu'],
        'pool_grants': {'gpu': ['gpu1'], 'sparks': ['kiwi', 'emu']},
        'env': {
            'PEERSWARM_GPU_DEVICES': '1',
            'PEERSWARM_GPU_LOCKS': 'gpu1',
            'PEERSWARM_SPARK_HOSTS': 'kiwi,emu',
        },
    }
    gr, snap, cfg, events = _setup_golden_run_harness(tmp_path, monkeypatch, grant_payload=grant)
    opts_argv = [
        '--task', 'pool-cnt', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--gpus', 'gpu:1', '--sparks', '2', '--command',
    ]
    tail_argv = ['--', 'echo', '{peers}']

    # 1. --dry-run reports counted pool locks (sparks:2,gpu:1) and never touches Sparks over SSH!
    assert gr.main([*opts_argv, '--dry-run', *tail_argv]) == 0
    dry_out = capsys.readouterr().out
    assert 'locks (fair queue, in order): sparks:2,gpu:1' in dry_out
    assert events['check_sparks_calls'] == []
    assert events['hold_calls'] == []

    # 2. Real run acquires sparks:2,gpu:1 and dynamically binds kiwi,emu + gpu1 from grant!
    assert gr.main([*opts_argv, *tail_argv]) == 0
    assert events['hold_calls'] == [['sparks:2', 'gpu:1']]
    # Pre-enqueue did zero Spark SSH; at-grant checked ONLY granted hosts kiwi,emu!
    assert events['check_sparks_calls'] == [(True, ['kiwi', 'emu'])]
    assert events['start_workers_calls'] == [(['kiwi', 'emu'], '10.55.0.4:19451,10.55.0.3:19451', [1])]

    cmd = events['docker_cmds'][0]
    assert '--device=nvidia.com/gpu=1' in cmd
    assert 'CUTEAFD_GOLDEN_SPARK_HOSTS=kiwi,emu' in cmd
    assert 'CUTEAFD_GOLDEN_PEERS=10.55.0.4:19451,10.55.0.3:19451' in cmd
    assert cmd[-2:] == ['echo', '10.55.0.4:19451,10.55.0.3:19451']

    root = tmp_path / 'caches/builds/pool-cnt/golden'
    plan = json.loads((root / 'plan.json').read_text())
    assert plan['requested_locks'] == ['sparks:2', 'gpu:1']
    assert plan['granted_locks'] == ['gpu1', 'kiwi', 'emu']
    assert plan['gpus'] == [1]
    assert plan['sparks']['hosts'] == ['kiwi', 'emu']
    summary = (root / 'summary.md').read_text()
    assert '0=kiwi, 1=emu' in summary


def test_golden_run_explicit_pinned_sparks_still_works(tmp_path, monkeypatch):
    grant = {
        'ticket_seq': 702,
        'granted_locks': ['gpu0', 'ostrich', 'emu'],
        'pool_grants': {'gpu': ['gpu0'], 'sparks': ['ostrich', 'emu']},
        'env': {'PEERSWARM_GPU_DEVICES': '0', 'PEERSWARM_SPARK_HOSTS': 'ostrich,emu'},
    }
    gr, snap, cfg, events = _setup_golden_run_harness(tmp_path, monkeypatch, grant_payload=grant)
    rc = gr.main([
        '--task', 'pinned-sparks', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--gpus', '0', '--sparks', 'ostrich,emu', '--command',
        '--', 'echo', '{peers}',
    ])
    assert rc == 0
    assert events['hold_calls'] == [['ostrich', 'emu', 'gpu0']]
    # Pinned hosts are checked both pre-enqueue (False) and at-grant (True).
    assert events['check_sparks_calls'] == [(False, ['ostrich', 'emu']), (True, ['ostrich', 'emu'])]
    assert events['start_workers_calls'] == [(['ostrich', 'emu'], '10.55.0.1:19451,10.55.0.3:19451', [0])]


def test_golden_run_enclosing_counted_lease_binds_and_rejects_shortfall(tmp_path, monkeypatch, capsys):
    # Covered enclosing lease: binds moa,rhea + gpu1 directly without calling hwlock.hold().
    gr, snap, cfg, events = _setup_golden_run_harness(
        tmp_path,
        monkeypatch,
        grant_payload={},
        enclosing_env={
            'PEERSWARM_LOCKS_HELD': 'gpu1,moa,rhea',
            'PEERSWARM_SPARK_HOSTS': 'moa,rhea',
            'PEERSWARM_GPU_DEVICES': '1',
        },
    )
    rc = gr.main([
        '--task', 'enclosing-ok', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--gpus', 'gpu:1', '--sparks', 'sparks:2', '--command',
        '--', 'echo', '{peers}',
    ])
    assert rc == 0
    assert events['hold_calls'] == []
    assert events['start_workers_calls'] == [(['moa', 'rhea'], '10.55.0.6:19451,10.55.0.5:19451', [1])]

    # Shortfall enclosing lease (only 1 Spark held, 2 requested) MUST fail closed with exit 2.
    monkeypatch.setenv('PEERSWARM_LOCKS_HELD', 'gpu1,moa')
    monkeypatch.setenv('PEERSWARM_SPARK_HOSTS', 'moa')
    rc_short = gr.main([
        '--task', 'enclosing-short', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--gpus', 'gpu:1', '--sparks', '2', '--command',
        '--', 'echo', '{peers}',
    ])
    assert rc_short == 2
    assert 'missing: sparks:2' in capsys.readouterr().err


@pytest.mark.parametrize('bad_grant,err_fragment', [
    (
        {'ticket_seq': 801, 'granted_locks': ['gpu0', 'moa'], 'env': {'PEERSWARM_GPU_DEVICES': '0', 'PEERSWARM_SPARK_HOSTS': 'moa'}},
        'expected 2 granted Spark',
    ),
    (
        {'ticket_seq': 802, 'granted_locks': ['gpu0', 'moa', 'rhea', 'kiwi'], 'env': {'PEERSWARM_GPU_DEVICES': '0', 'PEERSWARM_SPARK_HOSTS': 'moa,rhea,kiwi'}},
        'expected 2 granted Spark',
    ),
    (
        {'ticket_seq': 803, 'granted_locks': ['gpu0', 'kakapo', 'moa'], 'env': {'PEERSWARM_GPU_DEVICES': '0', 'PEERSWARM_SPARK_HOSTS': 'kakapo,moa'}},
        'kakapo is refused',
    ),
    (
        {'ticket_seq': 804, 'granted_locks': ['gpu0', 'gpu1', 'moa', 'rhea'], 'env': {'PEERSWARM_GPU_DEVICES': '0,1', 'PEERSWARM_SPARK_HOSTS': 'moa,rhea'}},
        'expected 1 granted GPU',
    ),
    (None, 'grant payload missing'),
])
def test_golden_run_fails_closed_on_mismatched_grant(tmp_path, monkeypatch, capsys, bad_grant, err_fragment):
    gr, snap, cfg, events = _setup_golden_run_harness(tmp_path, monkeypatch, grant_payload=bad_grant)
    rc = gr.main([
        '--task', 'bad-grant', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--gpus', 'gpu:1', '--sparks', '2', '--command',
        '--', 'echo', '{peers}',
    ])
    assert rc == 2
    assert err_fragment in capsys.readouterr().err
    assert events['start_workers_calls'] == []
    assert events['docker_cmds'] == []


def test_golden_run_counted_pool_timeout_writes_summary_cleanly(tmp_path, monkeypatch):
    gr, snap, cfg, events = _setup_golden_run_harness(
        tmp_path, monkeypatch, grant_payload=TimeoutError('timed out waiting for sparks:2'),
    )
    rc = gr.main([
        '--task', 'pool-timeout', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--gpus', 'gpu:1', '--sparks', '2', '--command',
        '--', 'echo', '{peers}',
    ])
    assert rc == 75
    summary = (tmp_path / 'caches/builds/pool-timeout/golden/summary.md').read_text()
    assert 'not granted' in summary
    assert events['start_workers_calls'] == []


def test_golden_run_sm121_counted_sparks_1_binds_granted_host(tmp_path, monkeypatch, capsys):
    gr = _load_mod('gr_1559_sm121', 'scripts/bench/golden-run.py')
    ws_root = _write_pool_workspace(tmp_path)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(tmp_path / 'caches'))
    for k in gr.hwlock.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    snap = _make_fake_model(tmp_path)

    # Seed realistic local slot directory with seed-host record (`kakapo`) so pre-enqueue
    # validates the sealed slot on the sealing host and locks its seal before grant.
    slot_dir = tmp_path / 'caches/builds/wip-inst/slots/slot1'
    slot_dir.mkdir(parents=True)
    (slot_dir / 'seed-host').write_text('kakapo\n', encoding='utf-8')

    seen_hosts = []
    hold_locks = []
    seal_by_host = {'kakapo': 'b' * 64, 'emu': 'b' * 64}

    def fake_check_sm121(state, name, arm):
        host = state['sm121']['host']
        seen_hosts.append(host)
        return {
            'root': '/slot', 'artifacts': {'cuteafd': '1'}, 'variants': {}, 'packages': {},
            'snapshot': str(snap), 'hub': str(tmp_path), 'serving_args': [],
            'image_id': 'sha256:' + 'a' * 64, 'image': 'spark:dev', 'sealed_image_id': 'sha256:' + 'a' * 64,
            'seal_sha256': seal_by_host[host], 'artifact_manifest_sha256': 'c' * 64,
            'source_manifest_sha256': 'd' * 64,
            'seccomp': '/seccomp', 'gpu': 'GB10', 'compute_cap': '12.1', 'stats': {},
            'native_test': None, 'toolchain': 'tc', 'scratch': '/scratch/golden-sm121',
        }

    @contextlib.contextmanager
    def fake_hold(locks, *_a, **_kw):
        hold_locks.append(list(locks))
        yield {
            'ticket_seq': 901,
            'granted_locks': ['emu'],
            'pool_grants': {'sparks': ['emu']},
            'env': {'PEERSWARM_SPARK_HOSTS': 'emu'},
        }

    ssh_hosts = []
    monkeypatch.setattr(gr, 'check_sm121', fake_check_sm121)
    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold)
    monkeypatch.setattr(gr, 'ssh', lambda host, *_a, **_kw: ssh_hosts.append(host))
    monkeypatch.setattr(gr, 'teardown_worker', lambda *_a, **_kw: None)
    monkeypatch.setattr(gr, 'copy_back', lambda *_a, **_kw: None)
    monkeypatch.setattr(
        gr.subprocess, 'Popen',
        lambda argv, stdout, **_kw: SimpleNamespace(pid=99998, wait=lambda timeout=None: 0, poll=lambda: 0),
    )

    # 1. --dry-run runs seed-host preflight and explicitly notes target host check is deferred until grant.
    rc_dry = gr.main([
        '--task', 'sm121-pool', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1', '--command', '--dry-run', '--', 'true',
    ])
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    assert 'verified sealed slot on seed host (a@kakapo)' in dry_out
    assert 'deferred until sparks:1 grant' in dry_out
    assert seen_hosts == ['kakapo']

    # 2. Full run probes seed host pre-enqueue, acquires sparks:1, and runs at-grant check + payload on `emu`.
    seen_hosts.clear()
    rc = gr.main([
        '--task', 'sm121-pool', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1', '--command', '--', 'true',
    ])
    assert rc == 0
    assert hold_locks == [['sparks:1']]
    assert seen_hosts == ['kakapo', 'emu']
    assert ssh_hosts and all(h == 'emu' for h in ssh_hosts)

    # 3. Review #5344 F3: slot resealed while queued MUST fail closed at grant!
    seal_by_host['emu'] = '9' * 64
    rc_reseal = gr.main([
        '--task', 'sm121-reseal', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1', '--command', '--', 'true',
    ])
    assert rc_reseal == 2
    assert 'changed since enqueue' in capsys.readouterr().err


def test_golden_run_sm121_sparks_1_preflight_rejects_missing_slot_and_checks_local_nest_seal(tmp_path, monkeypatch, capsys):
    """Review #5344 F3: `--sm121-host sparks:1` fails fast on missing local slots in --dry-run/--preflight-only,
    and verifies local spark-nest.json fingerprint across enqueue -> grant when no seed-host exists."""
    gr = _load_mod('gr_1559_sm121_f3', 'scripts/bench/golden-run.py')
    ws_root = _write_pool_workspace(tmp_path)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(tmp_path / 'caches'))
    for k in gr.hwlock.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    snap = _make_fake_model(tmp_path)

    # 1. Missing local slot MUST fail immediately in --dry-run and --preflight-only!
    for flag in ('--dry-run', '--preflight-only'):
        rc_missing = gr.main([
            '--task', 'sm121-missing', '--family', 'glmf', '--model', str(snap),
            '--sm121-host', 'sparks:1', '--arm', 'a=noinst:noslot', '--command', flag, '--', 'true',
        ])
        assert rc_missing == 2
        assert 'no local slot record for noinst:noslot' in capsys.readouterr().err

    # 2. Local spark-nest.json (without seed-host): --dry-run explicitly notes deferred remote check,
    #    and at-grant seal mismatch fails closed!
    slot_dir = tmp_path / 'caches/builds/wip-inst2/slots/nest1'
    slot_dir.mkdir(parents=True)
    (slot_dir / 'spark-nest.json').write_text(json.dumps({'fingerprint': 'a' * 64}), encoding='utf-8')
    rc_dry = gr.main([
        '--task', 'sm121-nest', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst2:nest1', '--command', '--dry-run', '--', 'true',
    ])
    assert rc_dry == 0
    assert 'remote Spark host/ELF checks deferred until sparks:1 grant' in capsys.readouterr().out

    @contextlib.contextmanager
    def fake_hold(*_a, **_kw):
        yield {'ticket_seq': 902, 'granted_locks': ['rhea'], 'env': {'PEERSWARM_SPARK_HOSTS': 'rhea'}}

    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold)
    monkeypatch.setattr(gr, 'check_sm121', lambda *_a, **_kw: {
        'root': '/slot', 'artifacts': {}, 'variants': {}, 'packages': {},
        'snapshot': str(snap), 'hub': str(tmp_path), 'serving_args': [],
        'image_id': 'sha256:' + 'a' * 64, 'image': 'spark:dev', 'sealed_image_id': 'sha256:' + 'a' * 64,
        'seal_sha256': 'f' * 64, 'artifact_manifest_sha256': 'c' * 64, 'source_manifest_sha256': 'd' * 64,
        'seccomp': '/seccomp', 'gpu': 'GB10', 'compute_cap': '12.1', 'stats': {},
        'native_test': None, 'toolchain': 'tc', 'scratch': '/scratch/golden-sm121',
    })
    rc_mismatch = gr.main([
        '--task', 'sm121-nest-bad', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst2:nest1', '--command', '--', 'true',
    ])
    assert rc_mismatch == 2
    assert 'spark-nest.json fingerprint' in capsys.readouterr().err

    # 3. Review #5347 F2: at-grant preflight_sm121 fails closed if any arm is missing from both
    #    previous (`slots`) and `local_seals` once enqueue preflight has run!
    fake_state = {
        'sm121': {'host': 'rhea', 'pre_enqueue_checked': True, 'local_seals': {}},
        'slots': {},
    }
    with pytest.raises(ValueError, match='missing enqueue-time SM121 seal record'):
        gr.preflight_sm121(fake_state, {'a': {'instance': 'inst2', 'slot': 'nest1'}})


def test_pool_members_fails_closed_on_malformed_peerswarm_toml(tmp_path):
    """Review #5347 F1: pool_members() raises ValueError on malformed/unreadable peerswarm.toml
    and returns () only when peerswarm.toml is absent or the pool is genuinely unconfigured."""
    ps = _load_mod('ps_1559_pool_members', 'scripts/hw/peerswarm_resource.py')

    # Missing file -> ()
    empty_dir = tmp_path / 'no-toml'
    empty_dir.mkdir()
    assert ps.pool_members('sparks', root=empty_dir) == ()

    # Valid file without [resources.pools.sparks] -> ()
    unconf_dir = tmp_path / 'unconfigured'
    unconf_dir.mkdir()
    (unconf_dir / 'peerswarm.toml').write_text('[resources]\norder = ["gpu0"]\n', encoding='utf-8')
    assert ps.pool_members('sparks', root=unconf_dir) == ()

    # Malformed TOML -> MUST raise ValueError (never silently fall back to ())!
    broken_dir = tmp_path / 'broken-toml'
    broken_dir.mkdir()
    (broken_dir / 'peerswarm.toml').write_text('[resources.pools.sparks\nmembers = ["moa"\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid peerswarm.toml'):
        ps.pool_members('sparks', root=broken_dir)

    # Malformed members list (non-string entry) -> MUST raise ValueError!
    bad_members_dir = tmp_path / 'bad-members'
    bad_members_dir.mkdir()
    (bad_members_dir / 'peerswarm.toml').write_text(
        '[resources.pools.sparks]\nmembers = [123]\n', encoding='utf-8',
    )
    with pytest.raises(ValueError, match='invalid \\[resources\\.pools\\.sparks\\]\\.members'):
        ps.pool_members('sparks', root=bad_members_dir)


def test_golden_run_partial_config_rejected_for_counted_pool_but_accepted_for_pinned(tmp_path, monkeypatch, capsys):
    """Review #5344 F2: a partial 2-Spark config rejects `--sparks 2` before enqueue (listing
    missing grantable pool members and hinting to pin), while accepting `--sparks ostrich,dodo`."""
    grant_pinned = {
        'ticket_seq': 750,
        'granted_locks': ['gpu0', 'ostrich', 'dodo'],
        'pool_grants': {'gpu': ['gpu0'], 'sparks': ['ostrich', 'dodo']},
        'env': {'PEERSWARM_GPU_DEVICES': '0', 'PEERSWARM_SPARK_HOSTS': 'ostrich,dodo'},
    }
    gr, snap, _full_cfg, events = _setup_golden_run_harness(tmp_path, monkeypatch, grant_payload=grant_pinned)
    partial_cfg = tmp_path / 'partial-2sparks.config'
    partial_cfg.write_text(
        'WIP_BUILD_SEED=kakapo\n'
        'SPARK_0_HOST=ostrich\nSPARK_0_LANE_A=10.55.0.1\n'
        'SPARK_1_HOST=dodo\nSPARK_1_LANE_A=10.55.0.2\n',
        encoding='utf-8',
    )

    # Counted `--sparks 2` MUST fail BEFORE enqueue (zero hold calls!) with actionable message.
    rc_pool = gr.main([
        '--task', 'partial-pool', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(partial_cfg),
        '--gpus', '0', '--sparks', '2', '--command', '--', 'echo', '{peers}',
    ])
    assert rc_pool == 2
    err = capsys.readouterr().err
    for missing_host in ('emu', 'kiwi', 'rhea', 'moa'):
        assert missing_host in err
    assert '--sparks ostrich,dodo' in err
    assert events['hold_calls'] == []

    # Explicit pinned `--sparks ostrich,dodo` succeeds on the same partial config!
    rc_pinned = gr.main([
        '--task', 'partial-pinned', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(partial_cfg),
        '--gpus', '0', '--sparks', 'ostrich,dodo', '--command', '--', 'echo', '{peers}',
    ])
    assert rc_pinned == 0
    assert events['start_workers_calls'] == [(['ostrich', 'dodo'], '10.55.0.1:19451,10.55.0.2:19451', [0])]


def test_golden_run_enclosing_counted_lease_preserves_concrete_locks_on_pre3b_toml(tmp_path, monkeypatch):
    """Review #5344 Nit 1: under an enclosing `ostrich,dodo` lease on a pre-3b peerswarm.toml
    (which defines only `sparks`, not per-host entries), plan.json/state['locks'] MUST record
    concrete `['ostrich', 'dodo', 'gpu0']` (and `['emu']` for sm121), NEVER collapsing to `sparks`."""
    gr, snap, cfg, events = _setup_golden_run_harness(
        tmp_path,
        monkeypatch,
        grant_payload={},
        enclosing_env={
            'PEERSWARM_LOCKS_HELD': 'gpu0,ostrich,dodo',
            'PEERSWARM_SPARK_HOSTS': 'ostrich,dodo',
            'PEERSWARM_GPU_DEVICES': '0',
        },
    )
    # Overwrite workspace peerswarm.toml with pre-3b definitions (bare `sparks` only).
    legacy_ws = tmp_path / 'legacy-ws'
    legacy_ws.mkdir()
    (legacy_ws / 'peerswarm.toml').write_text(
        '[resources]\norder = ["sparks", "gpu0", "gpu1", "rhea", "moa"]\n'
        '[resources.definitions.sparks]\ncapacity = 1\n'
        '[resources.definitions.gpu0]\ncapacity = 1\n'
        '[resources.definitions.gpu1]\ncapacity = 1\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('PEERSWARM_ROOT', str(legacy_ws))

    rc = gr.main([
        '--task', 'enclosing-concrete', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--gpus', 'gpu:1', '--sparks', '2', '--command', '--', 'echo', '{peers}',
    ])
    assert rc == 0
    assert events['hold_calls'] == []
    root = tmp_path / 'caches/builds/enclosing-concrete/golden'
    plan = json.loads((root / 'plan.json').read_text())
    assert plan['locks'] == ['ostrich', 'dodo', 'gpu0']
    assert 'sparks' not in plan['locks']
    summary = (root / 'summary.md').read_text()
    assert 'locks ostrich,dodo,gpu0' in summary

    # Same check for `--sm121-host sparks:1` under enclosing `emu` lease.
    slot_dir = tmp_path / 'caches/builds/wip-inst/slots/slot1'
    slot_dir.mkdir(parents=True, exist_ok=True)
    (slot_dir / 'spark-nest.json').write_text(json.dumps({'fingerprint': 'b' * 64}), encoding='utf-8')
    monkeypatch.setenv('PEERSWARM_LOCKS_HELD', 'emu')
    monkeypatch.setenv('PEERSWARM_SPARK_HOSTS', 'emu')
    monkeypatch.delenv('PEERSWARM_GPU_DEVICES', raising=False)
    monkeypatch.setattr(gr, 'check_sm121', lambda *_a, **_kw: {
        'root': '/slot', 'artifacts': {}, 'variants': {}, 'packages': {},
        'snapshot': str(snap), 'hub': str(tmp_path), 'serving_args': [],
        'image_id': 'sha256:' + 'a' * 64, 'image': 'spark:dev', 'sealed_image_id': 'sha256:' + 'a' * 64,
        'seal_sha256': 'b' * 64, 'artifact_manifest_sha256': 'c' * 64, 'source_manifest_sha256': 'd' * 64,
        'seccomp': '/seccomp', 'gpu': 'GB10', 'compute_cap': '12.1', 'stats': {},
        'native_test': None, 'toolchain': 'tc', 'scratch': '/scratch/golden-sm121',
    })
    monkeypatch.setattr(gr, 'ssh', lambda *_a, **_kw: None)
    monkeypatch.setattr(gr, 'teardown_worker', lambda *_a, **_kw: None)
    monkeypatch.setattr(gr, 'copy_back', lambda *_a, **_kw: None)
    rc_sm = gr.main([
        '--task', 'enclosing-sm121', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1', '--command', '--', 'true',
    ])
    assert rc_sm == 0
    sm_plan = json.loads((tmp_path / 'caches/builds/enclosing-sm121/golden/plan.json').read_text())
    assert sm_plan['locks'] == ['emu']


def test_golden_run_rejects_both_sparks_and_spark_hosts(tmp_path, monkeypatch, capsys):
    gr, snap, cfg, _events = _setup_golden_run_harness(tmp_path, monkeypatch, grant_payload={})
    rc = gr.main([
        '--task', 'both-flags', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(cfg),
        '--sparks', '2', '--spark-hosts', 'ostrich,emu', '--command', '--', 'true',
    ])
    assert rc == 2
    assert 'not both' in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 3. Documentation contract check (AGENTS.md)
# ---------------------------------------------------------------------------

def test_agents_md_documents_real_counted_pool_contract():
    text = (REPO / 'AGENTS.md').read_text(encoding='utf-8')
    # Real verified pool lock syntax, env vars, and --ready-file JSON keys.
    for required in (
        'sparks:N',
        'gpu:N',
        'PEERSWARM_LOCKS_HELD',
        'PEERSWARM_SPARK_HOSTS',
        'PEERSWARM_GPU_DEVICES',
        'PEERSWARM_GPU_LOCKS',
        'PEERSWARM_RESOURCE_TICKET',
        '--ready-file',
        'pool_grants',
        'granted_locks',
        'kakapo',
        'cassowary',
        'git merge --ff-only origin/dev',
    ):
        assert required in text, f'AGENTS.md missing required pool-lock contract token: {required}'
