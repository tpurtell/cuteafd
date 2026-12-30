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
members = ["moa", "rhea", "kiwi", "emu", "dodo", "ostrich", "kakapo", "cassowary"]
export_env = "PEERSWARM_SPARK_HOSTS"
exclusive_members = true
member_companions = { kakapo = ["kakapo-gpu"], cassowary = ["cassowary-gpu"] }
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
            'SPARK_6_HOST=kakapo', 'SPARK_6_LANE_A=10.55.0.7',
            'SPARK_7_HOST=cassowary', 'SPARK_7_LANE_A=10.55.0.8',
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
    # A 1/3 build slot on kakapo (with or without kakapo-gpu companion) never satisfies
    # serving Spark count unless all-slot exclusivity is authoritatively verified via
    # `exclusive_seeds` (sparks:N or --exclusive).
    assert ps.locks_cover_layout(['gpu0', 'kakapo', 'moa'], gpu_count=1, spark_count=2) == ['sparks:2']
    assert ps.locks_cover_layout(['gpu0', 'kakapo', 'kakapo-gpu', 'moa'], gpu_count=1, spark_count=2) == ['sparks:2']
    assert ps.locks_cover_layout(
        ['gpu0', 'kakapo', 'kakapo-gpu', 'moa'],
        gpu_count=1,
        spark_count=2,
        exclusive_seeds=['kakapo'],
    ) == []
    assert ps.locks_cover_layout(
        ['ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa', 'kakapo', 'kakapo-gpu', 'cassowary', 'cassowary-gpu'],
        spark_count=8,
    ) == ['sparks:8']
    assert ps.locks_cover_layout(
        ['ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa', 'kakapo', 'kakapo-gpu', 'cassowary', 'cassowary-gpu'],
        spark_count=8,
        exclusive_seeds=['kakapo', 'cassowary'],
    ) == []
    # Explicit spark_hosts on kakapo requires both kakapo-gpu AND verified exclusivity.
    assert ps.locks_cover_layout(['gpu0', 'kakapo'], gpus=[0], spark_hosts=['kakapo']) == ['kakapo-gpu']
    assert ps.locks_cover_layout(['gpu0', 'kakapo', 'kakapo-gpu'], gpus=[0], spark_hosts=['kakapo']) == ['kakapo(exclusive)']
    assert ps.locks_cover_layout(
        ['gpu0', 'kakapo', 'kakapo-gpu'],
        gpus=[0],
        spark_hosts=['kakapo'],
        exclusive_seeds=['kakapo'],
    ) == []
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

    # #1681 R2 Finding 7: 1-slot non-exclusive kakapo + kakapo-gpu MUST NOT be promoted to a serving Spark
    # even when peerswarm's ready-file populates pool_grants.sparks / env.PEERSWARM_SPARK_HOSTS!
    non_excl_seed = {
        'ticket_seq': 506,
        'granted_locks': ['kakapo', 'kakapo-gpu'],
        'pool_grants': {'sparks': ['kakapo']},
        'env': {'PEERSWARM_SPARK_HOSTS': 'kakapo'},
        'slots': {'kakapo': [0], 'kakapo-gpu': [0]},
        'exclusive': False,
    }
    assert ps.extract_grant_env(non_excl_seed, base_env={})['PEERSWARM_SPARK_HOSTS'] == ''
    assert ps.granted_spark_hosts(non_excl_seed) == []
    with pytest.raises(ValueError, match='expected 1 granted Spark'):
        ps.granted_spark_hosts(non_excl_seed, expected_count=1)

    # All-slot sparks:1 grant on kakapo (slots=[0,1,2], exclusive=False) and explicit --exclusive grant BOTH qualify!
    sparks_pool_seed = {
        'ticket_seq': 507,
        'granted_locks': ['kakapo', 'kakapo-gpu'],
        'pool_grants': {'sparks': ['kakapo']},
        'env': {'PEERSWARM_SPARK_HOSTS': 'kakapo'},
        'slots': {'kakapo': [0, 1, 2], 'kakapo-gpu': [0]},
        'exclusive': False,
    }
    assert ps.extract_grant_env(sparks_pool_seed, base_env={})['PEERSWARM_SPARK_HOSTS'] == 'kakapo'
    assert ps.granted_spark_hosts(sparks_pool_seed, expected_count=1) == ['kakapo']

    excl_seed = {
        'ticket_seq': 508,
        'granted_locks': ['kakapo', 'kakapo-gpu'],
        'slots': {'kakapo': [0, 1, 2], 'kakapo-gpu': [0]},
        'exclusive': True,
    }
    assert ps.extract_grant_env(excl_seed, base_env={})['PEERSWARM_SPARK_HOSTS'] == 'kakapo'
    assert ps.granted_spark_hosts(excl_seed, expected_count=1) == ['kakapo']

    # #1681 R3 Finding 3: malformed companion `-gpu` or seed slot lists MUST be rejected even
    # when non-empty or when `exclusive: True` is set!
    for bad_slots in (
        {'kakapo': [0, 1, 2], 'kakapo-gpu': [99]},
        {'kakapo': [0, 1, 2], 'kakapo-gpu': [0, 0]},
        {'kakapo': [0, 1, 2], 'kakapo-gpu': [True]},
        {'kakapo': [0, 1, 2], 'kakapo-gpu': [False]},
        {'kakapo': [0, 1, 2], 'kakapo-gpu': [0, 1]},
        {'kakapo': [0, 1, 2], 'kakapo-gpu': []},
        {'kakapo': [0, 1, 2]},
        {'kakapo': [0, 1, 99], 'kakapo-gpu': [0]},
        {'kakapo': [0, 0, 1], 'kakapo-gpu': [0]},
        {'kakapo': [0, 1, True], 'kakapo-gpu': [0]},
        {},
        [0, 1, 2],
    ):
        for excl_flag in (False, True):
            malformed_seed = {
                'ticket_seq': 509,
                'granted_locks': ['kakapo', 'kakapo-gpu'],
                'pool_grants': {'sparks': ['kakapo']},
                'env': {'PEERSWARM_SPARK_HOSTS': 'kakapo'},
                'slots': bad_slots,
                'exclusive': excl_flag,
            }
            assert ps.extract_grant_env(malformed_seed, base_env={})['PEERSWARM_SPARK_HOSTS'] == '', (bad_slots, excl_flag)
            assert ps.granted_spark_hosts(malformed_seed) == [], (bad_slots, excl_flag)
            with pytest.raises(ValueError, match='expected 1 granted Spark'):
                ps.granted_spark_hosts(malformed_seed, expected_count=1)


def test_live_peerswarm_dual_use_seed_exclusivity_for_serving_and_golden_run(tmp_path, monkeypatch):
    """#1681 R2 Findings 6 & 7: verify real `peerswarm` binary behavior across:
    1. 1-slot `gpu0,kakapo,kakapo-gpu` (non-exclusive) -> REJECTED by peerswarm_resource & golden-run
    2. `--exclusive --locks gpu0,kakapo,kakapo-gpu` -> ACCEPTED
    3. `--locks gpu0,sparks:8` (counted pool, all 3/3 slots on seeds) -> ACCEPTED
    """
    ps = _load_mod('ps_1681_live_excl', 'scripts/hw/peerswarm_resource.py')
    gr = _load_mod('gr_1681_live_excl', 'scripts/bench/golden-run.py')
    ps_bin = ps.peerswarm_bin()
    ws_root = _write_pool_workspace(tmp_path)
    state_dir = tmp_path / 'ps-excl-state'
    monkeypatch.setenv('PEERSWARM_BIN', ps_bin)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('PEERSWARM_STATE_DIR', str(state_dir))
    monkeypatch.delenv('PEERSWARM_HOST_ROLE', raising=False)
    for k in ps.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)

    base_env = {
        **minimal_env(),
        'PEERSWARM_BIN': ps_bin,
        'PEERSWARM_ROOT': str(ws_root),
        'PEERSWARM_STATE_DIR': str(state_dir),
    }
    en = subprocess.run(
        [ps_bin, '--root', str(ws_root), 'resource', 'pool-mode', 'enable', '--by', 'pytest'],
        env=base_env,
        capture_output=True,
        text=True,
    )
    if en.returncode != 0 and 'unrecognized subcommand' in (en.stderr or '').lower():
        pytest.skip('live peerswarm binary predates pool-mode')
    assert en.returncode == 0, en.stderr

    pinned_state = {'gpus': [0], 'sparks': {'hosts': ['kakapo']}, 'locks': ['gpu0', 'kakapo', 'kakapo-gpu']}
    counted_state = {'gpus': [0], 'sparks': {'hosts': None, 'requested_count': 1}, 'locks': ['gpu0', 'sparks:1']}

    # 1. Direct hold() with 1-slot kakapo,kakapo-gpu (non-exclusive): REJECTED for serving!
    with ps.hold(['gpu0', 'kakapo', 'kakapo-gpu'], wait=10, owner='pytest-1slot', exclusive=False) as g_shared:
        assert ps.granted_spark_hosts(g_shared) == []
        assert os.environ['PEERSWARM_SPARK_HOSTS'] == ''
        assert ps.leased_spark_hosts() == []
        assert ps.verified_exclusive_seeds() == set()
        with pytest.raises(ValueError, match='sparks:1'):
            ps.require_held_locks(['gpu:1', 'sparks:1'])
        with pytest.raises(ValueError, match=r'kakapo\(exclusive\)'):
            ps.require_held_locks(gpus=[0], spark_hosts=['kakapo'])
        assert gr.enclosing_lease_missing(pinned_state) == ['kakapo(exclusive)']
        assert gr.enclosing_lease_missing(counted_state) == ['sparks:1']
        with pytest.raises(ValueError, match='does not exclusively hold all slots of kakapo'):
            gr.require_exclusive_parent(['gpu0', 'kakapo', 'kakapo-gpu'], spark_hosts=['kakapo'])

    # 2. Direct hold() with --exclusive kakapo,kakapo-gpu: ACCEPTED!
    with ps.hold(['gpu0', 'kakapo', 'kakapo-gpu'], wait=10, owner='pytest-excl', exclusive=True) as g_excl:
        assert ps.granted_spark_hosts(g_excl, expected_count=1) == ['kakapo']
        assert os.environ['PEERSWARM_SPARK_HOSTS'] == 'kakapo'
        assert ps.leased_spark_hosts() == ['kakapo']
        assert ps.verified_exclusive_seeds() == {'kakapo'}
        assert ps.require_held_locks(['gpu:1', 'sparks:1'])['spark_hosts'] == ['kakapo']
        assert ps.require_held_locks(gpus=[0], spark_hosts=['kakapo'])['spark_hosts'] == ['kakapo']
        assert gr.enclosing_lease_missing(pinned_state) == []
        assert gr.enclosing_lease_missing(counted_state) == []
        gr.require_exclusive_parent(['gpu0', 'kakapo', 'kakapo-gpu'], spark_hosts=['kakapo'])

    # 3. Direct hold() with gpu0,sparks:8: ACCEPTED (both kakapo and cassowary hold all 3/3 slots)!
    with ps.hold(['gpu0', 'sparks:8'], wait=10, owner='pytest-s8') as g_s8:
        assert len(ps.granted_spark_hosts(g_s8, expected_count=8)) == 8
        assert ps.verified_exclusive_seeds() == {'kakapo', 'cassowary'}
        assert ps.require_held_locks(['gpu:1', 'sparks:8'])['gpu_devices'] == [0]
        assert gr.enclosing_lease_missing(pinned_state) == []
        assert gr.enclosing_lease_missing(counted_state) == []
        gr.require_exclusive_parent(['gpu0', 'kakapo', 'kakapo-gpu'], spark_hosts=['kakapo'])

    # 4. Real `peerswarm resource exec` subprocess verification (where real peerswarm exports
    #    PEERSWARM_SPARK_HOSTS=kakapo even for 1-slot non-exclusive kakapo,kakapo-gpu!):
    probe_py = (
        f"import importlib.util, sys; "
        f"s1 = importlib.util.spec_from_file_location('ps', {str(REPO / 'scripts/hw/peerswarm_resource.py')!r}); "
        f"ps = importlib.util.module_from_spec(s1); sys.modules['ps'] = ps; s1.loader.exec_module(ps); "
        f"s2 = importlib.util.spec_from_file_location('gr', {str(REPO / 'scripts/bench/golden-run.py')!r}); "
        f"gr = importlib.util.module_from_spec(s2); sys.modules['gr'] = gr; s2.loader.exec_module(gr); "
        f"st = {{'gpus': [0], 'sparks': {{'hosts': ['kakapo']}}, 'locks': ['gpu0', 'kakapo', 'kakapo-gpu']}}; "
        f"print('LEAS:', ps.leased_spark_hosts()); "
        f"print('MISS:', gr.enclosing_lease_missing(st)); "
        f"ps.require_held_locks(gpus=[0], spark_hosts=['kakapo']); "
        f"gr.require_exclusive_parent(st['locks'], spark_hosts=['kakapo'])"
    )
    r_1slot = subprocess.run(
        [ps_bin, '--root', str(ws_root), 'resource', 'exec', '--locks', 'gpu0,kakapo,kakapo-gpu', '--', sys.executable, '-c', probe_py],
        env=base_env, capture_output=True, text=True, timeout=30,
    )
    assert r_1slot.returncode != 0
    assert 'LEAS: []' in r_1slot.stdout
    assert "MISS: ['kakapo(exclusive)']" in r_1slot.stdout

    r_excl_exec = subprocess.run(
        [ps_bin, '--root', str(ws_root), 'resource', 'exec', '--locks', 'gpu0,kakapo,kakapo-gpu', '--exclusive', '--', sys.executable, '-c', probe_py],
        env=base_env, capture_output=True, text=True, timeout=30,
    )
    assert r_excl_exec.returncode == 0, (r_excl_exec.stdout, r_excl_exec.stderr)
    assert "LEAS: ['kakapo']" in r_excl_exec.stdout
    assert 'MISS: []' in r_excl_exec.stdout

    r_s8_exec = subprocess.run(
        [ps_bin, '--root', str(ws_root), 'resource', 'exec', '--locks', 'gpu0,sparks:8', '--', sys.executable, '-c', probe_py],
        env=base_env, capture_output=True, text=True, timeout=30,
    )
    assert r_s8_exec.returncode == 0, (r_s8_exec.stdout, r_s8_exec.stderr)
    assert 'MISS: []' in r_s8_exec.stdout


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

        # Only gpu0, moa, rhea are held now (sibling B exited), so 6 Sparks remain free
        # (kiwi, emu, dodo, ostrich, kakapo, cassowary): sparks:6 succeeds (acquiring
        # kakapo-gpu + cassowary-gpu companions!), while sparks:7 times out with exit 75.
        argv_s6 = ps.exec_argv(['sparks:6'], ['bash', '-c', probe_cmd], wait=5, owner='pytest-pool-s6')
        res_s6 = subprocess.run(argv_s6, env=base_env, capture_output=True, text=True, check=True)
        locks_s6, sparks_s6, _, _, _ = res_s6.stdout.strip().split('|')
        assert set(sparks_s6.split(',')) == {'kiwi', 'emu', 'dodo', 'ostrich', 'kakapo', 'cassowary'}
        assert {'kakapo', 'kakapo-gpu', 'cassowary', 'cassowary-gpu'} <= set(locks_s6.split(','))

        argv_c = ps.exec_argv(['sparks:7'], ['true'], wait=1, owner='pytest-pool-c')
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

    # Valid counted Spark specs (full 8-Spark serving pool).
    assert gr.parse_spark_spec('2') == {'mode': 'pool', 'count': 2, 'hosts': None, 'lock_spec': 'sparks:2'}
    assert gr.parse_spark_spec('4') == {'mode': 'pool', 'count': 4, 'hosts': None, 'lock_spec': 'sparks:4'}
    assert gr.parse_spark_spec('6') == {'mode': 'pool', 'count': 6, 'hosts': None, 'lock_spec': 'sparks:6'}
    assert gr.parse_spark_spec('7') == {'mode': 'pool', 'count': 7, 'hosts': None, 'lock_spec': 'sparks:7'}
    assert gr.parse_spark_spec('8') == {'mode': 'pool', 'count': 8, 'hosts': None, 'lock_spec': 'sparks:8'}
    assert gr.parse_spark_spec('sparks:2') == {'mode': 'pool', 'count': 2, 'hosts': None, 'lock_spec': 'sparks:2'}
    assert gr.parse_spark_spec('sparks:4') == {'mode': 'pool', 'count': 4, 'hosts': None, 'lock_spec': 'sparks:4'}
    assert gr.parse_spark_spec('sparks:8') == {'mode': 'pool', 'count': 8, 'hosts': None, 'lock_spec': 'sparks:8'}

    # Valid explicit pinned Spark host lists (including kakapo & cassowary).
    assert gr.parse_spark_spec('ostrich,emu') == {
        'mode': 'pinned', 'count': 2, 'hosts': ['ostrich', 'emu'], 'lock_spec': None,
    }
    assert gr.parse_spark_spec('moa') == {'mode': 'pinned', 'count': 1, 'hosts': ['moa'], 'lock_spec': None}
    assert gr.parse_spark_spec('kakapo,cassowary') == {
        'mode': 'pinned', 'count': 2, 'hosts': ['kakapo', 'cassowary'], 'lock_spec': None,
    }

    # Invalid Spark specs MUST fail closed.
    for bad in (
        '', '0', '-1', '-4', '02', '+2', '9',
        'sparks:0', 'sparks:-1', 'sparks:02', 'sparks:9', 'sparks:abc',
        'gpu:1', 'gpu:2', 'raptor', 'ostrich,ostrich', 'bogus',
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
    assert gr.locks_for([0], ['ostrich', 'emu']) == ['gpu0', 'ostrich', 'emu']
    assert gr.locks_for([0], ['kakapo', 'cassowary']) == ['gpu0', 'kakapo', 'cassowary', 'kakapo-gpu', 'cassowary-gpu']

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
    assert events['hold_calls'] == [['gpu0', 'ostrich', 'emu']]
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
        {'ticket_seq': 803, 'granted_locks': ['gpu0', 'raptor', 'moa'], 'env': {'PEERSWARM_GPU_DEVICES': '0', 'PEERSWARM_SPARK_HOSTS': 'raptor,moa'}},
        'raptor is refused',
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

    seen_calls = []
    hold_locks = []
    seal_by_host = {'kakapo': 'b' * 64, 'emu': 'b' * 64}

    def fake_check_sm121(state, name, arm, *, seed_only=False):
        host = state['sm121']['host']
        seen_calls.append((host, seed_only))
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

    # 1. --dry-run runs seed-host preflight (seed_only=True) and explicitly notes target host check is deferred until grant.
    rc_dry = gr.main([
        '--task', 'sm121-pool', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1', '--command', '--dry-run', '--', 'true',
    ])
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    assert 'verified sealed slot on seed host (a@kakapo)' in dry_out
    assert 'deferred until sparks:1 grant' in dry_out
    assert seen_calls == [('kakapo', True)]

    # 2. Full run probes seed host pre-enqueue (seed_only=True), acquires sparks:1, and runs full at-grant check (seed_only=False) + payload on `emu`.
    seen_calls.clear()
    rc = gr.main([
        '--task', 'sm121-pool', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1', '--command', '--', 'true',
    ])
    assert rc == 0
    assert hold_locks == [['sparks:1']]
    assert seen_calls == [('kakapo', True), ('emu', False)]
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
    for missing_host in ('emu', 'kiwi', 'rhea', 'moa', 'kakapo', 'cassowary'):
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
    assert plan['locks'] == ['gpu0', 'ostrich', 'dodo']
    assert 'sparks' not in plan['locks']
    summary = (root / 'summary.md').read_text()
    assert 'locks gpu0,ostrich,dodo' in summary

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
# 2b. #1559 Part 3 follow-up polish (Review #5348 & #5346/#51303)
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _make_real_sealed_spark_slot(
    home_dir: Path,
    instance: str,
    slot: str,
    *,
    cuteafd_bytes: bytes = b'fake-cuteafd-v1',
    native_lib_bytes: bytes = b'fake-native-lib-v1',
    full_target: bool = False,
) -> Path:
    """Create a cryptographically sealed `spark-expert` slot tree under `home_dir`."""
    sys.path.insert(0, str(REPO / 'scripts/lib'))
    import cuteafd_paths  # noqa: E402

    slot_root = home_dir / cuteafd_paths.REMOTE_CACHE_ROOT / 'builds' / f'wip-{instance}' / 'slots' / slot / 'spark-expert'
    art = slot_root / 'workspace/.cuteafd-wip'
    ws = slot_root / 'workspace'
    art.mkdir(parents=True, exist_ok=True)
    (art / 'cuteafd').write_bytes(cuteafd_bytes)
    (art / 'libcuteafd_native.so').write_bytes(native_lib_bytes)

    art_manifest = (
        f'{_sha256_bytes(cuteafd_bytes)}  cuteafd\n'
        f'{_sha256_bytes(native_lib_bytes)}  libcuteafd_native.so\n'
    ).encode('utf-8')
    (art / 'ARTIFACT_SHA256SUMS').write_bytes(art_manifest)

    src_manifest = b'0' * 64 + b'  src.rs\n'
    (slot_root / 'SOURCE_SHA256SUMS').write_bytes(src_manifest)

    meta = {
        'slot': slot,
        'role': 'spark-expert',
        'wip_instance': instance,
        'source_manifest_sha256': _sha256_bytes(src_manifest),
        'artifact_manifest_sha256': _sha256_bytes(art_manifest),
        'base_image': 'spark-dev:test',
        'base_image_id': 'sha256:' + 'a' * 64,
        'base_image_layers': ['sha256:' + '1' * 64],
    }
    meta_bytes = json.dumps(meta, sort_keys=True).encode('utf-8')
    (slot_root / 'META.json').write_bytes(meta_bytes)
    (slot_root / 'FINGERPRINT').write_text(_sha256_bytes(meta_bytes) + '\n', encoding='utf-8')

    if full_target:
        (ws / 'docker').mkdir(parents=True, exist_ok=True)
        (ws / 'third_party/sparkinfer').mkdir(parents=True, exist_ok=True)
        (ws / 'scripts/build').mkdir(parents=True, exist_ok=True)
        (ws / 'scripts/lib').mkdir(parents=True, exist_ok=True)
        (ws / 'docker/release-entrypoint.sh').write_text('#!/bin/sh\nexec "$@"\n', encoding='utf-8')
        (ws / 'docker/seccomp-code-bench.json').write_text('{}\n', encoding='utf-8')
        (ws / 'third_party/sparkinfer.lock.json').write_text('{}\n', encoding='utf-8')
        (ws / 'scripts/build/verify-sparkinfer-source.py').write_text('import sys; sys.exit(0)\n', encoding='utf-8')
        (ws / 'scripts/build/dev-toolchain.py').write_text('print("tc-test-hash")\n', encoding='utf-8')
        (ws / 'scripts/build/assert-build-filesystem.py').write_text('import sys; sys.exit(0)\n', encoding='utf-8')
        (ws / 'scripts/lib/release-common.sh').write_text(
            'release_serving_docker_args() { RELEASE_SERVING_ARGS=(--user 1000:1000); }\n',
            encoding='utf-8',
        )
        (ws / 'BUILD_IDENTITY.json').write_text(json.dumps({'commit': 'deadbeef', 'dirty': False}), encoding='utf-8')
    return slot_root


def _make_stub_seed_bin(bin_dir: Path) -> Path:
    """Stub `docker` and `nvidia-smi` on a seed host so SM121_SEED_CHECK never touches host daemons."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in ('docker', 'nvidia-smi'):
        tool = bin_dir / name
        tool.write_text('#!/bin/sh\nexit 1\n', encoding='utf-8')
        tool.chmod(0o755)
    return bin_dir


def _make_stub_sm121_bin(bin_dir: Path) -> Path:
    """Create stub `nvidia-smi` and `docker` executables for local SM121_CHECK execution."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    nvidia_smi = bin_dir / 'nvidia-smi'
    nvidia_smi.write_text('#!/bin/sh\necho "NVIDIA GB10, 12.1"\n', encoding='utf-8')
    nvidia_smi.chmod(0o755)

    docker = bin_dir / 'docker'
    docker.write_text(
        '#!/usr/bin/env python3\n'
        'import sys\n'
        'args = sys.argv[1:]\n'
        'if args[:2] == ["image", "inspect"]:\n'
        '    fmt = args[args.index("-f") + 1] if "-f" in args else ""\n'
        '    if "RootFS.Layers" in fmt:\n'
        '        print(\'["sha256:\' + "1" * 64 + \'"]\')\n'
        '    elif "toolchain.hash" in fmt:\n'
        '        print("tc-test-hash")\n'
        '    elif "{{.Id}}" in fmt:\n'
        '        print("sha256:" + "a" * 64)\n'
        '    sys.exit(0)\n'
        'if args[:2] == ["image", "ls"]:\n'
        '    print("sha256:" + "a" * 64)\n'
        '    sys.exit(0)\n'
        'if args[:1] == ["ps"]:\n'
        '    sys.exit(0)\n'
        'if args[:1] == ["inspect"]:\n'
        '    sys.exit(1)\n'
        'sys.exit(0)\n',
        encoding='utf-8',
    )
    docker.chmod(0o755)
    return bin_dir


def _make_elf(path: Path, *, machine: int = 183, payload: bytes = b'v1') -> Path:
    """Write a minimal executable ELF header (`machine=183` aarch64, `62` x86_64)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b'\x7fELF' + b'\x02\x01\x01' + (b'\x00' * 11) + machine.to_bytes(2, 'little')
    path.write_bytes(header + payload)
    path.chmod(0o755)
    return path


def test_sm121_sparks_1_refuses_relative_native_test_before_enqueue(tmp_path, monkeypatch, capsys):
    """Review #5348 [IMPORTANT] (a): `--sm121-host sparks:1` + relative `--native-test` fails fast
    before enqueueing (0 hold calls, 0 SSH calls) explaining WIP_ROOT/build/expert is not distributed."""
    gr = _load_mod('gr_1559_p3_rel', 'scripts/bench/golden-run.py')
    ws_root = _write_pool_workspace(tmp_path)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(tmp_path / 'caches'))
    for k in gr.hwlock.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    snap = _make_fake_model(tmp_path)

    slot_dir = tmp_path / 'caches/builds/wip-inst/slots/slot1'
    slot_dir.mkdir(parents=True)
    (slot_dir / 'seed-host').write_text('kakapo\n', encoding='utf-8')

    hold_calls = []
    ssh_calls = []

    @contextlib.contextmanager
    def fake_hold(locks, *_a, **_kw):
        hold_calls.append(list(locks))
        yield {'ticket_seq': 910, 'granted_locks': ['emu'], 'env': {'PEERSWARM_SPARK_HOSTS': 'emu'}}

    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold)
    monkeypatch.setattr(gr, 'ssh', lambda host, cmd, **_kw: ssh_calls.append((host, cmd)))

    for extra in ([], ['--dry-run'], ['--preflight-only']):
        rc = gr.main([
            '--task', 'sm121-rel-test', '--family', 'glmf', '--model', str(snap),
            '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1',
            '--native-test', 'native/cuteafd_native_selftest', *extra, '--', '--exact',
        ])
        assert rc == 2
        err = capsys.readouterr().err
        assert 'relative --native-test' in err
        assert 'WIP_ROOT/build/expert' in err
        assert 'wip.sh' in err
    assert hold_calls == []
    assert ssh_calls == []

    # Defense in depth: direct preflight_sm121_deferred call also refuses relative --native-test.
    with pytest.raises(ValueError, match='relative --native-test'):
        gr.preflight_sm121_deferred(
            {'sm121': {'host': None, 'pool_spec': 'sparks:1', 'native_test': 'native/selftest', 'mounts': []}},
            {'a': {'instance': 'inst', 'slot': 'slot1'}},
        )


def test_sm121_sparks_1_seed_check_skips_checkpoint_and_mount_until_grant(tmp_path, monkeypatch, capsys):
    """Review #5348 [IMPORTANT] (b): `--sm121-host sparks:1` pre-enqueue seed probe checks only
    slot seal + ELF (succeeding when seed lacks checkpoint/--mount), while full checkpoint/--mount
    verification still runs on the granted target Spark at grant."""
    gr = _load_mod('gr_1559_p3_seed', 'scripts/bench/golden-run.py')
    ws_root = _write_pool_workspace(tmp_path)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(tmp_path / 'caches'))
    for k in gr.hwlock.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    snap = _make_fake_model(tmp_path)

    seed_home = tmp_path / 'home-kakapo'
    target_home = tmp_path / 'home-emu'
    seed_bin = _make_stub_seed_bin(tmp_path / 'seed-bin')
    stub_bin = _make_stub_sm121_bin(tmp_path / 'stub-bin')
    _make_real_sealed_spark_slot(seed_home, 'inst', 'slot1', full_target=False)
    _make_real_sealed_spark_slot(target_home, 'inst', 'slot1', full_target=True)

    local_slot = tmp_path / 'caches/builds/wip-inst/slots/slot1'
    local_slot.mkdir(parents=True)
    (local_slot / 'seed-host').write_text('kakapo\n', encoding='utf-8')

    real_popen = subprocess.Popen
    ssh_log = []

    def fake_ssh(host, command, timeout=120, check=True):
        ssh_log.append((host, command))
        home = seed_home if host == 'kakapo' else target_home
        host_bin = seed_bin if host == 'kakapo' else stub_bin
        env = {
            **minimal_env(),
            'HOME': str(home),
            'PATH': f'{host_bin}:{os.environ["PATH"]}',
            'CUTEAFD_CDI_CHECK': 'off',
        }
        return subprocess.run(['bash', '-c', command], check=check, text=True, capture_output=True, timeout=timeout, env=env)

    def fake_popen(argv, *args, **kwargs):
        if isinstance(argv, (list, tuple)) and argv and argv[0] == 'ssh':
            return SimpleNamespace(pid=99997, wait=lambda timeout=None: 0, poll=lambda: 0)
        return real_popen(argv, *args, **kwargs)

    monkeypatch.setattr(gr, 'ssh', fake_ssh)
    monkeypatch.setattr(gr, 'teardown_worker', lambda *_a, **_kw: None)
    monkeypatch.setattr(gr, 'copy_back', lambda *_a, **_kw: None)
    monkeypatch.setattr(gr.subprocess, 'Popen', fake_popen)

    # 1. Direct seed-only check passes even when BOTH checkpoint and --mount do not exist anywhere!
    missing_ckpt = str(tmp_path / 'absent-checkpoint')
    missing_mount = str(tmp_path / 'absent-mount.dat')
    seed_state = {
        'task': 'seed-direct',
        'snapshot_container': missing_ckpt,
        'golden': ['true'],
        'sm121': {'host': 'kakapo', 'native_test': None, 'mounts': [missing_mount]},
    }
    seed_rec = gr.check_sm121(seed_state, 'a', {'instance': 'inst', 'slot': 'slot1'}, seed_only=True)
    assert len(seed_rec['seal_sha256']) == 64
    assert 'cuteafd' in seed_rec['artifacts']

    # Full target check with that same missing checkpoint MUST fail on `emu`!
    target_state_bad_ckpt = {**seed_state, 'sm121': {**seed_state['sm121'], 'host': 'emu'}}
    with pytest.raises(ValueError, match='emu: checkpoint not visible'):
        gr.check_sm121(target_state_bad_ckpt, 'a', {'instance': 'inst', 'slot': 'slot1'}, seed_only=False)

    # 2. End-to-end `main()` with --mount absent during seed preflight:
    #    (i) if still absent on granted target Spark `emu`, at-grant full check fails closed!
    target_only_mount = tmp_path / 'only-on-emu.dat'
    assert not target_only_mount.exists()
    hold_events = []

    @contextlib.contextmanager
    def fake_hold_no_mount(locks, *_a, **_kw):
        hold_events.append(list(locks))
        yield {'ticket_seq': 911, 'granted_locks': ['emu'], 'env': {'PEERSWARM_SPARK_HOSTS': 'emu'}}

    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold_no_mount)
    rc_missing_at_grant = gr.main([
        '--task', 'sm121-mount-missing', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--mount', str(target_only_mount),
        '--arm', 'a=inst:slot1', '--command', '--', 'true',
    ])
    assert rc_missing_at_grant == 2
    assert hold_events == [['sparks:1']]
    assert f'--mount {str(target_only_mount)!r} does not exist on emu' in capsys.readouterr().err

    #    (ii) when `target_only_mount` exists on granted target `emu` (absent on seed `kakapo`
    #         before enqueue!), pre-enqueue seed check passes AND full at-grant check on `emu` passes!
    @contextlib.contextmanager
    def fake_hold_with_target_mount(locks, *_a, **_kw):
        # Simulate mount existing only on granted target Spark (still absent during seed preflight!).
        target_only_mount.write_text('target-data', encoding='utf-8')
        yield {'ticket_seq': 912, 'granted_locks': ['emu'], 'env': {'PEERSWARM_SPARK_HOSTS': 'emu'}}

    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold_with_target_mount)
    rc_ok = gr.main([
        '--task', 'sm121-mount-ok', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--mount', str(target_only_mount),
        '--arm', 'a=inst:slot1', '--command', '--', 'true',
    ])
    assert rc_ok == 0


def test_sm121_sparks_1_absolute_native_test_verifies_elf_and_catches_drift(tmp_path, monkeypatch, capsys):
    """Review #5348 [IMPORTANT] (c): `--sm121-host sparks:1` + absolute `--native-test` verifies
    aarch64 ELF/sha256 on the seed before enqueueing and catches both binary drift and slot reseal at grant."""
    gr = _load_mod('gr_1559_p3_elf', 'scripts/bench/golden-run.py')
    ws_root = _write_pool_workspace(tmp_path)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(tmp_path / 'caches'))
    for k in gr.hwlock.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    snap = _make_fake_model(tmp_path)

    sys.path.insert(0, str(REPO / 'scripts/lib'))
    import cuteafd_paths  # noqa: E402

    # Shared HOME layout matching real Sparks where absolute path under ~/.../caches/builds exists on both hosts.
    shared_home = tmp_path / 'spark-home'
    seed_bin = _make_stub_seed_bin(tmp_path / 'seed-bin')
    stub_bin = _make_stub_sm121_bin(tmp_path / 'stub-bin')
    _make_real_sealed_spark_slot(shared_home, 'inst', 'slot1', full_target=True)

    local_slot = tmp_path / 'caches/builds/wip-inst/slots/slot1'
    local_slot.mkdir(parents=True)
    (local_slot / 'seed-host').write_text('kakapo\n', encoding='utf-8')

    real_popen = subprocess.Popen
    test_bin = shared_home / cuteafd_paths.REMOTE_CACHE_ROOT / 'builds' / 'shared-tests/sm121_selftest'
    hold_calls = []

    def fake_ssh(host, command, timeout=120, check=True):
        host_bin = seed_bin if host == 'kakapo' else stub_bin
        env = {
            **minimal_env(),
            'HOME': str(shared_home),
            'PATH': f'{host_bin}:{os.environ["PATH"]}',
            'CUTEAFD_CDI_CHECK': 'off',
        }
        return subprocess.run(['bash', '-c', command], check=check, text=True, capture_output=True, timeout=timeout, env=env)

    def fake_popen(argv, *args, **kwargs):
        if isinstance(argv, (list, tuple)) and argv and argv[0] == 'ssh':
            kwargs['stdout'].write('test result: ok. 1 passed; 0 failed\n')
            return SimpleNamespace(pid=99996, wait=lambda timeout=None: 0, poll=lambda: 0)
        return real_popen(argv, *args, **kwargs)

    @contextlib.contextmanager
    def fake_hold_clean(locks, *_a, **_kw):
        hold_calls.append(list(locks))
        yield {'ticket_seq': 920, 'granted_locks': ['emu'], 'env': {'PEERSWARM_SPARK_HOSTS': 'emu'}}

    monkeypatch.setattr(gr, 'ssh', fake_ssh)
    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold_clean)
    monkeypatch.setattr(gr, 'teardown_worker', lambda *_a, **_kw: None)
    monkeypatch.setattr(gr, 'copy_back', lambda *_a, **_kw: None)
    monkeypatch.setattr(gr.subprocess, 'Popen', fake_popen)

    # 1. Wrong-arch ELF (x86_64 = 62) fails on seed BEFORE enqueueing (0 hold calls!).
    _make_elf(test_bin, machine=62, payload=b'x86')
    rc_bad_elf = gr.main([
        '--task', 'sm121-bad-elf', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1',
        '--native-test', str(test_bin), '--', '--exact',
    ])
    assert rc_bad_elf == 2
    assert 'not an aarch64 ELF' in capsys.readouterr().err
    assert hold_calls == []

    # 2. Valid aarch64 ELF passes seed check + grant check and records verified sha256.
    _make_elf(test_bin, machine=183, payload=b'aarch64-v1')
    expected_sha = _sha256_bytes(test_bin.read_bytes())
    rc_ok = gr.main([
        '--task', 'sm121-elf-ok', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1',
        '--native-test', str(test_bin), '--', '--exact',
    ])
    assert rc_ok == 0
    assert hold_calls == [['sparks:1']]
    rec = json.loads((tmp_path / 'caches/builds/sm121-elf-ok/golden/a/r1/argv.json').read_text())
    assert rec['native_test_sha256'] == expected_sha

    # 3. Binary drift between seed pre-enqueue and target grant MUST fail closed!
    @contextlib.contextmanager
    def fake_hold_mutate_elf(locks, *_a, **_kw):
        _make_elf(test_bin, machine=183, payload=b'aarch64-v2-mutated')
        yield {'ticket_seq': 921, 'granted_locks': ['emu'], 'env': {'PEERSWARM_SPARK_HOSTS': 'emu'}}

    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold_mutate_elf)
    rc_elf_drift = gr.main([
        '--task', 'sm121-elf-drift', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1',
        '--native-test', str(test_bin), '--', '--exact',
    ])
    assert rc_elf_drift == 2
    assert 'changed since enqueue' in capsys.readouterr().err

    # 4. Slot reseal between seed pre-enqueue and target grant MUST also fail closed!
    @contextlib.contextmanager
    def fake_hold_reseal_slot(locks, *_a, **_kw):
        _make_real_sealed_spark_slot(shared_home, 'inst', 'slot1', cuteafd_bytes=b'fake-cuteafd-v2', full_target=True)
        yield {'ticket_seq': 922, 'granted_locks': ['emu'], 'env': {'PEERSWARM_SPARK_HOSTS': 'emu'}}

    monkeypatch.setattr(gr.hwlock, 'hold', fake_hold_reseal_slot)
    rc_reseal = gr.main([
        '--task', 'sm121-slot-reseal', '--family', 'glmf', '--model', str(snap),
        '--sm121-host', 'sparks:1', '--arm', 'a=inst:slot1',
        '--native-test', str(test_bin), '--', '--exact',
    ])
    assert rc_reseal == 2
    assert 'changed since enqueue' in capsys.readouterr().err


def test_golden_run_pinned_sparks_ignores_broken_unrelated_host_lane(tmp_path, monkeypatch, capsys):
    """Review #5348 [NIT]: pinned host mode validates lanes ONLY for the requested pinned hosts,
    while counted mode still validates every grantable pool member."""
    grant_pinned = {
        'ticket_seq': 760,
        'granted_locks': ['gpu0', 'ostrich', 'emu'],
        'pool_grants': {'gpu': ['gpu0'], 'sparks': ['ostrich', 'emu']},
        'env': {'PEERSWARM_GPU_DEVICES': '0', 'PEERSWARM_SPARK_HOSTS': 'ostrich,emu'},
    }
    gr, snap, _full_cfg, events = _setup_golden_run_harness(tmp_path, monkeypatch, grant_payload=grant_pinned)
    broken_unrelated_cfg = tmp_path / 'broken-moa.config'
    broken_unrelated_cfg.write_text(
        '\n'.join([
            'WIP_BUILD_SEED=kakapo',
            'SPARK_0_HOST=ostrich', 'SPARK_0_LANE_A=10.55.0.1',
            'SPARK_1_HOST=dodo', 'SPARK_1_LANE_A=10.55.0.2',
            'SPARK_2_HOST=emu', 'SPARK_2_LANE_A=10.55.0.3',
            'SPARK_3_HOST=kiwi', 'SPARK_3_LANE_A=10.55.0.4',
            'SPARK_4_HOST=rhea', 'SPARK_4_LANE_A=10.55.0.5',
            'SPARK_5_HOST=moa', 'SPARK_5_LANE_A=not-a-valid-ip',
            'SPARK_6_HOST=kakapo', 'SPARK_6_LANE_A=10.55.0.7',
            'SPARK_7_HOST=cassowary', 'SPARK_7_LANE_A=10.55.0.8',
        ]) + '\n',
        encoding='utf-8',
    )

    # 1. Pinned `--sparks ostrich,emu` and `--spark-hosts ostrich,emu` succeed despite broken `moa`!
    for flag, task in (('--sparks', 'pin-clean-a'), ('--spark-hosts', 'pin-clean-b')):
        rc = gr.main([
            '--task', task, '--family', 'glmf', '--model', str(snap),
            '--arm', 'a=inst:slot1', '--config', str(broken_unrelated_cfg),
            '--gpus', '0', flag, 'ostrich,emu', '--command', '--', 'echo', '{peers}',
        ])
        assert rc == 0
    assert events['start_workers_calls'] == [
        (['ostrich', 'emu'], '10.55.0.1:19451,10.55.0.3:19451', [0]),
        (['ostrich', 'emu'], '10.55.0.1:19451,10.55.0.3:19451', [0]),
    ]

    # 2. Pinning the broken host (`ostrich,moa`) still fails before enqueue!
    events['hold_calls'].clear()
    rc_pin_bad = gr.main([
        '--task', 'pin-bad', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(broken_unrelated_cfg),
        '--gpus', '0', '--sparks', 'ostrich,moa', '--command', '--', 'echo', '{peers}',
    ])
    assert rc_pin_bad == 2
    assert 'lane address of moa is not an IP' in capsys.readouterr().err
    assert events['hold_calls'] == []

    # 3. Counted mode (`--sparks 2`) still validates every grantable pool member and rejects broken `moa`!
    rc_counted_bad = gr.main([
        '--task', 'pool-bad', '--family', 'glmf', '--model', str(snap),
        '--arm', 'a=inst:slot1', '--config', str(broken_unrelated_cfg),
        '--gpus', '0', '--sparks', '2', '--command', '--', 'echo', '{peers}',
    ])
    assert rc_counted_bad == 2
    assert 'lane address of moa is not an IP' in capsys.readouterr().err
    assert events['hold_calls'] == []


def test_spark_seed_layers_uses_seed_host_and_falls_back_to_build_seed(tmp_path, monkeypatch):
    """Review #5346/#51303 [NIT]: `build_seed()` defaults to `kakapo` for legacy lookup when
    `seed-host` is absent, while `spark_seed_layers()` uses `seed-host` when recorded."""
    gr = _load_mod('gr_1559_p3_seed_layers', 'scripts/bench/golden-run.py')
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(tmp_path / 'caches'))

    cfg_default = tmp_path / 'no-seed.config'
    cfg_default.write_text('SPARK_0_HOST=ostrich\n', encoding='utf-8')
    assert gr.build_seed(str(cfg_default)) == 'kakapo'

    cfg_explicit = tmp_path / 'explicit-seed.config'
    cfg_explicit.write_text('WIP_BUILD_SEED=cassowary\n', encoding='utf-8')
    assert gr.build_seed(str(cfg_explicit)) == 'cassowary'

    queried_hosts = []

    def fake_ssh(host, _cmd, timeout=120, check=True):
        queried_hosts.append(host)
        return SimpleNamespace(stdout='["sha256:layer1"]\n')

    monkeypatch.setattr(gr, 'ssh', fake_ssh)

    # 1. Legacy slot without `seed-host` falls back to `state['sparks']['seed']` (build_seed -> kakapo).
    state = {'sparks': {'seed': gr.build_seed(str(cfg_default))}}
    layers_legacy = gr.spark_seed_layers(state, {'instance': 'instA', 'slot': 'legacy1', 'wip_root': None})
    assert layers_legacy == '["sha256:layer1"]'
    assert queried_hosts == ['kakapo']

    # 2. Modern slot with recorded `seed-host` (`emu` from sparks:1 build) queries `emu`.
    slot_dir = tmp_path / 'caches/builds/wip-instB/slots/modern1'
    slot_dir.mkdir(parents=True)
    (slot_dir / 'seed-host').write_text('emu\n', encoding='utf-8')
    layers_modern = gr.spark_seed_layers(state, {'instance': 'instB', 'slot': 'modern1', 'wip_root': None})
    assert layers_modern == '["sha256:layer1"]'
    assert queried_hosts == ['kakapo', 'emu']


def test_defined_resources_fails_closed_on_malformed_peerswarm_toml(tmp_path):
    """Review #5348 [NIT]: `defined_resources()` fails closed (`ValueError`) on malformed or
    unreadable `peerswarm.toml`, returning `frozenset()` only when absent or unconfigured."""
    ps = _load_mod('ps_1559_defined_resources', 'scripts/hw/peerswarm_resource.py')

    # Missing file -> frozenset()
    empty_dir = tmp_path / 'no-toml'
    empty_dir.mkdir()
    assert ps.defined_resources(root=empty_dir) == frozenset()

    # Valid TOML without [resources] -> frozenset()
    no_res_dir = tmp_path / 'no-resources'
    no_res_dir.mkdir()
    (no_res_dir / 'peerswarm.toml').write_text('[project]\nname = "x"\n', encoding='utf-8')
    assert ps.defined_resources(root=no_res_dir) == frozenset()

    # Valid [resources] lacking both definitions and order -> frozenset()
    bare_res_dir = tmp_path / 'bare-resources'
    bare_res_dir.mkdir()
    (bare_res_dir / 'peerswarm.toml').write_text('[resources]\ncompat_env_prefix = "CUTEAFD_HW"\n', encoding='utf-8')
    assert ps.defined_resources(root=bare_res_dir) == frozenset()

    # Valid [resources.definitions] -> declared keys
    defs_dir = tmp_path / 'with-defs'
    defs_dir.mkdir()
    (defs_dir / 'peerswarm.toml').write_text(
        '[resources.definitions.ostrich]\ncapacity = 1\n[resources.definitions.gpu0]\ncapacity = 1\n',
        encoding='utf-8',
    )
    assert ps.defined_resources(root=defs_dir) == frozenset({'ostrich', 'gpu0'})

    # Valid [resources].order without definitions -> declared names
    order_dir = tmp_path / 'with-order'
    order_dir.mkdir()
    (order_dir / 'peerswarm.toml').write_text('[resources]\norder = ["gpu0", "moa"]\n', encoding='utf-8')
    assert ps.defined_resources(root=order_dir) == frozenset({'gpu0', 'moa'})

    # Malformed TOML syntax -> ValueError
    broken_dir = tmp_path / 'broken-toml'
    broken_dir.mkdir()
    (broken_dir / 'peerswarm.toml').write_text('[resources.definitions\ngpu0 = 1\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid peerswarm.toml'):
        ps.defined_resources(root=broken_dir)

    # Invalid UTF-8 bytes -> ValueError
    bad_utf8_dir = tmp_path / 'bad-utf8'
    bad_utf8_dir.mkdir()
    (bad_utf8_dir / 'peerswarm.toml').write_bytes(b'\xff\xfe[resources]\n')
    with pytest.raises(ValueError, match='invalid peerswarm.toml'):
        ps.defined_resources(root=bad_utf8_dir)

    # Unreadable path (directory at peerswarm.toml) -> ValueError
    dir_as_file = tmp_path / 'dir-toml'
    (dir_as_file / 'peerswarm.toml').mkdir(parents=True)
    with pytest.raises(ValueError, match='invalid peerswarm.toml'):
        ps.defined_resources(root=dir_as_file)

    # Malformed [resources.definitions] (not a table) -> ValueError
    bad_defs_dir = tmp_path / 'bad-defs'
    bad_defs_dir.mkdir()
    (bad_defs_dir / 'peerswarm.toml').write_text('[resources]\ndefinitions = ["gpu0"]\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid \\[resources\\.definitions\\]'):
        ps.defined_resources(root=bad_defs_dir)

    # Malformed [resources].order (non-string element) -> ValueError
    bad_order_dir = tmp_path / 'bad-order'
    bad_order_dir.mkdir()
    (bad_order_dir / 'peerswarm.toml').write_text('[resources]\norder = [123]\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid \\[resources\\]\\.order'):
        ps.defined_resources(root=bad_order_dir)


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
