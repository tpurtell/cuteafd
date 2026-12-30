"""Tests verifying CuteAFD's PeerSwarm resource scheduler & cache integration."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

REPO = Path(__file__).resolve().parents[2]


def _load_ps_resource():
    spec = importlib.util.spec_from_file_location('peerswarm_resource', REPO / 'scripts/hw/peerswarm_resource.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_peerswarm_binary_and_config_present():
    ps = _load_ps_resource()
    assert (REPO / 'peerswarm.toml').is_file()
    bin_path = Path(ps.peerswarm_bin())
    assert bin_path.is_file()
    res = subprocess.run([str(bin_path), '--version'], capture_output=True, text=True, check=True)
    assert 'peerswarm' in res.stdout


def test_canonical_lock_order():
    ps = _load_ps_resource()
    assert ps.canonical(['gpu1.lock', 'sparks', 'gpu0']) == ['sparks', 'gpu0', 'gpu1']
    assert ps.canonical(['maxq', 'kakapo', 'rhea']) == ['rhea', 'kakapo', 'maxq']
    assert ps.canonical(['kakapo-gpu', 'maxq', 'kakapo']) == ['kakapo', 'kakapo-gpu', 'maxq']
    assert ps.canonical(['cpu-gate', 'build', 'maxq-build', 'maxq']) == ['maxq', 'maxq-build', 'build', 'cpu-gate']
    assert ps.canonical(['cpu-gate', 'export-mem', 'build', 'maxq-build']) == ['maxq-build', 'build', 'export-mem', 'cpu-gate']
    # Phase 1 (#1285): concrete Spark names and counted pool specs.
    assert ps.canonical(['kiwi', 'ostrich', 'gpu0', 'dodo', 'emu']) == ['gpu0', 'ostrich', 'dodo', 'emu', 'kiwi']
    assert ps.canonical(['gpu:1', 'sparks:2', 'ostrich']) == ['ostrich', 'sparks:2', 'gpu:1']
    assert ps.canonical(['gpu:2', 'sparks:8']) == ['sparks:8', 'gpu:2']
    for bad in (['nonexistent'], ['gpu'], ['gpu:0'], ['gpu:3'], ['gpu:01'], ['sparks:0'], ['sparks:9'], ['sparks:1', 'sparks:2'], ['gpu:1', 'gpu:1']):
        with pytest.raises(ValueError):
            ps.canonical(bad)


def test_hold_ready_file_env_propagation_and_restore(tmp_path, monkeypatch):
    """#1285: hold() reads concrete members strictly from --ready-file JSON,
    propagates all lease env vars, and restores original env on exit & exception."""
    ps = _load_ps_resource()
    fake_bin = tmp_path / 'fake-peerswarm'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import json, os, pathlib, signal, sys, time\n'
        'args = sys.argv[1:]\n'
        'ready = pathlib.Path(args[args.index("--ready-file") + 1])\n'
        'payload = json.loads(os.environ["FAKE_GRANT_JSON"])\n'
        'tmp = ready.with_suffix(".tmp")\n'
        'tmp.write_text(json.dumps(payload))\n'
        'tmp.replace(ready)\n'
        'signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n'
        'while True: time.sleep(0.05)\n'
    )
    fake_bin.chmod(0o755)
    monkeypatch.setenv('PEERSWARM_BIN', str(fake_bin))

    # Start with clean env (and one pre-existing sentinel value to verify restoration).
    for k in ps.PROPAGATED_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)

    # 1. v30 counted-pool grant (granted_locks + pool_grants); request uses pool tokens!
    v30_grant = {
        'ticket_seq': 77,
        'granted_locks': ['gpu1', 'emu', 'kiwi'],
        'pool_grants': {'gpu': ['gpu1'], 'sparks': ['emu', 'kiwi']},
    }
    monkeypatch.setenv('FAKE_GRANT_JSON', json.dumps(v30_grant))
    with ps.hold(['gpu:1', 'sparks:2'], wait=5, owner='test-v30') as g:
        assert g == v30_grant
        assert os.environ['PEERSWARM_LOCKS_HELD'] == 'gpu1,emu,kiwi'
        assert os.environ['CUTEAFD_HW_LOCKS_HELD'] == 'gpu1,emu,kiwi'
        assert os.environ['PEERSWARM_RESOURCE_TICKET'] == '77'
        assert os.environ['PEERSWARM_SPARK_HOSTS'] == 'emu,kiwi'
        assert os.environ['PEERSWARM_GPU_DEVICES'] == '1'
        assert os.environ['PEERSWARM_GPU_LOCKS'] == 'gpu1'
    for k in ps.PROPAGATED_ENV_KEYS:
        assert k not in os.environ

    # 2. GPU-only grant explicitly exports empty PEERSWARM_SPARK_HOSTS="" and restores on exception!
    gpu_only_grant = {'ticket_seq': 78, 'resources': ['gpu0']}
    monkeypatch.setenv('FAKE_GRANT_JSON', json.dumps(gpu_only_grant))
    monkeypatch.setenv('PEERSWARM_LOCKS_HELD', 'build')
    with pytest.raises(RuntimeError, match='boom'):
        with ps.hold(['gpu:1'], wait=5, owner='test-exc'):
            assert os.environ['PEERSWARM_SPARK_HOSTS'] == ''
            assert os.environ['PEERSWARM_GPU_DEVICES'] == '0'
            assert os.environ['PEERSWARM_GPU_LOCKS'] == 'gpu0'
            assert os.environ['PEERSWARM_LOCKS_HELD'] == 'gpu0,build'
            raise RuntimeError('boom')
    assert os.environ.get('PEERSWARM_LOCKS_HELD') == 'build'
    assert 'PEERSWARM_SPARK_HOSTS' not in os.environ
    assert 'PEERSWARM_GPU_DEVICES' not in os.environ
    assert 'PEERSWARM_GPU_LOCKS' not in os.environ

    # 3. Pre-v30 legacy ready-file (`locks` fallback with legacy bare `sparks`).
    legacy_grant = {'ticket_seq': 79, 'locks': ['sparks', 'gpu0']}
    monkeypatch.setenv('FAKE_GRANT_JSON', json.dumps(legacy_grant))
    monkeypatch.delenv('PEERSWARM_LOCKS_HELD', raising=False)
    with ps.hold(['sparks', 'gpu0'], wait=5, owner='test-legacy'):
        assert os.environ['PEERSWARM_LOCKS_HELD'] == 'sparks,gpu0'
        assert os.environ['PEERSWARM_SPARK_HOSTS'] == 'ostrich,dodo,emu,kiwi'
        assert os.environ['PEERSWARM_GPU_DEVICES'] == '0'
        assert os.environ['PEERSWARM_GPU_LOCKS'] == 'gpu0'
    for k in ps.PROPAGATED_ENV_KEYS:
        assert k not in os.environ

    # 4. Cancellation before ready-file leaves env untouched.
    fake_slow = tmp_path / 'fake-slow-peerswarm'
    fake_slow.write_text('#!/usr/bin/env python3\nimport signal, sys, time\nsignal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\nwhile True: time.sleep(0.05)\n')
    fake_slow.chmod(0o755)
    monkeypatch.setenv('PEERSWARM_BIN', str(fake_slow))
    ticks = [0]
    def _cancel_after_one():
        ticks[0] += 1
        return ticks[0] > 1
    with pytest.raises(ps.Cancelled):
        with ps.hold(['gpu:1'], wait=5, owner='test-cancel', cancelled=_cancel_after_one):
            pass
    for k in ps.PROPAGATED_ENV_KEYS:
        assert k not in os.environ


def _isolated_workspace(tmp_path: Path, monkeypatch, ps, state_name: str) -> tuple[Path, Path]:
    """Create a private test workspace root so worker hosts (e.g. maxq) can exercise
    local SQLite resource leases without weakening the live coordinator_host guard."""
    ps_bin = ps.peerswarm_bin()
    ws_root = tmp_path / 'ws-root'
    ws_root.mkdir(parents=True, exist_ok=True)
    raw = (REPO / 'peerswarm.toml').read_text(encoding='utf-8')
    stripped = '\n'.join(
        line for line in raw.splitlines()
        if not line.lstrip().startswith('coordinator_host')
    ) + '\n'
    (ws_root / 'peerswarm.toml').write_text(stripped, encoding='utf-8')
    state_dir = tmp_path / state_name
    monkeypatch.setenv('PEERSWARM_BIN', ps_bin)
    monkeypatch.setenv('PEERSWARM_ROOT', str(ws_root))
    monkeypatch.setenv('PEERSWARM_STATE_DIR', str(state_dir))
    monkeypatch.delenv('PEERSWARM_HOST_ROLE', raising=False)
    if 'allocatable = true' in stripped:
        init_env = {**minimal_env(), 'PEERSWARM_ROOT': str(ws_root), 'PEERSWARM_STATE_DIR': str(state_dir)}
        res = subprocess.run(
            [ps_bin, '--root', str(ws_root), 'resource', 'pool-mode', 'enable', '--by', 'pytest'],
            env=init_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or '').lower()
            if not (res.returncode == 2 and 'pool-mode' in detail and 'unrecognized subcommand' in detail):
                raise AssertionError(f'pool-mode enable failed (rc={res.returncode}): {res.stderr or res.stdout}')
    return ws_root, state_dir


def test_hold_and_exec_use_isolated_sqlite_state(tmp_path, monkeypatch):
    ps = _load_ps_resource()
    ws_root, state_dir = _isolated_workspace(tmp_path, monkeypatch, ps, 'ps-state')

    with ps.hold(['gpu0'], wait=10, owner='pytest-hold') as grant:
        assert grant['resources'] == ['gpu0']
        assert os.environ.get('CUTEAFD_HW_LOCKS_HELD') == 'gpu0'
        assert (state_dir / 'work' / 'peerswarm.db').is_file()

        # Competing sibling subprocess waiting 1s on gpu0 must time out with exit 75
        argv = ps.exec_argv(['gpu0'], ['true'], wait=1, owner='pytest-contender')
        env = {**minimal_env(), 'PEERSWARM_STATE_DIR': str(state_dir), 'PEERSWARM_ROOT': str(ws_root)}
        res = subprocess.run(argv, env=env, capture_output=True, text=True)
        assert res.returncode == 75

    # Nested non-gate exec inside exec must be refused immediately with exit 77
    inner = ps.exec_argv(['gpu1'], ['true'], wait=1, owner='pytest-nested-inner')
    outer = ps.exec_argv(['gpu0'], inner, wait=5, owner='pytest-nested-outer')
    res_nested = subprocess.run(
        outer,
        env={**minimal_env(), 'PEERSWARM_STATE_DIR': str(state_dir), 'PEERSWARM_ROOT': str(ws_root)},
        capture_output=True,
        text=True,
    )
    assert res_nested.returncode == ps.NESTED_EXIT

    # After exiting the context manager, gpu0 is free immediately
    argv = ps.exec_argv(['gpu0'], ['bash', '-c', 'echo "$CUTEAFD_HW_LOCKS_HELD:$PEERSWARM_LOCKS_HELD"'], wait=5, owner='pytest-after')
    res = subprocess.run(argv, env={**minimal_env(), 'PEERSWARM_STATE_DIR': str(state_dir), 'PEERSWARM_ROOT': str(ws_root)}, capture_output=True, text=True, check=True)
    assert res.stdout.strip() == 'gpu0:gpu0'


def test_preflight_failure_exits_78(tmp_path, monkeypatch):
    ps = _load_ps_resource()
    ws_root, state_dir = _isolated_workspace(tmp_path, monkeypatch, ps, 'ps-preflight')

    with pytest.raises(ps.PreflightFailed):
        with ps.hold(['gpu1'], wait=5, owner='pytest-pf', preflight='exit 1'):
            pass

    argv = ps.exec_argv(['gpu1'], ['true'], wait=5, preflight='exit 1', owner='pytest-pf-cli')
    res = subprocess.run(argv, env={**minimal_env(), 'PEERSWARM_STATE_DIR': str(state_dir), 'PEERSWARM_ROOT': str(ws_root)})
    assert res.returncode == 78


def test_seed_pool_pick_balances_loaded_seed(tmp_path, monkeypatch):
    ps = _load_ps_resource()
    _isolated_workspace(tmp_path, monkeypatch, ps, 'ps-pool')

    with ps.hold(['kakapo'], wait=10, owner='pytest-seed'):
        picked = ps.pick('lan_seeds', prefer='kakapo', fallback=['rhea', 'moa'], probe_ssh=False)
        assert picked == 'cassowary'


def test_wip_cards_and_golden_run_and_cpu_gate_import_cleanly():
    for rel in ('scripts/bench/wip-cards.py', 'scripts/bench/golden-run.py', 'scripts/dev/cpu-gate'):
        path = REPO / rel
        res = subprocess.run([sys.executable, str(path), '--help'], capture_output=True, text=True)
        assert res.returncode == 0, f'{rel} --help failed: {res.stderr}'


def test_seed_gpu_locks_match_peerswarm_toml():
    """Each LAN seed has a one-slot GPU lock beside its counting build lock, in the same order everywhere."""
    import tomllib
    ps = _load_ps_resource()
    config = tomllib.loads((REPO / 'peerswarm.toml').read_text())['resources']
    toml_order = list(config['order'])
    assert set(toml_order).issubset(set(ps.ORDER))
    assert [name for name in ps.ORDER if name in toml_order] == toml_order
    for host in ps.LEGACY_SPARK_HOSTS:
        assert host in ps.ORDER
    for seed in ps.LAN_SEEDS:
        assert config['definitions'][seed]['capacity'] == 3
        gpu = config['definitions'][f'{seed}-gpu']
        assert (gpu['capacity'], gpu['ssh_host']) == (1, seed)
    sparks_pool = config['pools']['sparks']
    assert sparks_pool['allocatable'] is True
    assert sparks_pool['exclusive_members'] is True
    assert sparks_pool['members'] == ['moa', 'rhea', 'kiwi', 'emu', 'dodo', 'ostrich', 'kakapo', 'cassowary']
    assert sparks_pool['member_companions'] == {'kakapo': ['kakapo-gpu'], 'cassowary': ['cassowary-gpu']}


def test_golden_run_takes_a_seed_gpu_lock():
    golden = _load_script('golden-run', REPO / 'scripts' / 'bench' / 'golden-run.py')
    assert golden.sm121_locks('kakapo') == ['kakapo', 'kakapo-gpu']
    assert golden.sm121_locks('cassowary') == ['cassowary', 'cassowary-gpu']
    assert golden.sm121_locks('rhea') == ['rhea']


def test_conftest_enable_isolated_pool_mode_surfaces_errors_and_handles_unsupported(tmp_path):
    """#1681 R2 Finding 1: pool-mode enable errors must fail loudly with stderr, never be swallowed."""
    conftest = _load_script('conftest_pool_mode_check', REPO / 'scripts' / 'tests' / 'conftest.py')
    ws_root = tmp_path / 'ws'
    lock_dir = tmp_path / 'locks'
    ws_root.mkdir()
    lock_dir.mkdir()

    def _make_stub(name: str, body: str) -> str:
        p = tmp_path / name
        p.write_text('#!/usr/bin/env bash\n' + body + '\n', encoding='utf-8')
        p.chmod(0o755)
        return str(p)

    ok_bin = _make_stub('ps-ok', 'echo "enabled"; exit 0')
    assert conftest._enable_isolated_pool_mode(ok_bin, ws_root, lock_dir) is True

    old_bin = _make_stub(
        'ps-old',
        'echo "error: unrecognized subcommand \'pool-mode\'" >&2; exit 2',
    )
    assert conftest._enable_isolated_pool_mode(old_bin, ws_root, lock_dir) is False

    fail_bin = _make_stub('ps-fail', 'echo "database is locked: boom" >&2; exit 1')
    with pytest.raises(RuntimeError, match=r'rc=1.*database is locked: boom'):
        conftest._enable_isolated_pool_mode(fail_bin, ws_root, lock_dir)

    bad_flag_bin = _make_stub('ps-bad-flag', 'echo "error: unexpected argument \'--by\'" >&2; exit 2')
    with pytest.raises(RuntimeError, match=r'rc=2.*unexpected argument'):
        conftest._enable_isolated_pool_mode(bad_flag_bin, ws_root, lock_dir)


def test_golden_run_consolidated_mistral_snapshot(tmp_path):
    golden = _load_script('golden-run', REPO / 'scripts/bench/golden-run.py')
    snapshot = tmp_path / 'models--org--nano/snapshots/rev'
    snapshot.mkdir(parents=True)
    (snapshot / 'params.json').write_text(json.dumps({'vocab_size': 262144}))
    assert golden.resolve_model('org/nano@rev', hub=tmp_path)[0] == snapshot
    assert golden.vocab_size(snapshot) == 262144
    args = ['--snapshot', '{snapshot}', '--dump-dir', '{out}/data']
    assert golden.golden_args('nemochonk', args) == ['nemochonk-golden', *args]
    assert golden.golden_args('muse_glimmer', args) == ['muse-glimmer-golden', *args]
    (snapshot / 'config.json').write_text(json.dumps({'text_config': {'vocab_size': 32000}}))
    assert golden.vocab_size(snapshot) == 32000


def test_nemochonk_wave_pair_requires_logits_and_frontier_receipts(tmp_path, monkeypatch):
    golden = _load_script('golden-run', REPO / 'scripts/bench/golden-run.py')
    monkeypatch.setattr(golden, 'numpy_python', lambda: None)
    state = dict(root=tmp_path, family='nemochonk', mode='golden')
    for arm in ('one', 'three'):
        (tmp_path / arm / 'r1').mkdir(parents=True)
        (tmp_path / arm / 'r1/p_gen_logits.bin').touch()
    result, = golden.compare_pairs(state, [('one', 'three')], 1)
    assert 'missing NemoChonk prefill frontier receipt' in result['error']
    # Two identical but empty receipts cannot certify the prefill state.
    for arm in ('one', 'three'):
        (tmp_path / arm / 'r1/logits-sha256.json').write_text('{}')
    result, = golden.compare_pairs(state, [('one', 'three')], 1)
    assert 'empty or invalid NemoChonk prefill frontier receipt' in result['error']
    (tmp_path / 'one/r1/p_mtp_logits.bin').touch()
    result, = golden.compare_pairs(state, [('one', 'three')], 1)
    assert 'mismatched NemoChonk logits dumps' in result['error']


def test_nemochonk_rejects_missing_rows_and_wrong_first_row(tmp_path):
    import hashlib
    golden = _load_script('golden-run', REPO / 'scripts/bench/golden-run.py')
    entry = dict(id='p', max_new_tokens=2, greedy_tokens=[0, 1], gen_logits_file='p_gen_logits.bin',
                 mtp_draft_ids=[1], mtp_logits_file='p_mtp_logits.bin')
    gen = tmp_path / entry['gen_logits_file']
    draft = tmp_path / entry['mtp_logits_file']
    # Only exercise rejection here. No invented reference logits.
    gen.touch()
    draft.touch()
    row = b'damaged!'
    digest = hashlib.sha256(row).hexdigest()
    for invalid in (b'', row, row * 3):
        gen.write_bytes(invalid)
        with pytest.raises(ValueError, match=r'gen_logits.*expected FP32 shape'):
            golden.check_nemochonk_rows(tmp_path, entry, 1, 2, digest)
    gen.write_bytes(row * 2)
    with pytest.raises(ValueError, match='first row differs'):
        golden.check_nemochonk_rows(tmp_path, entry, 1, 2, hashlib.sha256(b'').hexdigest())
    with pytest.raises(ValueError, match=r'mtp_logits.*expected FP32 shape'):
        golden.check_nemochonk_rows(tmp_path, entry, 1, 2, digest)
    with pytest.raises(ValueError, match='invalid NemoChonk row summary'):
        golden.check_nemochonk_rows(tmp_path, dict(entry, greedy_tokens=[0]), 1, 2, digest)
