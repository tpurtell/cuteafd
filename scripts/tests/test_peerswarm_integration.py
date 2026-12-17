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
    with pytest.raises(ValueError, match='unknown hardware locks'):
        ps.canonical(['nonexistent'])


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
    assert tuple(config['order']) == ps.ORDER
    for seed in ps.LAN_SEEDS:
        assert config['definitions'][seed]['capacity'] == 3
        gpu = config['definitions'][f'{seed}-gpu']
        assert (gpu['capacity'], gpu['ssh_host']) == (1, seed)


def test_golden_run_takes_a_seed_gpu_lock():
    golden = _load_script('golden-run', REPO / 'scripts' / 'bench' / 'golden-run.py')
    assert golden.sm121_locks('kakapo') == ['kakapo', 'kakapo-gpu']
    assert golden.sm121_locks('cassowary') == ['cassowary', 'cassowary-gpu']
    assert golden.sm121_locks('rhea') == ['rhea']
