"""Check inherited OS limits and terminal evidence with real child descriptor tables."""
import json
from pathlib import Path
import resource
import signal
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import fd_guard


def run_child(root, code, interval, validate_success=None):
    production = root/'production'
    production.mkdir()
    (production/'events.jsonl').touch()
    evidence = root/'guard'
    original = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, original[1]))
    try:
        result = fd_guard.supervise([sys.executable, '-c', code, str(production)], production, evidence,
                                    limit=64, reserve=12, interval=interval, termination_timeout=.1,
                                    validate_success=validate_success)
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (64, original[1])
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, original)
    rows = [json.loads(s) for s in (evidence/'events.jsonl').read_text().splitlines()]
    assert rows[0]['inherited'][0] == 64 and rows[-1]['event'] == 'terminal'
    return result, rows


@pytest.mark.parametrize('ignore_term', [False, True])
def test_stops_actual_child_at_headroom_and_keeps_outer_receipt(tmp_path, ignore_term):
    code = f"""import os, signal, sys, time
from pathlib import Path
if {ignore_term}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
root=Path(sys.argv[1])
files=[open(root/'events.jsonl','rb') for _ in range(52)]
time.sleep(10)
"""
    result, rows = run_child(tmp_path, code, .02)
    assert result == 75 and rows[-1]['reason'] == 'descriptor_stop'
    assert rows[-2]['event'] == 'descriptor_stop'
    assert rows[-1]['escalated'] is ignore_term
    assert rows[-1]['returncode'] == -(signal.SIGKILL if ignore_term else signal.SIGTERM)
    assert rows[-1]['unit_cleanup_required'] is False
    assert 52 <= rows[-1]['sampled_peak'] < 64
    assert any(r.get('classes', {}).get('production', 0) >= 52 for r in rows)


def test_child_emfile_does_not_block_supervisor_terminal_record(tmp_path):
    code = """import errno, os, resource, sys
from pathlib import Path
assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] == 64
fds=[]
try:
    while True:
        fds.append(os.open(os.devnull,os.O_RDONLY))
except OSError as exc:
    assert exc.errno == errno.EMFILE
    try: (Path(sys.argv[1])/'child-receipt.json').touch()
    except OSError as inner:
        assert inner.errno == errno.EMFILE
        sys.exit(24)
"""
    result, rows = run_child(tmp_path, code, 1)
    assert result == 24 and rows[-1]['reason'] == 'producer_exit'
    assert not (tmp_path/'production/child-receipt.json').exists()


@pytest.mark.parametrize('unavailable', ['missing', 'denied'])
@pytest.mark.parametrize('exit_code,receipt_ok,expected', [(0,True,0),(17,True,17),(0,False,75)])
def test_exit_time_fd_race_requires_reaped_status_and_receipt(tmp_path,monkeypatch,unavailable,
                                                              exit_code,receipt_ok,expected):
    def no_access(*_):
        if unavailable == 'missing':
            return None
        raise PermissionError
    monkeypatch.setattr(fd_guard,'descriptors',no_access)
    checked = []
    def validate():
        checked.append(True)
        if not receipt_ok:
            raise ValueError('missing receipt')
    result,rows=run_child(tmp_path,f'import sys;sys.exit({exit_code})',1,validate)
    assert result==expected and rows[-1]['returncode']==exit_code
    assert bool(checked)==(exit_code==0)


def test_live_unobservable_child_is_stopped(tmp_path,monkeypatch):
    monkeypatch.setattr(fd_guard,'descriptors',lambda *_: None)
    result,rows=run_child(tmp_path,'import time;time.sleep(10)',.1)
    assert result==75 and rows[-1]['reason']=='observer_unavailable'
    assert rows[-1]['returncode']==-signal.SIGTERM


def test_delayed_exit_during_unobservable_teardown_uses_grace(tmp_path,monkeypatch):
    monkeypatch.setattr(fd_guard,'descriptors',lambda *_: None)
    result,rows=run_child(tmp_path,'import time;time.sleep(.035)',.005,lambda:None)
    assert result==0 and rows[-1]['reason']=='producer_exit'
    assert not any(r['event']=='observer_unavailable' for r in rows)


@pytest.mark.parametrize('receipt_ok',[True,False])
def test_zero_exit_after_observer_stop_still_requires_sealed_receipt(tmp_path,monkeypatch,receipt_ok):
    monkeypatch.setattr(fd_guard,'descriptors',lambda *_: None)
    code = """import signal, sys, time
from pathlib import Path
def stop(*_):
    Path(sys.argv[1],'closed').touch()
    sys.exit(0)
signal.signal(signal.SIGTERM,stop)
time.sleep(10)
"""
    def validate():
        assert (tmp_path/'production/closed').is_file()
        if not receipt_ok:
            raise ValueError('invalid completion')
    result,rows=run_child(tmp_path,code,.005,validate)
    assert result==(0 if receipt_ok else 75) and rows[-1]['returncode']==0
    assert rows[-1]['reason']==('producer_exit' if receipt_ok else 'invalid_completion')


def test_fresh_child_owns_journal_and_records_versioned_identity(tmp_path):
    production = tmp_path / 'new'
    evidence = tmp_path / 'guard'
    child = """import json,sys,time
from pathlib import Path
root=Path(sys.argv[1])
assert not root.exists()
root.mkdir()
time.sleep(.06)
(root/'events.jsonl').write_text(json.dumps(dict(event='resumed',layer=4))+'\\n')
time.sleep(.15)
"""
    result = fd_guard.supervise([sys.executable, '-c', child, str(production)], production, evidence,
                                new_root=True, producer_revision='reviewed', producer_identity='new-identity',
                                interval=.01, limit=64, reserve=8, validate_success=lambda: None)
    events = [json.loads(line) for line in (evidence/'events.jsonl').read_text().splitlines()]
    assert result == 0
    assert (events[0]['producer'], events[0]['identity']) == ('reviewed', 'new-identity')
    assert [{'event':'resumed','layer':4}] in [e.get('observed_boundaries') for e in events]
    assert events[-1]['reason'] == 'producer_exit' and events[-1]['returncode'] == 0
