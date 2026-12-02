"""Check inherited OS limits and terminal evidence with real child descriptor tables."""
import json
from pathlib import Path
import resource
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import fd_guard


def run_child(root, code, interval):
    production = root/'production'
    production.mkdir()
    (production/'events.jsonl').touch()
    evidence = root/'guard'
    original = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, original[1]))
    try:
        result = fd_guard.supervise([sys.executable, '-c', code, str(production)], production, evidence,
                                    limit=64, reserve=12, interval=interval)
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (64, original[1])
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, original)
    rows = [json.loads(s) for s in (evidence/'events.jsonl').read_text().splitlines()]
    assert rows[0]['inherited'][0] == 64 and rows[-1]['event'] == 'terminal'
    return result, rows


def test_stops_actual_child_at_headroom_and_keeps_outer_receipt(tmp_path):
    code = """import os, sys, time
from pathlib import Path
root=Path(sys.argv[1])
files=[open(root/'events.jsonl','rb') for _ in range(52)]
time.sleep(10)
"""
    result, rows = run_child(tmp_path, code, .02)
    assert result == 75 and rows[-1]['reason'] == 'descriptor_stop'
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
