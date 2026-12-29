"""Full proposals are necessary for counterfactual GLM draft policy scores."""
import json
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[1] / 'qualify/glm5/glm-draft-trace.py'


def score(tmp_path, *drafts):
    trace = tmp_path / 'trace.jsonl'
    n = len(drafts)
    cycle = dict(request_ids=list(range(n)), starts=[8] * n, neural_tokens=drafts,
                 verify_tokens=[[9, 10]] * n, committed_tokens=[[10, 11]] * n,
                 accepted=[1] * n, finished=[True] * n)
    trace.write_text(json.dumps({'type': 'draft_round'}) + '\n' + json.dumps(cycle) + '\n')
    return subprocess.run([sys.executable, SCRIPT, trace], capture_output=True, text=True)


def test_full_proposal_with_short_verify_and_undrafted_members(tmp_path):
    result = score(tmp_path, [10, 11, 12, 13, 14, 15, 16], None, [])
    assert result.returncode == 0, result.stderr
    assert 'consistency: 1/1' in result.stdout
    assert 'mean counterfactual acceptance 2.00 of 7' in result.stdout


def test_truncated_member_refuses_entire_trace(tmp_path):
    result = score(tmp_path, [10, 11, 12, 13, 14, 15, 16], [10])
    assert result.returncode != 0
    assert 'line 2, request 1: expected a full 7-token DFlash2 proposal, got 1' in result.stderr
    assert not result.stdout
