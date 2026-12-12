"""Lean pure-Python pairing math tests for scripts/bench/wip-cards.py (prompt-matched, symmetric, throttled)."""
import importlib.util
import json
import math
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('wip_cards', ROOT / 'scripts/bench/wip-cards.py')
cards = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cards)


def _retry_row(arm, repeat, windows):
    def attempts(selected, value):
        return [
            {
                'attempt': k,
                'aggregate_tok_s': value if k == selected else value * 0.9,
                'prompt_sha256': 'h',
                'window_health': {'dirty': k < selected, 'dirty_reasons': ['cpu_psi>5.0%'] if k < selected else []},
            }
            for k in range(selected + 1)
        ]

    values = [value for _, value in windows]
    if len(windows) == 1:
        selected, value = windows[0]
        point = {
            'c': 1,
            'phase': 'levels',
            'aggregate_tok_s': value,
            'prompt_sha256': 'h',
            'selected_attempt': selected,
            'window_health': {'dirty': False},
            'attempts': attempts(selected, value),
        }
    else:
        point = {
            'c': 1,
            'phase': 'levels',
            'aggregate_tok_s': sorted(values)[len(values) // 2],
            'prompt_sha256': 'h',
            'level_repeats': len(windows),
            'window_health': {'dirty': False},
            'level_summary': {'total_windows': len(windows), 'clean_windows': len(windows)},
            'windows': [
                {
                    'window': i + 1,
                    'aggregate_tok_s': value,
                    'selected_attempt': selected,
                    'window_health': {'dirty': False},
                    'attempts': attempts(selected, value),
                }
                for i, (selected, value) in enumerate(windows)
            ],
        }
    return dict(
        card='c',
        arm=arm,
        repeat=repeat,
        status='pass',
        simulated=False,
        prompt_identity={'sweep C1': 'h'},
        **{'sweep C1': point['aggregate_tok_s']},
        sweep_windows=cards.sweep_window_rows({'points': [point]}),
    )


def _k_window_row(arm, repeat, specs, *, metric_c=8, pass1_specs=None, card='ml4-exl3-min'):
    def make_point(win_specs):
        clean_idx = [i for i, s in enumerate(win_specs) if not s[1]]
        used_idx = clean_idx if clean_idx else list(range(len(win_specs)))
        band_contam = not clean_idx
        med_val = statistics.median(win_specs[i][0] for i in used_idx)
        windows = []
        for i, (val, contam, sel, psha, osha) in enumerate(win_specs):
            dirty_h = {
                'dirty': True,
                'dirty_reasons': ['graph_captures>20'],
                'graph_captures_delta': 436,
                'effective_cpu_psi_pct': 0.05,
            }
            clean_h = {
                'dirty': False,
                'dirty_reasons': [],
                'graph_captures_delta': 0,
                'effective_cpu_psi_pct': 0.04,
            }
            sel_h = dirty_h if contam else clean_h
            attempts = [
                {
                    'attempt': k,
                    'aggregate_tok_s': val if k == sel else val * 0.99,
                    'prompt_sha256': psha,
                    'output_sha256': osha,
                    'window_health': sel_h if k == sel else dirty_h,
                }
                for k in range(sel + 1)
            ]
            windows.append(
                dict(
                    window=i + 1,
                    aggregate_tok_s=val,
                    contaminated=contam,
                    selected_attempt=sel,
                    window_health=sel_h,
                    prompt_sha256=psha,
                    output_sha256=osha,
                    attempts=attempts,
                )
            )
        rep = windows[used_idx[0]]
        return dict(
            c=metric_c,
            phase='levels',
            aggregate_tok_s=med_val,
            prompt_sha256='agg:' + ':'.join(s[3] for s in win_specs),
            output_sha256='agg:' + ':'.join(s[4] for s in win_specs),
            window_health=rep['window_health'],
            contaminated=band_contam,
            selected_attempt=rep['selected_attempt'],
            level_repeats=len(win_specs),
            level_summary=dict(
                total_windows=len(win_specs),
                clean_windows=len(clean_idx),
                dirty_windows=len(win_specs) - len(clean_idx),
                used_windows=used_idx,
                selected_window=used_idx[0],
                total_attempts=sum(len(w['attempts']) for w in windows),
            ),
            windows=windows,
        )

    headline_pt = make_point(specs)
    if pass1_specs is not None:
        sweep = {
            'decode_prompts': 'decode-fixed-v1',
            'passes': [
                {'pass': 1, 'points': [make_point(pass1_specs)], 'prefill': []},
                {'pass': 2, 'points': [headline_pt], 'prefill': []},
            ],
        }
    else:
        sweep = {'decode_prompts': 'decode-fixed-v1', 'points': [headline_pt], 'prefill': []}
    metric = f'sweep C{metric_c}'
    row = dict(
        card=card,
        arm=arm,
        repeat=repeat,
        status='pass',
        simulated=False,
        decode_prompts='decode-fixed-v1',
        prompt_identity={metric: headline_pt['prompt_sha256']},
        output_identity={metric: headline_pt['output_sha256']},
        **{metric: headline_pt['aggregate_tok_s']},
        sweep_windows=cards.sweep_window_rows(sweep),
    )
    cards.record_window_health(row, metric, headline_pt)
    return row


def test_summary_medians_paired_not_ratio_of_medians():
    rows = [
        dict(card='c', arm=arm, repeat=i, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
        for i, values in enumerate(((10, 20), (100, 110), (20, 40)), 1)
        for arm, v in zip(('base', 'candidate'), values)
    ]
    medians, paired = cards.summary_math(rows, ['base', 'candidate'])
    assert medians[0]['C1'] == 20 and medians[1]['C1'] == 40
    delta = next(p for p in paired if p['metric'] == 'C1')
    assert (delta['median_delta'], delta['median_percent'], delta['pairs']) == (10, 100, 3)
    rows[0]['simulated'] = True
    assert next(p for p in cards.summary_math(rows, ['base', 'candidate'])[1] if p['metric'] == 'C1')['pairs'] == 2


def test_summary_pairs_decode_metrics_only_on_matched_prompts_and_suppresses_unmatched_ratio(tmp_path):
    def row(arm, repeat, c1, identity):
        made = dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, C1=c1, **{'8K': 1000.0 + repeat})
        if identity:
            made.update(prompt_identity={'C1': identity}, decode_prompts='decode-fixed-v1')
        return made

    rows = [
        row('base', 1, 100.0, 'h'),
        row('cand', 1, 110.0, 'h'),
        row('base', 2, 100.0, None),
        row('cand', 2, 150.0, 'h'),
        row('base', 3, 100.0, None),
        row('cand', 3, 120.0, None),
    ]
    _medians, paired = cards.summary_math(rows, ['base', 'cand'], ('C1', '8K'))
    c1 = next(p for p in paired if p['metric'] == 'C1')
    assert c1['pairs'] == 1 and c1['unmatched_prompt_repeats'] == [2] and c1['unverifiable_prompt_repeats'] == [3]
    assert c1['median_percent'] == pytest.approx(10.0)
    other = next(p for p in paired if p['metric'] == '8K')
    assert other['pairs'] == 3 and 'unmatched_prompt_repeats' not in other

    # Changed prompt set is unmatched too, never a speed change.
    rows[1]['prompt_identity'] = {'C1': 'h2'}
    c1_diff = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1_diff['pairs'] == 0 and c1_diff['unmatched_prompt_repeats'] == [1, 2]

    # Table suppresses Ratio for unmatched decode prompts even when medians differ.
    unmatched_rows = [
        dict(card='c', arm='base', repeat=1, status='pass', simulated=False, C1=100.0, **{'8K': 1000.0}),
        dict(card='c', arm='cand', repeat=1, status='pass', simulated=False, C1=150.0, **{'8K': 1100.0},
             prompt_identity={'C1': 'h'}, decode_prompts='decode-fixed-v1'),
    ]
    cards.write_summary(tmp_path, unmatched_rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | C1 | 100 | 150 | unmatched |  | 0 |' in text and '| 1.5 |' not in text
    assert '| c | 8K | 1000 | 1100 | 1.1 | 10 | 1 |' in text


def test_symmetric_attempt_and_clean_window_subset_pairing(tmp_path):
    # Dirty-window retries pair only on matching attempt indices.
    retry_rows = [
        _retry_row('base', 1, [(0, 100.0)]),
        _retry_row('cand', 1, [(0, 99.0)]),
        _retry_row('base', 2, [(1, 104.0)]),
        _retry_row('cand', 2, [(0, 99.0)]),
        _retry_row('base', 3, [(1, 103.0)]),
        _retry_row('cand', 3, [(1, 102.0)]),
    ]
    c1 = next(p for p in cards.summary_math(retry_rows, ['base', 'cand'], ('sweep C1',))[1])
    assert c1['pairs'] == 2 and c1['asymmetric_retry_repeats'] == [2]
    assert c1['median_delta'] == pytest.approx(-1.0)

    base_w = _retry_row('base', 1, [(0, 100.0), (1, 130.0), (0, 102.0)])
    cand_w = _retry_row('cand', 1, [(0, 90.0), (0, 80.0), (0, 94.0)])
    a, b, win_info = cards.matched_attempt_pair(base_w, cand_w, 'sweep C1')
    assert (a, b) == (101.0, 92.0)
    assert [w['matched'] for w in win_info] == [True, False, True]

    # Asymmetric clean-window subsets intersect identical clean prompts and fail closed when disjoint.
    off = _k_window_row('off', 1, [(103.69, True, 0, 'p1', 'o1'), (108.03, True, 0, 'p2', 'o2'), (116.72, False, 0, 'p3', 'o3')])
    on = _k_window_row('on', 1, [(103.50, False, 0, 'p1', 'o1'), (107.84, False, 0, 'p2', 'o2'), (116.70, False, 0, 'p3', 'o3')])
    assert cards.matched_attempt_pair(off, on, 'sweep C8')[:2] == (pytest.approx(116.72), pytest.approx(116.70))
    cards.write_summary(tmp_path / 'subset', [off, on], {'off': {}, 'on': {}})
    c8 = next(p for p in json.loads((tmp_path / 'subset' / 'summary.json').read_text())['paired_deltas'] if p['metric'] == 'sweep C8')
    assert c8['pairs'] == 1 and c8['matched_ratio'] == pytest.approx(116.70 / 116.72)
    assert c8['clean_window_subsets']['1']['clean_intersection'] == [3]

    off_disjoint = _k_window_row('off', 1, [(100.0, False, 0, 'p1', 'o1'), (110.0, True, 0, 'p2', 'o2'), (120.0, True, 0, 'p3', 'o3')])
    on_disjoint = _k_window_row('on', 1, [(100.0, True, 0, 'p1', 'o1'), (110.0, False, 0, 'p2', 'o2'), (120.0, True, 0, 'p3', 'o3')])
    assert cards.matched_attempt_pair(off_disjoint, on_disjoint, 'sweep C8') == (None, None, [])
    c8_empty = next(p for p in cards.summary_math([off_disjoint, on_disjoint], ['off', 'on'], ('sweep C8',))[1])
    assert c8_empty['pairs'] == 0 and c8_empty['matched_ratio'] is None and c8_empty['empty_clean_window_repeats'] == [1]


def test_throttled_cells_excluded_from_medians_pairs_and_matched_ratio(tmp_path):
    capped = {
        'verdict': 'throttled',
        'throttle_s': 1.4,
        'fraction': 1.0,
        'reasons': ['sw_power_cap'],
        'sm_clock_mean_mhz': 1807.0,
        'power_limit_mean_w': 400.0,
    }

    def row(arm, repeat, c1, sweep, throttle=None):
        made = dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, C1=c1, **{'sweep C1': sweep},
                    prompt_identity={'C1': 'h', 'sweep C1': 's'})
        if throttle:
            made['throttle'] = throttle
        return made

    rows = [
        row('a', 1, 200.0, 207.8),
        row('b', 1, 202.0, 204.6),
        row('a', 2, 240.0, 155.4, {'sweep C1': capped}),
        row('b', 2, 238.0, 198.0),
        row('a', 3, 220.0, 200.0),
        row('b', 3, 222.0, 202.0, {'C1': {'verdict': 'clean'}}),
    ]
    medians, paired = cards.summary_math(rows, ['a', 'b'], ('C1', 'sweep C1'))
    a = next(m for m in medians if m['arm'] == 'a')
    assert a['sweep C1'] == pytest.approx(203.9) and a['throttled'] == {'sweep C1': 1}
    sweep = next(p for p in paired if p['metric'] == 'sweep C1')
    assert sweep['pairs'] == 2 and sweep['throttle_excluded_repeats'] == [2]
    cards.write_summary(tmp_path / 'throttled', rows, {'a': {}, 'b': {}})
    text = (tmp_path / 'throttled' / 'summary.md').read_text()
    assert '| c | sweep C1 | 203.9 | 202 | 0.9971 |' in text and '| 2 (+1 throttle-excluded) |' in text

    # Failed/simulated rows carrying throttle records never affect Ratio; passing throttled cells do.
    r_rows = [
        dict(card='c', arm=arm, repeat=r, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
        for arm, r, v in [('base', 1, 100.0), ('cand', 1, 90.0), ('base', 2, 200.0), ('cand', 2, 180.0)]
    ]
    r_rows.append(dict(card='c', arm='base', repeat=3, status='failed', simulated=False, C1=150.0,
                       prompt_identity={'C1': 'h'}, throttle={'C1': capped}))
    r_rows.append(dict(card='c', arm='cand', repeat=4, status='pass', simulated=True, C1=150.0,
                       prompt_identity={'C1': 'h'}, throttle={'C1': capped}))
    c1_clean = next(p for p in cards.summary_math(r_rows, ['base', 'cand'], ('C1',))[1])
    assert 'matched_ratio' not in c1_clean and 'throttle_excluded_repeats' not in c1_clean

    r_rows[2]['throttle'] = {'C1': capped}
    c1_cap = next(p for p in cards.summary_math(r_rows, ['base', 'cand'], ('C1',))[1])
    assert c1_cap['matched_ratio'] == pytest.approx(0.9) and c1_cap['pairs'] == 1
    r_rows[1]['throttle'] = {'C1': {'verdict': 'unknown'}}
    c1_none = next(p for p in cards.summary_math(r_rows, ['base', 'cand'], ('C1',))[1])
    assert c1_none['matched_ratio'] is None and c1_none['pairs'] == 0


@pytest.mark.parametrize('label', ['', ' (pre-PeerSwarm marker)'])
def test_inline_check_error_names_foreign_owner_from_traceback(label):
    import subprocess
    stderr = (
        'Traceback (most recent call last):\n'
        '  File "<string>", line 9, in <module>\n'
        f"    assert got==owner, 'foreign WIP owner{label} task='+str(got.get('task') if isinstance(got,dict) else got)\n"
        '           ^^^^^^^^^^\n'
        f'AssertionError: foreign WIP owner{label} task=other-task\n')
    error = subprocess.CalledProcessError(1, 'python3', stderr=stderr)
    message = str(cards.inline_check_error(error, 'raptor', 'owner', 'x'))
    assert 'owned by task other-task;' in message


def _kv_quality_pair(tmp_path, candidate_kv='i4m', *, control_kv='i8', family='mimo_v2',
                     candidate_edits=None):
    # Same control/arm settings and role receipts as a same-slot interleaved card.
    shared = dict(artifacts={'raptor': {'slot': 'slot', 'seal_sha256': 'same'}},
                  launcher={'repo': '/repo', 'commit': 'commit'}, binary='/runner',
                  probes={'fabric'}, planned_speculator='off')
    jobs, variants = [], {}
    for name, kv in [('ctl', control_kv), ('kv', candidate_kv)]:
        values = {'MODEL': 'checkpoint', 'GQA_KV_CACHE': kv}
        if name == 'kv':
            values.update(candidate_edits or {})
        variants['card', name] = dict(family=family, resolved_values=values)
        jobs.append(dict(shared, card='card', arm=name, repeat=1, simulated=False,
                         state=str(tmp_path / name), entry=dict(name=name, set=values, profile='smoke')))
    return jobs, variants


@pytest.mark.parametrize('format', ['i4', 'i4m', 'i8:i4m', 'fp8'])
def test_opt_in_kv_measurement_only_for_candidate(tmp_path, format):
    jobs, variants = _kv_quality_pair(tmp_path, candidate_kv=format)
    cards.mark_opt_in_kv_arms(jobs, variants, ['ctl', 'kv'])
    assert 'opt_in_kv_quality' not in jobs[0]
    assert jobs[1]['opt_in_kv_quality'] == {'control': 'ctl', 'formats': {'GQA_KV_CACHE': format}}


@pytest.mark.parametrize('case', ['no-change', 'default', 'default-alias', 'unknown-format', 'model',
                                  'core-view', 'other-option', 'other-artifacts', 'other-binary',
                                  'other-launcher', 'other-env', 'other-probes', 'unknown-family',
                                  'no-control', 'missing-seal'])
def test_opt_in_kv_does_not_relax_unrelated_cards(tmp_path, case):
    jobs, variants = _kv_quality_pair(tmp_path)
    a, b = jobs
    values = variants['card', 'kv']['resolved_values']
    if case == 'no-change':
        values['GQA_KV_CACHE'] = 'i8'
    elif case in ('default', 'default-alias'):
        variants['card', 'ctl']['resolved_values']['GQA_KV_CACHE'] = 'i4m'
        values['GQA_KV_CACHE'] = 'i8' if case == 'default' else 'i8:i8'
    elif case == 'unknown-format':
        values['GQA_KV_CACHE'] = 'unknown'
    elif case == 'model':
        values['MODEL'] = 'other-checkpoint'
    elif case == 'core-view':
        values['CORE_VIEW'] = 'k4-compact'
    elif case == 'other-option':
        values['SPECULATOR'] = 'mtp'
    elif case == 'other-artifacts':
        b['artifacts'] = {'raptor': {'slot': 'slot', 'seal_sha256': 'different'}}
    elif case == 'other-binary':
        b['binary'] = '/other'
    elif case == 'other-launcher':
        b['launcher'] = {'repo': '/repo', 'commit': 'different'}
    elif case == 'other-env':
        b['arm_env'] = {'CUTEAFD_DIAG_FOO': 'on'}
    elif case == 'other-probes':
        b['probes'] = {'fabric', 'memory'}
    elif case == 'unknown-family':
        variants['card', 'kv']['family'] = 'unknown'
    elif case == 'no-control':
        jobs = [b]
    elif case == 'missing-seal':
        a.pop('artifacts')
    cards.mark_opt_in_kv_arms(jobs, variants, ['ctl', 'kv'])
    assert all('opt_in_kv_quality' not in j for j in jobs)


def _write_quick_report(job, *, additional_failure=None, missing=0, nonfinite=0, outcome='done',
                        report_status='done', reasons=None, kl=0.03084115995949268, top1=0.9493464052287787):
    # Reduced report protocol fixture from job #8574's recorded MiMo i4m
    # generated-row quick-fidelity miss; no model/reference rows are re-created.
    dest = Path(job['state'])
    fidelity = dict(id='fidelity', status='fail',
                    summary=f'KL {kl:.3f} · top-1 {100 * top1:.1f}% · 1836 generated / 4096 total rows · 8 windows',
                    metrics=dict(kl=kl, top1=top1, positions=1836,
                                 missing=missing, run={'score': {'missing': missing, 'non_finite': nonfinite}},
                                 verdict={'pass': False, 'generated': {
                                     'kl': kl, 'top1': top1,
                                     'positions': 1836, 'missing': missing, 'non_finite': nonfinite},
                                     'reasons': reasons if reasons is not None else [
                                     'generated top-1 below strict tier bar 0.95',
                                     'generated KL above strict tier bar 0.03']}))
    checks = [fidelity, {'id': 'cache_exact', 'status': 'info'}, {'id': 'spec_lossless', 'status': 'pass'}]
    if additional_failure:
        checks.append({'id': additional_failure, 'status': 'fail', 'summary': 'check failed'})
    card = {'decode': [{'content': 'code', 'tok_s': 60.0}], 'prefill': {'tok_s': 1000.0}}
    cards.save(dest / 'reports' / 'run' / 'report.json',
               dict(status=report_status, server={'configuration': {'settings': [
                   {'name': 'speculator', 'source': 'resolved', 'value': 'off'}]}},
                    baseline={'quality': {'status': 'fail', 'checks': checks}, 'card': card}))
    cards.save(dest / 'smoke' / 'state.json', {job['entry']['name']: {'status': outcome}})


def test_opt_in_kv_report_preserves_missed_bar_and_card_metrics(tmp_path):
    jobs, variants = _kv_quality_pair(tmp_path)
    cards.mark_opt_in_kv_arms(jobs, variants, ['ctl', 'kv'])
    for job in jobs:
        _write_quick_report(job)
    ctl, kv = [cards.summarize_job(j, 0) for j in jobs]
    assert ctl['status'] == 'failed' and ctl['failure_kind'] == 'quality'
    assert kv['status'] == 'pass' and kv['exit_code'] == 0 and kv['quality'] == 'fail'
    assert kv['kl'] == 0.03084115995949268 and kv['top1'] == 0.9493464052287787
    assert json.loads((Path(jobs[1]['state']) / 'result.json').read_text()) == kv
    # A valid measured arm remains in the card medians and preserves the
    # failed-bar notation; unlike the strict failure it doesn't fail a run.
    assert cards.record_outcomes(tmp_path, [], {'kv': {}}, [kv]) == 0
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['medians'][0]['kl'] == kv['kl'] and summary['medians'][0]['top1'] == kv['top1']
    assert 'Opt-in KV Quality (measured, not gated)' in (tmp_path / 'summary.md').read_text()
    assert 'KL 0.031 · top-1 94.9%' in (tmp_path / 'summary.md').read_text()


@pytest.mark.parametrize('tier,top1_bar,kl_bar', [
    ('strict', 0.95, 0.03),
    ('3 to <6 bpw', 0.93, 0.05),
    ('<3 bpw', 0.90, 0.08),
])
def test_opt_in_kv_numeric_miss_accepts_all_rust_tier_names(tmp_path, tier, top1_bar, kl_bar):
    # Report-protocol test only: use scores below/above the selected tier
    # bar and the exact reason strings emitted by fidelity::verdict.
    jobs, variants = _kv_quality_pair(tmp_path, candidate_kv='i4m', control_kv='fp8', family='minimax_m3')
    cards.mark_opt_in_kv_arms(jobs, variants, ['ctl', 'kv'])
    job = jobs[1]
    top1, kl = top1_bar - .01, kl_bar + .01
    _write_quick_report(job, kl=kl, top1=top1, reasons=[
        f'generated top-1 below {tier} tier bar {top1_bar:.2f}',
        f'generated KL above {tier} tier bar {kl_bar:.2f}',
    ])
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass' and row['exit_code'] == 0
    assert row['quality'] == 'fail' and row['opt_in_kv_quality']
    assert row['kl'] == kl and row['top1'] == top1
    assert cards.record_outcomes(tmp_path, [], {'kv': {}}, [row]) == 0


@pytest.mark.parametrize('kwargs,rc', [
    ({'additional_failure': 'cache_exact'}, 0),
    ({'additional_failure': 'spec_lossless'}, 0),
    ({'missing': 1}, 0),
    ({'nonfinite': 1}, 0),
    ({'reasons': ['missing routed-expert precision/tier']}, 0),
    ({'reasons': ['generated KL above unresolved tier bar 0.00']}, 0),
    ({'reasons': ['generated KL above unknown tier bar 0.05']}, 0),
    ({'reasons': ['generated KL above mid tier bar 0.05']}, 0),
    ({'reasons': ['generated KL above 3 to <6 bpw tier bar 0.050']}, 0),
    ({'reasons': ['generated KL above <3 bpw tier bar 0.08 extra']}, 0),
    ({'reasons': ['generated KL above 3 to <6 bpw tier bar 0.05',
                  'missing routed-expert precision/tier']}, 0),
    ({'report_status': 'failed'}, 0),
    ({'outcome': 'failed'}, 0),
    ({}, 1),
])
def test_opt_in_kv_keeps_non_fidelity_and_incomplete_failures(tmp_path, kwargs, rc):
    jobs, variants = _kv_quality_pair(tmp_path)
    cards.mark_opt_in_kv_arms(jobs, variants, ['ctl', 'kv'])
    job = jobs[1]
    _write_quick_report(job, **kwargs)
    row = cards.summarize_job(job, rc)
    assert row['status'] == 'failed'
    assert cards.record_outcomes(tmp_path, [], {'kv': {}}, [row]) == 1


def test_opt_in_kv_multi_plane_and_draft_defaults(tmp_path):
    jobs, variants = _kv_quality_pair(tmp_path, candidate_kv='fp8',
                                       candidate_edits={'SWA_KV_CACHE': 'fp8'})
    variants['card', 'ctl']['resolved_values']['SWA_KV_CACHE'] = 'i8'
    cards.mark_opt_in_kv_arms(jobs, variants, ['ctl', 'kv'])
    assert jobs[1]['opt_in_kv_quality']['formats'] == {'GQA_KV_CACHE': 'fp8', 'SWA_KV_CACHE': 'fp8'}
    assert cards.opt_in_kv_format('step5', 'GQA_KV_CACHE', 'i8', 'off')
    assert not cards.opt_in_kv_format('mimo_v2', 'GQA_KV_CACHE', 'i8', 'off')
    assert not cards.opt_in_kv_format('kimi_k3', 'MLA_KV_CACHE', 'fp8:bf16', 'off')
    assert not cards.opt_in_kv_format('kimi_k3', 'DRAFT_KV_CACHE', 'i8', 'off')
    assert cards.opt_in_kv_format('kimi_k3', 'DRAFT_KV_CACHE', 'i8', 'dflash2')
    assert not cards.opt_in_kv_format('qwen3_5', 'DRAFT_KV_CACHE', 'bf16', 'mtp')
    assert cards.opt_in_kv_format('qwen3_5', 'DRAFT_KV_CACHE', 'fp8', 'mtp')


def _quick_skip_protocol(tmp_path):
    # Reduced report/log protocol from job #8575. Only measured counts,
    # hashes and progress records are retained; no model/reference fixture.
    jobs, variants = _kv_quality_pair(tmp_path, control_kv='fp8', family='minimax_m3')
    for job in jobs:
        job['planned_speculator'] = 'dspark'
    cards.mark_opt_in_kv_arms(jobs, variants, ['ctl', 'kv'])
    trace = [
        ('legacy', '2bf27f937b47bd3c', 2.5965710491311493, .357421875, 'ctx 512 rows'),
        ('a00', 'd9c10969a7db764c', 2.1587362103209915, .638671875, 'gen 68 rows'),
        ('a04', 'db33364d59e495c4', 1.8236428025918354, .671875, 'gen 71 rows'),
        ('a08', '62f013ff562e59a4', .0030022460385192855, .9921875, 'gen 512 rows'),
        ('a20', '8a2c19dca9796ca2', .015051818632359359, .958984375, 'gen 512 rows'),
        ('c00', 'a00eaa0238d78e0a', 1.0146421576905784, .75390625, 'ctx 512 rows'),
        ('d00', '669b734bd15a3e0d', .2992209982056226, .859375, 'gen 401 rows'),
        ('e00', 'd0a01e3af485aa70', .023104880963291545, .95703125, 'gen 512 rows'),
    ]
    def admission(h):
        return f'matched benchmark prompt engine="minimax_m3" prompt_token_hash={h}\n'
    prefix = admission('ed5c81c3cd6bb087') + admission('35bcc7673e02d48d') * 2
    suffix = admission('548bf9a3316e7fce') * 2 + admission('4b8884382f67c2be')
    logs = [
        prefix + ''.join(admission(h) + f'{window}: {progress}, top1 {top1*100:.2f}%, KL {kl:.6f}\n'
                         for window, h, kl, top1, progress in trace) + suffix,
        prefix + admission(trace[0][1]) + suffix,
    ]
    def score(positions, kl, top1):
        return dict(positions=positions, kl=kl, top1=top1, missing=0, non_finite=0)
    metrics = dict(
        dataset={'quick_subset': {'version': 'bench-v1', 'windows': list(cards.QUICK_WINDOWS)}},
        quick_subset='bench-v1:' + ','.join(cards.QUICK_WINDOWS),
        run={'score': score(4096, .9917465204467916, .773681640625)},
        verdict={'pass': True, 'generated': score(2076, .023709178914683937, .9571290944122867)},
        per_window={window: score(512, kl, top1) for window, _, kl, top1, _ in trace},
    )
    identity = dict(family='minimax_m3', model='MiniMaxAI/MiniMax-M3.1-Flash',
                    revision='54e4e69dfc452b1e94a426c24a4fdeeaa8e3ad5e')
    fidelities = [
        dict(id='fidelity', status='pass', metrics=metrics),
        dict(id='fidelity', status='fail', summary=cards.MINIMAX_BMS_SCORING_REFUSAL, metrics={}),
    ]
    reports = [dict(server=dict(identity), status='done', baseline={'quality': {
        'status': f['status'], 'checks': [f, {'id': 'spec_lossless', 'status': 'pass'}]}})
        for f in fidelities]
    return jobs, logs, reports


def _quick_skip_rows(jobs, logs, reports):
    rows = []
    for job, log, report in zip(jobs, logs, reports):
        Path(job['state']).mkdir(parents=True)
        hashes = cards.prompt_token_hashes(log)
        row = {k: job[k] for k in ('card', 'arm', 'repeat', 'state', 'artifacts', 'launcher')}
        row.update(status='pass', exit_code=0, nonce_seed='927474aea3ebc93c', served_speculator='dspark',
                   prompt_identity={'C1': 'b66cf4c225f25ed4d1e9f0a0078f72346a450d7e43038e8233a3adc8887eb0d0'},
                   all_prompt_token_hashes=hashes, prompt_token_hashes=sorted(hashes))
        if job['arm'] == 'kv':
            row.update(status='failed', exit_code=81, failure_kind='quality',
                       error='quality: fidelity: ' + cards.MINIMAX_BMS_SCORING_REFUSAL)
        cards.record_quick_quality_prompt_evidence(row, job, report, log)
        rows.append(row)
    return rows


@pytest.mark.parametrize('reverse', [False, True])
def test_matched_quality_refusal_keeps_control_and_records_only_proved_skips(tmp_path, reverse):
    rows = _quick_skip_rows(*_quick_skip_protocol(tmp_path))
    ctl, candidate = rows
    before = ctl['prompt_token_hashes'][:]
    cards.validate_matched_pairs(rows[::-1] if reverse else rows, ['ctl', 'kv'])
    assert ctl['status'] == 'pass' and ctl['exit_code'] == 0
    assert ctl['prompt_token_hashes'] == before  # never drop raw evidence
    assert candidate['status'] == 'failed' and candidate['exit_code'] == 81
    assert candidate['failure_kind'] == 'quality'
    receipt = candidate['quick_quality_pairing']
    assert [s['window'] for s in receipt['skipped']] == list(cards.QUICK_WINDOWS[1:])
    assert receipt['attempted_unscored']['window'] == 'legacy'
    assert receipt['common_prompt_token_hashes'] == candidate['prompt_token_hashes']
    assert receipt['reason'] == cards.MINIMAX_BMS_SCORING_REFUSAL
    assert json.loads((Path(candidate['state']) / 'result.json').read_text())['quick_quality_pairing'] == receipt


@pytest.mark.parametrize('case', [
    'no-opt-in', 'other-format', 'wrong-refusal', 'partial-score', 'candidate-progress',
    'other-quality-failure', 'incomplete-report', 'wrong-server', 'wrong-revision',
    'no-generated', 'nonfinite-score', 'incomplete-window', 'missing-window-progress',
    'reordered-windows', 'duplicate-fidelity-hash', 'missing-measured', 'extra-measured',
    'changed-measured', 'missing-attempt', 'wrong-attempt-boundary', 'wrong-prompt-identity',
    'wrong-artifacts', 'wrong-launcher', 'wrong-nonce', 'no-prompt-provenance',
    'malformed-trace', 'malformed-refusal', 'retry', 'waves',
])
def test_quick_quality_refusal_does_not_mask_other_pair_mismatches(tmp_path, case):
    jobs, logs, reports = _quick_skip_protocol(tmp_path)
    f0, f1 = (r['baseline']['quality']['checks'][0] for r in reports)
    if case == 'no-opt-in':
        jobs[1].pop('opt_in_kv_quality')
    elif case == 'other-format':
        jobs[1]['opt_in_kv_quality']['formats']['GQA_KV_CACHE'] = 'i4'
    elif case == 'wrong-refusal':
        f1['summary'] += ' unexpected failure'
    elif case == 'partial-score':
        f1['metrics']['positions'] = 512
    elif case == 'candidate-progress':
        logs[1] += 'legacy: ctx 512 rows, top1 35.74%, KL 2.596571\n'
    elif case == 'other-quality-failure':
        reports[1]['baseline']['quality']['checks'][1]['status'] = 'fail'
    elif case == 'incomplete-report':
        reports[1]['status'] = 'failed'
    elif case == 'wrong-server':
        reports[1]['server']['family'] = 'mimo_v2'
    elif case == 'wrong-revision':
        reports[1]['server']['revision'] = 'different'
    elif case == 'no-generated':
        f0['metrics']['verdict']['generated']['positions'] = 0
    elif case == 'nonfinite-score':
        f0['metrics']['run']['score']['kl'] = float('nan')
    elif case == 'incomplete-window':
        f0['metrics']['per_window']['a00']['missing'] = 1
    elif case == 'missing-window-progress':
        logs[0] = logs[0].replace('a00: gen', 'not-a-window: gen')
    elif case == 'reordered-windows':
        logs[0] = logs[0].replace('a00: gen', 'a08: gen', 1)
    elif case == 'duplicate-fidelity-hash':
        logs[0] += 'matched benchmark prompt prompt_token_hash=62f013ff562e59a4\n'
    elif case == 'missing-measured':
        logs[1] = logs[1].replace('matched benchmark prompt engine="minimax_m3" prompt_token_hash=ed5c81c3cd6bb087\n', '')
    elif case == 'extra-measured':
        logs[1] += 'matched benchmark prompt prompt_token_hash=ed5c81c3cd6bb087\n'
    elif case == 'changed-measured':
        logs[1] = logs[1].replace('ed5c81c3cd6bb087', 'c732bdea72a40e8c')
    elif case == 'missing-attempt':
        logs[1] = logs[1].replace('matched benchmark prompt engine="minimax_m3" prompt_token_hash=2bf27f937b47bd3c\n', '')
    elif case == 'wrong-attempt-boundary':
        # Same multiset, but the attempted quality admission is not at the
        # sequential panel boundary. Do not infer coverage from counts alone.
        logs[1] = logs[1].replace('35bcc7673e02d48d\nmatched benchmark prompt engine="minimax_m3" prompt_token_hash=2bf27f937b47bd3c',
                                  '2bf27f937b47bd3c\nmatched benchmark prompt engine="minimax_m3" prompt_token_hash=35bcc7673e02d48d')
    rows = _quick_skip_rows(jobs, logs, reports)
    ctl, candidate = rows
    if case == 'wrong-prompt-identity':
        candidate['prompt_identity'] = {'C1': 'different'}
    elif case == 'wrong-artifacts':
        candidate['artifacts'] = {'bad': 'seal'}
    elif case == 'wrong-launcher':
        candidate['launcher'] = {'repo': '/other'}
    elif case == 'wrong-nonce':
        candidate['nonce_seed'] = 'different'
    elif case == 'no-prompt-provenance':
        ctl.pop('prompt_identity')
        candidate.pop('prompt_identity')
    elif case == 'malformed-trace':
        ctl['quick_quality_trace'].pop('windows')
    elif case == 'malformed-refusal':
        candidate['quick_quality_refusal'].pop('reason')
    elif case == 'retry':
        candidate['retry_prompt_admissions'] = 1
    elif case == 'waves':
        candidate['measured_prompt_waves'] = [candidate['prompt_token_hashes']]
    cards.validate_matched_pairs(rows, ['ctl', 'kv'])
    assert ctl['status'] == 'failed' and ctl['exit_code'] == 81
    assert ctl['error'] == 'matched pair mismatched prompt token hashes'
    assert 'quick_quality_pairing' not in candidate


@pytest.mark.parametrize(('width', 'version'), [(1, 'distinct-v1'), (32, 'distinct-v1'), (64, 'distinct-v2')])
def test_scoped_concurrency_matches_only_timed_versioned_wave(width, version):
    # The wire protocol emits one prompt hash per admission: warm-up first,
    # then the equal-width timed wave. No measured model data is needed here.
    hashes = [f'{i:016x}' for i in range(2 * width)]
    log = '\n'.join(f'2026-12-01T00:00:00Z matched benchmark prompt prompt_token_hash={h}'
                    for h in hashes)
    window = dict(prelude_path='server-v1', start_unix_s=1796083199, end_unix_s=1796083201)
    point = dict(c=width, errors=0, prompts=version)
    report = dict(panels=[dict(id='concurrency', status='done', passes=[dict(points=[point])])])
    assert cards.measured_prompt_hashes(log, window, report) == ([hashes[width:]], hashes[:width])
    point['prompts'] = 'distinct-v1' if version == 'distinct-v2' else 'distinct-v2'
    with pytest.raises(ValueError, match='versioned distinct closed batch'):
        cards.measured_prompt_hashes(log, window, report)


# #550: CPU-only budget contracts. These are synthetic scheduling receipts,
# not numerical model fixtures or performance/qualification evidence.
def _budget_job(**entry):
    return dict(card='tiny', arm='a', repeat=1, simulated=False, probes={'fabric'},
                entry={'profile': 'panels:', 'set': {'MODEL_ID': 'model', 'MODEL_REVISION': 'revision'},
                       'gpus': [1], 'sparks': [], 'levels': [1, 8],
                       'timeout_s': 1500, 'run_timeout_s': 2400,
                       'sweep_tokens': 128, 'sweep_passes': 2,
                       'sweep_window': {'dirty_retries': 2}, **entry})


def _budget_report():
    return {'status': 'done', 'server': {'model': 'model', 'revision': 'revision',
                                        'hardware': {'gpus': [{'used': True}], 'sparks': []},
                                        'readiness_s': 30},
            'baseline': {'card': {'decode': [{'content': 'code', 'tok_s': 80}],
                                   'concurrency': [{'width': 8, 'aggregate_tok_s': 400}]}}}


def test_serving_budget_short_plain_sweep_uses_measured_startup_and_rates():
    job = _budget_job()
    report = _budget_report()
    budget = cards.turn_budget([job] * 6, reports=[('receipt', report)])
    # All six launches; two passes, one warm wave + three timed attempts.
    run_s = 6 * (2 + 128 / 80) + 2 * (15 + 4 * (4 + 128 / 80 + 1024 / 400))
    expected = 30 + run_s + 45
    assert budget['jobs'][0]['expected_s'] == pytest.approx(expected)
    assert budget['max_run_s'] == 6 * (math.ceil(1.5 * expected) + 75)
    assert budget['max_run_s'] < budget['worst_case_s'] / 10
    assert budget['jobs'][0]['source'] == 'receipt'


def test_serving_budget_retries_and_passes_scale_measured_work_not_startup():
    report = _budget_report()
    clean = _budget_job(sweep_passes=1, sweep_window={'dirty_retries': 0})
    repeated = _budget_job(sweep_window={'dirty_retries': 2, 'level_repeats': 2})
    clean_s = cards.sweep_job_estimate(clean, report)
    repeated_s = cards.sweep_job_estimate(repeated, report)
    assert repeated_s > clean_s
    assert repeated_s - clean_s == pytest.approx(15 + 12 * (4 + 128/80 + 1024/400))
    # The hard timeout formula still reserves the full worst case.
    assert cards.job_max_run(repeated) > cards.job_max_run(clean)


@pytest.mark.parametrize('entry', [
    {'sweep_tokens': 0}, {'prefill_lengths': [131072]}, {'sweep_verify': {'shapes': ['4x8']}},
    {'profile': 'full'}, {'panel_config': {'concurrency': {'sustained': True}}},
    {'window': {'open': {'timeout_s': 300}}}, {'observer': {'timeout_s': 7200}},
    {'precheck': {'argv': ['custom'], 'timeout_s': 180}},
    {'set': {'MODEL_ID': 'model', 'MODEL_REVISION': 'revision', 'PROFILE': 'nsys'}},
])
def test_serving_budget_unknown_workloads_fall_back(entry):
    job = _budget_job(**entry)
    budget = cards.turn_budget([job], reports=[('receipt', _budget_report())])
    assert budget['max_run_s'] == min(cards.DEFAULT_TURN_CAP_S, budget['worst_case_s'])
    assert budget['jobs'][0]['source'] == 'worst-case fallback'


@pytest.mark.parametrize('mutation', ['revision', 'topology', 'incomplete', 'nan', 'missing', 'wrong-type', 'view', 'null'])
def test_serving_budget_bad_receipts_fall_back(mutation):
    report = _budget_report()
    if mutation == 'revision':
        report['server']['revision'] = 'wrong'
    elif mutation == 'topology':
        report['server']['hardware']['sparks'] = [{}]
    elif mutation == 'incomplete':
        report['status'] = 'failed'
    elif mutation == 'nan':
        report['server']['readiness_s'] = float('nan')
    elif mutation == 'null':
        report = None
    elif mutation == 'view':
        report['server']['configuration'] = {'settings': [{'name': 'core-view', 'value': 'k8-compact'}]}
    elif mutation == 'wrong-type':
        report['server'] = None
    else:
        del report['baseline']
    budget = cards.turn_budget([_budget_job()], reports=[('bad', report)])
    assert budget == cards.turn_budget([_budget_job()])
    assert budget['jobs'][0]['source'] == 'planned decode sweep'


def test_serving_budget_unpublished_smoke_sweeps():
    # #678, four launches with two passes each and no published card.
    levels = [1, 4, 8, 16, 32, 48, 64]
    job = _budget_job(profile='smoke', levels=levels, timeout_s=2400, run_timeout_s=3600)
    del job['entry']['sweep_tokens']
    budget = cards.turn_budget([job] * 4)
    wave = sum(2 + 192 * math.sqrt(width) / 20 for width in levels)
    # Cold startup, smoke panels, six prelude requests, one warm wave and
    # up to three timed attempts per level per pass, then collection.
    expected = 180 + 600 + 6 * (2 + 192 / 20) + 2 * (15 + 4 * wave) + 45
    assert budget['jobs'][0]['expected_s'] == pytest.approx(expected)
    assert budget['uncapped_s'] == 4 * (math.ceil(1.5 * expected) + 75)
    assert budget['max_run_s'] == min(14400, budget['uncapped_s'])
    assert cards.turn_budget([job])['max_run_s'] == budget['uncapped_s'] // 4


def test_smoke_sweep_budgets_real_kimi_panels_once():
    path = ROOT / ('benchmarks/kimi_k3/2026-12-05-smoke-kimi-k3-1-pro-exl3-k2-mc-'
                   '1rtx-6spark-kimi-k31-mc-k8-compact-min/report.json')
    report = json.loads(path.read_text())
    server = report['server']
    values = dict(MODEL_ID=server['model'], MODEL_REVISION=server['revision'], CORE_VIEW='k8-compact')
    job = _budget_job(profile='smoke', levels=[1], sweep_tokens=16, sweep_passes=1,
                      sweep_window={}, set=values, sparks=server['hardware']['sparks'])
    baseline = report['baseline']['seconds']
    prefix = next(p['seconds'] for p in report['panels'] if p['id'] == 'shared_prefix')
    budget = cards.turn_budget([job], reports=[(str(path), report)])
    assert budget['jobs'][0]['source'] == str(path)
    assert budget['max_run_s'] > server['readiness_s'] + baseline + prefix
    for passes in (1, 2):
        job['entry'].update(sweep_passes=passes, profile='panels:', baseline=False)
        sweep = cards.sweep_job_estimate(job, report)
        job['entry']['profile'] = 'smoke'
        assert cards.sweep_job_estimate(job, report) == pytest.approx(sweep + prefix)
        assert cards.smoke_panel_seconds(job['entry'], None) == 280
        job['entry']['baseline'] = True
        assert cards.sweep_job_estimate(job, report) == pytest.approx(sweep + baseline + prefix)


def test_smoke_panel_missing_or_invalid_seconds():
    report = _budget_report()
    report['baseline']['seconds'] = 45
    report['panels'] = [{'id': 'shared_prefix', 'status': 'done', 'seconds': float('nan')}]
    assert cards.smoke_panel_seconds({'profile': 'smoke'}, report) == 45 + 280
    report['baseline']['seconds'] = None
    report['panels'][0]['seconds'] = 30
    assert cards.smoke_panel_seconds({'profile': 'smoke'}, report) == 320 + 30


def test_serving_budget_caps_whole_turn_including_unmodelled_work():
    jobs = [_budget_job(profile='full')] * 4
    budget = cards.turn_budget(jobs)
    assert budget['uncapped_s'] == budget['worst_case_s'] > budget['max_run_s'] == 14400
    assert cards.turn_budget(jobs, override=20000)['max_run_s'] == 20000
    assert cards.turn_budget([])['max_run_s'] == 0


def test_serving_budget_prefers_explicit_expected_and_caps_estimates():
    job = _budget_job(prefill_lengths=[131072], prefill_purge={'timeout_s': 300})
    budget = cards.turn_budget([job] * 4, expected={'tiny': 180})
    assert budget['max_run_s'] == 4 * (270 + 75)
    assert budget['jobs'][0]['source'] == 'explicit per-launch estimate'
    capped = cards.turn_budget([job], expected={'tiny': 99999})
    assert capped['uncapped_s'] == capped['worst_case_s']
    assert capped['max_run_s'] == cards.DEFAULT_TURN_CAP_S
    # Manual whole-turn limits are literal, not multiplied by number of arms.
    assert cards.turn_budget([job] * 4, override=600)['max_run_s'] == 600
    assert cards.turn_budget([job], override=999999)['max_run_s'] == 999999
    assert cards.turn_budget([], override=600)['max_run_s'] == 0


def test_serving_budget_long_known_work_and_unknown_arm():
    report = _budget_report()
    long_job = _budget_job(sweep_tokens=8192, levels=[1, 8, 64], sweep_passes=20)
    short_job = _budget_job()
    unknown = _budget_job(gpus=[0, 1])
    known = cards.turn_budget([long_job, short_job], reports=[('r', report)])
    assert known['jobs'][0]['max_run_s'] > known['jobs'][1]['max_run_s']
    mixed = cards.turn_budget([long_job, unknown], reports=[('r', report)])
    assert mixed['jobs'][1]['source'] == 'planned decode sweep'
    assert mixed['jobs'][1]['expected_s'] == cards.sweep_job_estimate(unknown)
    assert mixed['max_run_s'] <= mixed['worst_case_s']


@pytest.mark.parametrize('bad', [0, -1, 1.5, True, cards.MAX_TURN_S + 1])
def test_serving_budget_rejects_invalid_override(bad):
    with pytest.raises(ValueError, match='--max-run'):
        cards.turn_budget([_budget_job()], override=bad)


@pytest.mark.parametrize('bad', [['tiny=0'], ['missing=1'], ['tiny=1.5'], ['tiny'], ['tiny=2', 'tiny=3']])
def test_expected_job_validation(bad):
    with pytest.raises(ValueError, match='--expected-job'):
        cards.expected_job_seconds(bad, ['tiny'])


def test_serving_turn_passes_identical_fixed_budget_and_refuses_enclosing_override(monkeypatch):
    from contextlib import contextmanager
    seen = []
    @contextmanager
    def fake_hold(locks, wait, owner, **kwargs):
        seen.append((locks, kwargs['max_run']))
        yield

    monkeypatch.setattr(cards.hwlock, 'hold', fake_hold)
    job = _budget_job()
    budget = cards.turn_budget([job], override=300)
    env = {}
    with cards.serving_turn([job], env, 30, budget):
        assert env['CUTEAFD_HW_LOCKS_HELD'] == 'gpu1'
    assert seen == [(['gpu1'], budget['max_run_s'])]
    with pytest.raises(ValueError, match='enclosing lease'):
        with cards.serving_turn([job], {'CUTEAFD_HW_LOCKS_HELD': 'gpu1'}, 30, budget):
            pytest.fail('must refuse ineffective override')
    assert len(seen) == 1


def test_current_card_reports_skips_missing_files_and_noncurrent_cells(tmp_path):
    benchmarks = tmp_path / 'benchmarks'
    card_dir = benchmarks / 'card'
    card_dir.mkdir(parents=True)
    report = _budget_report()
    (card_dir / 'report.json').write_text(json.dumps(report))
    (benchmarks / 'current-matrix.json').write_text(json.dumps({'cells': [
        {'1rtx': {'status': 'current', 'report': 'benchmarks/missing'},
         '2rtx': {'status': 'retired', 'report': 'benchmarks/card'}},
        {'checkpoint': 'model', '1rtx': {'status': 'current', 'report': 'benchmarks/card'}}
    ]}))
    assert list(cards.current_card_reports(tmp_path)) == [('benchmarks/card/report.json', report)]
    assert list(cards.current_card_reports(tmp_path, models={'model'})) == [('benchmarks/card/report.json', report)]
    assert list(cards.current_card_reports(tmp_path, models={'other'})) == []
    (benchmarks / 'current-matrix.json').write_text('invalid')
    assert list(cards.current_card_reports(tmp_path)) == []


# #624: Right-sized perf A/Bs (1-pair default, per-repeat notifications, guarded --early-stop).
def _ab_row(arm, repeat, *, card='c', c1=100.0, c8=None, prefill_8k=None, status='pass',
            simulated=False, prompt_sha='p1', output_sha='o1', trace=None, stage_timings_us=None,
            verify_shapes=None, throttle=None, window_health=None, ab_verdict='eligible',
            extra_metrics=None):
    row = dict(
        card=card, arm=arm, repeat=repeat, status=status, simulated=simulated,
        ab_verdict=ab_verdict,
        prompt_identity={}, output_identity={},
    )
    if c1 is not None:
        row['C1'] = c1
        if prompt_sha is not None:
            row['prompt_identity']['C1'] = prompt_sha
        if output_sha is not None:
            row['output_identity']['C1'] = output_sha
    if c8 is not None:
        row['C8'] = c8
        if prompt_sha is not None:
            row['prompt_identity']['C8'] = prompt_sha + '-c8'
        if output_sha is not None:
            row['output_identity']['C8'] = output_sha + '-c8'
    if prefill_8k is not None:
        row['8K'] = prefill_8k
    if extra_metrics:
        for k, v in extra_metrics.items():
            row[k] = v
            if cards.decode_metric(k):
                if prompt_sha is not None:
                    row['prompt_identity'][k] = f'{prompt_sha}-{k}'
                if output_sha is not None:
                    row['output_identity'][k] = f'{output_sha}-{k}'
    if trace is not None:
        row['trace'] = trace
    if stage_timings_us is not None:
        row['stage_timings_us'] = stage_timings_us
    if verify_shapes is not None:
        row['verify_shapes'] = verify_shapes
    if throttle is not None:
        row['throttle'] = throttle
    if window_health is not None:
        row['window_health'] = window_health
    return row


def _make_fake_kit(tmp_path, *, entry_extra=None, defaults_extra=None, matrix_extra=None, kit_name='kit'):
    kit = tmp_path / kit_name
    (kit / 'cfg').mkdir(parents=True, exist_ok=True)
    cfg = kit / 'cfg' / 'tiny.config'
    cfg.write_text('MODEL_ID=org/model\nMODEL_REVISION=rev1\nSPARK_COUNT=0\nGPU_IDS=1\n')
    entry = {
        'name': 'tiny-card',
        'family': 'qwen4',
        'config': 'cfg/tiny.config',
        'gpus': [1],
        'sparks': [],
        'profile': 'smoke',
        'set': {},
        'timeout_s': 600,
        'run_timeout_s': 600,
    }
    if entry_extra:
        entry.update(entry_extra)
    matrix = {'entries': [entry]}
    if defaults_extra:
        matrix['defaults'] = dict(defaults_extra)
    if matrix_extra:
        matrix.update(matrix_extra)
    (kit / 'matrix-tiny.json').write_text(json.dumps(matrix))
    return kit


def _assert_markdown_tables_aligned(md_text):
    """Assert every markdown table block has identical unescaped pipe-column counts across
    its header, separator, and data rows; return the list of parsed tables."""
    import re as _re
    lines = md_text.splitlines()
    tables = []
    i = 0
    while i < len(lines):
        if lines[i].startswith('|'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                block.append(lines[i])
                i += 1
            if len(block) >= 2 and '---' in block[1]:
                col_counts = []
                for row_line in block:
                    assert row_line.endswith('|'), f'unterminated markdown row: {row_line!r}'
                    # Split on unescaped pipes; outer leading/trailing pipes leave empty ends.
                    parts = _re.split(r'(?<!\\)\|', row_line)
                    assert parts[0] == '' and parts[-1] == '', f'malformed markdown row: {row_line!r}'
                    col_counts.append(len(parts) - 2)
                assert len(set(col_counts)) == 1, (
                    f'mismatched markdown table column counts {col_counts} in:\n' + '\n'.join(block)
                )
                tables.append((col_counts[0], block))
        else:
            i += 1
    return tables


def _patch_main_for_cli(monkeypatch, tmp_path, *, execute_outcomes=None):
    """Minimal CPU-only patches so `cards.main()` runs dry-run or mocked-execution loops."""
    from contextlib import contextmanager
    import subprocess as _sp

    kit = _make_fake_kit(tmp_path)
    fake_repo = tmp_path / 'repo'
    fake_repo.mkdir(exist_ok=True)
    monkeypatch.setattr(cards, 'check_launcher_submodules', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'build_arms', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'adopt_roots', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'dry_run_deployments', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'requested_panels', lambda *a, **kw: {'baseline'})
    monkeypatch.setattr(cards, 'binary_supports', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'install_stop_handlers', lambda: None)
    monkeypatch.setattr(cards, 'current_card_reports', lambda *a, **kw: [])
    monkeypatch.setattr(cards, 'panel_binary', lambda *a, **kw: '/fake/cuteafd')
    monkeypatch.setattr(cards, 'resolve_binary', lambda *a, **kw: '/fake/cuteafd')

    def fake_resolve_launchers(arms, *a, **kw):
        for arm in arms.values():
            arm['repo'] = str(fake_repo)
            arm['repo_commit'] = 'deadbeef'
    monkeypatch.setattr(cards, 'resolve_launchers', fake_resolve_launchers)
    monkeypatch.setattr(cards, 'slot_needs', lambda card: {})
    monkeypatch.setattr(cards, 'preflight_job', lambda job, arm: {'raptor': {'slot': arm['slot'], 'seal_sha256': 's-' + arm['slot']}})
    monkeypatch.setattr(cards, 'assert_absent', lambda job: None)

    @contextmanager
    def fake_turn(jobs, env, wait, budget):
        yield
    monkeypatch.setattr(cards, 'serving_turn', fake_turn)

    executed = []
    if execute_outcomes is not None:
        def fake_detached(cmd, log, exit_file, env):
            exit_file.write_text('0\n')
            return object()
        monkeypatch.setattr(cards, 'detached', fake_detached)
        monkeypatch.setattr(cards, 'wait_detached', lambda proc: 0)

        def fake_summarize(job, code):
            executed.append((job['repeat'], job['arm'], job['card']))
            row = execute_outcomes(job)
            cards.save(Path(job['state']) / 'result.json', row)
            return row
        monkeypatch.setattr(cards, 'summarize_job', fake_summarize)

    mail_calls = []
    def fake_send_run(cmd, **kwargs):
        body_idx = cmd.index('--body-file') + 1
        body_text = Path(cmd[body_idx]).read_text()
        mail_calls.append(dict(cmd=list(cmd), body=body_text))
        return _sp.CompletedProcess(cmd, 0, stdout='ok', stderr='')
    return kit, executed, mail_calls, fake_send_run


@pytest.mark.parametrize('dry_run, override', [(True, None), (False, None), (True, 20000), (False, 20000)])
def test_turn_cap_warning_and_timeout_guidance(tmp_path, monkeypatch, capsys, dry_run, override):
    from contextlib import contextmanager
    import sys
    kit, _, _, _ = _patch_main_for_cli(monkeypatch, tmp_path)
    monkeypatch.setattr(cards.hwlock, 'OVERRAN', [False])

    @contextmanager
    def expire(*args):
        cards.hwlock.OVERRAN[0] = True
        raise cards.hwlock.Cancelled()
        yield

    monkeypatch.setattr(cards, 'serving_turn', expire)
    state = tmp_path / 'cap'
    argv = ['wip-cards', '--kit', str(kit), '--cards', 'tiny-card', '--state', str(state),
            '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB', '--interleave', '--repeats', '5',
            '--expected-job', 'tiny-card=1200']
    if dry_run:
        argv.append('--dry-run')
    if override:
        argv.extend(['--max-run', str(override)])
    monkeypatch.setattr(sys, 'argv', argv)
    assert cards.cli() == (0 if dry_run else 124)
    err = capsys.readouterr().err
    budget = json.loads((state / 'plan.json').read_text())['serving_budget']
    assert budget['uncapped_s'] == 18750
    assert err.count('WARNING default cap truncates') == (0 if override else 1 if dry_run else 2)
    if not override:
        assert '--expected-job' in err and '--max-run 18750' in err
    if not dry_run:
        assert '--resume' in err and 'split the turn' in err


def test_interleave_defaults_to_one_repeat_and_explicit_repeats_still_works(tmp_path, monkeypatch):
    import sys as _sys
    kit, _, _, _ = _patch_main_for_cli(monkeypatch, tmp_path)

    # Default --interleave (no --repeats) -> 1 repeat (2 launches).
    state1 = tmp_path / 'run-default'
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave', '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--state', str(state1), '--dry-run',
    ])
    assert cards.main() == 0
    plan1 = json.loads((state1 / 'plan.json').read_text())
    assert plan1['repeats'] == 1
    assert len(plan1['jobs']) == 2
    assert [(j['repeat'], j['arm']) for j in plan1['jobs']] == [(1, 'off'), (1, 'on')]

    # Explicit --repeats 3 -> 3 repeats (6 alternating launches).
    state3 = tmp_path / 'run-r3'
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--state', str(state3), '--dry-run',
    ])
    assert cards.main() == 0
    plan3 = json.loads((state3 / 'plan.json').read_text())
    assert plan3['repeats'] == 3
    assert len(plan3['jobs']) == 6
    assert [(j['repeat'], j['arm']) for j in plan3['jobs']] == [
        (1, 'off'), (1, 'on'), (2, 'on'), (2, 'off'), (3, 'off'), (3, 'on'),
    ]

    # --adaptive-bar without --repeats still plans up to 3 pairs.
    state_ad = tmp_path / 'run-adaptive'
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave', '--matched-prompts', '--adaptive-bar', '0.98', '--levels', '1,8',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--state', str(state_ad), '--dry-run',
    ])
    assert cards.main() == 0
    plan_ad = json.loads((state_ad / 'plan.json').read_text())
    assert plan_ad['repeats'] == 3 and plan_ad['max_pairs'] == 3
    assert len(plan_ad['jobs']) == 6


@pytest.mark.parametrize('bad_args', [
    ['--matrix', '--early-stop', '--arm', 'a=i1:s1', '--arm', 'b=i2:s2'],
    ['--interleave', '--early-stop', '--arm', 'a=i1:s1', '--arm', 'b=i2:s2'],
    ['--interleave', '--repeats', '1', '--early-stop', '--arm', 'a=i1:s1', '--arm', 'b=i2:s2'],
    ['--interleave', '--repeats', '3', '--early-stop',
     '--arm-release', 'a=i1:v7-rc1', '--arm-release', 'b=i2:v7-rc2'],
    ['--interleave', '--early-stop', '--adaptive-bar', '0.98', '--matched-prompts', '--levels', '1,8',
     '--arm', 'a=i1:s1', '--arm', 'b=i2:s2'],
    ['--interleave', '--notify-item', 'not-an-id', '--arm', 'a=i1:s1', '--arm', 'b=i2:s2'],
    ['--interleave', '--primary-metric', '', '--arm', 'a=i1:s1', '--arm', 'b=i2:s2'],
])
def test_early_stop_and_notify_cli_validation(monkeypatch, bad_args):
    import sys as _sys
    monkeypatch.setattr(_sys, 'argv', ['wip-cards', *bad_args])
    with pytest.raises(SystemExit) as exc:
        cards.main()
    assert exc.value.code == 2


@pytest.mark.parametrize('kit_kwargs', [
    {'entry_extra': {'published': True}},
    {'entry_extra': {'profile_published': True}},
    {'defaults_extra': {'published': True}},
    {'matrix_extra': {'published': True}},
])
def test_early_stop_rejected_on_published_card_metadata_and_release_only_runs(tmp_path, monkeypatch, capsys, kit_kwargs):
    import sys as _sys
    _patch_main_for_cli(monkeypatch, tmp_path)
    pub_kit = _make_fake_kit(tmp_path, kit_name='pub-kit', **kit_kwargs)

    # Published / profile_published metadata fails closed even in --dry-run.
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(pub_kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3', '--early-stop',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--state', str(tmp_path / 'pub-state'), '--dry-run',
    ])
    with pytest.raises(SystemExit) as exc:
        cards.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert 'published' in err and 'tiny-card' in err

    # Release-only (--arm-release on all arms) also fails closed.
    plain_kit = _make_fake_kit(tmp_path, kit_name='plain-kit')
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(plain_kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3', '--early-stop',
        '--arm-release', 'rc1=inst1:v7-rc1', '--arm-release', 'rc2=inst2:v7-rc2',
        '--state', str(tmp_path / 'rel-only-state'), '--dry-run',
    ])
    with pytest.raises(SystemExit) as exc_rel:
        cards.main()
    assert exc_rel.value.code == 2
    assert 'release-only' in capsys.readouterr().err

    # Mixed WIP candidate vs release baseline on a non-published card remains allowed.
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(plain_kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3', '--early-stop',
        '--arm-release', 'base=inst1:v7.0.0', '--arm', 'cand=inst2:slotB',
        '--state', str(tmp_path / 'mixed-state'), '--dry-run',
    ])
    assert cards.main() == 0


def test_repeat_summary_and_notification_formatting_clean_text_diff_confounded_aa_and_timers():
    # Clean win with A/A arm + trace & kernel timers across repeats 1..2.
    rows = [
        _ab_row('off', 1, c1=100.0, c8=500.0,
                trace={'draft_ms_median': 6.47, 'verify_ms_median': 12.0, 'cycle_ms_median': 18.5},
                stage_timings_us={'draft': {'samples': 10, 'median': 6470.0, 'max': 7000.0}}),
        _ab_row('on', 1, c1=108.2, c8=530.0,
                trace={'draft_ms_median': 4.84, 'verify_ms_median': 12.0, 'cycle_ms_median': 16.9},
                stage_timings_us={'draft': {'samples': 10, 'median': 4840.0, 'max': 5200.0}}),
        _ab_row('aa', 1, c1=100.3, c8=501.0,
                trace={'draft_ms_median': 6.48, 'verify_ms_median': 12.0, 'cycle_ms_median': 18.5}),
        _ab_row('off', 2, c1=100.0, c8=500.0,
                trace={'draft_ms_median': 6.46, 'verify_ms_median': 12.1, 'cycle_ms_median': 18.6},
                stage_timings_us={'draft': {'samples': 10, 'median': 6460.0, 'max': 7000.0}}),
        _ab_row('on', 2, c1=108.0, c8=528.0,
                trace={'draft_ms_median': 4.85, 'verify_ms_median': 12.0, 'cycle_ms_median': 16.9},
                stage_timings_us={'draft': {'samples': 10, 'median': 4850.0, 'max': 5200.0}}),
        _ab_row('aa', 2, c1=99.8, c8=499.0,
                trace={'draft_ms_median': 6.46, 'verify_ms_median': 12.1, 'cycle_ms_median': 18.6}),
    ]
    summary = cards.build_repeat_summary(rows, ['off', 'on', 'aa'], 2, 3, elapsed_s=600.0, eta_s=300.0)
    assert summary['text_diff'] == []
    assert summary['confounded'] == []
    assert summary['aa_spread'][('c', 'C1')] == pytest.approx(0.5)
    assert summary['treatment_pairs'] == [('on', 'off')]
    assert summary['aa_pairs'] == [('aa', 'off')]
    subj, body, prio = cards.format_repeat_notification('ergo-ab', summary)
    assert prio is None
    assert 'wip-cards ergo-ab: r2/3' in subj
    assert 'TEXT-DIFF' not in subj and 'CONFOUNDED' not in subj
    assert 'Elapsed: 10m 00s | Remaining ETA: 5m 00s' in body
    assert '## Observed A/A Spread' in body
    assert '## Trace / Kernel Timer Medians' in body
    assert 'trace draft_ms' in body and 'stage draft' in body
    assert '+8.00%' in body and '+8.10%' in body

    # TEXT-DIFF flag on repeat 1.
    diff_rows = [
        _ab_row('off', 1, c1=100.0, output_sha='out-a'),
        _ab_row('on', 1, c1=108.0, output_sha='out-b'),
    ]
    diff_summary = cards.build_repeat_summary(diff_rows, ['off', 'on'], 1, 3, elapsed_s=120.0, eta_s=240.0)
    assert len(diff_summary['text_diff']) == 1
    subj_td, body_td, prio_td = cards.format_repeat_notification('td-ab', diff_summary)
    assert '[TEXT-DIFF]' in subj_td and prio_td == 'high'
    assert '**TEXT-DIFF**' in body_td and 'not like for like' in body_td.lower()

    # CONFOUNDED flag (throttle + failed arm) on repeat 1.
    conf_rows = [
        _ab_row('off', 1, c1=100.0, throttle={'C1': {'verdict': 'throttled', 'reasons': ['sw_power_cap']}}),
        _ab_row('on', 1, c1=108.0),
    ]
    conf_summary = cards.build_repeat_summary(conf_rows, ['off', 'on'], 1, 3, elapsed_s=90.0, eta_s=180.0)
    assert any(c['kind'] == 'throttle_excluded_repeats' for c in conf_summary['confounded'])
    subj_cf, body_cf, prio_cf = cards.format_repeat_notification('cf-ab', conf_summary)
    assert '[CONFOUNDED]' in subj_cf and prio_cf == 'high'
    assert '**CONFOUNDED**' in body_cf and 'throttle_excluded_repeats' in body_cf


def test_send_repeat_notification_nonfatal_on_failure_and_missing_binary(tmp_path, capsys):
    import subprocess as _sp

    # Non-zero exit logs a warning and returns False without raising.
    def failing_run(cmd, **kwargs):
        return _sp.CompletedProcess(cmd, 1, stdout='', stderr='db locked')
    ok = cards.send_repeat_notification(
        'agy', 'wip-cards t: r1/3', 'body text',
        notify_item='624', state=tmp_path, repeat=1, run_fn=failing_run,
    )
    assert ok is False
    assert 'warning: repeat notification mail failed (rc=1)' in capsys.readouterr().err
    assert (tmp_path / 'repeat-1-notify.md').read_text() == 'body text'

    # Missing peerswarm binary (FileNotFoundError) logs warning and returns False.
    def missing_run(cmd, **kwargs):
        raise FileNotFoundError('peerswarm not found')
    ok2 = cards.send_repeat_notification(
        'agy', 'wip-cards t: r2/3', 'body 2', state=tmp_path, repeat=2, run_fn=missing_run,
    )
    assert ok2 is False
    assert 'peerswarm not found' in capsys.readouterr().err

    # Empty notify_peer does nothing and returns False.
    called = []
    assert cards.send_repeat_notification(None, 'subj', 'body', run_fn=lambda *a, **kw: called.append(a)) is False
    assert called == []


def test_summarize_job_extracts_trace_medians_from_speculation_trace(tmp_path):
    dest = tmp_path / 'job'
    (dest / 'smoke').mkdir(parents=True)
    trace_file = dest / 'speculation-trace.jsonl'
    trace_file.write_text('\n'.join([
        json.dumps({'depths': [3], 'draft_ms': 4.80, 'verify_ms': 11.2, 'cycle_ms': 16.0}),
        json.dumps({'depths': [4], 'draft_ms': 4.90, 'verify_ms': 11.4, 'cycle_ms': 16.3}),
        json.dumps({'depths': [3], 'draft_ms': 4.84, 'verify_ms': 11.3, 'cycle_ms': 16.14}),
        json.dumps({'type': 'draft_round', 'draft_us': 99000, 'verify_us': 99000, 'round_us': 198000, 'requests': [{'proposed': 3}]}),
    ]) + '\n')
    job = dict(
        card='c', arm='on', repeat=1, simulated=False, state=str(dest), trace=True,
        planned_speculator='dflash2',
        entry=dict(name='on', profile='panels:', baseline=False, set={'SPECULATION_TRACE': str(trace_file), 'SPECULATOR': 'dflash2'}),
    )
    cards.save(dest / 'smoke' / 'state.json', {'on': {'status': 'done'}})
    cards.save(dest / 'precheck.json', {'speculator': 'dflash2'})
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass'
    assert row['trace']['draft_ms_median'] == pytest.approx(4.84)
    assert row['trace']['verify_ms_median'] == pytest.approx(11.3)
    assert row['trace']['cycle_ms_median'] == pytest.approx(16.14)
    assert row[cards.DRAFTER_MS_METRIC] == pytest.approx(4.84)

    # Also verify draft_round-only fallback (e.g. MiMo/GLM trace records without cycle_ms).
    dest2 = tmp_path / 'job2'
    (dest2 / 'smoke').mkdir(parents=True)
    trace2 = dest2 / 'speculation-trace.jsonl'
    trace2.write_text('\n'.join([
        json.dumps({'type': 'draft_round', 'draft_us': 5100, 'verify_us': 12000, 'round_us': 17100, 'requests': [{'proposed': 3}]}),
        json.dumps({'type': 'draft_round', 'draft_us': 5300, 'verify_us': 12200, 'round_us': 17500, 'requests': [{'proposed': 4}]}),
    ]) + '\n')
    job2 = dict(job, state=str(dest2), entry=dict(job['entry'], set={'SPECULATION_TRACE': str(trace2), 'SPECULATOR': 'dflash2'}))
    cards.save(dest2 / 'smoke' / 'state.json', {'on': {'status': 'done'}})
    cards.save(dest2 / 'precheck.json', {'speculator': 'dflash2'})
    row2 = cards.summarize_job(job2, 0)
    assert row2['trace']['draft_ms_median'] == pytest.approx(5.2)
    assert row2[cards.DRAFTER_MS_METRIC] == pytest.approx(5.2)


def test_early_stop_never_fires_on_repeat_1():
    rows = [
        _ab_row('off', 1, c1=100.0),
        _ab_row('on', 1, c1=120.0),  # huge +20% win on r1 still must NOT stop on r1!
    ]
    res = cards.evaluate_early_stop(rows, ['off', 'on'], 1, 3)
    assert res['decided_early'] is False
    assert 'repeat 1' in res['reason']


def test_early_stop_fires_on_repeat_2_for_clean_win_regression_and_lower_is_better_trace():
    # Clean strong same-sign win (+8.2%, +8.0%).
    win_rows = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=108.2),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=108.0),
    ]
    win = cards.evaluate_early_stop(win_rows, ['off', 'on'], 2, 3)
    assert win['decided_early'] is True and win['status'] == 'DECIDED-EARLY'
    assert win['direction'] == 'win'
    assert (win['completed_repeats'], win['planned_repeats'], win['skipped_repeats']) == (2, 3, 1)
    assert win['primary_metrics'][0]['noise_floor_percent'] == pytest.approx(0.5)
    assert win['primary_metrics'][0]['threshold_percent'] == pytest.approx(2.0)

    # Clear same-sign regression (-6.5%, -6.2%).
    reg_rows = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=93.5),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=93.8),
    ]
    reg = cards.evaluate_early_stop(reg_rows, ['off', 'on'], 2, 3)
    assert reg['decided_early'] is True and reg['status'] == 'DECIDED-EARLY'
    assert reg['direction'] == 'regression'
    assert reg['skipped_repeats'] == 1

    # Combined tok/s win (+8%) + lower-is-better drafter ms/cycle drop (-25%).
    trace_rows = [
        _ab_row('off', 1, c1=100.0, trace={'draft_ms_median': 6.40}),
        _ab_row('on', 1, c1=108.0, trace={'draft_ms_median': 4.80}),
        _ab_row('off', 2, c1=100.0, trace={'draft_ms_median': 6.40}),
        _ab_row('on', 2, c1=107.8, trace={'draft_ms_median': 4.82}),
    ]
    tr = cards.evaluate_early_stop(trace_rows, ['off', 'on'], 2, 3)
    assert tr['decided_early'] is True and tr['direction'] == 'win'
    assert {m['metric'] for m in tr['primary_metrics']} == {'C1', cards.DRAFTER_MS_METRIC}


def test_early_stop_blocks_on_sign_disagreement_spread_floor_and_aa_spread():
    # Repeat 1 and 2 disagree in sign (+8.0%, -2.5%).
    sign_rows = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=108.0),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=97.5),
    ]
    res_sign = cards.evaluate_early_stop(sign_rows, ['off', 'on'], 2, 3)
    assert res_sign['decided_early'] is False
    assert 'signs disagree' in res_sign['reason']

    # Primary metrics disagree in direction (C1 +8% win, C8 -5% regression).
    mixed_prim = [
        _ab_row('off', 1, c1=100.0, c8=500.0), _ab_row('on', 1, c1=108.0, c8=475.0),
        _ab_row('off', 2, c1=100.0, c8=500.0), _ab_row('on', 2, c1=108.2, c8=474.0),
    ]
    res_mixed = cards.evaluate_early_stop(mixed_prim, ['off', 'on'], 2, 3)
    assert res_mixed['decided_early'] is False
    assert 'primary metrics disagree in direction' in res_mixed['reason']

    # Spread |d1 - d2| makes 3 * noise_floor >= min(|d1|, |d2|): +3.5% and +0.8%.
    spread_rows = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=103.5),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=100.8),
    ]
    res_spread = cards.evaluate_early_stop(spread_rows, ['off', 'on'], 2, 3)
    assert res_spread['decided_early'] is False
    assert res_spread['primary_metrics'][0]['noise_floor_percent'] == pytest.approx(2.7)

    # Even when min > 2.0%, spread 2.5% -> threshold 7.5% >= 3.5% blocks.
    spread_rows2 = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=106.0),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=103.5),
    ]
    res_spread2 = cards.evaluate_early_stop(spread_rows2, ['off', 'on'], 2, 3)
    assert res_spread2['decided_early'] is False
    assert res_spread2['primary_metrics'][0]['threshold_percent'] == pytest.approx(7.5)

    # Below 2.0% effect floor even with 0 spread (+1.9%, +1.9%).
    small_rows = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=101.9),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=101.9),
    ]
    assert cards.evaluate_early_stop(small_rows, ['off', 'on'], 2, 3)['decided_early'] is False

    # A/A spread makes 3 * aa_spread >= min(|d1|, |d2|): candidate +4.0%/+4.1%, A/A +1.5%/+1.4% (3*1.5=4.5 >= 4.0).
    aa_rows = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=104.0), _ab_row('aa', 1, c1=101.5),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=104.1), _ab_row('aa', 2, c1=101.4),
    ]
    res_aa = cards.evaluate_early_stop(aa_rows, ['off', 'on', 'aa'], 2, 3)
    assert res_aa['decided_early'] is False
    assert res_aa['primary_metrics'][0]['aa_spread_percent'] == pytest.approx(1.5)
    assert res_aa['primary_metrics'][0]['threshold_percent'] == pytest.approx(4.5)

    # Same candidate deltas with tight A/A (+0.2%/-0.1%) -> noise_floor=0.5%, threshold=2.0% < 4.0% -> fires!
    tight_aa = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=104.0), _ab_row('aa', 1, c1=100.2),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=104.1), _ab_row('aa', 2, c1=99.9),
    ]
    assert cards.evaluate_early_stop(tight_aa, ['off', 'on', 'aa'], 2, 3)['decided_early'] is True


@pytest.mark.parametrize('confound_case', [
    'text_diff',
    'throttled',
    'unmatched_prompt',
    'unverifiable_prompt',
    'contaminated',
    'asymmetric_retry',
    'empty_clean_window',
    'window_count_mismatch',
    'failed_arm',
    'incomplete_arm',
    'ab_verdict_rerun',
])
def test_early_stop_blocks_on_any_text_diff_or_confounding_flag(confound_case):
    if confound_case == 'asymmetric_retry':
        rows = [
            _retry_row('off', 1, [(0, 100.0)]), _retry_row('on', 1, [(0, 110.0)]),
            _retry_row('off', 2, [(1, 100.0)]), _retry_row('on', 2, [(0, 110.0)]),
        ]
    elif confound_case == 'empty_clean_window':
        rows = [
            _k_window_row('off', 1, [(100.0, False, 0, 'p1', 'o1'), (110.0, True, 0, 'p2', 'o2')], card='c'),
            _k_window_row('on', 1, [(110.0, True, 0, 'p1', 'o1'), (120.0, False, 0, 'p2', 'o2')], card='c'),
            _k_window_row('off', 2, [(100.0, False, 0, 'p1', 'o1'), (110.0, False, 0, 'p2', 'o2')], card='c'),
            _k_window_row('on', 2, [(110.0, False, 0, 'p1', 'o1'), (120.0, False, 0, 'p2', 'o2')], card='c'),
        ]
    elif confound_case == 'window_count_mismatch':
        rows = [
            _k_window_row('off', 1, [(100.0, False, 0, 'p1', 'o1')], card='c'),
            _k_window_row('on', 1, [(110.0, False, 0, 'p1', 'o1'), (112.0, False, 0, 'p2', 'o2')], card='c'),
            _k_window_row('off', 2, [(100.0, False, 0, 'p1', 'o1')], card='c'),
            _k_window_row('on', 2, [(110.0, False, 0, 'p1', 'o1')], card='c'),
        ]
    else:
        rows = [
            _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=110.0),
            _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=110.0),
        ]
        if confound_case == 'text_diff':
            rows[1]['output_identity']['C1'] = 'diverged-output'
        elif confound_case == 'throttled':
            rows[2]['throttle'] = {'C1': {'verdict': 'throttled', 'reasons': ['sw_power_cap']}}
        elif confound_case == 'unmatched_prompt':
            rows[1]['prompt_identity']['C1'] = 'different-prompt'
        elif confound_case == 'unverifiable_prompt':
            rows[0]['prompt_identity'] = {}
            rows[1]['prompt_identity'] = {}
        elif confound_case == 'contaminated':
            rows[0]['window_health'] = {'C1': {'contaminated': True}}
        elif confound_case == 'failed_arm':
            rows[3]['status'] = 'failed'
        elif confound_case == 'incomplete_arm':
            rows.pop()
        elif confound_case == 'ab_verdict_rerun':
            rows[0]['ab_verdict'] = 'rerun'

    res = cards.evaluate_early_stop(rows, ['off', 'on'], 2, 3, cards=['c'])
    assert res['decided_early'] is False
    if confound_case == 'text_diff':
        assert res['text_diff'] and 'TEXT-DIFF' in res['reason']
    else:
        assert res['confounding'] and 'CONFOUNDED' in res['reason']


def test_early_stop_secondary_tok_s_regression_guardrail_and_missing_primary():
    # Primary C1 wins (+8.0%, +8.2%), secondary C8 regresses -1.5% (> 1%) -> blocked!
    rows_sec_reg = [
        _ab_row('off', 1, c1=100.0, c8=500.0), _ab_row('on', 1, c1=108.0, c8=492.5),
        _ab_row('off', 2, c1=100.0, c8=500.0), _ab_row('on', 2, c1=108.2, c8=492.5),
    ]
    res_block = cards.evaluate_early_stop(rows_sec_reg, ['off', 'on'], 2, 3, primary_metrics=['C1'])
    assert res_block['decided_early'] is False
    assert 'secondary regression' in res_block['reason']

    # Primary C1 wins (+8.0%, +8.2%), secondary C8 flat/minor dip (-0.5% within 1% guardrail) -> fires!
    rows_sec_ok = [
        _ab_row('off', 1, c1=100.0, c8=500.0), _ab_row('on', 1, c1=108.0, c8=497.5),
        _ab_row('off', 2, c1=100.0, c8=500.0), _ab_row('on', 2, c1=108.2, c8=497.5),
    ]
    res_ok = cards.evaluate_early_stop(rows_sec_ok, ['off', 'on'], 2, 3, primary_metrics=['C1'])
    assert res_ok['decided_early'] is True and res_ok['direction'] == 'win'

    # Primary C1 regresses (-6.5%, -6.2%), secondary C8 improves +2.0% -> mixed tradeoff -> blocked!
    rows_reg_tradeoff = [
        _ab_row('off', 1, c1=100.0, c8=500.0), _ab_row('on', 1, c1=93.5, c8=510.0),
        _ab_row('off', 2, c1=100.0, c8=500.0), _ab_row('on', 2, c1=93.8, c8=510.0),
    ]
    res_tradeoff = cards.evaluate_early_stop(rows_reg_tradeoff, ['off', 'on'], 2, 3, primary_metrics=['C1'])
    assert res_tradeoff['decided_early'] is False
    assert 'contradicts regression' in res_tradeoff['reason']

    # Primary C1 regresses (-6.5%, -6.2%), secondary C8 also regresses (-3.0%) -> unambiguous regression -> fires!
    rows_reg_both = [
        _ab_row('off', 1, c1=100.0, c8=500.0), _ab_row('on', 1, c1=93.5, c8=485.0),
        _ab_row('off', 2, c1=100.0, c8=500.0), _ab_row('on', 2, c1=93.8, c8=485.0),
    ]
    res_reg_both = cards.evaluate_early_stop(rows_reg_both, ['off', 'on'], 2, 3, primary_metrics=['C1'])
    assert res_reg_both['decided_early'] is True and res_reg_both['direction'] == 'regression'

    # Missing explicitly requested primary metric -> blocked!
    res_missing = cards.evaluate_early_stop(rows_sec_ok, ['off', 'on'], 2, 3, primary_metrics=['C1', 'prefill 32768'])
    assert res_missing['decided_early'] is False
    assert 'missing declared primary metric' in res_missing['reason']


def test_end_to_end_wip_cards_loop_early_stop_skips_repeat_3_and_stamps_report(tmp_path, monkeypatch):
    import sys as _sys

    def make_outcome(job):
        c1 = 100.0 if job['arm'] == 'off' else (108.2 if job['repeat'] == 1 else 108.0)
        return _ab_row(job['arm'], job['repeat'], card=job['card'], c1=c1, c8=500.0 if job['arm'] == 'off' else 525.0)

    kit, executed, mail_calls, fake_send_run = _patch_main_for_cli(
        monkeypatch, tmp_path, execute_outcomes=make_outcome,
    )
    monkeypatch.setattr(cards.subprocess, 'run', fake_send_run)
    monkeypatch.delenv('PEERSWARM_PEER', raising=False)
    monkeypatch.delenv('PEERSWARM_ITEM_ID', raising=False)

    state = tmp_path / 'e2e-early-stop'
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3', '--early-stop',
        '--notify-peer', 'agy', '--notify-item', '624',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--task', 'ab624', '--state', str(state),
    ])
    assert cards.main() == 0

    # Repeat 3 must NEVER be executed: only repeats 1 and 2 (4 jobs total).
    assert executed == [(1, 'off', 'tiny-card'), (1, 'on', 'tiny-card'), (2, 'on', 'tiny-card'), (2, 'off', 'tiny-card')]

    # summary.json and summary.md stamp DECIDED-EARLY + completed/planned repeats.
    summary = json.loads((state / 'summary.json').read_text())
    assert summary['decided_early'] is True
    assert summary['completed_repeats'] == 2
    assert summary['planned_repeats'] == 3
    assert summary['early_stop']['status'] == 'DECIDED-EARLY'
    assert summary['early_stop']['skipped_repeats'] == 1
    assert len(summary['rows']) == 4
    md = (state / 'summary.md').read_text()
    assert '## DECIDED-EARLY' in md
    assert 'repeat 2/3' in md
    assert 'Min abs delta %' in md
    assert 'Min |Delta| %' not in md
    tables = _assert_markdown_tables_aligned(md)
    es_tables = [(cols, blk) for cols, blk in tables if 'Min abs delta %' in blk[0]]
    assert len(es_tables) == 1 and es_tables[0][0] == 8
    assert json.loads((state / 'early-stop.json').read_text())['decided_early'] is True

    # Two owner notifications sent: r1 progress + r2 DECIDED-EARLY final.
    assert len(mail_calls) == 2
    for call in mail_calls:
        assert call['cmd'][:7] == ['peerswarm', 'mail', 'send', '--from', 'agy', '--to', 'agy']
        assert '--item' in call['cmd'] and call['cmd'][call['cmd'].index('--item') + 1] == '624'
        assert '--kind' in call['cmd'] and call['cmd'][call['cmd'].index('--kind') + 1] == 'status'
        _assert_markdown_tables_aligned(call['body'])
    assert 'r1/3' in mail_calls[0]['cmd'][mail_calls[0]['cmd'].index('--subject') + 1]
    assert '[DECIDED-EARLY]' in mail_calls[1]['cmd'][mail_calls[1]['cmd'].index('--subject') + 1]
    assert 'DECIDED-EARLY' in mail_calls[1]['body']


def test_end_to_end_no_notify_suppresses_mail_and_default_1_repeat_sends_no_mail(tmp_path, monkeypatch):
    import sys as _sys

    def make_outcome(job):
        c1 = 100.0 if job['arm'] == 'off' else 108.0
        return _ab_row(job['arm'], job['repeat'], card=job['card'], c1=c1)

    kit, executed, mail_calls, fake_send_run = _patch_main_for_cli(
        monkeypatch, tmp_path, execute_outcomes=make_outcome,
    )
    monkeypatch.setattr(cards.subprocess, 'run', fake_send_run)
    monkeypatch.setenv('PEERSWARM_PEER', 'agy')
    monkeypatch.setenv('PEERSWARM_ITEM_ID', '624')

    # --no-notify suppresses mail even when PEERSWARM_PEER is set, while --early-stop still skips r3.
    state_quiet = tmp_path / 'e2e-no-notify'
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3', '--early-stop', '--no-notify',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--task', 'ab624-quiet', '--state', str(state_quiet),
    ])
    assert cards.main() == 0
    assert len(executed) == 4
    assert mail_calls == []
    assert json.loads((state_quiet / 'summary.json').read_text())['decided_early'] is True

    # Default --interleave (repeats == 1) executes 2 jobs and sends no per-repeat mail.
    executed.clear()
    state_r1 = tmp_path / 'e2e-default-r1'
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--task', 'ab624-r1', '--state', str(state_r1),
    ])
    assert cards.main() == 0
    assert executed == [(1, 'off', 'tiny-card'), (1, 'on', 'tiny-card')]
    assert mail_calls == []
    assert 'decided_early' not in json.loads((state_r1 / 'summary.json').read_text())


def test_end_to_end_early_stop_continues_when_noisy_picks_up_env_vars_and_survives_mail_failure(tmp_path, monkeypatch):
    import subprocess as _sp
    import sys as _sys

    # Noisy repeats (+3.5% on r1, +0.8% on r2, +2.0% on r3) -> must NOT early-stop, must run all 6 jobs.
    def make_noisy_outcome(job):
        deltas = {1: 103.5, 2: 100.8, 3: 102.0}
        c1 = 100.0 if job['arm'] == 'off' else deltas[job['repeat']]
        return _ab_row(job['arm'], job['repeat'], card=job['card'], c1=c1,
                       verify_shapes=[{'shape': '4x8', 'verify_ms': 4.0 if job['arm'] == 'off' else 3.6}])

    kit, executed, mail_calls, _ = _patch_main_for_cli(
        monkeypatch, tmp_path, execute_outcomes=make_noisy_outcome,
    )

    def flaky_mail_run(cmd, **kwargs):
        body_text = Path(cmd[cmd.index('--body-file') + 1]).read_text()
        mail_calls.append(dict(cmd=list(cmd), body=body_text))
        # Fail mail subprocess on every call to prove non-fatal delivery.
        return _sp.CompletedProcess(cmd, 1, stdout='', stderr='mail unavailable')

    monkeypatch.setattr(cards.subprocess, 'run', flaky_mail_run)
    monkeypatch.setenv('PEERSWARM_PEER', 'claude')
    monkeypatch.setenv('PEERSWARM_ITEM_ID', '777')

    state = tmp_path / 'e2e-noisy'
    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3', '--early-stop',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--task', 'ab624-noisy', '--state', str(state),
    ])
    assert cards.main() == 0
    assert len(executed) == 6
    summary = json.loads((state / 'summary.json').read_text())
    assert 'decided_early' not in summary
    assert len(summary['rows']) == 6
    # Intermediate r1 & r2 notifications picked up PEERSWARM_PEER/PEERSWARM_ITEM_ID and included verify timer.
    assert len(mail_calls) == 2
    for call in mail_calls:
        assert call['cmd'][call['cmd'].index('--from') + 1] == 'claude'
        assert call['cmd'][call['cmd'].index('--to') + 1] == 'claude'
        assert call['cmd'][call['cmd'].index('--item') + 1] == '777'
        assert 'verify 4x8' in call['body']
    assert 'Early-stop status: continuing' in mail_calls[1]['body']


def test_early_stop_one_sided_trace_and_sweep_primary_alias():
    # When baseline has SPECULATOR=off (no trace draft_ms) and candidate has dflash2,
    # one-sided drafter ms/cycle must not block early-stop on clean tok/s win.
    rows_one_sided = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=145.0, trace={'draft_ms_median': 4.8}),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=144.0, trace={'draft_ms_median': 4.8}),
    ]
    res = cards.evaluate_early_stop(rows_one_sided, ['off', 'on'], 2, 3)
    assert res['decided_early'] is True and [m['metric'] for m in res['primary_metrics']] == ['C1']

    # --primary-metric C1 resolves to 'sweep C1' when only sweep levels are present,
    # keeping 'sweep C8' as the secondary tok/s regression guardrail.
    sweep_rows = [
        _ab_row('off', 1, c1=None, extra_metrics={'sweep C1': 100.0, 'sweep C8': 500.0}),
        _ab_row('on', 1, c1=None, extra_metrics={'sweep C1': 108.0, 'sweep C8': 490.0}),
        _ab_row('off', 2, c1=None, extra_metrics={'sweep C1': 100.0, 'sweep C8': 500.0}),
        _ab_row('on', 2, c1=None, extra_metrics={'sweep C1': 108.2, 'sweep C8': 490.0}),
    ]
    res_sweep = cards.evaluate_early_stop(sweep_rows, ['off', 'on'], 2, 3, primary_metrics=['C1'])
    assert res_sweep['decided_early'] is False
    assert 'secondary regression' in res_sweep['reason']
    assert res_sweep['primary_metrics'][0]['metric'] == 'sweep C1'
    assert res_sweep['secondary_metrics'][0]['metric'] == 'sweep C8'

    # Explicit aa_spread_override also raises noise_floor and blocks early-stop.
    clean_rows = [
        _ab_row('off', 1, c1=100.0), _ab_row('on', 1, c1=104.0),
        _ab_row('off', 2, c1=100.0), _ab_row('on', 2, c1=104.2),
    ]
    assert cards.evaluate_early_stop(clean_rows, ['off', 'on'], 2, 3, aa_spread_override={'C1': 1.5})['decided_early'] is False
    assert cards.evaluate_early_stop(clean_rows, ['off', 'on'], 2, 3, aa_spread_override={'C1': 0.4})['decided_early'] is True


def test_resume_without_matched_prompts_recognizes_kept_repeat_skips_renotify_and_computes_fresh_eta(
    tmp_path, monkeypatch, capsys,
):
    import sys as _sys

    state = tmp_path / 'resume-ab'
    # Pre-populate repeat 1 result.json files exactly as non-matched-prompt summarize_job writes them:
    # status='pass', precheck={'speculator': ...}, and NO 'state' field.
    for arm, c1 in (('off', 100.0), ('on', 103.5)):
        job_dir = state / f'tiny-card-{arm}-r1'
        job_dir.mkdir(parents=True)
        prev = _ab_row(arm, 1, card='tiny-card', c1=c1)
        prev['precheck'] = {'speculator': 'dflash2'}
        assert 'state' not in prev
        cards.save(job_dir / 'result.json', prev)
        (job_dir / 'exit').write_text('0\n')

    # Advance fake monotonic clock ONLY when freshly executed jobs run (60s per arm = 120s per fresh repeat).
    now = [1000.0]

    def make_fresh_outcome(job):
        now[0] += 60.0
        c1 = 100.0 if job['arm'] == 'off' else (101.0 if job['repeat'] == 2 else 102.0)
        row = _ab_row(job['arm'], job['repeat'], card=job['card'], c1=c1)
        row['precheck'] = {'speculator': 'dflash2'}
        return row

    kit, executed, mail_calls, fake_send_run = _patch_main_for_cli(
        monkeypatch, tmp_path, execute_outcomes=make_fresh_outcome,
    )
    monkeypatch.setattr(cards.subprocess, 'run', fake_send_run)
    monkeypatch.setattr(cards.time, 'monotonic', lambda: now[0])
    monkeypatch.delenv('PEERSWARM_PEER', raising=False)
    monkeypatch.delenv('PEERSWARM_ITEM_ID', raising=False)

    monkeypatch.setattr(_sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', 'tiny-card',
        '--interleave', '--repeats', '3', '--resume',
        '--notify-peer', 'agy', '--notify-item', '624',
        '--arm', 'off=inst1:slotA', '--arm', 'on=inst2:slotB',
        '--task', 'ab624-resume', '--state', str(state),
    ])
    assert cards.main() == 0
    out = capsys.readouterr().out

    # (a) Repeat 1 was kept (only repeats 2 and 3 ran fresh), and kept rows received 'state' cleanly.
    assert executed == [
        (2, 'on', 'tiny-card'), (2, 'off', 'tiny-card'),
        (3, 'off', 'tiny-card'), (3, 'on', 'tiny-card'),
    ]
    summary = json.loads((state / 'summary.json').read_text())
    assert len(summary['rows']) == 6
    kept_rows = [r for r in summary['rows'] if r['repeat'] == 1]
    assert len(kept_rows) == 2
    assert all(r['state'] == str(state / f"tiny-card-{r['arm']}-r1") for r in kept_rows)

    # (b) Repeat 1 notification was NOT re-sent; only repeat 2 sent an intermediate progress mail.
    assert len(mail_calls) == 1
    assert 'r2/3' in mail_calls[0]['cmd'][mail_calls[0]['cmd'].index('--subject') + 1]
    assert not (state / 'repeat-1-notify.md').exists()
    assert (state / 'repeat-2-notify.md').exists()
    assert 'completed repeat 1/3' not in out

    # (c) fresh_repeats == 1 at end of repeat 2 (120s elapsed, 1 remaining -> ETA 2m 00s, NOT 1m 00s).
    assert 'Elapsed: 2m 00s | Remaining ETA: 2m 00s' in mail_calls[0]['body']
    assert 'wip-cards: completed repeat 2/3 (elapsed 2m 00s, ETA 2m 00s)' in out

    # Direct unit proof: record_outcomes recognizes kept repeats via (card, arm, repeat) even when
    # EVERY row lacks 'state' completely.
    direct_state = tmp_path / 'direct-resume'
    direct_state.mkdir()
    unit_now = [500.0]

    def unit_outcomes():
        for rep, c1_on, step_s in ((1, 103.5, 0.0), (2, 101.0, 45.0), (3, 102.0, 45.0)):
            for arm, c1 in (('off', 100.0), ('on', c1_on)):
                unit_now[0] += step_s
                r = _ab_row(arm, rep, card='tiny-card', c1=c1)
                assert 'state' not in r
                yield r

    direct_mails = []

    def capture_notify(peer, subj, body, **kw):
        direct_mails.append((kw.get('repeat'), subj, body))
        return True

    rc = cards.record_outcomes(
        direct_state, [], {'off': {}, 'on': {}}, unit_outcomes(),
        task='unit-resume', cards=['tiny-card'], planned_repeats=3,
        notify_peer='agy', notify_item='624',
        kept_jobs={('tiny-card', 'off', 1), ('tiny-card', 'on', 1)},
        notify_fn=capture_notify,
        clock_fn=lambda: unit_now[0],
    )
    assert rc == 0
    assert len(direct_mails) == 1
    assert direct_mails[0][0] == 2
    assert 'Elapsed: 1m 30s | Remaining ETA: 1m 30s' in direct_mails[0][2]


def _claim(monkeypatch, staged, down, candidates=('kakapo', 'cassowary')):
    """claim_root's ssh targets, with the hosts in `down` unreachable (ssh exit 255)."""
    import subprocess
    contacted = []

    def fake_run(cmd, *args, **kwargs):
        host = 'raptor' if cmd[0] != 'ssh' else cmd[3]
        contacted.append(host)
        if host in down:
            raise subprocess.CalledProcessError(255, cmd, stderr=f'ssh: connect to host {host}: No route to host')
        return subprocess.CompletedProcess(cmd, 0, '', '')

    monkeypatch.setattr(cards, 'run', fake_run)
    monkeypatch.setattr(cards, 'owner_marker_script', lambda *args, **kwargs: 'pass')
    arm = {'build_role': 'both', 'instance': 'i682', 'slot': 'claude-i682', 'seed_explicit': False}
    cards.claim_root(Path('/nonexistent/wip-i682'), 'task-682', arm, 'a' * 40, list(candidates), list(staged))
    return contacted


def test_claim_root_skips_a_down_spark_the_build_does_not_stage_to(monkeypatch, capsys):
    """#682: dodo down must not stop a build whose staging config names other Sparks."""
    contacted = _claim(monkeypatch, ['ostrich', 'emu'], down={'dodo'})
    assert contacted == ['raptor', 'ostrich', 'emu', 'kakapo', 'cassowary']
    assert 'owner marker skips Sparks this build does not stage to: dodo,kiwi,rhea,moa' in capsys.readouterr().out


def test_claim_root_fails_closed_on_a_down_staged_spark(monkeypatch):
    with pytest.raises(ValueError, match='dodo: owner marker check failed: ssh: connect to host dodo'):
        _claim(monkeypatch, ['ostrich', 'dodo'], down={'dodo'})
    # An unreachable automatic seed outside the staged hosts is still skipped.
    assert _claim(monkeypatch, ['ostrich', 'emu'], down={'kakapo'})[-2:] == ['kakapo', 'cassowary']


def _cleanup(monkeypatch, arm, down):
    """cleanup()'s targets, with the hosts in `down` unreachable (ssh exit 255)."""
    import subprocess
    contacted = []

    def fake_run(cmd, *args, **kwargs):
        host = 'raptor' if cmd[0] != 'ssh' else cmd[3]
        contacted.append(host)
        if host in down:
            raise subprocess.CalledProcessError(255, cmd, stderr=f'ssh: connect to host {host}: No route to host')
        return subprocess.CompletedProcess(cmd, 0, 'verified absent', '')

    monkeypatch.setattr(cards, 'run', fake_run)
    monkeypatch.setattr(cards, 'cleanup_script', lambda *args, **kwargs: 'pass')
    monkeypatch.setattr(cards, 'NEST_BUILD_AREA', Path('/nonexistent/sparknest/build-cache/wip'))
    cards.cleanup({'base': {'instance': 'i682', 'slot': 'claude-i682', **arm}}, 'task-682', False)
    return contacted


def test_cleanup_skips_a_down_spark_the_build_did_not_stage_to(monkeypatch, capsys):
    contacted = _cleanup(monkeypatch, {'staged_hosts': ['ostrich', 'emu']}, down={'dodo'})
    assert 'dodo' in contacted and contacted[0] == 'raptor'
    assert '# cleanup skips unreachable dodo: this build did not stage to it' in capsys.readouterr().out


def test_cleanup_fails_closed_on_a_down_staged_spark_or_an_old_plan(monkeypatch):
    import subprocess
    with pytest.raises(subprocess.CalledProcessError):
        _cleanup(monkeypatch, {'staged_hosts': ['ostrich', 'dodo']}, down={'dodo'})
    # A plan from before staged_hosts was recorded cannot tell, so every host stays strict.
    with pytest.raises(subprocess.CalledProcessError):
        _cleanup(monkeypatch, {}, down={'dodo'})


_AUTO_SEED = {'staged_hosts': ['ostrich', 'emu'], 'build_role': 'both',
              'seed_candidates': ['kakapo', 'cassowary', 'rhea', 'moa']}


def test_cleanup_requires_the_seed_the_build_used(monkeypatch, capsys):
    """#692: the automatic seed that compiled the build holds the root, so cleanup must reach it;
    the other candidates hold none of it and are skipped while down."""
    import subprocess
    contacted = _cleanup(monkeypatch, {**_AUTO_SEED, 'seed_used': 'cassowary'}, down={'kakapo', 'moa'})
    assert {'kakapo', 'cassowary', 'moa'} <= set(contacted)
    out = capsys.readouterr().out
    assert '# cleanup skips unreachable kakapo' in out and '# cleanup skips unreachable moa' in out
    with pytest.raises(subprocess.CalledProcessError):
        _cleanup(monkeypatch, {**_AUTO_SEED, 'seed_used': 'cassowary'}, down={'cassowary'})


@pytest.mark.parametrize('down', _AUTO_SEED['seed_candidates'])
def test_cleanup_keeps_every_seed_candidate_strict_without_a_record(monkeypatch, down):
    """No recorded seed (a failed build, or a plan from before seed_used): any candidate may have
    compiled the build, so none is skipped as "did not stage to it"."""
    import subprocess
    for arm in ({**_AUTO_SEED, 'seed_used': None}, _AUTO_SEED):
        with pytest.raises(subprocess.CalledProcessError):
            _cleanup(monkeypatch, arm, down={down})
    # A coordinator-only build used no seed.
    _cleanup(monkeypatch, {**_AUTO_SEED, 'staged_hosts': [], 'build_role': 'coordinator'}, down={down})


def test_cleanup_requires_every_claim_a_build_still_holds(monkeypatch, capsys):
    """#692 R1: claim_root leaves a task-owned root on every candidate it marks. A sealed build
    releases the unused ones; a claim it could not release stays required, while a candidate
    never claimed (or already released) is skipped when down."""
    import subprocess
    held = {**_AUTO_SEED, 'seed_used': 'cassowary', 'seed_claims': ['rhea']}
    with pytest.raises(subprocess.CalledProcessError):
        _cleanup(monkeypatch, held, down={'rhea'})
    with pytest.raises(subprocess.CalledProcessError):
        _cleanup(monkeypatch, held, down={'cassowary'})
    _cleanup(monkeypatch, held, down={'kakapo', 'moa'})
    assert '# cleanup skips unreachable kakapo' in capsys.readouterr().out
    # A failed build: every claimed candidate may hold the build; an unclaimed one holds nothing.
    failed = {**_AUTO_SEED, 'seed_used': None, 'seed_claims': ['kakapo', 'cassowary']}
    for down in ('kakapo', 'cassowary'):
        with pytest.raises(subprocess.CalledProcessError):
            _cleanup(monkeypatch, failed, down={down})
    _cleanup(monkeypatch, failed, down={'rhea', 'moa'})


def test_claim_root_returns_the_seed_candidates_it_marked(monkeypatch):
    import subprocess
    claimed = []

    def fake_run(cmd, *args, **kwargs):
        host = 'raptor' if cmd[0] != 'ssh' else cmd[3]
        if host == 'cassowary':
            raise subprocess.CalledProcessError(255, cmd, stderr='ssh: connect to host cassowary: No route to host')
        return subprocess.CompletedProcess(cmd, 0, '', '')

    monkeypatch.setattr(cards, 'run', fake_run)
    monkeypatch.setattr(cards, 'owner_marker_script', lambda *args, **kwargs: 'pass')
    arm = {'build_role': 'both', 'instance': 'i692', 'slot': 'claude-i692', 'seed_explicit': False}
    claimed = cards.claim_root(Path('/nonexistent/wip-i692'), 'task-692', arm, 'a' * 40,
                               ['kakapo', 'cassowary', 'rhea'], ['ostrich', 'rhea'])
    assert claimed == ['kakapo']
    assert cards.claim_root(Path('/nonexistent/wip-i692'), 'task-692', {**arm, 'build_role': 'coordinator'},
                            'a' * 40, ['kakapo'], []) == []


@pytest.mark.parametrize('status', [0, 1])
def test_build_records_the_seed_wip_sh_sealed_on(monkeypatch, tmp_path, status):
    """#692: build_arms keeps the seed wip.sh recorded for a sealed build in plan.json (cleanup's
    input) and releases the other claimed candidates' roots, keeping a claim on a host that did not
    answer; a failed build records no seed and releases nothing, so every claim stays strict."""
    import subprocess
    monkeypatch.setattr(cards.cuteafd_paths, 'builds_root', lambda repo: tmp_path / 'builds')
    for name, value in (('build_scopes', {}), ('build_lock_mode', 'native-phase'), ('build_slot_capable', True),
                        ('seed_option_capable', True), ('lan_seeds_known', ('kakapo', 'cassowary')),
                        ('toolchain_hash', 'abc')):
        monkeypatch.setattr(cards, name, lambda *args, value=value, **kwargs: value)
    monkeypatch.setattr(cards, 'claim_root', lambda *args, **kwargs: ['kakapo', 'cassowary', 'moa'])
    monkeypatch.setattr(cards, 'cleanup_script', lambda *args, **kwargs: 'pass')
    released = []

    def fake_run(cmd, *args, **kwargs):
        host = 'raptor' if cmd[0] != 'ssh' else cmd[3]
        released.append(host)
        if host == 'moa':
            raise subprocess.CalledProcessError(255, cmd, stderr='ssh: connect to host moa: No route to host')
        return subprocess.CompletedProcess(cmd, 0, 'verified absent', '')

    monkeypatch.setattr(cards, 'run', fake_run)

    def fake_build(cmd, *args, **kwargs):
        if any(str(part).endswith('wip.sh') for part in cmd):
            record = tmp_path / 'builds/wip-i692/slots/claude-i692/seed-host'
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text('cassowary\n')
            return status
        return 0

    monkeypatch.setattr(cards, 'run_build', fake_build)
    arms = {'base': {'instance': 'i692', 'slot': 'claude-i692'}}
    card = {'name': 'c', 'config': 'unused', 'sparks': ['ostrich', 'emu'],
            'resolved_values': {'SPARK_COUNT': '2', 'MODEL_ID': 'x/y'}}
    state = tmp_path / 'state'
    state.mkdir()
    build = lambda: cards.build_arms({'base': 'a' * 40}, arms, [card], state, 'task-692', False, 'auto')
    if status:
        with pytest.raises(ValueError, match='build failed: base'):
            build()
    else:
        build()
    saved = json.loads((state / 'plan.json').read_text())['arms']['base']
    assert saved['seed_used'] == (None if status else 'cassowary')
    assert saved['seed_candidates'] == ['kakapo', 'cassowary', 'rhea', 'moa']
    assert released == ([] if status else ['kakapo', 'moa'])
    assert saved['seed_claims'] == (['kakapo', 'cassowary', 'moa'] if status else ['moa'])
