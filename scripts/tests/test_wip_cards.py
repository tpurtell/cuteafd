"""Lean pure-Python pairing math tests for scripts/bench/wip-cards.py (prompt-matched, symmetric, throttled)."""
import importlib.util
import json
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
