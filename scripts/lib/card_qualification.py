"""CPU-only adaptive verdict for matched decode-level A/B cards.

Never choose which *pairs* to count by speed. Each level must have pair 1
with wholly clean evidence and the extra margin, or all three counted pairs
with the original median bar. A dirty window can be excluded symmetrically
from a three-pair verdict, but never justifies the early stop.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

MAX_PAIRS = 3
DEFAULT_MARGIN = 0.03
POWER_MISMATCH = 0.05


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def positive(value):
    return finite(value) and value > 0


def validate_policy(bar, margin, psi_max):
    if not positive(bar) or not finite(margin) or margin < 0 or not finite(bar + margin):
        raise ValueError('qualification needs a finite positive bar and a finite non-negative margin')
    if not finite(psi_max) or not 0 <= psi_max <= 100:
        raise ValueError('qualification needs an enabled CPU PSI threshold in 0..100')


def matched_hashes_equal(hashes_a, extra_a, hashes_b, extra_b):
    """Identical prompt multisets, accounting for verified dirty-window retries."""
    if not extra_a and not extra_b:
        return hashes_a == hashes_b
    if set(hashes_a) != set(hashes_b) or len(hashes_a) - extra_a != len(hashes_b) - extra_b:
        return False
    ca, cb = Counter(hashes_a), Counter(hashes_b)
    return (sum(max(0, ca[h] - cb[h]) for h in ca) <= extra_a
            and sum(max(0, cb[h] - ca[h]) for h in cb) <= extra_b)


def matched_rows(a, b):
    if not a.get('nonce_seed') or a['nonce_seed'] != b.get('nonce_seed'):
        return False
    if (a.get('matched_pair') or b.get('matched_pair')):
        return False
    if 'measured_prompt_waves' in a or 'measured_prompt_waves' in b:
        return bool(a.get('measured_prompt_waves')) and a.get('measured_prompt_waves') == b.get('measured_prompt_waves')
    x, y = a.get('prompt_token_hashes'), b.get('prompt_token_hashes')
    ea, eb = a.get('retry_prompt_admissions', 0), b.get('retry_prompt_admissions', 0)
    if not x or not y or not all(type(n) is int and n >= 0 for n in (ea, eb)):
        return False
    if not matched_hashes_equal(x, ea, y, eb):
        return False
    ids_a, ids_b = a.get('prompt_identity') or {}, b.get('prompt_identity') or {}
    return not (ea or eb) or all(ids_a[k] == ids_b[k] for k in ids_a.keys() & ids_b.keys())


def graph_clean(window):
    graph = window.get('graph') or {}
    devices = graph.get('devices') or []
    return (graph.get('available') is True and bool(devices)
            and all((d.get('totals') or {}).get('evictions') == 0 for d in devices))


def power_limits(window):
    # Compare the budget of each physical GPU, not only the minimum reported by
    # the aggregate throttle verdict (a TP2 rank can be capped independently).
    limits = {}
    for gpu in (window.get('thermal') or {}).get('gpus') or []:
        index = gpu.get('index')
        value = (gpu.get('interval') or {}).get('power_limit_mean_w')
        if index is None or index in limits or not positive(value):
            return {}
        limits[index] = value
    return limits


def healthy_window(window, psi_max):
    health = window.get('window_health') or {}
    throttle = window.get('throttle') or {}
    psi = health.get('effective_cpu_psi_pct')
    return (not window.get('contaminated') and health.get('dirty') is False
            and finite(psi) and 0 <= psi <= psi_max
            and throttle.get('verdict') == 'clean'
            and positive(throttle.get('covered_s')) and positive(throttle.get('reason_covered_s'))
            and graph_clean(window) and window.get('errors') == 0
            and positive(window.get('aggregate_tok_s')))


def matched_power(a, b):
    x, y = power_limits(a), power_limits(b)
    return bool(x) and x.keys() == y.keys() and all(
        min(x[k], y[k]) >= (1 - POWER_MISMATCH) * max(x[k], y[k]) for k in x)


def level_point(row, level):
    points = [p for p in row.get('sweep', []) if p.get('phase', 'levels') == 'levels' and p.get('c') == level]
    return points[0] if len(points) == 1 else None


def pair_level(base, cand, level, psi_max):
    """One level's counted ratio and early-stop eligibility, with audit reasons."""
    a, b = level_point(base, level), level_point(cand, level)
    def refuse(reason):
        return dict(ratio=None, wholly_clean=False, counted_windows=0, reason=reason)
    if not a or not b:
        return refuse('missing or duplicate level')
    if a.get('contaminated') or b.get('contaminated'):
        return refuse('contaminated level')
    wa, wb = a.get('windows') or [a], b.get('windows') or [b]
    if len(wa) != len(wb) or len(wa) != (a.get('level_repeats') or 1) or len(wb) != (b.get('level_repeats') or 1):
        return refuse('window count mismatch')
    if not all(w.get('window', i) == i for windows in (wa, wb) for i, w in enumerate(windows, 1)):
        return refuse('window order mismatch')
    pairs, excluded = [], []
    early_clean = True
    for i, (x, y) in enumerate(zip(wa, wb), 1):
        # Even a dirty selected attempt can expose a correctness failure:
        # never turn a text mismatch into a clean subset by dropping that window.
        for key in ('prompt_sha256', 'output_sha256'):
            if not x.get(key) or x[key] != y.get(key):
                return refuse(f'window {i}: missing/mismatched {key}')
        if not graph_clean(x) or not graph_clean(y):
            return refuse(f'window {i}: eviction or missing graph evidence')
        if not healthy_window(x, psi_max) or not healthy_window(y, psi_max):
            excluded.append(f'window {i}: not clean')
            continue
        if not matched_power(x, y):
            excluded.append(f'window {i}: power budgets differ or unknown')
            continue
        if (x.get('selected_attempt') != y.get('selected_attempt')
                or type(x.get('selected_attempt')) is not int or x['selected_attempt'] < 0):
            excluded.append(f'window {i}: asymmetric or missing attempt index')
            continue
        # Require zero retries/captures for the one-pair shortcut. At three
        # pairs, matched retries use the same clean-intersection rule as before.
        for w in (x, y):
            health = w.get('window_health') or {}
            if (w['selected_attempt'] != 0 or len(w.get('attempts') or []) > 1
                    or health.get('graph_captures_delta') != 0
                    or (w.get('throttle') or {}).get('throttle_s') != 0):
                early_clean = False
        pairs.append((x['aggregate_tok_s'], y['aggregate_tok_s']))
    if not pairs:
        return refuse('; '.join(excluded) or 'no common clean windows')
    ratio = statistics.median(y for _, y in pairs) / statistics.median(x for x, _ in pairs)
    if not positive(ratio):
        return refuse('non-finite or non-positive ratio')
    return dict(ratio=ratio, wholly_clean=early_clean and not excluded, counted_windows=len(pairs),
                total_windows=len(wa), excluded=excluded)


def evaluate(rows, cards, levels, baseline, candidate, *, completed_pairs, bar, margin=DEFAULT_MARGIN, psi_max=5.0):
    """Return a complete verdict snapshot after one, two or three whole rounds.

    rows retain explicit pair numbers (repeat). Every expected card/arm/level
    must have evidence; no metric-dependent skipping or speed-directed retries.
    """
    validate_policy(bar, margin, psi_max)
    if completed_pairs not in range(1, MAX_PAIRS + 1) or not cards or not levels or baseline == candidate:
        raise ValueError('qualification requires known cards, levels, two distinct arms and 1..3 pairs')
    if len(set(cards)) != len(cards) or len(set(levels)) != len(levels):
        raise ValueError('duplicate expected card/level')
    expected = {(c, arm, p) for p in range(1, completed_pairs + 1) for c in cards for arm in (baseline, candidate)}
    by_key = {}
    for row in rows:
        key = (row.get('card'), row.get('arm'), row.get('repeat'))
        if key not in expected or key in by_key:
            raise ValueError(f'unexpected or duplicate qualification row {key}')
        by_key[key] = row
    # A repeated seed is not another independent matched pair. Detect even
    # re-submission of the first summary as pair 3 in split-chain mode.
    seeds = {(c, p): by_key.get((c, baseline, p), {}).get('nonce_seed')
             for c in cards for p in range(1, completed_pairs + 1)}
    repeated_seeds = {(c, p) for (c, p), seed in seeds.items()
                      if seed and list(v for (card, _), v in seeds.items() if c == card).count(seed) > 1}
    # Separate-pair chains may cross a new checkout or slot rebuild between
    # leases. Keep each arm bound to its first observed seal/launcher.
    identities = {}
    for (card, arm, p), row in by_key.items():
        if (row.get('launcher') or {}).get('commit') and row.get('artifacts'):
            identities[card, arm, p] = (row['launcher'], row['artifacts'])
    results = []
    for card in cards:
        for level in levels:
            evidence = []
            for p in range(1, completed_pairs + 1):
                a, b = (by_key.get((card, arm, p)) for arm in (baseline, candidate))
                if (not a or not b or any(r.get('status') != 'pass' or r.get('simulated') is not False
                                         or r.get('exit_code') != 0 or r.get('ab_verdict') != 'eligible'
                                         for r in (a, b))):
                    result = dict(ratio=None, wholly_clean=False, reason='missing/failed/confounded arm')
                elif any((card, arm, p) not in identities or identities.get((card, arm, p)) != identities.get((card, arm, 1))
                         for arm in (baseline, candidate)):
                    result = dict(ratio=None, wholly_clean=False, reason='missing or changed sealed arm identity')
                elif (card, p) in repeated_seeds:
                    result = dict(ratio=None, wholly_clean=False, reason='reused pair nonce')
                elif not matched_rows(a, b):
                    result = dict(ratio=None, wholly_clean=False, reason='unverified matched prompts')
                else:
                    result = pair_level(a, b, level, psi_max)
                evidence.append(dict(pair=p, **result))
            counted = [e['ratio'] for e in evidence if e['ratio'] is not None]
            results.append(dict(card=card, level=level, n=len(counted), evidence=evidence,
                                median=statistics.median(counted) if counted else None))
    early = completed_pairs == 1 and all(
        r['n'] == 1 and r['evidence'][0]['wholly_clean'] and r['median'] >= bar + margin for r in results)
    final_pass = completed_pairs == MAX_PAIRS and all(r['n'] == MAX_PAIRS and r['median'] >= bar for r in results)
    decision = 'pass' if early or final_pass else 'fail' if completed_pairs == MAX_PAIRS else 'continue'
    return dict(decision=decision, early_pass=early, completed_pairs=completed_pairs,
                bar=bar, margin=margin, baseline=baseline, candidate=candidate, levels=results)


def read_pair_summaries(paths, cards, baseline, candidate):
    """Legacy chain kits write a separate summary (repeat=1) for each pair.

    Number those summaries in launch order; require the same card/arm order
    as alternating interleaved runs. The chain must still check its pinned
    launcher/slot, bucket route and other model-specific correctness gates.
    """
    rows = []
    for p, path in enumerate(paths, 1):
        summary = json.loads(Path(path).read_text())
        order = [baseline, candidate] if p % 2 else [candidate, baseline]
        expected = [(card, arm) for card in cards for arm in order]
        if [(r.get('card'), r.get('arm')) for r in summary['rows']] != expected:
            raise ValueError(f'pair {p}: unexpected card or alternating arm order')
        for row in summary['rows']:
            if row.get('repeat') != 1:
                raise ValueError('split-pair summary must contain repeat 1 only')
            rows.append(dict(row, repeat=p))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bar', type=float, required=True)
    parser.add_argument('--margin', type=float, default=DEFAULT_MARGIN)
    parser.add_argument('--psi-max', type=float, default=5.0)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--cards', nargs='+', required=True)
    parser.add_argument('--levels', required=True, help='comma-separated levels')
    parser.add_argument('--summary', action='append', required=True, help='one summary per pair in launch order')
    parser.add_argument('--candidate-first', action='store_true', help='legacy chains start with candidate, then alternate')
    args = parser.parse_args()
    try:
        first, second = (args.candidate, args.baseline) if args.candidate_first else (args.baseline, args.candidate)
        rows = read_pair_summaries(args.summary, args.cards, first, second)
        verdict = evaluate(rows, args.cards, [int(x) for x in args.levels.split(',')], args.baseline, args.candidate,
                           completed_pairs=len(args.summary), bar=args.bar, margin=args.margin, psi_max=args.psi_max)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'card qualification: {error}\n')
    print(json.dumps(verdict, indent=2, allow_nan=False))
    # 3 is "need more pairs", 1 is final fail, 2 is malformed evidence.
    return {'pass': 0, 'fail': 1, 'continue': 3}[verdict['decision']]


if __name__ == '__main__':
    raise SystemExit(main())
