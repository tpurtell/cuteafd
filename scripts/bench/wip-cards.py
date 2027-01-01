#!/usr/bin/env python3
"""Task-private WIP cards. Build/seal first, then hold one fair serving turn.

The union of the smoke jobs' locks stays held across every arm and repeat, until
the last smoke has torn down. Children inherit CUTEAFD_HW_LOCKS_HELD, so smoke
does not take those locks again. Builds (including legacy builds and seed/GPU
exports) finish before this turn; dry-run runs the launcher's CPU deployment
preflight per arm and card, then prints the turn.

Stopping: SIGTERM, SIGINT or SIGHUP stops the active build or reaches every running smoke, which
tears down its coordinator and Spark workers (bounded, 60 s) before it exits;
wip-cards waits for that (75 s, up to SMOKE_STOP_GRACE_S), starts no further job
and exits 128 + the signal. This fits hwlock.py's 80 s outer stop grace (if
wrapped) and systemd's 90 s stop timeout. Launch it as a systemd user unit with
the defaults (KillMode=control-group, TimeoutStopSec=90 s), e.g.
  systemd-run --user --unit=TASK --collect --setenv=PATH="$PATH" --setenv=HOME="$HOME" \\
    --working-directory=REPO scripts/bench/wip-cards.py ...
and stop it with `systemctl --user stop TASK`: the locks are released only
after the containers are gone. Never pass KillMode=mixed or KillMode=process
(only the main process would be signalled, so smoke would not tear down), a
TimeoutStopSec below 90 s (systemd would SIGKILL the teardown), and never
`systemctl kill -s KILL` or `kill -9` a running card.
"""
from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import contextlib
import datetime
import fcntl
import math
import functools
import itertools
import hashlib
from http.client import HTTPException
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import statistics
import socket
import threading
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts/lib'))
import cuteafd_paths  # noqa: E402
import card_qualification  # noqa: E402
import prefill_timing  # noqa: E402
import wip_slot_lifecycle  # noqa: E402
_cdi_spec = importlib.util.spec_from_file_location('cdi_gpus', REPO / 'scripts/lib/cdi_gpus.py')
_cdi = importlib.util.module_from_spec(_cdi_spec)
_cdi_spec.loader.exec_module(_cdi)
cdi_gpu_args = _cdi.cdi_gpu_args
sys.path.insert(0, str(REPO / 'scripts/lib'))
from wip_aot_scopes import exl3_spark_layouts, family_scopes
_hw_spec = importlib.util.spec_from_file_location('hwlock', REPO / 'scripts/hw/peerswarm_resource.py')
hwlock = importlib.util.module_from_spec(_hw_spec)
_hw_spec.loader.exec_module(hwlock)
# Profilers that wrap a serving process (PROFILE on the coordinator, PROFILE_SPARK
# on Spark workers), and their report suffix.
PROFILER_REPORTS = {'nsys': '.nsys-rep', 'ncu': '.ncu-rep'}
VERIFY_SHAPE = re.compile(r'\d+(x\d+)?(,\d+(x\d+)?)*(@\d+)?')
NSYS_SESSION = 'cuteafd-profile'  # RELEASE_NSYS_SESSION in scripts/lib/release-common.sh
HOSTS = ('ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa', 'kakapo', 'cassowary')
# Dual-use GB10 build seeds (capacity=3 counting build slots + serving Sparks
# ranks 6-7 on 200G RoCE). Keep in sync with release_lan_seed_hosts
# (scripts/lib/release-common.sh).
SEED_HOSTS = ('kakapo', 'cassowary')
SEEDS = ('auto', 'rhea', 'moa', *SEED_HOSTS)
# 'auto': current wip.sh requests one fabric Spark. A named seed
# is a placement request (wip.sh --seed).
DEFAULT_SEED = 'auto'
CORRECTNESS = {'sim-5090', 'fidelity', 'cache', 'image', 'no-fit', 'packed-check'}
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*\Z')
ANSI = re.compile(r'\x1b\[[0-9;]*m')
DRAFTER_MS_METRIC = 'drafter ms/cycle'
METRICS = ('C1', 'C8', '8K', 'kl', 'top1', 'pool', 'readiness_s')
# Before -> after table: baseline card metrics, then the client sweep's levels
# (sweep C<n>) and post-load C1, which are separate measurements.
SUMMARY_METRICS = ('C1', 'C8', 'sweep C1', 'sweep C4', 'sweep C8', 'sweep C16', 'sustained C1', 'sustained C4', 'sustained C8', 'sustained C16', 'post-load C1', '8K', '8K w/tail', DRAFTER_MS_METRIC, 'kl', 'top1', 'pool', 'readiness_s')
FIDELITY_PANELS = {'fidelity', 'fidelity_full'}
IMAGE_PREFIX_PROBES = {'image-prefix', 'image-prefix-partial'}
IMAGE_PROBES = {'image'} | IMAGE_PREFIX_PROBES
SCOPED_PANELS = {'hardware', 'configuration', 'decode_content', 'concurrency', 'spec_lossless_set'}
LOWER_IS_BETTER = {'kl', 'readiness_s', DRAFTER_MS_METRIC}  # also every 'prefill N TTFT s'
EARLY_STOP_MIN_REPEATS = 2
EARLY_STOP_NOISE_FLOOR_MIN_PCT = 0.5
EARLY_STOP_EFFECT_FLOOR_PCT = 2.0
EARLY_STOP_NOISE_MULTIPLIER = 3.0
EARLY_STOP_SECONDARY_REGRESSION_PCT = 1.0
CONFOUNDING_PAIR_FIELDS = (
    'unmatched_prompt_repeats',
    'unverifiable_prompt_repeats',
    'contaminated_repeats',
    'power_limit_mismatch_repeats',
    'asymmetric_retry_repeats',
    'throttle_excluded_repeats',
    'empty_clean_window_repeats',
    'window_count_mismatch_repeats',
)


def is_lower_is_better(metric):
    """Whether smaller numeric values represent an improvement for `metric`."""
    return metric in LOWER_IS_BETTER or metric.endswith((' TTFT s', ' ms/cycle', '_ms', '_us'))


def is_tok_s_metric(metric):
    """Delivered throughput (tok/s) metrics: decode levels, sustained levels, and prefill points."""
    if decode_metric(metric):
        return True
    if metric in ('8K', '8K w/tail'):
        return True
    if metric.startswith('prefill ') and not metric.endswith(' TTFT s'):
        return True
    return False


def _metric_raw_value(row, metric):
    """Numeric value for `metric` from `row`, falling back to trace medians for drafter ms/cycle."""
    if not isinstance(row, dict):
        return None
    val = row.get(metric)
    if val is None and metric == DRAFTER_MS_METRIC:
        trace = row.get('trace') or {}
        if isinstance(trace, dict):
            val = trace.get('draft_ms_median')
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val <= 0:
                val = None
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return val
    return None


def prompt_identity(row, metric):
    """The exact-prompt hash behind a row's decode metric (`prompt_identity`),
    or None when its card or sweep predates fixed decode prompts."""
    return (row.get('prompt_identity') or {}).get(metric)


def record_prompt_identity(row, metric, sha, prompts):
    """Keeps a decode metric's fixed-prompt identity: the timed request text's
    hash and the prompt set (cuteafd-bench `text::DECODE_PROMPTS`) behind it."""
    if sha:
        row.setdefault('prompt_identity', {})[metric] = sha
    if prompts:
        row['decode_prompts'] = prompts


def output_identity(row, metric):
    """The exact-output text hash behind a row's decode metric (`output_identity`),
    or None when absent."""
    return (row.get('output_identity') or {}).get(metric)


def record_output_identity(row, metric, sha):
    """Keeps a decode metric's exact generated-output hash (`text::outputs_sha256`)."""
    if sha:
        row.setdefault('output_identity', {})[metric] = sha


DEFAULT_WINDOW_CPU_PSI_MAX = 5.0
DEFAULT_WINDOW_CAPTURES_MAX = 20
DEFAULT_DIRTY_WINDOW_RETRIES = 2
MAX_DIRTY_WINDOW_RETRIES = 10
MAX_LEVEL_REPEATS = 11


def parse_window_cpu_psi_max(value):
    """Parse --window-cpu-psi-max: finite float in 0..=100, or 'none'/'off' to disable."""
    text = str(value).strip().lower()
    if text in ('none', 'off'):
        return None
    try:
        number = float(text)
    except ValueError:
        raise ValueError(f'--window-cpu-psi-max must be a number in 0..100 or "none", got {value!r}') from None
    if not (math.isfinite(number) and 0.0 <= number <= 100.0):
        raise ValueError(f'--window-cpu-psi-max must be finite in 0..100 or "none", got {value!r}')
    return number


def parse_window_captures_max(value):
    """Parse --window-captures-max: non-negative integer, or 'none'/'off' to disable."""
    text = str(value).strip().lower()
    if text in ('none', 'off'):
        return None
    if not text.isascii() or not text.isdigit():
        raise ValueError(f'--window-captures-max must be a non-negative integer or "none", got {value!r}')
    return int(text)


def _compact_attempt(attempt, selected, value_key='aggregate_tok_s'):
    # Request throttle covers the timed wave. The surrounding thermal and
    # fabric samples have their own bounds and can also cover counter queries.
    thermal = attempt.get('thermal') or {}
    fabric = attempt.get('fabric') or {}
    if fabric and fabric.get('ports') is None:
        # Use the same empty sample set for the audit and timed rerun checks.
        fabric = dict(fabric, ports=[])
    health = attempt.get('window_health') or {}
    return dict(
        attempt=attempt.get('attempt', 0),
        selected=attempt['attempt'] == selected if selected is not None and attempt.get('attempt') is not None else None,
        value=attempt.get(value_key),
        window_wall_s=health.get('window_wall_s'),
        cpu_psi_total_delta_us=health.get('cpu_psi_total_delta_us'),
        throttle=attempt.get('throttle'),
        thermal_bounds={k: thermal.get(k) for k in ('from_s', 'to_s')} if thermal else None,
        fabric_samples=[{k: port.get(k) for k in ('host', 'device', 'port', 'sampled_start_s', 'sampled_end_s')}
                        for port in fabric.get('ports', [])],
        fabric_rerun_reasons=fabric_rerun_reasons([fabric]) if fabric else None,
        window_cpu_psi_pct=health.get('window_cpu_psi_pct'),
        cpu_psi_avg10=health.get('cpu_psi_avg10'),
        effective_cpu_psi_pct=health.get('effective_cpu_psi_pct'),
        graph_captures_delta=health.get('graph_captures_delta'),
        decode_captures_delta=health.get('decode_captures_delta'),
        dirty=bool(health.get('dirty')),
        dirty_reasons=list(health.get('dirty_reasons') or []),
        prompt_sha256=attempt.get('prompt_sha256'),
        output_sha256=attempt.get('output_sha256'),
    )


_WINDOW_HEALTH_KEYS = ('window_health', 'attempts', 'windows', 'level_summary', 'contaminated')


def _point_window_health(point):
    """Derive shared window-health counts and metrics from a decode or prefill point,
    or None if the point carries no window-health provenance."""
    if not isinstance(point, dict) or not any(k in point for k in _WINDOW_HEALTH_KEYS):
        return None
    health = point.get('window_health') or {}
    windows = point.get('windows') or []
    summary = point.get('level_summary') or {}
    attempts = point.get('attempts') or []
    total_windows = summary.get('total_windows', len(windows) if windows else 1)
    contaminated = bool(point.get('contaminated'))
    if summary:
        clean_windows = summary.get('clean_windows', 0)
        dirty_windows = summary.get('dirty_windows', total_windows - clean_windows)
        attempts_total = summary.get('total_attempts', sum(max(1, len(w.get('attempts') or [])) for w in windows))
    else:
        clean_windows = 0 if contaminated else 1
        dirty_windows = 1 if contaminated else 0
        attempts_total = max(1, len(attempts))
    entry = dict(
        window_cpu_psi_pct=health.get('window_cpu_psi_pct'),
        cpu_psi_avg10=health.get('cpu_psi_avg10'),
        effective_cpu_psi_pct=health.get('effective_cpu_psi_pct'),
        graph_captures_delta=health.get('graph_captures_delta'),
        dirty=bool(health.get('dirty')),
        dirty_reasons=list(health.get('dirty_reasons') or []),
        contaminated=contaminated,
        selected_attempt=point.get('selected_attempt', 0),
        attempts_total=attempts_total,
        retries_used=max(0, attempts_total - total_windows),
        total_windows=total_windows,
        clean_windows=clean_windows,
        dirty_windows=dirty_windows,
    )
    if 'used_windows' in summary:
        entry['used_windows'] = list(summary['used_windows'])
    return entry


def record_window_health(row, metric, point):
    """Store per-metric timed-window health, retry, and repeat provenance on a summary row."""
    entry = _point_window_health(point)
    if entry is None:
        return
    if point.get('level_repeats'):
        entry['level_repeats'] = point['level_repeats']
    row.setdefault('window_health', {})[metric] = entry


def _sweep_metric(point):
    phase = point.get('phase', 'levels')
    c = point.get('c')
    return (f'sustained C{c}' if phase == 'sustained' else
            'post-load C1' if phase == 'post_load' else f'sweep C{c}')


def _power_limits(row, metric, matched):
    """Selected final-pass samples by window and physical GPU, never the governor snapshot."""
    point = next((p for p in reversed(row.get('sweep') or []) if _sweep_metric(p) == metric), None)
    if not point:
        return {}
    limits = {}
    for i, window in enumerate(point.get('windows') or [point], 1):
        number = window.get('window', i)
        if number not in matched:
            continue
        for gpu in (window.get('thermal') or {}).get('gpus') or []:
            uuid = gpu.get('uuid')
            watts = gpu.get('power_limit_w') or {}
            lo, hi = watts.get('min'), watts.get('max')
            if (uuid and all(type(v) in (int, float) and math.isfinite(v) for v in (lo, hi))
                    and 0 < lo <= hi):
                limits[number, uuid] = lo, hi
    return limits


def _power_limit_mismatch(base, cand, metric, wp):
    # Overlapping ranges are inconclusive. Different draws or mean caps alone
    # can reflect workload variation under the same dynamic governor.
    matched = {w['window'] for w in wp['attempt_windows'] if w['matched']} if wp else {1}
    a, b = (_power_limits(row, metric, matched) for row in (base, cand))
    return any(a[k][1] < b[k][0] or b[k][1] < a[k][0] for k in a.keys() & b.keys())


def sweep_window_rows(sweep):
    """Extract per-timed-window audit rows across all passes of a sweep.json."""
    rows = []
    if not isinstance(sweep, dict):
        return rows
    passes = sweep.get('passes') or [sweep]
    for index, one in enumerate(passes):
        pass_num = one.get('pass') or (index + 1)
        for point in one.get('points', []):
            summary_fields = _point_window_health(point)
            if summary_fields is None:
                continue
            phase = point.get('phase', 'levels')
            c = point.get('c')
            metric = _sweep_metric(point)
            band = f'{phase} C{c}'
            windows = point.get('windows') or []
            attempts = point.get('attempts') or []
            item = {
                'pass': pass_num,
                'band': band,
                'metric': metric,
                'value': point.get('aggregate_tok_s'),
                'level_repeats': point.get('level_repeats') or 1,
                **summary_fields,
                'prompt_sha256': point.get('prompt_sha256'),
                'output_sha256': point.get('output_sha256'),
            }
            if attempts:
                item['attempts'] = [_compact_attempt(a, point.get('selected_attempt')) for a in attempts]
            if windows:
                item['windows'] = [dict(
                    window=w.get('window', wi + 1),
                    value=w.get('aggregate_tok_s'),
                    contaminated=bool(w.get('contaminated')),
                    selected_attempt=w.get('selected_attempt', 0),
                    window_health=w.get('window_health') or {},
                    prompt_sha256=w.get('prompt_sha256'),
                    output_sha256=w.get('output_sha256'),
                    attempts=[_compact_attempt(a, w.get('selected_attempt')) for a in (w.get('attempts') or [])],
                ) for wi, w in enumerate(windows)]
            rows.append(item)
        for point in one.get('prefill', []):
            summary_fields = _point_window_health(point)
            if summary_fields is None:
                continue
            length = point.get('length')
            metric = f'prefill {length}'
            attempts = point.get('attempts') or []
            item = {
                'pass': pass_num,
                'band': metric,
                'metric': metric,
                'value': point.get('tok_s'),
                'level_repeats': 1,
                **summary_fields,
                'prompt_sha256': point.get('prompt_sha256'),
                'output_sha256': None,
            }
            if attempts:
                item['attempts'] = [_compact_attempt(a, point.get('selected_attempt'), 'tok_s') for a in attempts]
            rows.append(item)
    return rows


def _window_contaminated(entry):
    """True when a single timed window (or K=1 sweep-window item) ended contaminated."""
    if entry.get('contaminated'):
        return True
    health = entry.get('window_health')
    if isinstance(health, dict) and health.get('dirty'):
        return True
    return bool(entry.get('dirty')) and not entry.get('windows')


def window_records(row, metric):
    """A row's timed windows for one sweep metric in its headline (final) pass, as
    normalized dicts; None without window records."""
    items = [w for w in row.get('sweep_windows') or [] if w.get('metric') == metric]
    if not items:
        return None
    last = max(w.get('pass', 1) for w in items)
    item = [w for w in items if w.get('pass', 1) == last][-1]
    raw_windows = item.get('windows') or [item]
    return [dict(
        window=w.get('window', i + 1),
        attempt=w.get('selected_attempt', 0),
        value=w.get('value'),
        contaminated=_window_contaminated(w),
        prompt_sha256=w.get('prompt_sha256'),
        output_sha256=w.get('output_sha256'),
    ) for i, w in enumerate(raw_windows)]


def window_attempts(row, metric):
    """A row's timed windows for one sweep metric in its headline (final) pass, as
    (selected attempt index, value) per window; None without window records."""
    records = window_records(row, metric)
    return None if records is None else [(w['attempt'], w['value']) for w in records]


def _window_prompts_match(pa, pb, check_prompts):
    if not check_prompts:
        return True
    if pa is not None and pb is not None:
        return pa == pb
    return pa is None and pb is None


def matched_window_pair(baseline, candidate, metric):
    """Pairs two arms' timed sweep windows on the intersection of clean, prompt-matched
    windows, and within that intersection checks retry-attempt parity (`attempt k` with `k`).

    `sweep.rs` aggregates a K-window level across clean windows only when any exist, so
    dropping capture- or PSI-dirty windows on one arm leaves the two arms' headline values
    on different prompt subsets. Comparing only the clean, prompt-matched intersection
    eliminates cross-prompt bias; an empty clean intersection fails closed (`None`).

    Returns None when neither row carries `sweep_windows` records for `metric` (legacy
    `sweep.json` compatibility)."""
    ra, rb = window_records(baseline, metric), window_records(candidate, metric)
    if ra is None and rb is None:
        return None
    def _synthetic(row):
        return [dict(window=1, attempt=0, value=row.get(metric), contaminated=False,
                     prompt_sha256=prompt_identity(row, metric), output_sha256=output_identity(row, metric))]
    ra = ra if ra is not None else _synthetic(baseline)
    rb = rb if rb is not None else _synthetic(candidate)

    check_prompts = decode_metric(metric)
    same_len = len(ra) == len(rb)
    multi_window = same_len and len(ra) > 1
    total_windows = max(len(ra), len(rb))
    baseline_clean = [w['window'] for w in ra if not w['contaminated']]
    candidate_clean = [w['window'] for w in rb if not w['contaminated']]

    windows = []
    if same_len:
        for i, (x, y) in enumerate(zip(ra, rb)):
            win_num = x['window'] if x['window'] == y['window'] else (i + 1)
            p_match = _window_prompts_match(x['prompt_sha256'], y['prompt_sha256'], check_prompts)
            oa, ob = x['output_sha256'], y['output_sha256']
            o_match = (oa == ob) if (oa is not None and ob is not None) else None
            # `sweep.rs` drops dirty windows only when K > 1; for K == 1 (and prefill
            # points) both arms always report the same sole window, so contamination
            # stays flag-only (`contaminated_repeats`) without dropping the pair.
            in_clean = ((not x['contaminated']) and (not y['contaminated']) and p_match) if multi_window else True
            a_match = x['attempt'] == y['attempt']
            windows.append(dict(
                window=win_num,
                baseline_value=x['value'],
                candidate_value=y['value'],
                baseline_clean=not x['contaminated'],
                candidate_clean=not y['contaminated'],
                prompt_matched=p_match,
                output_matched=o_match,
                in_clean_intersection=in_clean,
                baseline_attempt=x['attempt'],
                candidate_attempt=y['attempt'],
                attempt_matched=a_match,
            ))

    clean_windows = [w for w in windows if w['in_clean_intersection']]
    clean_intersection = [w['window'] for w in clean_windows]
    clean_pairs = [(w['baseline_value'], w['candidate_value']) for w in clean_windows
                   if isinstance(w['baseline_value'], (int, float)) and isinstance(w['candidate_value'], (int, float))]

    matched_windows = [w for w in clean_windows if w['attempt_matched']]
    matched_pairs = [(w['baseline_value'], w['candidate_value']) for w in matched_windows
                     if isinstance(w['baseline_value'], (int, float)) and isinstance(w['candidate_value'], (int, float))]
    matched_base = statistics.median(a for a, _ in matched_pairs) if matched_pairs else None
    matched_cand = statistics.median(b for _, b in matched_pairs) if matched_pairs else None
    clean_ratio = (matched_cand / matched_base) if (matched_base and matched_cand is not None) else None
    matched_delta = (matched_cand - matched_base) if (matched_base is not None and matched_cand is not None) else None
    matched_percent = (100 * (matched_cand - matched_base) / matched_base) if (matched_base and matched_cand is not None) else None

    attempt_windows = [dict(window=w['window'], baseline_attempt=w['baseline_attempt'],
                            candidate_attempt=w['candidate_attempt'], matched=w['attempt_matched'])
                       for w in clean_windows]
    output_differs_in_clean = [w['window'] for w in clean_windows if w['output_matched'] is False]
    if not clean_windows:
        paired_output_matched = None
    elif output_differs_in_clean:
        paired_output_matched = False
    elif all(w['output_matched'] is True for w in clean_windows):
        paired_output_matched = True
    else:
        paired_output_matched = None

    window_count_mismatch = not same_len
    subset_mismatch = multi_window and (
        (baseline_clean != candidate_clean) or any(
            w['baseline_clean'] and w['candidate_clean'] and not w['prompt_matched'] for w in windows
        )
    )
    empty_clean = multi_window and len(clean_pairs) == 0

    return dict(
        total_windows=total_windows,
        baseline_window_count=len(ra),
        candidate_window_count=len(rb),
        window_count_mismatch=window_count_mismatch,
        baseline_clean_windows=baseline_clean,
        candidate_clean_windows=candidate_clean,
        clean_intersection=clean_intersection,
        subset_mismatch=subset_mismatch,
        empty_clean_intersection=empty_clean,
        clean_pairs=clean_pairs,
        clean_baseline_value=statistics.median(a for a, _ in clean_pairs) if clean_pairs else None,
        clean_candidate_value=statistics.median(b for _, b in clean_pairs) if clean_pairs else None,
        clean_ratio=clean_ratio,
        matched_pairs=matched_pairs,
        matched_baseline_value=matched_base,
        matched_candidate_value=matched_cand,
        matched_delta=matched_delta,
        matched_percent=matched_percent,
        attempt_windows=attempt_windows,
        all_attempts_matched=all(w['matched'] for w in attempt_windows),
        output_differs_in_clean=output_differs_in_clean,
        paired_output_matched=paired_output_matched,
        windows=windows,
    )


def matched_attempt_pair(baseline, candidate, metric):
    """Pairs two arms' metric on the intersection of clean, prompt-matched windows
    with matched retry attempt indices (`attempt k` with `k`).

    A dirty-window retry resends its window's prompts into a warm mapped-table (Engram)
    cache, and asymmetric clean-window filtering in `sweep.rs` leaves the two arms'
    headline medians on different prompt subsets. Returns `(baseline value, candidate
    value, windows)`: the rows' values when every window is clean, prompt-matched, and
    selected the same attempt index in both arms, else the medians over the clean,
    prompt-matched windows that matched attempt indices; `(None, None, windows)` when
    none did or when the arms have different window counts. `windows` lists each
    clean-intersection window's attempt indices and whether they matched; empty without
    window records, on window-count mismatch, or on an empty clean intersection.
    Kit analyzers pairing windows themselves use the same rule."""
    wp = matched_window_pair(baseline, candidate, metric)
    if wp is None:
        return baseline.get(metric), candidate.get(metric), []
    if wp['window_count_mismatch'] or wp['empty_clean_intersection']:
        return None, None, []
    if not wp['subset_mismatch'] and wp['all_attempts_matched'] and len(wp['clean_intersection']) == wp['total_windows']:
        return baseline.get(metric), candidate.get(metric), wp['attempt_windows']
    return wp['matched_baseline_value'], wp['matched_candidate_value'], wp['attempt_windows']


def sweep_retry_extra_requests(sweep):
    """Total extra request admissions caused by dirty-window retries across all passes.
    Verifies every retry attempt kept the exact same `prompt_sha256` as attempt 0."""
    if not isinstance(sweep, dict):
        return 0
    extra = 0
    for one in (sweep.get('passes') or [sweep]):
        for point in one.get('points', []):
            c = point.get('c') or 1
            windows = point.get('windows') or [point]
            for window in windows:
                attempts = window.get('attempts') or []
                if len(attempts) <= 1:
                    continue
                base_sha = attempts[0].get('prompt_sha256')
                if not base_sha or any(a.get('prompt_sha256') != base_sha for a in attempts[1:]):
                    raise ValueError(f"dirty window retry changed prompt_sha256 for {point.get('phase', 'levels')} C{c}")
                extra += (len(attempts) - 1) * int(c)
        for point in one.get('prefill', []):
            attempts = point.get('attempts') or []
            if len(attempts) <= 1:
                continue
            base_sha = attempts[0].get('prompt_sha256')
            if not base_sha or any(a.get('prompt_sha256') != base_sha for a in attempts[1:]):
                raise ValueError(f"dirty window retry changed prompt_sha256 for prefill {point.get('length')}")
            extra += len(attempts) - 1
    return extra


_matched_hashes_equal = card_qualification.matched_hashes_equal


def decode_metric(metric):
    """Decode rates, whose value follows the prompt's greedy text and drafts."""
    return metric in ('C1', 'C8') or metric.startswith(('sweep C', 'sustained C', 'post-load C'))


def throttle_verdict(row, metric):
    """A decode metric's own-interval verdict (cuteafd-bench `throttle::Throttle`,
    kept as `row['throttle'][metric]`): clean, throttled, unknown, or None."""
    return ((row.get('throttle') or {}).get(metric) or {}).get('verdict')


def throttled(row, metric):
    """Whether a row's decode metric cannot count as a clean measurement: it ran
    throttled, or part of its interval had no throttle reading (unknown)."""
    return throttle_verdict(row, metric) in ('throttled', 'unknown')


def record_throttle(row, metric, record):
    """Keeps a decode metric's throttle record from its card entry or sweep point."""
    if isinstance(record, dict):
        row.setdefault('throttle', {})[metric] = record


def metric_value(row, metric):
    """A row's numeric metric, or None when absent, throttled or throttle-unknown."""
    value = _metric_raw_value(row, metric)
    return value if value is not None and not throttled(row, metric) else None


FAILURE = re.compile(r'(?i)(\berror\b|\bpanicked\b|\bfatal\b|\bfailed\b|undefined symbol|no such file|refus|exited:|timed out|out of memory|traceback)')
@functools.lru_cache(maxsize=None)
def bench_panels(binary='cuteafd'):
    """Ask the host cuteafd binary (`cuteafd bench panels --json`) for the selectable panel ids."""
    cmd = str(binary or shutil.which('cuteafd') or 'cuteafd')
    try:
        result = subprocess.run([cmd, 'bench', 'panels', '--json'],
                                capture_output=True, text=True, timeout=30)
    except OSError as error:
        raise ValueError(f'{cmd} bench panels --json failed: {error}') from error
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()[-1:]
        raise ValueError(f'{cmd} bench panels --json failed: {detail}')
    try:
        panels = json.loads(result.stdout)
    except ValueError as error:
        raise ValueError(f'{cmd} bench panels --json returned invalid JSON: {error}') from error
    if not isinstance(panels, list) or not panels or not all(isinstance(p, str) and p for p in panels):
        raise ValueError(f'{cmd} bench panels --json returned invalid panel list')
    return frozenset(panels)


def short_instance(value):
    if not NAME.fullmatch(value):
        raise ValueError('invalid instance: ' + value)
    return value if len(value) <= 41 else value[:32] + '-' + hashlib.sha256(value.encode()).hexdigest()[:8]


def launcher_defaults(repo=REPO):
    """Read the launcher's default EXPERT_PORT and ADDR from scripts/launch/run-family.sh."""
    text = (Path(repo) / 'scripts/launch/run-family.sh').read_text()
    defaults = {match[1]: match[2] for match in re.finditer(r'\$\(get\s+(EXPERT_PORT|ADDR)\s+([^\s")]+)\)', text)}
    if {'EXPERT_PORT', 'ADDR'} - defaults.keys():
        raise ValueError('missing EXPERT_PORT/ADDR defaults in scripts/launch/run-family.sh')
    return defaults


LAUNCHER_DEFAULTS = launcher_defaults()


def resolve_container_keys(entry):
    """Resolve and validate the container-name and endpoint keys a launch uses."""
    values = entry.get('set', {})
    instance = str(values.get('INSTANCE', ''))
    if not instance or len(instance) > 41 or not NAME.fullmatch(instance):
        raise ValueError(f'INSTANCE must be [A-Za-z0-9_.-] (1..41 chars): {instance!r}')
    port = str(values['EXPERT_PORT']) if 'EXPERT_PORT' in values else LAUNCHER_DEFAULTS['EXPERT_PORT']
    if not port.isascii() or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise ValueError(f'EXPERT_PORT must be in 1..65535: {port!r}')
    addr = str(values['ADDR']) if 'ADDR' in values else LAUNCHER_DEFAULTS['ADDR']
    sparks = list(entry.get('sparks', []))
    for host in sparks:
        if not isinstance(host, str) or not NAME.fullmatch(host) or host not in HOSTS:
            raise ValueError(f'invalid Spark host: {host!r}')
    return dict(instance=instance, expert_port=port, addr=addr, sparks=sparks)


def container_targets(job):
    resolved = resolve_container_keys(job['entry'])
    targets = [('raptor', 'cuteafd-coordinator-' + resolved['instance'])]
    targets += [(host, f"cuteafd-spark-expert-{host}-{resolved['expert_port']}") for host in job.get('spark_role_hosts', resolved['sparks'])]
    return targets


def load_lossless_set(path):
    """An absolute, checked spec_lossless_set case file; the server re-validates."""
    path = Path(path).expanduser().resolve()
    cases = json.loads(path.read_text())
    if not isinstance(cases, list) or not cases or len(cases) > 64:
        raise ValueError(f'{path}: a lossless set is a JSON list of 1 to 64 cases')
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) - {'id', 'prompt', 'nonce', 'source', 'reconstructed'} \
                or not all(isinstance(case.get(k), str) and case[k].strip() for k in ('id', 'prompt', 'nonce')):
            raise ValueError(f'{path}: each case needs string id, prompt and nonce (optional source, reconstructed)')
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', case['id']) or case['id'] in ids:
            raise ValueError(f"{path}: invalid or duplicate case id {case['id']!r}")
        if re.search(r'[\[\]\x00-\x1f]', case['nonce']):
            raise ValueError(f"{path}: case {case['id']}: nonce has brackets or control characters")
        ids.add(case['id'])
    return str(path)


def parse_lossless_dump(text, set_path=None):
    """`CASE[,CASE...]:START-END` for the spec_lossless_set panel's full-vocabulary row dumps:
    both arms, rows predicting generated tokens START..END (inclusive, 0..127)."""
    match = re.fullmatch(r'([A-Za-z0-9_.,-]+):(\d+)-(\d+)', text.strip())
    if not match:
        raise ValueError(f'{text!r}: expected CASE[,CASE...]:START-END, e.g. code-2:70-80')
    cases = match.group(1).split(',')
    start, end = int(match.group(2)), int(match.group(3))
    if not all(cases) or len(set(cases)) != len(cases) or not start <= end <= 127:
        raise ValueError(f'{text!r}: distinct case ids and a window 0 <= START <= END <= 127')
    known = {c['id'] for c in json.loads(Path(set_path or REPO / 'scripts/bench/fixtures/spec-lossless-set-v1.json').read_text())}
    unknown = [c for c in cases if c not in known]
    if unknown:
        raise ValueError(f"{text!r}: cases not in the lossless set: {', '.join(unknown)}")
    return dict(cases=cases, start=start, end=end)


def requested_panels(profile, binary=None):
    if not profile.startswith('panels:'):
        return []
    panels = [p.strip() for p in profile[7:].split(',') if p.strip()]
    if not panels:
        return []
    allowed = bench_panels(binary or shutil.which('cuteafd') or 'cuteafd')
    bad = set(panels) - allowed - {'baseline'}
    if bad:
        raise ValueError('unknown requested panel: ' + ', '.join(sorted(bad)))
    return panels


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def config(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip()
    return values


def run(cmd, **kwargs):
    timeout = kwargs.pop('timeout', 120)
    return subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout, **kwargs)


def card_layout(card, overrides=None):
    """(coordinator GPUs, Spark hosts) a card launches on: its resolved layout.

    The single source every lock derivation follows (#2364): COORDINATOR_GPUS
    (defaulting to the card's gpus) and the first SPARK_COUNT ranks' hosts
    (defaulting to the card's sparks). `overrides` are arm config values,
    applied on top exactly as generate() does.
    """
    values = card.get('resolved_values')
    if values is None:
        values = {**config(card['config']), **card.get('set', {})}
    if overrides:
        values = {**values, **overrides}
    try:
        explicit_gpus = [int(x) for x in str(values.get('COORDINATOR_GPUS', '')).split(',') if x]
    except ValueError:
        raise ValueError('invalid coordinator GPUs') from None
    if explicit_gpus:
        gpus = explicit_gpus
    else:
        gpus = list(card.get('gpus', [0]))
        leased_gpus = hwlock.leased_gpu_devices()
        if leased_gpus and len(gpus) == 1 and gpus[0] not in leased_gpus:
            valid_leased = [g for g in leased_gpus if g in (0, 1)]
            if valid_leased:
                gpus = [valid_leased[0]]
    if not 1 <= len(gpus) <= 2 or len(set(gpus)) != len(gpus) or not set(gpus) <= {0, 1}:
        raise ValueError('invalid coordinator GPUs')
    hosts = list(card.get('sparks', []))
    explicit_spark_hosts = str(values.get('SPARK_HOSTS', '')).strip()
    if explicit_spark_hosts:
        parsed_hosts = [h.strip() for h in explicit_spark_hosts.split(',') if h.strip()]
        if not parsed_hosts or len(set(parsed_hosts)) != len(parsed_hosts) or not set(parsed_hosts) <= set(HOSTS):
            raise ValueError('invalid Spark inventory')
        if 'SPARK_COUNT' in values and str(values['SPARK_COUNT']).strip() != '':
            try:
                count = int(values['SPARK_COUNT'])
            except ValueError:
                raise ValueError('invalid Spark count') from None
            if count != len(parsed_hosts):
                raise ValueError('invalid Spark count')
        return gpus, parsed_hosts
    try:
        count = int(values.get('SPARK_COUNT', len(hosts)))
    except ValueError:
        raise ValueError('invalid Spark count') from None
    if not 0 <= count <= len(HOSTS):
        raise ValueError('invalid Spark count')
    hosts = [values.get(f'SPARK_{i}_HOST', hosts[i] if i < len(hosts) else HOSTS[i]) for i in range(count)]
    if len(set(hosts)) != count or not set(hosts) <= set(HOSTS):
        raise ValueError('invalid Spark inventory')
    return gpus, hosts


def arms_from(values, releases=()):
    arms = {}
    for value in values:
        name, address = value.split('=', 1)
        instance, slot = address.split(':', 1)
        if not all(NAME.fullmatch(x) for x in (name, instance, slot)) or len(instance) > 41 or len(slot) > 64:
            raise ValueError('invalid arm, WIP instance or slot')
        if name in arms or instance in [a['instance'] for a in arms.values()]:
            raise ValueError('arm names and WIP instances must be unique')
        arms[name] = {'instance': instance, 'slot': slot}
    for value in releases:
        name, address = value.split('=', 1)
        instance, tag = address.split(':', 1)
        if not all(NAME.fullmatch(x) for x in (name, instance, tag)) or len(instance) > 41 or len(tag) > 128:
            raise ValueError('invalid release arm, instance or tag')
        if name in arms or instance in [a['instance'] for a in arms.values()]:
            raise ValueError('arm names and instances must be unique')
        arms[name] = {'instance': instance, 'slot': None, 'release': tag}
    return arms


def shared_wip(arms, mappings, builds, parallel):
    if mappings and (builds or parallel != 1):
        raise ValueError('--arm-wip refuses --build and parallel runs')
    for value in mappings:
        name, instance = value.split('=', 1)
        if name not in arms or 'release' in arms[name] or not NAME.fullmatch(instance) or len(instance) > 41:
            raise ValueError('invalid --arm-wip mapping')
        if 'wip_instance' in arms[name]:
            raise ValueError('duplicate --arm-wip mapping')
        arms[name]['wip_instance'] = instance
    # Arms of one WIP instance may name different sealed slots (e.g. a base and a
    # candidate source built in the same instance): launches stage per slot and
    # serving instance (release_wip_serving_layout), and --arm-wip runs one arm
    # at a time, so slots never swap files under each other.


def load_cards(kit, names):
    cards = {}
    for matrix in sorted(kit.glob('matrix-*.json')):
        data = json.loads(matrix.read_text())
        for raw in data['entries']:
            entry = {**data.get('defaults', {}), **raw}
            for flag in ('published', 'profile_published'):
                if flag not in entry and data.get(flag):
                    entry[flag] = data[flag]
            entry['set'] = {**data.get('defaults', {}).get('set', {}), **raw.get('set', {})}
            entry['profile'] = entry.get('profile', data.get('profile', 'smoke'))
            entry['source_matrix'] = str(matrix)
            if entry['name'] in cards:
                raise ValueError('duplicate card name: ' + entry['name'])
            if not NAME.fullmatch(entry['name']):
                raise ValueError('unsafe card name')
            path = Path(entry['config']).expanduser()
            if not path.is_absolute():
                # Kit-relative, else repository-relative (in-repo kits name examples/configs/*).
                path = kit / path if (kit / path).is_file() else REPO / path
            if not path.is_file():
                path = kit / 'cfg' / path.name
            entry['config'] = str(path.resolve())
            cards[entry['name']] = entry
    missing = set(names) - cards.keys()
    if missing:
        raise ValueError('unknown cards: ' + ', '.join(sorted(missing)))
    return [cards[name] for name in names]


def overrides_from(items):
    overrides = {}
    for item in items:
        card, setting = item.split(':', 1)
        key, value = setting.split('=', 1)
        if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key) or '\n' in value or '\r' in value:
            raise ValueError('invalid override')
        if key in {'API_KEY_FILE', 'CUTEAFD_API_KEY', 'WIP_INSTANCE', 'WIP_ROOT', 'INSTANCE', 'BENCH_SIMULATED'}:
            raise ValueError('driver owns override ' + key)
        overrides.setdefault(card, {})[key] = value
    return overrides


def arm_env_from(items, arms):
    """Per-arm private diagnostics, so one sealed binary can run an off/on pair.
    Only CUTEAFD_DIAG_* names: the launcher forwards exactly those, and nothing
    else may differ between arms through the environment."""
    out = {}
    for item in items:
        name, setting = item.split(':', 1)
        key, value = setting.split('=', 1)
        if name not in arms:
            raise ValueError('unknown --arm-env arm: ' + name)
        if not re.fullmatch(r'CUTEAFD_DIAG_[A-Z0-9_]+', key) or '\n' in value or '\r' in value:
            raise ValueError('--arm-env takes CUTEAFD_DIAG_* names only: ' + key)
        out.setdefault(name, {})[key] = value
    return out


def expert_use_from(items, arms):
    """Per arm the saved expert use every one of its starts gets a fresh copy of (#1744). Without one a start has none."""
    for item in items:
        name, file = item.split('=', 1)
        path = Path(file).resolve()
        if name not in arms:
            raise ValueError('unknown --expert-use arm: ' + name)
        if not path.is_file() or not re.fullmatch(r'expert-use-.+\.json', path.name):
            raise ValueError('--expert-use needs an existing expert-use-*.json: ' + file)
        arms[name]['expert_use'] = str(path)


def keep_expert_use(arms, folder):
    """The run's own copy per arm: every repeat and every resume starts from these bytes, whatever happens to the original."""
    for name, arm in arms.items():
        if not arm.get('expert_use'):
            continue
        source = Path(arm['expert_use'])
        kept = Path(folder) / 'expert-use' / name / source.name
        if kept.exists():
            if kept.read_bytes() != source.read_bytes():
                raise ValueError(f'--expert-use {name}={source} is not what this run began with ({kept}); take a new --state')
        else:
            # Whole or not at all: half a copy would look like another content to every resume.
            data = source.read_bytes()
            kept.parent.mkdir(parents=True, exist_ok=True)
            new = kept.with_name(f'{kept.name}.{os.getpid()}-{time.time_ns()}.new')
            fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, 'wb') as file:
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(new, kept)
            except BaseException:
                new.unlink(missing_ok=True)
                raise
        arm['expert_use'] = str(kept)


def probe_selection(items, cards, arms):
    probes = {card['name']: set(card.get('probes', [])) | {'fabric'} for card in cards}
    scoped = {}
    for item in items:
        selector = item.split(':')
        if len(selector) == 2:
            card, values = selector
            arm = None
        elif len(selector) == 3:
            arm, card, values = selector
            if arm not in arms:
                raise ValueError('probe arm must be selected')
        else:
            raise ValueError('probe needs CARD:probes or ARM:CARD:probes')
        if card not in probes:
            raise ValueError('probe card must be selected')
        values = set(filter(None, values.split(',')))
        if not values <= IMAGE_PROBES | {'memory', 'console', 'fabric'}:
            raise ValueError('unknown probe')
        if arm is None:
            probes[card] = values
        else:
            scoped.setdefault(arm, {})[card] = values
    return probes, scoped


# Default --client limit; smoke bounds every hook at 7200 s.
CLIENT_TIMEOUT_S = 3600


def generate(entry, arm_name, arm, state, key_file, overrides, probes, expected_pool, repeat, trace=False, exact_state=None,
             cold_hosts=None, binary=None, client=None, client_timeout=CLIENT_TIMEOUT_S):
    entry = json.loads(json.dumps(entry))
    requested_panels(entry.get('profile', 'smoke'), binary=binary)
    entry['fabric'] = 'fabric' in probes
    gpus, hosts = card_layout(entry, overrides)
    values = entry.pop('resolved_values', None)
    if values is None:
        values = config(entry['config'])
        values.update(entry.pop('set', {}))
    else:
        entry.pop('set', None)
    simulated = values.pop('BENCH_SIMULATED', '') or 'sim5090' in entry['name'] or 'sim-5090' in entry['name']
    values.pop('BENCH_HARDWARE_CLASS', None)
    values.update(overrides)
    ring_expectation = values.pop('BENCH_EXPECT_GLM_RING', None)
    if ring_expectation is not None:
        observer = entry.get('observer')
        if not observer or not observer.get('argv'):
            raise ValueError('BENCH_EXPECT_GLM_RING requires an observer')
        if probes & {'memory', 'console'}:
            raise ValueError('BENCH_EXPECT_GLM_RING requires its own observer, not a probe replacement')
        observer['argv'] = ['env', 'BENCH_EXPECT_GLM_RING=' + ring_expectation, *observer['argv']]
    if 'CUTEAFD_API_KEY' in values:
        raise ValueError('inline API keys are forbidden')
    # The sanitized base also removes publication-only keys from original configs.
    values.pop('SPARK_HOSTS', None)
    count = len(hosts)
    for key in list(values):
        if re.fullmatch(r'SPARK_[0-7]_(HOST|LANE_A|LANE_B)', key):
            del values[key]
    # Only V4.1's launcher reads a secondary rail; other families reject the key.
    lane_b = entry.get('family') == 'deepseek_v41'
    for i, host in enumerate(hosts):
        index = HOSTS.index(host) + 1
        values.update({f'SPARK_{i}_HOST': host, f'SPARK_{i}_LANE_A': f'10.55.0.{index}'})
        if lane_b:
            values[f'SPARK_{i}_LANE_B'] = f'10.55.1.{index}'
    values.update(API_KEY_FILE=str(key_file), ENABLE_BENCH='on', WIP_INSTANCE=arm.get('wip_instance', arm['instance']), INSTANCE=arm['instance'], SPARK_COUNT=str(count), RTX_GPUS=str(len(gpus)), COORDINATOR_GPUS=','.join(map(str, gpus)))
    run_args = ['--wip', arm['slot']]
    if 'release' in arm:
        values.pop('WIP_INSTANCE', None)
        values.pop('WIP_ROOT', None)
        values['COORDINATOR_DOCKER_INFERENCE'] = 'ghcr.io/tpurtell/cuteafd-coordinator:' + arm['release']
        if count > 0:
            values['SPARK_EXPERT_DOCKER_INFERENCE'] = 'ghcr.io/tpurtell/cuteafd-spark-expert:' + arm['release']
        run_args = []
    elif arm.get('root'):
        values['WIP_ROOT'] = arm['root']
    card = entry['name']
    values['INSTANCE'] = short_instance(f"{arm['instance']}-{card}-r{repeat}")
    if len(values['INSTANCE']) > 41:
        raise ValueError('serving INSTANCE exceeds 41 characters')
    label = f'{card}-{arm_name}-r{repeat}' + ('-simulated' if simulated else '')
    dest = state / label
    dest.mkdir(parents=True, exist_ok=True)
    if values.get('PROFILE') or values.get('PROFILE_SPARK') or 'memory' in probes:
        # One per-job directory, mounted on the coordinator and every Spark at
        # the same path; Spark-side files are collected back after the run.
        values['PROFILE_DIR'] = str(dest / 'profile')
        (dest / 'profile').mkdir(exist_ok=True)
        if 'memory' in probes:
            save(dest / 'profile' / 'observer-context.json', {'pending': True})
        # nsys sessions start paused (the coordinator's under PROFILE=nsys, each
        # selected Spark rank's under PROFILE_SPARK=nsys); smoke opens them after
        # the sweep's first warm wave and closes them (writing the reports) at
        # sweep end, or before teardown if the sweep stopped in between.
        sessions = []
        resolved = resolve_container_keys(dict(set=values, sparks=hosts))
        if 'nsys' in values.get('PROFILE', '').split(','):
            # PROFILE_NSYS_ROOT runs its own nsys; the window must talk to the same one.
            nsys = values['PROFILE_NSYS_ROOT'] + '/nsys' if values.get('PROFILE_NSYS_ROOT') else '/usr/local/cuda/bin/nsys'
            sessions.append(['docker', 'exec', 'cuteafd-coordinator-' + resolved['instance'], nsys])
        if values.get('PROFILE_SPARK') == 'nsys':
            for rank in spark_profile_ranks(values, hosts):
                worker = f"cuteafd-spark-expert-{hosts[rank]}-{resolved['expert_port']}"
                sessions.append(['ssh', '-o', 'BatchMode=yes', hosts[rank], 'docker', 'exec', worker, '/usr/local/cuda/bin/nsys'])
        if sessions:
            if not sweeping(entry):
                raise ValueError(card + ': PROFILE=nsys and PROFILE_SPARK=nsys capture the timed sweep; pass --levels, --prefill-lengths or --verify-shapes')
            # A cold window drops the clean page cache first, so the profiled
            # timed wave reads cold (warm-up already ran before the window).
            purge = [cold_purge_argv(cold_hosts)] if cold_hosts else []
            entry['window'] = dict(
                open=dict(argv=window_argv(purge + [s + ['start', '--session=' + NSYS_SESSION] for s in sessions]), timeout_s=300, required=True),
                close=dict(argv=window_argv([s + ['stop', '--session=' + NSYS_SESSION] for s in sessions]), timeout_s=1800, required=True))
    elif 'PROFILE_DIR' in values:
        raise ValueError(card + ': PROFILE_DIR is owned by the driver; set PROFILE only')
    if client and (exact_state or cold_hosts):
        raise ValueError(card + ': --client excludes --exact-state and --cold-window')
    if cold_hosts and entry.get('prefill_lengths'):
        # Every prefill point starts cold: the purge runs before its warm-up and
        # again before its timed request. Decode levels after them are
        # post-prefill, not cold.
        entry['prefill_purge'] = dict(argv=cold_purge_argv(cold_hosts), timeout_s=300, required=True)
    elif cold_hosts and not entry.get('window'):
        if not entry.get('levels'):
            raise ValueError(card + ': --cold-window drops the page cache before the timed sweep; pass --levels or --prefill-lengths')
        if exact_state:
            raise ValueError(card + ': --cold-window and --exact-state both use the measurement window')
        entry['window'] = dict(open=dict(argv=cold_purge_argv(cold_hosts), timeout_s=300, required=True),
                               close=dict(argv=['true'], timeout_s=10, required=True))
    if exact_state:
        # A family's exact prefix-state golden, run against the live server while
        # smoke holds the card's locks (CUTEAFD_SMOKE_URL); output in the job dir.
        if entry.get('window'):
            raise ValueError(card + ': --exact-state uses the measurement window; drop PROFILE=nsys')
        if not (entry.get('levels') or entry.get('prefill_lengths')):
            raise ValueError(card + ': --exact-state runs at the end of the sweep; pass --levels')
        # Smoke exports the live server's address as CUTEAFD_SMOKE_URL to every hook.
        argv = [*exact_state, '--output', str(dest / 'exact-state')]
        entry['window'] = dict(open=dict(argv=['true'], timeout_s=10, required=True),
                               close=dict(argv=['sh', '-c', 'exec "$@" --resume-url "$CUTEAFD_SMOKE_URL"', 'exact-state', *argv],
                                          timeout_s=3600, required=True))
    if entry.get('lossless_dump') or 'image-prefix-partial' in probes:
        # The server writes each dumped probe under this job's directory (mounted at the same path).
        if values.get('PROBE_DUMP_ROOT'):
            raise ValueError(card + ': the selected row dump owns PROBE_DUMP_ROOT; drop the explicit setting')
        root = dest / ('lossless-rows' if entry.get('lossless_dump') else 'image-prefix-rows')
        root.mkdir(exist_ok=True)
        values['PROBE_DUMP_ROOT'] = str(root)
    if trace:
        if values.get('SPECULATION_TRACE'):
            raise ValueError(card + ': --trace owns SPECULATION_TRACE; drop the explicit setting')
        values['SPECULATION_TRACE'] = str(dest / 'speculation-trace.jsonl')
    base = dest / 'base.config'
    base.write_text(''.join(f'{k}={v}\n' for k, v in sorted(values.items())))
    metadata = {k: entry.pop(k) for k in ('source_matrix', 'correctness_only', 'published', 'profile_published', 'compared', 'kind', 'probes', 'expected_pool') if k in entry}
    entry.update(name=label, config=str(base), set=values, gpus=gpus, sparks=hosts, run_args=run_args)
    if arm.get('expert_use'):
        entry['expert_use'] = arm['expert_use']
    job = dict(card=card, arm=arm_name, repeat=repeat, simulated=bool(simulated), state=str(dest), entry=entry, metadata=metadata, probes=probes, expected_pool=expected_pool, trace=bool(trace))
    hook = [sys.executable, str(Path(__file__).resolve())]
    if 'census' in values.get('PROFILE', '').split(',') and sweeping(entry):
        sample = dict(argv=hook + ['--census-final-sample', str(dest / 'job.json')], timeout_s=180, required=True)
        window = entry.setdefault('window', dict(open=dict(argv=['true'], timeout_s=10, required=True)))
        previous = window.get('close')
        if previous:
            sample['argv'] = window_argv([previous['argv'], sample['argv']])
            sample['timeout_s'] += previous.get('timeout_s', 0)
        window['close'] = sample
    timeout = int(entry.get('timeout_s', 900)) + int(entry.get('run_timeout_s', 900)) * entry_passes(entry) * entry_window_scale(entry) + 120
    if probes & {'memory', 'console'} or trace:
        entry['observer'] = dict(argv=hook + ['--observe', str(dest / 'job.json')], timeout_s=min(timeout, 7200),
                                 finish_timeout_s=OBSERVER_FINISH_TIMEOUT_S, required=True)
        if 'memory' in probes:
            entry['observer']['cleanup'] = sampler_cleanup(job)
    # Attest the deployment against the live server before any existing hook or timing.
    previous = entry.get('precheck')
    check = hook + ['--precheck', str(dest / 'job.json')]
    check_timeout = 1800 if probes & IMAGE_PREFIX_PROBES else 180
    if previous:
        check = precheck_argv(check, previous['argv'])
        check_timeout += previous.get('timeout_s', 0)
    entry['precheck'] = dict(argv=check, timeout_s=check_timeout, required=True)
    if 'memory' in probes and hosts and (entry.get('levels') or entry.get('prefill_lengths')):
        sample = dict(argv=hook + ['--spark-memory-boundary', str(dest / 'job.json')], timeout_s=20, required=True)
        window = entry.setdefault('window', dict(open=dict(argv=['true'], timeout_s=10, required=True)))
        previous = window.get('close')
        if previous:
            sample['argv'] = window_argv([previous['argv'], sample['argv']])
            sample['timeout_s'] += previous.get('timeout_s', 0)
        window['close'] = sample
    if client:
        # A client workload against the live server once it is ready, inside the
        # card's turn (smoke's precheck hook: after readiness, before teardown,
        # required). It runs in JOB/client with CUTEAFD_SMOKE_URL, the server's
        # API key file (CUTEAFD_API_KEY_FILE) and CUTEAFD_CLIENT_OUT exported.
        if entry.get('profile') != 'panels:' or entry.get('levels') or entry.get('prefill_lengths') or entry.get('window'):
            raise ValueError(card + ': --client needs --panels none and no sweep, levels or measurement window')
        if not 1 <= client_timeout <= 7200:
            raise ValueError(card + ': --client-timeout must be 1..7200 seconds')
        out = dest / 'client'
        out.mkdir(exist_ok=True)
        argv = ['env', f'CUTEAFD_CLIENT_OUT={out}', f'CUTEAFD_API_KEY_FILE={key_file}',
                'sh', '-c', 'cd "$CUTEAFD_CLIENT_OUT" && exec "$@"', 'client', *client]
        previous = entry.get('precheck')
        entry['precheck'] = dict(argv=precheck_argv(previous['argv'], argv) if previous else argv,
                                 timeout_s=client_timeout + (previous['timeout_s'] if previous else 0), required=True)
        if entry['precheck']['timeout_s'] > 7200:
            raise ValueError(card + ': --client-timeout plus the card\'s own precheck exceeds smoke\'s 7200 s hook limit')
        job['client'] = argv
    # Re-checked at grant: smoke runs prelaunch once it holds this card's locks.
    entry['prelaunch'] = dict(argv=hook + ['--preflight-job', str(dest / 'job.json')], timeout_s=300, required=True)
    if entry.get('family') == 'glm5_flash':
        job['coordinator_host'] = socket.gethostname()
    save(dest / 'job.json', {**job, 'probes': sorted(probes)})
    save(dest / 'matrix.json', dict(build='wip-cards', profile=entry.get('profile', 'smoke'), entries=[entry]))
    return job


def apply_arm_config(job, overrides, unsets):
    """Apply explicit launch-schema edits after generated defaults, on both copies."""
    if not overrides and not unsets:
        return
    if overrides.keys() & unsets:
        raise ValueError('arm config key is both set and unset')
    values = job['entry']['set']
    values.update(overrides)
    for key in unsets:
        values.pop(key, None)
    dest = Path(job['state'])
    Path(job['entry']['config']).write_text(''.join(f'{k}={v}\n' for k, v in sorted(values.items())))
    save(dest / 'matrix.json', dict(build='wip-cards', profile=job['entry'].get('profile', 'smoke'), entries=[job['entry']]))


def parallel_safe(jobs, parallel):
    if parallel <= 1:
        return
    for job in jobs:
        e = job['entry']
        meta = job['metadata']
        kind = meta.get('kind', 'sim-5090' if job['simulated'] else None)
        if not (meta.get('correctness_only') is True or kind in CORRECTNESS) or meta.get('published') or meta.get('compared'):
            raise ValueError('--parallel is correctness-only; performance card: ' + job['card'])
        profile = e.get('profile', 'smoke')
        # Smoke always includes a baseline, even for panels:. Those incidental
        # timings are discarded for correctness-only parallel cards, not compared.
        if meta.get('profile_published'):
            raise ValueError('parallel profile is published')
    for a, b in itertools.combinations(jobs, 2):
        ea, eb = a['entry'], b['entry']
        ra, rb = resolve_container_keys(ea), resolve_container_keys(eb)
        if set(ea['gpus']) & set(eb['gpus']) or set(ra['sparks']) & set(rb['sparks']):
            raise ValueError('parallel cards overlap GPUs or Sparks')
        for key, field in (('ADDR', 'addr'), ('EXPERT_PORT', 'expert_port')):
            if ra[field] == rb[field]:
                raise ValueError('parallel cards overlap ' + key)
        if ra['instance'] == rb['instance']:
            raise ValueError('parallel cards need separate instances')


def schedule(cards, arms, repeats, interleave):
    for repeat in range(1, repeats + 1):
        for card in cards:
            order = list(arms.items())
            if interleave and repeat % 2 == 0:
                order.reverse()
            for name, arm in order:
                yield card, name, arm, repeat


def smoke_groups(jobs, parallel):
    if parallel > 1 and len({j['arm'] for j in jobs}) == 1:
        return [jobs]
    return [[job] for job in jobs]


def layout_locks(layouts):
    """The locks a serving turn needs, from resolved (GPUs, Spark hosts) layouts.

    Mirrors smoke.rs locks_for: every coordinator GPU the layout resolves to,
    `sparks` only when a pool host (ostrich/dodo/emu/kiwi) is attached,
    rhea/moa when those out-of-pool hosts are used, and dual-use build seeds
    (kakapo/cassowary) together with their `-gpu` companion locks so serving
    cards exclude standalone GPU leases (and acquire `--exclusive` to block
    concurrent build slots). `exclusive` is a scheduling rule inside one smoke
    run (V4.1 runs alone), not a claim on both GPUs: it never widens this set
    (#2364). GPU0 no longer implies `sparks`; card_layout resolves SPARK_COUNT
    and the hosts explicitly, so a zero-Spark layout takes no pool lock.
    """
    names = set()
    for gpus, hosts in layouts:
        if set(hosts) & set(HOSTS[:4]):
            names.add('sparks')
        names.update(f'gpu{gpu}' for gpu in gpus)
        names.update(set(hosts) & {'rhea', 'moa', *SEED_HOSTS})
        for seed in set(hosts) & set(SEED_HOSTS):
            names.add(f'{seed}-gpu')
    return hwlock.canonical(names)


def serving_locks(jobs):
    """The serving turn's lock set; mirror of smoke.rs locks_for (parity test)."""
    layouts = []
    for job in jobs:
        entry = job['entry']
        gpus = entry.get('gpus')
        layouts.append(([0] if gpus is None else gpus, entry.get('sparks') or []))
    return layout_locks(layouts)


# Driver work per job inside the turn beyond smoke's own budgets: the at-grant
# job preflight, the leftover-container check and result collection.
JOB_DRIVER_SLACK_S = 600


def sweeping(entry):
    """Whether smoke runs a client-side sweep: decode levels, prefill lengths or verify shapes."""
    return bool(entry.get('levels') or entry.get('prefill_lengths') or entry.get('sweep_verify'))


# Same-server passes: smoke caps them like the server caps panel passes.
MAX_SWEEP_PASSES = 20


def entry_passes(entry):
    """Same-server passes of the sweep and context_load (`sweep_passes`, default 1)."""
    return int(entry.get('sweep_passes') or 1)


def entry_window_scale(entry):
    """Upper-bound multiplier for sweep_window repeats and dirty-window retries."""
    window = entry.get('sweep_window') or {}
    level_repeats = int(window.get('level_repeats') or 1)
    dirty_retries = int(window.get('dirty_retries') or 0)
    return level_repeats * (1 + dirty_retries)


def runs_context_load(profile):
    """Whether a profile runs the server's context_load panel (explicit panels, or the
    built-in profiles that plan it)."""
    if profile.startswith('panels:'):
        return 'context_load' in [p.strip() for p in profile[7:].split(',')]
    return profile in ('long', 'full')


def pass_snapshots(sweep, context_records):
    """Every same-server pass's per-band evidence, in order: the sweep's points
    (speed), prefill points, graph bands (#2649 deltas, #2670 sites and thermals)
    and phase thermals, plus that pass's context_load points and bands. Bands
    carry their pass number when there is more than one pass."""
    sweeps = (sweep.get('passes') or [sweep]) if sweep else []
    count = max(len(sweeps), len(context_records))
    if count <= 1:
        return []
    snapshots = []
    for index in range(count):
        number = index + 1
        snapshot = dict(passes=count, **{'pass': number})
        if index < len(sweeps):
            one = sweeps[index]
            snapshot['sweep'] = dict(points=one.get('points', []), prefill=one.get('prefill', []),
                                     thermal=one.get('thermal', {}),
                                     graph_bands=[{**band, 'pass': number} for band in one.get('graph_bands', [])])
            if one.get('verify'):
                snapshot['sweep']['verify'] = one['verify']
        if index < len(context_records):
            record = context_records[index]
            snapshot['context_load'] = dict(points=record.get('points', []), thermal=record.get('thermal'),
                                            graph_bands=[{**band, 'pass': number} for band in record.get('graph_bands', [])])
        snapshots.append(snapshot)
    return snapshots


def job_max_run(job):
    """Old worst-case hold bound: smoke's launch and run budget
    (timeout_s + run_timeout_s + 120 s, the observer's bound), every hook's own
    timeout, smoke's teardown and the driver's checks around it."""
    entry = job['entry']
    dirty_retries = int((entry.get('sweep_window') or {}).get('dirty_retries') or 0)
    # run_timeout_s bounds each same-server pass (smoke scales the panel deadline);
    # dirty retries and per-level repeats scale the sweep run bound accordingly.
    run = int(entry.get('run_timeout_s', 900)) * entry_passes(entry) * entry_window_scale(entry)
    bound = int(entry.get('timeout_s', 900)) + run + 120
    if sweeping(entry) and entry.get('profile') != 'panels:':
        bound += run  # panels and a sweep: smoke bounds only the panels by run_timeout_s
    hooks = [entry.get('prelaunch'), entry.get('precheck'), *(entry.get('window') or {}).values()]
    bound += sum(int(hook['timeout_s']) for hook in hooks if hook)
    if entry.get('prefill_purge'):
        # Before each prefill point's warm-up and again before each timed attempt.
        points = len(entry.get('prefill_lengths') or []) * (2 if entry.get('prefill_repeat') else 1) * entry_passes(entry)
        bound += (1 + (1 + dirty_retries)) * points * int(entry['prefill_purge']['timeout_s'])
    return bound + SMOKE_STOP_GRACE_S + JOB_DRIVER_SLACK_S


# A lease is a hard STOP deadline, not a prediction that extends itself. Only
# estimate known workloads, retain generous headroom, and never change the
# individual launch/hook/run timeouts. Unmodelled work uses the old bound.
ESTIMATE_HEADROOM = 1.5
DEFAULT_TURN_CAP_S = 4 * 3600
ESTIMATE_MIN_JOB_S = 180
MAX_TURN_S = int(threading.TIMEOUT_MAX)


def positive_seconds(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0 < value <= MAX_TURN_S)


def current_card_reports(repo=REPO, models=None):
    """Read only the locally committed current matrix, never live telemetry."""
    try:
        matrix = json.loads((repo / 'benchmarks/current-matrix.json').read_text())
        for cell in matrix['cells']:
            if models is not None and cell.get('checkpoint') not in models:
                continue
            for column in ('1rtx', '2rtx'):
                selected = cell.get(column) or {}
                if selected.get('status') != 'current':
                    continue
                path = repo / selected['report'] / 'report.json'
                try:
                    yield str(path.relative_to(repo)), json.loads(path.read_text())
                except (OSError, ValueError, TypeError):
                    continue
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return


def smoke_panel_seconds(entry, report):
    """Smoke runs each panel once, even with multiple same-server sweep passes."""
    if entry['profile'] != 'smoke':
        return 0
    # Allow for slow cards (Kimi K3.1 1× RTX) when either timing is missing.
    report = report or {}
    baseline = (report.get('baseline') or {}).get('seconds')
    prefix = next((p.get('seconds') for p in report.get('panels') or []
                   if p.get('id') == 'shared_prefix' and p.get('status') == 'done'), None)
    seconds = prefix if positive_seconds(prefix) else 280
    if entry.get('baseline') is not False:
        seconds += baseline if positive_seconds(baseline) else 320
    return seconds


def sweep_job_estimate(job, report=None):
    """Estimate a plain closed-batch decode sweep including its untimed waves.

    Only reuse rates from matching checkpoints and layouts. Without a
    report use a scheduling heuristic. Six serial prelude requests, one untimed
    wave per level/pass, all allowed timed windows/retries. The fixed small
    overheads cover ordinary launcher/precheck/collection/teardown work; the
    enclosing estimate has 1.5x headroom. This is not a performance verdict.
    """
    entry = job['entry']
    precheck = entry.get('precheck') or {}
    # A composed custom precheck may run an arbitrary workload. The generated
    # standard precheck has just the interpreter, driver, switch and job file.
    standard_check = (not precheck or precheck.get('argv', [])[2:3] == ['--precheck']
                      and len(precheck['argv']) == 4)
    if (not standard_check or job.get('simulated') or job.get('client') or job.get('trace') or job.get('arm_env')
            or set(job.get('probes', ())) - {'fabric'}
            or entry.get('profile') not in ('panels:', 'smoke') or not entry.get('levels')
            or any(entry.get(k) for k in ('window', 'observer', 'prefill_lengths', 'prefill_purge',
                                          'sweep_c1', 'sweep_verify', 'panel_config'))
            or entry.get('set', {}).get('PROFILE') not in (None, '', 'off')
            or entry.get('set', {}).get('PROFILE_SPARK') not in (None, '', 'off')):
        return None
    tokens = entry.get('sweep_tokens', 192)
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
        return None  # omitted max_tokens: the requested workload is unknown
    try:
        levels = [*entry['levels'], *([1] if entry.get('post_load_c1') else [])]
        if report is None:
            # Unpublished cards (#678). Allow three minutes for cold startup
            # and model sublinear batching at 20 tok/s C1 (roughly the slow
            # Ergo sweep in #450, ~70 tok/s at C16). No measured rate implied.
            startup, c1 = 180, 20
            wave_s = sum(2 + tokens * math.sqrt(width) / c1 for width in levels)
        else:
            server = report['server']
            values = entry['set']
            hardware = server['hardware']
            if (report['status'] != 'done' or not values.get('MODEL_ID') or not values.get('MODEL_REVISION')
                    or server['model'] != values.get('MODEL_ID')
                    or server['revision'] != values.get('MODEL_REVISION')
                    or sum(gpu.get('used') is True for gpu in hardware['gpus']) != len(entry['gpus'])
                    or len(hardware.get('sparks') or []) != len(entry.get('sparks') or [])):
                return None
            settings = {item['name']: item.get('value') for item in server.get('configuration', {}).get('settings', [])}
            if values.get('CORE_VIEW', 'original') != settings.get('core-view', 'original'):
                return None
            startup = server['readiness_s']
            card = report['baseline']['card']
            c1 = next(point['tok_s'] for point in card['decode'] if point['content'] == 'code')
            if not positive_seconds(startup) or not positive_seconds(c1):
                return None
            rates = {1: c1}
            for point in card.get('concurrency') or []:
                width, rate = point['width'], point['aggregate_tok_s']
                if isinstance(width, int) and width > 1 and positive_seconds(rate):
                    rates[width] = rate
            # Never assume more throughput than a measured narrower batch. Allow
            # fixed per-wave control overhead even when the actual decode is short.
            wave_s = sum(2 + tokens * width / rates[max(c for c in rates if c <= width)] for width in levels)
        run_s = 6 * (2 + tokens / c1) + entry_passes(entry) * (15 + wave_s * (1 + entry_window_scale(entry)))
        return startup + smoke_panel_seconds(entry, report) + run_s + 45
    except (KeyError, TypeError, ValueError, StopIteration, AttributeError, OverflowError):
        return None


def turn_budget(jobs, override=None, expected=None, reports=()):
    """One fixed budget and auditable source per pending job, including all adaptive pairs.

    Explicit expected seconds describe a whole launch with planned passes,
    retries and hooks already included. An override sets the whole turn limit;
    automatic/expected estimates are individually capped by the old bound.
    """
    if override is not None and (not isinstance(override, int) or isinstance(override, bool) or not 1 <= override <= MAX_TURN_S):
        raise ValueError(f'--max-run must be an integer in 1..{MAX_TURN_S} seconds')
    expected = expected or {}
    reports = list(reports)
    rows = []
    for job in jobs:
        worst = math.ceil(job_max_run(job))
        seconds = expected.get(job['card'])
        if positive_seconds(seconds):
            source = 'explicit per-launch estimate'
        else:
            candidates = [(duration, path) for path, report in reports
                          if report is not None and (duration := sweep_job_estimate(job, report)) is not None
                          and positive_seconds(duration)]
            if candidates:
                seconds, source = max(candidates)
            else:
                seconds = sweep_job_estimate(job)
                source = 'planned decode sweep' if seconds is not None else 'worst-case fallback'
        budget = min(worst, max(ESTIMATE_MIN_JOB_S, math.ceil(ESTIMATE_HEADROOM * seconds)
                                + int(SMOKE_STOP_GRACE_S))) if seconds is not None else worst
        rows.append(dict(card=job['card'], arm=job['arm'], repeat=job['repeat'], source=source,
                         expected_s=seconds, max_run_s=budget, worst_case_s=worst))
    worst = sum(row['worst_case_s'] for row in rows)
    estimate = sum(row['max_run_s'] for row in rows)
    limit = min(estimate, DEFAULT_TURN_CAP_S)
    if rows and override is not None:
        limit = override
    return dict(max_run_s=limit, uncapped_s=estimate, default_cap_s=DEFAULT_TURN_CAP_S,
                worst_case_s=worst, jobs=rows, override=override)


def warn_turn_cap(budget):
    planned = budget['uncapped_s']
    cap = budget['default_cap_s']
    if budget['override'] is None and planned > cap:
        print(f"wip-cards: WARNING default cap truncates the {planned} s plan to {cap} s "
              f"(including any --expected-job estimates). Set --max-run {planned} to allow the full "
              "plan or split the turn. Use --resume to keep completed jobs after a timeout.",
              file=sys.stderr)


def expected_job_seconds(items, cards):
    out = {}
    for text in items:
        card, sep, seconds = text.partition('=')
        if (not sep or card not in cards or card in out or not seconds.isascii() or not seconds.isdecimal()
                or not 1 <= int(seconds) <= MAX_TURN_S):
            raise ValueError('--expected-job needs unique selected CARD=SECONDS with a positive finite integer')
        out[card] = int(seconds)
    return out


def held_by_ancestor(env=None):
    """Locks an enclosing PeerSwarm/hwlock hold already has (`PEERSWARM_LOCKS_HELD` / `CUTEAFD_HW_LOCKS_HELD`)."""
    return hwlock.held_locks(env)


def serving_turn_missing(jobs, held, env=None):
    """Return concrete locks/hosts needed by `jobs` that are not covered by `held`."""
    gpus = []
    sparks = []
    for job in jobs:
        entry = job['entry']
        entry_gpus = [0] if entry.get('gpus') is None else entry.get('gpus')
        for g in entry_gpus:
            if g not in gpus:
                gpus.append(g)
        for h in (entry.get('sparks') or []):
            if h not in sparks:
                sparks.append(h)
    excl_seeds = hwlock.verified_exclusive_seeds(env) if env is not None else ()
    return hwlock.locks_cover_layout(held, gpus=gpus, spark_hosts=sparks, exclusive_seeds=excl_seeds)


@contextlib.contextmanager
def serving_turn(jobs, env, wait, budget):
    """Hold one post-build turn until every smoke has exited and torn down.

    The caller drains detached smokes before leaving, even on a stop signal:
    60 s smoke teardown, 75 s here, 80 s outer hwlock if used, 90 s systemd.
    Never put a build or export inside this scope. The turn is bounded by the
    fixed planned lease budget (or explicit --max-run), which hwlock records
    and enforces, and which lets it backfill ahead of an older
    ticket it cannot delay.

    Under an enclosing PeerSwarm/hwlock hold (`PEERSWARM_LOCKS_HELD` /
    `CUTEAFD_HW_LOCKS_HELD`), the turn's layout must already be covered (either
    by legacy `sparks` or by concrete Spark/GPU locks covering every requested
    host/GPU; never inferring full 4-Spark ownership from a partial grant or
    dual-use seed exclusivity from lock names alone): an inner ticket for a
    lock the outer hold does not cover queues behind tickets waiting on the
    outer hold itself and cannot be granted (#2364). Fail at once instead.
    """
    parent = held_by_ancestor(env)
    locks = serving_locks(jobs)
    needs_exclusive = any(seed in locks for seed in SEED_HOSTS)
    if parent:
        missing = serving_turn_missing(jobs, parent, env=env)
        if missing:
            excl_flag = ' --exclusive' if needs_exclusive else ''
            raise ValueError(
                f'serving turn needs {",".join(locks)}{excl_flag}, but the enclosing hwlock holds {",".join(parent)}: '
                f'an inner ticket for {",".join(missing)} cannot be granted while the outer hold waits. '
                f'Rerun under: peerswarm resource exec --locks {",".join(locks)}{excl_flag} -- ...')
        wanted = []
    else:
        wanted = list(locks)
    with contextlib.ExitStack() as stack:
        grant = None
        if wanted:
            hold_kwargs = dict(cancelled=lambda: STOP['signal'] is not None, max_run=budget['max_run_s'])
            if needs_exclusive:
                hold_kwargs['exclusive'] = True
            grant = stack.enter_context(hwlock.hold(wanted, wait, 'wip-cards arms/repeats', **hold_kwargs))
        elif locks and budget['override'] is not None:
            raise ValueError('--max-run cannot change an enclosing lease; set it on the outer resource hold')
        if isinstance(grant, dict):
            env.update(hwlock.extract_grant_env(grant, env))
        elif parent:
            merged = ','.join(hwlock.canonical(parent)) if all(t in hwlock.ORDER for t in parent) else ','.join(parent)
            env['CUTEAFD_HW_LOCKS_HELD'] = merged
            env['PEERSWARM_LOCKS_HELD'] = merged
        else:
            merged = ','.join(hwlock.canonical([*parent, *locks]))
            env['CUTEAFD_HW_LOCKS_HELD'] = merged
            env['PEERSWARM_LOCKS_HELD'] = merged
        yield


def adopt_roots(arms):
    """An existing (not --build) arm's root is its coordinator container's /wip
    mount source, the same root the seal check reads, so the smoke binary and the
    launch config's WIP_ROOT name the slot that was checked. A build that used a
    custom WIP_ROOT otherwise resolved to the default wip-<instance> layout."""
    for arm in arms.values():
        if 'release' in arm or arm.get('root'):
            continue
        container = 'cuteafd-coordinator-wip-' + arm.get('wip_instance', arm['instance'])
        try:
            found = subprocess.run(['docker', 'inspect', '-f',
                                    '{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}', container],
                                   capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if found.returncode == 0 and found.stdout.strip():
            arm['root'] = found.stdout.strip()


def slot_workspace(arm):
    """A sealed WIP slot's frozen coordinator source tree."""
    root = arm.get('root') or str(cuteafd_paths.builds_root(REPO) / ('wip-' + arm.get('wip_instance', arm['instance'])))
    return Path(root) / 'slots' / arm['slot'] / 'coordinator/workspace'


def slot_binary(arm):
    """The smoke runner a sealed WIP slot ships: the arm's own coordinator build."""
    return slot_workspace(arm) / '.cuteafd-wip/cuteafd'


def resolve_binary(binary, arm, dry=False):
    """The cuteafd that runs one arm's smoke: --binary as given, else the one on
    PATH, else the arm's own sealed slot binary. An agent shell rarely has cuteafd
    on PATH, and the slot binary is the runner that arm's build shipped, so it is
    the right default per arm (an A/B of two builds keeps each arm's own smoke)."""
    if binary:
        if not dry and not (Path(binary).is_file() or shutil.which(binary)):
            raise ValueError(f'--binary {binary} is neither a file nor on PATH')
        return binary
    found = shutil.which('cuteafd')
    if found:
        return found
    if dry:
        return 'cuteafd'
    if 'release' in arm:
        raise ValueError('--binary is required for a release arm: it serves published images and ships no host binary')
    path = slot_binary(arm)
    if not path.is_file():
        raise ValueError(f'--binary: cuteafd is not on PATH and this arm\'s sealed slot has no binary at {path}; '
                         'build the arm (--build) or pass --binary')
    return str(path)


def panel_binary(binary, arms):
    """The host cuteafd binary for panel queries: --binary, else cuteafd on PATH,
    else the first arm's sealed slot binary."""
    if binary:
        return binary
    found = shutil.which('cuteafd')
    if found:
        return found
    for arm in (arms or {}).values():
        if 'release' not in arm and slot_binary(arm).is_file():
            return str(slot_binary(arm))
    return 'cuteafd'


def binary_supports(binary, repo, job, needs):
    """Asks the smoke binary itself (a CPU-only --dry-run of this job's matrix)
    whether it knows each needed entry field; an older binary would ignore them."""
    if not needs:
        return
    result = subprocess.run([binary, 'bench', 'smoke', '--matrix', str(Path(job['state']) / 'matrix.json'), '--repo', str(repo),
                             '--state', str(Path(job['state']) / 'smoke-dry'), '--dry-run'],
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise ValueError(f"{binary} bench smoke --dry-run failed: {(result.stderr or result.stdout).strip().splitlines()[-1:]}")
    if 'matched_panel_window' in needs and 'matched_panel_window=true' not in result.stderr:
        raise ValueError(f'{binary} lacks matched panel windows; pass a current shared host runner with --binary')
    if 'warm_prelude' in needs and 'warm_prelude=server-v1' not in result.stderr:
        raise ValueError(f'{binary} lacks the server-owned warm prelude; build a current cuteafd and pass --binary before using hardware')
    missing = [field for field in needs if field + '=' not in result.stderr]
    if missing:
        raise ValueError(f"{binary} predates smoke fields {', '.join(missing)}; build cuteafd from this checkout and pass --binary")


def launcher_forwards_v41_trace(repo):
    """Whether the checkout's V4.1 launch forwards SPECULATION_TRACE: run.sh's own
    path before #82, run-family.sh's shared trace helper since."""
    family = repo / 'scripts/launch/run-family.sh'
    if family.is_file() and 'launch_deepseek_v41' in family.read_text():
        return 'CUTEAFD_SPECULATION_TRACE' in family.read_text()
    return 'CUTEAFD_SPECULATION_TRACE' in (repo / 'run.sh').read_text()


def speculating(values):
    """Whether a launch resolves a speculator (traces are written only then)."""
    return values.get('SPECULATOR', 'auto') != 'off' and values.get('DSPARK', 'on') != 'off'


def planned_speculator(job, deployment):
    """Attest the identity, not just that deployment admission succeeded."""
    selected = deployment.get('speculator')
    if selected not in {'off', 'mtp', 'dspark', 'dflash2', 'dfly2'}:
        raise ValueError('launcher deployment preflight returned no resolved speculator identity')
    values = job['entry']['set']
    requested = values.get('SPECULATOR', 'auto')
    if requested != 'auto' and requested != selected:
        raise ValueError(f'planned speculator {selected} differs from requested {requested}')
    previous = job.get('planned_speculator')
    if previous is not None and previous != selected:
        raise ValueError(f'planned speculator changed since enqueue: {previous} -> {selected}')
    if selected == 'off' and values.get('DRAFT_LENGTH') and speculating(values):
        raise ValueError('DRAFT_LENGTH requested but the planned launch has no speculator')
    job['planned_speculator'] = selected


def served_speculator(settings):
    """Normalize the server's startup settings, not the launch config request."""
    options = {item['name']: item.get('value') for item in settings if 'name' in item}
    resolved = next((item.get('value') for item in settings
                     if item.get('name') == 'speculator' and item.get('source') == 'resolved'), None)
    if resolved is not None:
        return resolved
    if options.get('dspark') == 'true':
        return 'dspark'
    draft = options.get('draft')
    if draft and draft != 'false':
        return 'dspark' if 'dspark' in draft.lower() else 'dflash2'
    if str(options.get('mtp', '')).isdigit() and int(options['mtp']) > 0:
        return 'mtp'
    return 'off'


def attest_c64(panel, settings, decode_rows):
    """Check the resolved capacity and the measured C64 point of each pass."""
    for key, expected in [('max-sequences', 64), ('decode-rows', decode_rows)]:
        values = {str(s.get('value')) for s in settings if s.get('name') == key and s.get('source') == 'resolved'}
        if values != {str(expected)}:
            raise ValueError(f'C64 requires resolved {key}={expected}, found {sorted(values)}')
    if panel.get('status') != 'done' or not panel.get('passes'):
        raise ValueError('incomplete C64 concurrency panel')
    for record in panel['passes']:
        points = [p for p in record.get('points', []) if p.get('c') == 64]
        if len(points) != 1:
            raise ValueError('expected one C64 point per concurrency pass')
        point = points[0]
        if point.get('errors') != 0 or point.get('prompts') != 'distinct-v2' or not point.get('tokens'):
            raise ValueError('expected successful distinct-v2 C64 requests')


def attest_served_speculator(job, settings):
    selected = job.get('planned_speculator')
    if selected is None:
        return None
    if not settings:
        raise ValueError(f'no served startup settings for planned speculator {selected}')
    served = served_speculator(settings)
    if selected != served:
        raise ValueError(f'planned speculator {selected} differs from served {served}')
    return served


def preflight_at_grant(job, arm):
    """Smoke's prelaunch hook, run once it holds this card's locks: the absence of
    our containers is only meaningful then. Checked up front it would refuse a job
    queued behind a running task that still holds a container of the same name."""
    artifacts = preflight_job(job, arm)
    assert_absent(job)
    assert_port_free(job)
    if 'memory' in job['probes']:
        save(Path(job['entry']['set']['PROFILE_DIR']) / 'observer-context.json', {'pending': True})
    return artifacts


def preflight_deployment(job, arm):
    """Use the launcher's CPU deployment admission, not a second family policy."""
    repo = Path(arm.get('repo', REPO))
    entry = job['entry']
    cmd = [str(repo / 'run.sh'), '--config', entry['config'],
           *entry.get('run_args', []), '--dry-run', '--total-capacity']
    for key, value in sorted(entry.get('set', {}).items()):
        cmd += ['--set', f'{key}={value}']
    try:
        result = run(cmd, timeout=300)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or str(error)).strip()
        raise ValueError('launcher deployment preflight refused: ' + detail) from None
    except subprocess.TimeoutExpired:
        raise ValueError('launcher deployment preflight timed out after 300 seconds') from None
    decoder = json.JSONDecoder()
    for offset, char in enumerate(result.stdout):
        if char != '{':
            continue
        try:
            deployment, _ = decoder.raw_decode(result.stdout[offset:])
        except ValueError:
            continue
        if isinstance(deployment, dict) and isinstance(deployment.get('spark_roles'), list):
            planned_speculator(job, deployment)
            return deployment
    raise ValueError('launcher deployment preflight returned no typed Spark roles')


def dry_run_deployments(jobs, arms):
    """--dry-run's share of preflight_job: the launcher's CPU deployment admission
    (preflight_deployment) once per arm and card, so a layout this build refuses
    fails the dry run instead of after a hardware queue. An arm whose launcher a
    dry run does not create (a --build source or a slot's launcher checkout) is
    skipped with a note. Repeats of a card on an arm differ only in state paths."""
    problems, done, skipped = [], set(), set()
    for job in jobs:
        arm = arms[job['arm']]
        repo = Path(arm.get('repo', REPO))
        if not (repo / 'run.sh').is_file():
            if job['arm'] not in skipped:
                skipped.add(job['arm'])
                print(f"# deployment preflight skipped for arm {job['arm']}: launcher {repo} "
                      'does not exist in a dry run (a --build source or slot launcher checkout)')
            continue
        if (job['arm'], job['card']) in done:
            continue
        done.add((job['arm'], job['card']))
        try:
            preflight_deployment(job, arm)
        except (ValueError, subprocess.SubprocessError) as error:
            problems.append(f"{job['card']}/{job['arm']}: {error}")
    if problems:
        raise ValueError('dry-run deployment preflight failed:\n  ' + '\n  '.join(problems))


def preflight_job(job, arm):
    """Everything about one job that is checkable before its turn: the arm is
    sealed on every host it runs on, the slot holds the packages and audio entry
    the card needs, and the job's trace/profile directories are writable. Container
    absence is asserted at grant (preflight_at_grant), not here. Returns the
    artifact record."""
    values = job['entry']['set']
    if 'image-prefix-partial' in job['probes']:
        try:
            run([sys.executable, '-c', 'import numpy'], timeout=10)
        except subprocess.SubprocessError:
            raise ValueError('image-prefix-partial needs NumPy; run wip-cards with the gate venv Python') from None
        root = values.get('PROBE_DUMP_ROOT')
        if not root or not Path(root).is_dir() or not os.access(root, os.W_OK):
            raise ValueError('image-prefix-partial requires its writable PROBE_DUMP_ROOT')
    needs = job.get('needs') or {'coordinator': [], 'spark': [], 'audio': False}
    artifacts, problems = {}, []
    try:
        container_targets(job)
    except ValueError as error:
        problems.append(str(error))
    if problems:
        raise ValueError('; '.join(problems))
    deployment = preflight_deployment(job, arm)
    required_packages = deployment.get('artifact_requirements', {}).get('spark_packages')
    if required_packages is None:
        # Older sealed binaries register recipes but do not attest installed variants.
        tp = deployment.get('topology', {}).get('tp') or int(values.get('SPARK_COUNT', 0))
        required_packages = {package: exl3_spark_layouts(
            package.removeprefix('exl3/exl3-').rsplit('-k', 1)[0] + ':exl3-k' + package.rsplit('-k', 1)[1], tp)
            for package in needs['spark'] if package.startswith('exl3/') and tp}
    inventory = resolve_container_keys(job['entry'])['sparks']
    active_roles = {}
    for role in deployment['spark_roles']:
        rank = role.get('rank')
        if type(rank) is not int or not 0 <= rank < len(inventory):
            raise ValueError(f'planner Spark role rank has no configured host: {rank!r}')
        active_roles[inventory[rank]] = role
    job['spark_role_hosts'] = list(active_roles)
    for host in ('raptor', *active_roles):
        meta = json.loads(slot_check(arm, host))
        release = 'release' in arm
        if not release:
            sealed_rev = meta.get('sealed_source_revision')
            unsealed = bool(meta.get('sealed_source_revision_unsealed'))
            cloned_from = meta.get('cloned_from')
            if arm.get('build_revision'):
                expected_rev = arm['build_revision']
                if unsealed or sealed_rev != expected_rev:
                    problems.append(
                        f"{host}: slot {arm['instance']}:{arm['slot']} sealed source revision "
                        f"{sealed_rev!r} does not match build_revision {expected_rev!r}"
                    )
            elif arm.get('explicit_arm_repo') and not arm.get('allow_arm_repo_mismatch'):
                expected_rev = arm.get('arm_repo_revision') or arm.get('repo_commit')
                if expected_rev and (unsealed or sealed_rev != expected_rev):
                    slot_inst = arm.get('wip_instance', arm['instance'])
                    if host != 'raptor' and not unsealed and isinstance(cloned_from, str) and cloned_from.strip():
                        print(
                            f"# note: {host}: slot {slot_inst}:{arm['slot']} spark-expert kept from "
                            f"cloned_from={cloned_from.strip()} at sealed source revision {sealed_rev!r} "
                            f"(--arm-repo is {expected_rev!r})"
                        )
                    else:
                        problems.append(
                            f"{host}: slot {slot_inst}:{arm['slot']} sealed source revision "
                            f"{sealed_rev!r} does not match --arm-repo revision {expected_rev!r} "
                            '(pass --allow-arm-repo-mismatch to override)'
                        )
        keys = (
            ('image', 'image_id', 'repo_digests')
            if release else ('slot', 'seal_sha256', 'artifact_manifest_sha256', 'sealed_source_revision')
        )
        artifacts[host] = {k: (meta.get(k) if k == 'sealed_source_revision' else meta[k]) for k in keys}
        contents = meta.get('contents')
        if host != 'raptor' and active_roles[host]['experts'] and required_packages and release:
            command = ['docker', 'run', '--rm', '--network', 'none', '-i', '--entrypoint', 'python3',
                       meta['image'], '-', json.dumps(required_packages),
                       f"{job['card']} {job['entry'].get('family', '<unknown>')} {host} image {meta['image_id']}"]
            try:
                run(['ssh', '-o', 'BatchMode=yes', host, shlex.join(command)],
                    input=(REPO / 'scripts/launch/preflight-spark-packages.py').read_text())
            except subprocess.SubprocessError as error:
                problems.append((getattr(error, 'stderr', None) or str(error)).strip())
        if host != 'raptor' and active_roles[host]['experts'] and required_packages and not release:
            present = set((contents or {}).get('spark_variants', []))
            for package, layouts in required_packages.items():
                for layout in layouts:
                    variant = f'{package}/{layout}'
                    if variant not in present:
                        problems.append(f"{job['card']} {job['entry'].get('family', '<unknown>')}: {host}: "
                                        f"missing Spark package {variant}; seal {meta['seal_sha256']} "
                                        f"slot {arm['slot']}")
        if release or contents is None:
            continue
        role = active_roles.get(host)
        wanted = needs['coordinator'] if host == 'raptor' else (needs['spark'] if role['experts'] else [])
        missing = sorted(set(wanted) - set(contents['packages']))
        if missing:
            problems.append(f"{host}: slot {arm['slot']} lacks {', '.join(missing)} (build with the card's scopes: wip-cards --build)")
        needs_audio = needs['audio'] if host == 'raptor' else bool(role.get('audio_encoder'))
        if needs_audio and contents.get('audio') is False:
            problems.append(f"{host}: slot {arm['slot']} was built without the audio tower (AUDIO={values.get('AUDIO', 'auto')}); "
                            'rebuild with CUTEAFD_WIP_AUDIO_AOT=ON or set AUDIO=off')
        if needs_audio and job['entry'].get('family') == 'muse_spark' and contents.get('pcm_audio') is not True:
            problems.append(f"{host}: slot {arm['slot']} lacks the Muse audio tower (cuteafd_pcm_required); "
                            'rebuild with CUTEAFD_WIP_AUDIO_AOT=ON')
        tp_role = deployment.get('artifact_requirements', {}).get('spark_tp_role')
        # The seal check always reports tp_roles (None: no TP manifest); a record
        # without the field is not a seal check result and carries no attestation.
        if tp_role and host != 'raptor' and role['experts'] and 'tp_roles' in contents:
            problems.extend(tp_role_problems(host, arm['slot'], tp_role, needs.get('nvfp4', False), contents))
    for key in ('SPECULATION_TRACE', 'PROFILE_DIR'):
        if values.get(key):
            directory = Path(values[key]) if key == 'PROFILE_DIR' else Path(values[key]).parent
            if not os.access(directory, os.W_OK):
                problems.append(f'{key} directory {directory} is not writable')
    if problems:
        raise ValueError('; '.join(problems))
    return artifacts


def tp_role_problems(host, slot, role, nvfp4, contents):
    """The launcher's fail-closed V4.1 role check (#98): every Spark rank's slot
    attests the role, with verified symbols and matching hashes."""
    attested = contents.get('tp_roles')
    rebuild = f'rebuild with CUTEAFD_WIP_SPARK_TP_ROLES={role} (wip-cards --build derives it from the card)'
    if attested is None:
        return [f'{host}: slot {slot} has no V41_EXPERT_TP_AOT.json; it cannot attest Spark TP role {role}; {rebuild}']
    if attested.get('error'):
        return [f"{host}: slot {slot} cannot attest Spark TP role {role}: {attested['error']}; {rebuild}"]
    if role not in attested.get('roles', []):
        return [f"{host}: slot {slot} attests Spark TP roles {';'.join(attested.get('roles')) or '<none>'}, not {role}; {rebuild}"]
    if not attested.get('verified'):
        return [f'{host}: slot {slot}: TP symbols are not verified for {role}; {rebuild}']
    if nvfp4 and role not in attested.get('nvfp4', []):
        return [f'{host}: slot {slot} lacks verified NVFP4 {role} exports; {rebuild} with the NVFP4 scope']
    return []


def git_head(repo):
    result = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=60)
    return result.stdout.strip() if result.returncode == 0 else None


def explicit_launchers(arms, arm_repos):
    """The --arm-repo ARM=PATH mappings, validated."""
    explicit = {}
    for item in arm_repos:
        name, _, path = item.partition('=')
        if name not in arms or not path:
            raise ValueError('invalid --arm-repo mapping: ' + item)
        if name in explicit:
            raise ValueError('duplicate --arm-repo mapping: ' + name)
        explicit[name] = Path(path).expanduser()
    return explicit


# Publishing/tooling submodules: no launcher, build or serving path reads them, so
# wip-source-checkout.sh leaves them uninitialized.
# Initialized, they must still sit at their pins.
LAUNCHER_OPTIONAL_SUBMODULES = frozenset({'peerswarm', 'third_party/gptqmodel', 'third_party/tool-eval-bench'})


def submodule_problems(repo):
    """How a launcher checkout's submodules differ from what run.sh verifies: every
    submodule (recursively) initialized at the commit its superproject records, and
    each third_party/<name> at the revision third_party/<name>.lock.json pins. The
    publishing-only LAUNCHER_OPTIONAL_SUBMODULES may stay uninitialized: a launcher
    wip-source-checkout.sh made must pass the check it is resolved against (#2924)."""
    try:
        status = run(['git', '-C', str(repo), 'submodule', 'status', '--recursive']).stdout
    except subprocess.CalledProcessError as error:
        return ['git submodule status failed: ' + (error.stderr or error.stdout or str(error)).strip()]
    except subprocess.TimeoutExpired:
        return ['git submodule status timed out']
    problems, commits = [], {}
    for line in status.splitlines():
        if not line.strip():
            continue
        flag, (commit, path, *_rest) = line[0], line[1:].split()
        if flag == '-':
            if path not in LAUNCHER_OPTIONAL_SUBMODULES:
                problems.append(f'{path} is not initialized')
        elif flag == '+':
            problems.append(f'{path} is checked out at {commit[:12]}, not the commit the superproject records')
        elif flag == 'U':
            problems.append(f'{path} has merge conflicts')
        else:
            commits[path] = commit
    for lock in sorted(Path(repo).glob('third_party/*.lock.json')):
        path = 'third_party/' + lock.name.removesuffix('.lock.json')
        try:
            pinned = json.loads(lock.read_text())['revision']
        except (OSError, ValueError, KeyError, TypeError):
            problems.append(f'{lock} has no readable revision')
            continue
        if path in commits and commits[path] != pinned:
            problems.append(f'{path} is at {commits[path][:12]}, not {pinned[:12]} pinned by {lock.name}')
    return problems


def check_launcher_submodules(arms, arm_repos, builds, global_repo):
    """Refuses, before any build, seed lease or hardware ticket, an arm whose launcher
    checkout run.sh would reject at launch (#2722): run.sh verifies the live arm
    worktree's SparkInfer source, not the sealed build copy. --build arms serve from
    the source checkout wip-source-checkout.sh creates and verifies against the locks.
    Refuses rather than initializing: the worktree belongs to its owner."""
    explicit = explicit_launchers(arms, arm_repos)
    problems = []
    # A WIP slot arm's launcher is its slot's own source commit (resolve_launchers):
    # the global checkout only when it sits at that commit and passes this same check,
    # else a fresh checkout wip-source-checkout.sh verifies against the locks.
    checked = [name for name in arms if name not in builds and (name in explicit or 'release' in arms[name])]
    for repo, names in itertools.groupby(sorted((str(explicit.get(name, global_repo)), name) for name in checked),
                                         key=lambda item: item[0]):
        found = submodule_problems(repo)
        if not found:
            continue
        script = Path(repo) / 'scripts/dev/submodule-init-local'
        fix = shlex.quote(str(script)) if script.is_file() else f'git -C {shlex.quote(repo)} submodule update --init --recursive'
        problems.append(f"arm {', '.join(name for _repo, name in names)}: launcher worktree {repo}: {'; '.join(found)}; "
                        f'fix with {fix} (wip-cards does not change an arm worktree)')
    if problems:
        raise ValueError('launcher submodules are not at their pinned commits, refused before taking any lock:\n  '
                         + '\n  '.join(problems))


def slot_source_commit(name, arm):
    """The commit a sealed WIP slot was built from: wip.sh's sealed
    .cuteafd-source-revision stamp. A slot without a clean commit stamp names no
    launcher, and serving it through another checkout's run.sh is how an A/B gets
    flags or keys its binary never knew (#2907, #2831), so it refuses."""
    path = slot_workspace(arm) / '.cuteafd-source-revision'
    fix = f'pass --arm-repo {name}=PATH naming the checkout it was built from'
    try:
        stamp = path.read_text().strip()
    except OSError as error:
        raise ValueError(f"{name}: WIP slot {arm['instance']}:{arm['slot']} records no source revision "
                         f'({path}: {error.strerror or error}); {fix}') from None
    if not re.fullmatch(r'[0-9a-f]{40}', stamp):
        raise ValueError(f"{name}: WIP slot {arm['instance']}:{arm['slot']} was built from {stamp!r}, "
                         f'not a clean commit; {fix}')
    return stamp


def clean_checkout_at(repo, commit):
    """Whether REPO is a clean checkout of COMMIT with its submodules at their pins."""
    if git_head(repo) != commit:
        return False
    status = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'],
                            capture_output=True, text=True, timeout=60)
    return status.returncode == 0 and not status.stdout.strip() and not submodule_problems(repo)


def slot_launcher(name, arm, global_repo, task, dry):
    """(repo, commit) of the launcher for a WIP slot arm: a checkout of the commit
    the slot was built from. The global --repo when it is a clean checkout of that
    commit, else <builds>/<task>/launcher-<sha12> (reused on --resume), made the way
    --build sources are (wip-source-checkout.sh, verified against the tree locks)."""
    commit = slot_source_commit(name, arm)
    if clean_checkout_at(global_repo, commit):
        return str(global_repo), commit
    repo = cuteafd_paths.builds_root(REPO) / task / ('launcher-' + commit[:12])
    if (repo / '.git').exists():
        if not clean_checkout_at(repo, commit):
            raise ValueError(f'{name}: launcher checkout {repo} is not a clean checkout of {commit[:12]}; remove it or use a new --task')
        return str(repo), commit
    if subprocess.run(['git', '-C', str(REPO), 'cat-file', '-e', commit + '^{commit}'], capture_output=True, timeout=60).returncode:
        raise ValueError(f'{name}: the slot\'s source commit {commit[:12]} is not in {REPO}; fetch it or pass --arm-repo {name}=PATH')
    cmd = ['bash', str(REPO / 'scripts/build/wip-source-checkout.sh'), str(REPO), commit, str(repo)]
    print(shlex.join(cmd))
    if dry:
        return str(repo), commit
    repo.parent.mkdir(parents=True, exist_ok=True)
    try:
        run(cmd, timeout=1800)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        detail = (getattr(error, 'stderr', None) or str(error)).strip()
        raise ValueError(f'{name}: could not check out launcher {commit[:12]} at {repo}: {detail}') from None
    if git_head(repo) != commit or not (repo / 'run.sh').is_file():
        raise ValueError(f'{name}: launcher checkout {repo} is not at {commit[:12]} or has no run.sh')
    return str(repo), commit


def resolve_launchers(arms, arm_repos, builds, global_repo, state, task, dry, *, allow_arm_repo_mismatch=False):
    """Gives every arm the launcher checkout that serves it (recorded in the plan as
    arm['repo'] and arm['repo_commit']): a --build arm its own <builds>/<task>/source-<arm>
    (which must be at the built revision), an --arm-repo ARM=PATH arm that path, a WIP
    slot arm a checkout of the commit its slot was built from (slot_launcher), and a
    release arm the global --repo. Every launcher must be a git checkout holding run.sh."""
    explicit = explicit_launchers(arms, arm_repos)
    if set(explicit) & set(builds):
        raise ValueError('--arm-repo refuses --build arms (their source checkout is the launcher): ' + ', '.join(sorted(set(explicit) & set(builds))))
    for name, arm in arms.items():
        if name in builds:
            # The commit pinned by resolve_builds, never a ref resolved again here.
            wanted = builds[name]
            repo = Path(arm['source']) if arm.get('source') else resolve_build_source(task, name, wanted, dry=dry)[0]
        elif name in explicit:
            repo, wanted = explicit[name], None
        elif 'release' in arm:
            arm['repo'], arm['repo_commit'] = str(global_repo), git_head(global_repo)
            continue
        else:
            arm['repo'], arm['repo_commit'] = slot_launcher(name, arm, global_repo, task, dry)
            continue
        head = wanted
        if not (dry and name in builds):
            if not (repo / 'run.sh').is_file():
                raise ValueError(f'{name}: launcher {repo} has no run.sh')
            head = git_head(repo)
            if (repo / '.git').exists() is False or head is None:
                raise ValueError(f'{name}: launcher {repo} is not a git checkout')
            if wanted and head != wanted:
                raise ValueError(f'{name}: source checkout {repo} is at {head[:12]}, not its built revision {wanted[:12]}')
        arm['repo'], arm['repo_commit'] = str(repo), head
        if name in explicit and 'release' not in arm:
            status = subprocess.run(
                ['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'],
                capture_output=True, text=True, timeout=60,
            )
            dirty = status.returncode == 0 and bool(status.stdout.strip())
            arm['explicit_arm_repo'] = True
            arm['arm_repo_revision'] = f'{head} dirty' if dirty else head
            if allow_arm_repo_mismatch:
                arm['allow_arm_repo_mismatch'] = True
    return arms


def smoke_command(binary, repo, job):
    dest = Path(job['state'])
    return [binary, 'bench', 'smoke', '--matrix', str(dest / 'matrix.json'), '--repo', str(repo), '--state', str(dest / 'smoke'), '--out-root', str(dest / 'reports'), '--parallel', '1']


# How long a signalled smoke may take to tear down before it is killed: above its
# own 60 s bound, under hwlock.py's 80 s grace and systemd's 90 s TimeoutStopSec.
SMOKE_STOP_GRACE_S = 75.0
# Matches HookChild::spawn's default finish_timeout_s in rust/crates/cuteafd-bench/src/smoke.rs.
OBSERVER_FINISH_TIMEOUT_S = 5


def observer_teardown_budget(job):
    """Total observer teardown budget, derived from and strictly shorter than finish_timeout_s."""
    observer = (job.get('entry') or {}).get('observer') or {}
    finish_timeout = float(observer.get('finish_timeout_s') or OBSERVER_FINISH_TIMEOUT_S)
    margin = 1.5 if finish_timeout > 2.0 else finish_timeout * 0.3
    return max(0.1, min(finish_timeout * 0.7, finish_timeout - margin))
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
# The first stop signal received, and the detached smoke process groups it reaches.
STOP = dict(signal=None)
_LIVE = {}  # id(process) -> process
_LIVE_LOCK = threading.RLock()  # re-entrant: the handler runs on the main thread


def _signal_live(signum):
    with _LIVE_LOCK:
        live = list(_LIVE.values())
    for process in live:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signum)


def forward_stop(signum, _frame=None):
    """Signal handler: remember the first stop signal and pass it to every
    running smoke's process group (smoke ignores repeats)."""
    if STOP['signal'] is None:
        STOP['signal'] = signum
    _signal_live(signum)


def install_stop_handlers():
    for sig in STOP_SIGNALS:
        signal.signal(sig, forward_stop)


def stopped_code():
    return 128 + STOP['signal'] if STOP['signal'] is not None else None


def detached(cmd, log, exit_file, env):
    # Shell remains in the detached group and writes a numeric status even if the
    # CLI disappears. It records stop signals but waits for smoke's teardown;
    # even a child that exits zero after termination cannot publish success. The
    # parent's serving turn outlives this process and its container teardown.
    # setsid may fork when its caller is a process-group leader; --wait must
    # propagate the child status rather than report the successful fork.
    script = ('terminated=0; trap \'terminated=143\' TERM; trap \'terminated=130\' INT; '
              'trap \'terminated=129\' HUP; "$@"; rc=$?; '
              'if ((terminated)); then rc=$terminated; echo "terminated (exit $rc)" >&2; fi; '
              'printf "%s\\n" "$rc" > "$CARD_EXIT"; exit "$rc"')
    with Path(log).open('w') as output:
        process = subprocess.Popen(['setsid', '--wait', 'bash', '-c', script, 'wip-card', *cmd], stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, env={**env, 'CARD_EXIT': str(exit_file)}, start_new_session=False)
    with _LIVE_LOCK:
        _LIVE[id(process)] = process
    if STOP['signal'] is not None:  # arrived while it started
        _signal_live(STOP['signal'])
    return process


def wait_detached(process, grace=SMOKE_STOP_GRACE_S):
    """Waits for a detached smoke. After a stop signal it gets `grace` seconds
    to tear down, then its group is killed."""
    deadline = None
    try:
        while True:
            try:
                return process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            if STOP['signal'] is not None:
                deadline = deadline or time.monotonic() + grace
                if time.monotonic() >= deadline:
                    print(f'wip-cards: smoke did not stop within {grace:.0f} s; killing it', file=sys.stderr)
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGKILL)
                    return process.wait()
    finally:
        with _LIVE_LOCK:
            _LIVE.pop(id(process), None)


def http(url, path, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url + path, data=data, headers={'Authorization': 'Bearer ' + os.environ['CUTEAFD_API_KEY'], 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'HTTP {error.code}: {error.read().decode(errors="replace")}') from None


def census_final_sample(job):
    """Close census evidence on the server's report clock, outside timed work."""
    sample = http(os.environ['CUTEAFD_SMOKE_URL'], '/v1/thermal')
    validate_census_clock(sample['now_s'])
    save(Path(job['state']) / 'census-final-thermal.json', sample)


def validate_census_clock(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid census server clock')
    return value


def merge_census_marker(job):
    """Translate server now_s through daemon clock anchors, never client time."""
    dest = Path(job['state'])
    sample = json.loads((dest / 'census-final-thermal.json').read_text())
    now = validate_census_clock(sample['now_s'])
    log = dest / 'smoke' / 'logs' / (job['entry']['name'] + '.coordinator.log')
    text = log.read_text()
    offsets, queries = [], []
    decoder = json.JSONDecoder()
    for raw in text.splitlines():
        line = ANSI.sub('', raw)
        if 'cuteafd::thermal:' not in line or 'current=' not in line:
            continue
        stamp = datetime.datetime.fromisoformat(line.split()[0].replace('Z', '+00:00')).timestamp()
        queried = validate_census_clock(decoder.raw_decode(line.split('current=', 1)[1])[0]['queried_s'])
        # Every anchor, including teardown queries logged after the final
        # sample, only fixes the server-to-wall clock offset; ordering does not.
        offsets.append(stamp - queried)
        queries.append(queried)
    if not offsets or max(offsets) - min(offsets) > .050:
        raise ValueError('missing or inconsistent daemon thermal clock anchors')
    if now < min(queries):
        raise ValueError('final census sample precedes every daemon thermal anchor')
    stamp = datetime.datetime.fromtimestamp(statistics.median(offsets) + now, datetime.timezone.utc)
    marker = (stamp.isoformat(timespec='microseconds').replace('+00:00', 'Z')
              + ' INFO cuteafd::bench_census: final server thermal sample'
              + f' server_now_s={now} source=census-final-thermal.json\n')
    if marker not in text:
        with log.open('a') as output:
            output.write('\n' + marker)


def red_square():
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))
    raw = (b'\x00' + b'\xff\x00\x00' * 224) * 224
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', 224, 224, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def image_prefix_probe(url, dest, dump_root=None):
    """Keep every attempt and its assertion, including a smoke hook's teardown retry."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for number in itertools.count(1):
        attempt = dest / f'image-prefix-attempt-{number}'
        try:
            attempt.mkdir()
            break
        except FileExistsError:
            continue
    try:
        result = image_prefix_attempt(url, attempt, dump_root)
    except Exception as error:
        save(attempt / 'verdict.json', dict(status='failed', error=str(error)))
        raise
    save(attempt / 'verdict.json', dict(status='pass', requests=result))
    return result


def image_prefix_tokens(url, model, prefix, image, question):
    counted = http(url, '/v1/responses/input_tokens', dict(model=model,
        input=[dict(role='user', content=[dict(type='input_text', text=prefix),
            dict(type='input_image', image_url=image), dict(type='input_text', text=question)])],
        reasoning=dict(effort='none')), timeout=120)
    if counted.get('exact_token_count') is not True:
        raise ValueError('image-prefix boundary probe requires exact token counts')
    return counted['input_tokens']


def image_prefix_attempt(url, dest, dump_root=None):
    """Diverge after a cached image, then restore the exact next-turn ancestor (#2340)."""
    model = http(url, '/v1/models')['data'][0]['id']
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))
    raw = (b'\x00' + b'\xff\x00\x00' * 160 + b'\x00\x00\xff' * 160) * 200
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', 320, 200, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
    image = 'data:image/png;base64,' + base64.b64encode(png).decode()
    nonce = str(time.time_ns())
    results, quality = [], []
    question_a = 'Which colours are in the image? Brief.'
    question_b = 'Is there red in the image? yes/no.'
    for variant, entries, padding in [('even', 120, ''), ('odd', 120, ' x'), ('long', 4096, '')]:
        prefix = f'Run {nonce} {variant}. Reference notes. ' + ' '.join(
            f'Entry {i} is code {i * 7}.' for i in range(entries)) + padding
        # Count the same image/question template, without generation, to exercise actual
        # odd/even prompt frontiers rather than guessing from a character's tokenization.
        desired = 1 if variant == 'odd' else 0
        for pad in range(16):
            candidate = prefix + ' x' * pad
            count = image_prefix_tokens(url, model, candidate, image, question_b)
            if count % 2 == desired:
                prefix, prompt_tokens = candidate, count
                break
        else:
            raise ValueError(f'{variant}: could not select an exact prompt frontier parity')
        save(dest / f'image-prefix-{variant}-boundary.json',
             dict(input_tokens=prompt_tokens, parity=desired, padding=pad))
        requests = [
            ('text-a', False, 'What is the code of entry 3? Number only.', r'\b21\b'),
            ('text-b', False, 'What is the code of entry 5? Number only.', r'\b35\b'),
            ('image-a', True, question_a, r'(?is)(?=.*\bred\b)(?=.*\bblue\b)'),
            ('image-b', True, question_b, r'\byes\b'),
        ]
        previous_content = previous_answer = None
        exact_bodies = []
        for label, with_image, question, expected in requests + [('next-turn', True, question_b, r'\byes\b')]:
            content = [dict(type='text', text=prefix)]
            if with_image:
                content.append(dict(type='image_url', image_url=dict(url=image)))
            content.append(dict(type='text', text=question))
            messages = [dict(role='user', content=content)]
            if label == 'next-turn':
                messages = [dict(role='user', content=previous_content),
                            dict(role='assistant', content=previous_answer),
                            dict(role='user', content=question)]
            receipt = dest / f'image-prefix-{variant}-{label}.json'
            try:
                response = http(url, '/v1/chat/completions', dict(model=model,
                    messages=messages, max_tokens=32,
                    reasoning_effort='none', temperature=0, stream=False), timeout=600)
            except Exception as error:
                save(receipt, dict(error=str(error)))
                raise
            save(receipt, response)
            answer = response['choices'][0]['message'].get('content') or ''
            if not re.search(expected, answer, re.I):
                raise ValueError(f'{variant}/{label}: incorrect answer {answer!r}')
            usage = response['usage']
            cached = usage.get('prompt_cache_hit_tokens', 0)
            source = usage.get('prefix_cache_source')
            if label == 'image-b' and usage['prompt_tokens'] != prompt_tokens:
                raise ValueError(f'{variant}: count and serving frontiers differ: {usage} != {prompt_tokens}')
            # Exact-only families deliberately miss on divergence, while page/replay
            # families may reuse the common prefix. Both are valid if provenance agrees.
            if label == 'text-a' and (cached != 0 or source != 'miss'):
                raise ValueError(f'{variant}/{label}: unique prefix was not a miss: {usage}')
            if label != 'text-a' and (source not in {'miss', 'device', 'host'}
                    or (cached > 0) != (source != 'miss')):
                raise ValueError(f'{variant}/{label}: inconsistent prefix provenance: {usage}')
            if dump_root and label == 'image-b' and not (0 < cached < prompt_tokens):
                raise ValueError(f'{variant}/{label}: request 4 did not partially hit: {usage}')
            if label == 'next-turn' and not (cached >= prompt_tokens and source in {'device', 'host'}):
                raise ValueError(f'{variant}/{label}: exact image ancestor did not hit: {usage}')
            if label == 'image-b':
                previous_content, previous_answer = content, answer
            results.append(dict(variant=variant, request=label, answer=answer, cached=cached, source=source))
            if label in {'image-b', 'next-turn'}:
                exact_bodies.append((label, dict(model=model, messages=messages, max_tokens=32,
                    reasoning_effort='none', temperature=0, stream=False)))
        for label, body in exact_bodies:
            # A turn ancestor inherits decode-produced KV, and image-b may have
            # approximate SWA state. Exact restores must match the capture, not cold.
            probes = []
            for name, cold in [('reference', False), ('cold', True), ('warm', False), ('warm-repeat', False)]:
                reply = http(url, '/v1/bench/probe', dict(body=body,
                    spec=dict(cold=cold, no_speculation=True, pair_exempt=True,
                              record_state=True, record_rows=1, top_k=5)), timeout=600)
                save(dest / f'image-prefix-{variant}-{label}-{name}.json', reply)
                record = reply.get('probe') or {}
                if record.get('cold') is not cold or record.get('no_speculation') is not True:
                    raise ValueError(f'{variant}/{label}: engine did not honor exact probe switches')
                if not record.get('generated'):
                    raise ValueError(f'{variant}/{label}: exact probe omitted generated token IDs')
                probes.append(record)
            reference, cold, warm, repeat = probes
            image_next_turn_fidelity(reference, warm, repeat)
            if warm.get('cached_tokens', 0) < len(cold.get('prompt_ids') or []):
                raise ValueError(f'{variant}/{label}: exact image prompt was not fully restored')
        if dump_root:
            # This namespace has only the divergent seed, never an exact image-b hit.
            score_prefix = prefix.replace(f'Run {nonce}', f'Quality {nonce}', 1)
            quality.append(image_partial_fidelity(url, dest, Path(dump_root), variant, model,
                score_prefix, image, question_a, question_b))
    if quality:
        rows = sum(q['rows'] for q in quality)
        kl = sum(q['mean_kl'] * q['rows'] for q in quality) / rows
        top1 = sum(q['top1_agreement'] * q['rows'] for q in quality) / rows
        # Same strict quality bars as the fidelity panel, pooled over the fixed fixture.
        passed = round(kl, 6) <= 0.03 and round(top1, 6) >= 0.95
        save(dest / 'partial-fidelity.json', dict(status='pass' if passed else 'failed',
             rows=rows, mean_kl=kl, top1_agreement=top1, variants=quality))
        if not passed:
            raise ValueError(f'image partial fidelity failed: KL {kl:.6f} (max 0.03), top-1 {top1:.2%} (min 95%) over {rows} rows')
    return results


IMAGE_CONTINUATION = ('Yes, there is red on the left half of the image, and blue on the right half. '
                      'The two colors fill equal rectangular regions and meet at a straight vertical boundary.')


def image_partial_fidelity(url, dest, dump_root, variant, model, prefix, image, seed_question, question):
    def body(question):
        content = [dict(type='text', text=prefix), dict(type='image_url', image_url=dict(url=image)),
                   dict(type='text', text=question)]
        return dict(model=model, messages=[dict(role='user', content=content)],
                    reasoning_effort='none', temperature=0, max_tokens=32, stream=False)

    start = image_prefix_tokens(url, model, prefix, image, question)
    positions = list(range(start, start + 24))
    score_body = body(question)
    score_body['messages'].append(dict(role='assistant', content=IMAGE_CONTINUATION))
    stem = f'{dest.name}-{variant}'
    paths = {arm: dump_root / f'{stem}-{arm}' for arm in ('cold', 'partial')}
    records = {}
    for arm, path in paths.items():
        cold = arm == 'cold'
        if not cold:
            seed = http(url, '/v1/chat/completions', body(seed_question), timeout=600)
            save(dest / f'{variant}-partial-seed.json', seed)
            usage = seed['usage']
            if usage.get('prompt_cache_hit_tokens') != 0 or usage.get('prefix_cache_source') != 'miss':
                raise ValueError(f'{variant}: quality seed did not prefill cold: {usage}')
        reply = http(url, '/v1/bench/probe', dict(body=score_body, spec=dict(cold=cold,
            no_speculation=True, pair_exempt=True, score_from=start, score_reuse_prefix=not cold, score_path='decode',
            score_positions=positions, dump_rows=str(path), top_k=1)), timeout=600)
        save(dest / f'{variant}-score-{arm}.json', reply)
        record = records[arm] = reply['probe']
        rows = record['rows']
        if (record['cold'] is not cold or record['no_speculation'] is not True
                or record['score_path'] != 'decode' or record['error'] or record['generated']
                or record['scored'] != len(positions) or [r['position'] for r in rows] != positions
                or len(record['prompt_ids']) < start + len(positions) or not all(r['finite'] for r in rows)):
            raise ValueError(f'{variant}/{arm}: incomplete fixed-continuation scoring')
        cached = record['cached_tokens']
        if not (cached == 0 if cold else 0 < cached < start):
            raise ValueError(f'{variant}/{arm}: unexpected scoring cache hit of {cached} tokens')
        restore = (record.get('provenance') or {}).get('prefix_restore')
        if not cold and restore is not None and restore.get('partial') is not True:
            raise ValueError(f'{variant}/{arm}: scoring used an exact ancestor, not partial replay')
        if not cold and record.get('engine') == 'deepseek_v41':
            plan = (restore or {}).get('plan') or {}
            lag = plan.get('lag') or {}
            if (plan.get('fidelity') != 'ApproximateReplay' or plan.get('target_end') != start
                    or lag.get('replay_start') != cached or not cached < lag.get('source_end', 0) < start):
                raise ValueError(f'{variant}/{arm}: scoring did not attest bounded replay: {restore}')
    if records['cold']['prompt_ids'] != records['partial']['prompt_ids']:
        raise ValueError(f'{variant}: scored prompt IDs differ across cold and partial arms')
    receipt = dest / f'{variant}-partial-kl.json'
    run([sys.executable, str(REPO / 'scripts/bench/compare-logits.py'), str(paths['cold']),
         str(paths['partial']), '--json', str(receipt)])
    metrics = json.loads(receipt.read_text())
    if (metrics['rows'] != len(positions) or any(metrics[k] for k in ('only_a', 'only_b', 'nonfinite_rows'))
            or not all(math.isfinite(metrics[k]) for k in ('mean_kl', 'top1_agreement'))):
        raise ValueError(f'{variant}: full-vocabulary dumps do not cover the fixed continuation')
    return dict(variant=variant, cached=records['partial']['cached_tokens'], **{
        k: metrics[k] for k in ('rows', 'mean_kl', 'max_kl', 'top1_agreement')})


def image_next_turn_fidelity(reference, warm, repeat):
    """Restore identity is relative to the capture, not a differently rounded cold prefill."""
    def state(record, kind):
        rows = [s for s in record.get('states', []) if s['kind'] == kind]
        if len(rows) != 1:
            raise ValueError(f'next-turn probe requires one {kind} state')
        return {k: rows[0][k] for k in ('end', 'sha256', 'bytes')}
    captured = state(reference, 'prompt')
    for record in (warm, repeat):
        if state(record, 'restore') != captured or state(record, 'prompt') != captured:
            raise ValueError('next-turn restored state differs from captured state')
        if record.get('prompt_ids') != reference.get('prompt_ids'):
            raise ValueError('next-turn probe prompt IDs differ')
    if any(warm.get(k) != repeat.get(k) for k in ('generated', 'rows', 'states')):
        raise ValueError('next-turn warm repeat is not byte-identical')
    if warm.get('generated') != reference.get('generated') or warm.get('rows') != reference.get('rows'):
        raise ValueError('next-turn warm output differs from fixed reference')


def ready_log(job):
    name = 'cuteafd-coordinator-' + job['entry']['set']['INSTANCE']
    result = run(['docker', 'logs', name])
    text = result.stdout + result.stderr
    (Path(job['state']) / 'ready.log').write_text(text)
    return ANSI.sub('', text)


def admitted_pool(text):
    # key=value forms, and GLM's admission line ("...; pool 2097152 tokens").
    values = re.findall(r'\b(?:admitted_pool_tokens|admitted_tokens|pool_tokens)\s*=\s*(\d+)|\bpool (\d+) tokens\b',
                        ANSI.sub('', text))
    values = [a or b for a, b in values]
    if not values:
        raise ValueError('ready.log has no admitted pool value')
    return int(values[-1])


def precheck(job):
    dest = Path(job['state'])
    result = {}
    try:
        if job.get('planned_speculator') is not None:
            status = http(os.environ['CUTEAFD_SMOKE_URL'], '/v1/bench/status', timeout=10)
            result['speculator'] = attest_served_speculator(job, status.get('settings'))
            result['drafter'] = status.get('drafter')
        if 'memory' in job['probes'] and job['entry'].get('sparks'):
            spark_memory_boundary(job, 'ready')
        text = ready_log(job) if job['expected_pool'] is not None or set(job['probes']) & IMAGE_PROBES else ''
        if job['expected_pool'] is not None:
            result['pool'] = admitted_pool(text)
            if result['pool'] != job['expected_pool']:
                raise ValueError(f"admitted pool {result['pool']} != expected {job['expected_pool']}")
        if 'image' in job['probes']:
            url = os.environ['CUTEAFD_SMOKE_URL']
            model = http(url, '/v1/models')['data'][0]['id']
            response = http(url, '/v1/chat/completions', dict(model=model, messages=[dict(role='user', content=[dict(type='text', text='What color is this square? Answer with just the color.'), dict(type='image_url', image_url=dict(url=red_square()))])], max_tokens=512, temperature=0, stream=False))
            save(dest / 'image-response.json', response)
            answer = response['choices'][0]['message'].get('content') or ''
            result['image'] = {'model': model, 'answer': answer}
            if not re.search(r'\bred\b', answer, re.I):
                raise ValueError('image answer does not identify red')
        if set(job['probes']) & IMAGE_PREFIX_PROBES:
            dump_root = job['entry']['set']['PROBE_DUMP_ROOT'] if 'image-prefix-partial' in job['probes'] else None
            result['image-prefix'] = [image_prefix_probe(os.environ['CUTEAFD_SMOKE_URL'], dest, dump_root)
                                      for _ in range(1 if dump_root else 3)]
        result['status'] = 'pass'
    except Exception as error:
        result.update(status='failed', error=str(error))
        save(dest / 'precheck.json', result)
        raise
    save(dest / 'precheck.json', result)


# Executed inside the architecture-matching image, with host PID namespace so
# NVML sees the sampler's own PID. Never use nvidia-smi totals for GB10 memory.
CUDA_SAMPLER = r'''
import ctypes as c, ctypes.util, json, os, time
cuda=c.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.13')
nv=c.CDLL('libnvidia-ml.so.1')
class Process(c.Structure):
    _fields_=[('pid',c.c_uint),('usedGpuMemory',c.c_ulonglong),('gpuInstanceId',c.c_uint),('computeInstanceId',c.c_uint)]
def check(rc):
    if rc: raise RuntimeError('CUDA/NVML status '+str(rc))
check(nv.nvmlInit_v2())
devices=[int(x) for x in os.environ['CARD_GPUS'].split(',')]
# Both CUDA and NVML numeric indices are filtered by CDI inside this container.
os.environ['CUDA_VISIBLE_DEVICES']=os.environ['CARD_GPU_UUIDS']
for i in range(len(devices)):
    check(cuda.cudaSetDevice(i)); check(cuda.cudaFree(c.c_void_p()))
while True:
    rows=[]
    for i,physical in enumerate(devices):
        check(cuda.cudaSetDevice(i)); free=c.c_size_t(); total=c.c_size_t()
        check(cuda.cudaMemGetInfo(c.byref(free),c.byref(total)))
        pci=c.create_string_buffer(32); check(cuda.cudaDeviceGetPCIBusId(pci,32,i))
        handle=c.c_void_p(); check(nv.nvmlDeviceGetHandleByPciBusId_v2(pci,c.byref(handle)))
        count=c.c_uint(128); procs=(Process*128)()
        check(nv.nvmlDeviceGetComputeRunningProcesses_v3(handle,c.byref(count),procs))
        own=[p.usedGpuMemory for p in procs[:count.value] if p.pid==os.getpid()]
        if len(own)!=1 or own[0]==2**64-1: raise RuntimeError('sampler NVML context unavailable')
        raw=total.value-free.value
        rows.append(dict(gpu=physical,raw_bytes=raw,sampler_bytes=own[0],corrected_bytes=max(0,raw-own[0])))
    print(json.dumps(dict(time=time.time(),devices=rows)),flush=True)
    time.sleep(.05)
'''


# A persistent SSH stream avoids a connection per sample and creates no CUDA
# context. EOF or a lost observer heartbeat ends the remote process too.
SPARK_MEMORY_SAMPLER = r'''
import json, os, select, sys, time
from pathlib import Path
rank, host, lifetime = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
fields = {'MemAvailable', 'MemFree', 'Cached', 'SReclaimable', 'AnonPages',
          'PageTables', 'SecPageTables', 'Slab', 'VmallocUsed'}
started = heartbeat = time.monotonic()
phase = 'loading'
pending = ''
once = len(sys.argv) > 4 and sys.argv[4] == 'once'
while time.monotonic() - started < lifetime:
    began = time.monotonic()
    readable, _, _ = select.select([sys.stdin], [], [], 0)
    if readable and not once:
        control = os.read(sys.stdin.fileno(), 65536)
        if not control:
            break
        pending += control.decode()
        while '\n' in pending:
            line, pending = pending.split('\n', 1)
            phase = json.loads(line)['phase']
        heartbeat = began
    if began - heartbeat > 5:
        break
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in fields:
            parts = value.split()
            if parts[1:] != ['kB']:
                raise RuntimeError(key + ': unexpected meminfo unit: ' + line)
            mem[key] = int(parts[0]) * 1024
    missing = fields - mem.keys()
    # SecPageTables is not present on older kernels; retain that fact as null.
    if missing - {'SecPageTables'}:
        raise RuntimeError('missing meminfo fields: ' + str(sorted(missing)))
    mem.setdefault('SecPageTables', None)
    print(json.dumps(dict(time=time.time(), rank=rank, host=host, phase=phase, mem=mem)), flush=True)
    if once:
        break
    time.sleep(max(0, .05 - (time.monotonic() - began)))
'''


def spark_memory_command(rank, host, lifetime):
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
            '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2', host,
            shlex.join(['python3', '-I', '-u', '-c', SPARK_MEMORY_SAMPLER,
                        str(rank), host, str(lifetime)])]


def spark_memory_read(child, output, guard_bytes, job, rank, host, errors):
    try:
        for line in child.stdout:
            row = json.loads(line)
            if row['rank'] != rank or row['host'] != host:
                raise ValueError('Spark sampler identity mismatch')
            if guard_bytes and row['mem']['MemAvailable'] < guard_bytes:
                row['guard'] = 'MemAvailable below 512 MiB'
                output.write(json.dumps(row) + '\n')
                output.flush()
                stop_memory_worker(job, host)
                raise RuntimeError(f'{host}: memory guard stopped this card worker')
            output.write(json.dumps(row) + '\n')
            output.flush()
    except Exception as error:
        errors.append(str(error))


def stop_memory_worker(job, host):
    values = job['entry']['set']
    slot = next(iter(job['entry']['run_args'][1:]), None)
    if not slot or '--wip' not in job['entry']['run_args']:
        raise ValueError('memory guard requires a WIP card with verifiable worker mounts')
    instance = values['INSTANCE']
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', instance):
        raise ValueError(f'invalid serving instance: {instance!r}')
    layout_base = f'/{cuteafd_paths.REMOTE_CACHE_ROOT}/wip-run/' + (values.get('WIP_INSTANCE', '') + '/' if values.get('WIP_INSTANCE') else '')
    layout_base += slot + '/serve-' + instance
    name = 'cuteafd-spark-expert-' + host + '-' + values['EXPERT_PORT']
    program = '''import json,re,subprocess,sys
name,layout_base,instance=sys.argv[1:]
p=subprocess.run(['docker','inspect',name],capture_output=True,text=True,timeout=2)
if p.returncode: raise RuntimeError('card worker unavailable: '+name)
info=json.loads(p.stdout)[0]
labels=(info.get('Config') or {}).get('Labels') or {}
labeled=labels.get('io.cuteafd.serving.instance')
if labeled is not None and labeled!=instance:
    raise RuntimeError('refusing foreign card worker '+name)
legacy_pat=re.compile(re.escape(layout_base)+r'/bin$')
hashed_pat=re.compile(re.escape(layout_base)+r'@[0-9a-f]{16}/bin$')
matched=False
for m in info.get('Mounts',[]):
    if m.get('Destination')!='/opt/cuteafd/bin':
        continue
    src=m.get('Source','')
    if hashed_pat.search(src):
        if labeled==instance:
            matched=True
            break
    elif legacy_pat.search(src):
        matched=True
        break
if not matched:
    raise RuntimeError('refusing foreign card worker '+name)
subprocess.run(['docker','stop','-t','1',info['Id']],check=True,timeout=3)
'''
    run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=2', host,
         shlex.join(['python3', '-I', '-c', program, name, layout_base, instance])], timeout=6)


def spark_memory_phase(url, diagnostics, timeout=.5):
    def telemetry(endpoint):
        began = time.monotonic()
        record = dict(endpoint=endpoint, timeout_s=timeout, exception_type=None)
        try:
            result = http(url, endpoint, timeout=timeout)
            record['status'] = 'ok'
            return result
        except Exception as error:
            record.update(status='unavailable', exception_type=type(error).__name__, error=str(error))
            raise
        finally:
            record['elapsed_s'] = time.monotonic() - began
            diagnostics.append(record)

    try:
        snapshot = telemetry('/v1/console/snapshot')
        if snapshot.get('starting'):
            return 'loading'
        gauges = snapshot.get('g', {})
        if gauges.get('prefilling_n', 0):
            return 'prefill'
        if gauges.get('active', 0):
            return 'decode'
        active = telemetry('/v1/bench/status').get('active')
        return 'panel:' + str(active['panel']) if active else 'ready-idle'
    except (OSError, HTTPException, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as error:
        diagnostics.append(dict(status='unavailable', source='phase-classification',
                                exception_type=type(error).__name__, error=str(error)))
        return 'unavailable'


def spark_memory_boundary(job, boundary):
    """Capture real host state at readiness/sweep completion, even for subsecond sweeps."""
    diagnostics = []
    # Boundary hooks can tolerate busy-server latency. Continuous observation
    # keeps its short timeout so telemetry cannot starve Spark heartbeats.
    phase = spark_memory_phase(os.environ['CUTEAFD_SMOKE_URL'], diagnostics, timeout=3.)
    # Both hooks run after smoke has confirmed health; an older starting
    # snapshot cannot make this known-ready boundary a loading sample.
    if phase == 'loading':
        phase = 'ready-idle'
    evidence = dict(phase=phase, boundary=boundary, ready=True, telemetry=diagnostics)
    save(Path(job['state']) / f'memory-phase-{boundary}.json', evidence)
    hosts = job['entry'].get('sparks', [])
    def sample(item):
        rank, host = item
        command = spark_memory_command(rank, host, 5)
        command[-1] += ' once'
        result = run(command, timeout=8)
        row = json.loads(result.stdout)
        if row['rank'] != rank or row['host'] != host:
            raise ValueError('Spark boundary sampler identity mismatch')
        row.update(evidence)
        path = Path(job['state']) / f'memory-spark-rank{rank}-{boundary}.jsonl'
        with path.open('w') as output:
            output.write(json.dumps(row) + '\n')
        if job.get('memory_guard_bytes', 0) and row['mem']['MemAvailable'] < job['memory_guard_bytes']:
            stop_memory_worker(job, host)
            raise RuntimeError(f'{host}: memory guard stopped this card worker at {boundary}')
    if hosts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as pool:
            list(pool.map(sample, enumerate(hosts)))


def spark_memory_report(dest):
    ranks = {}
    for path in sorted(dest.glob('memory-spark-rank*.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rank = ranks.setdefault(str(row['rank']), dict(host=row['host'], samples=0, phases={}))
            available = row['mem']['MemAvailable']
            rank['samples'] += 1
            rank['min_mem_available_bytes'] = min(rank.get('min_mem_available_bytes', available), available)
            phase = rank['phases'].setdefault(row['phase'], dict(samples=0, min_mem_available_bytes=available, peak_bytes={}))
            phase['samples'] += 1
            phase['min_mem_available_bytes'] = min(phase['min_mem_available_bytes'], available)
            for key, value in row['mem'].items():
                if value is not None:
                    phase['peak_bytes'][key] = max(phase['peak_bytes'].get(key, 0), value)
            if row.get('guard'):
                rank['guard'] = row['guard']
    return ranks


def console_frames(url, stop, output):
    from urllib.parse import urlparse
    parsed = urlparse(url)
    def exact(sock, size):
        data = b''
        while len(data) < size:
            part = sock.recv(size - len(data))
            if not part:
                raise EOFError
            data += part
        return data
    while not stop.exists():
        try:
            with socket.create_connection((parsed.hostname, parsed.port), timeout=1) as sock:
                nonce = base64.b64encode(os.urandom(16)).decode()
                request = ('GET /v1/console HTTP/1.1\r\nHost: ' + parsed.netloc + '\r\nAuthorization: Bearer ' + os.environ['CUTEAFD_API_KEY'] + '\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ' + nonce + '\r\nSec-WebSocket-Version: 13\r\n\r\n')
                sock.sendall(request.encode())
                header = b''
                while not header.endswith(b'\r\n\r\n'):
                    header += exact(sock, 1)
                    if len(header) > 16384:
                        raise ValueError('oversized websocket header')
                if b' 101 ' not in header:
                    raise ValueError('console websocket not ready')
                while not stop.exists():
                    a, b = exact(sock, 2)
                    size = b & 127
                    if size == 126:
                        size = struct.unpack('>H', exact(sock, 2))[0]
                    elif size == 127:
                        size = struct.unpack('>Q', exact(sock, 8))[0]
                    if size > 16 * 1024 * 1024:
                        raise ValueError('oversized console frame')
                    mask = exact(sock, 4) if b & 128 else None
                    body = exact(sock, size)
                    if mask:
                        body = bytes(x ^ mask[i % 4] for i, x in enumerate(body))
                    opcode = a & 15
                    if opcode == 8:
                        break
                    if opcode == 9 and size <= 125:
                        mask = os.urandom(4)
                        sock.sendall(bytes([0x8a, 0x80 | size]) + mask + bytes(x ^ mask[i % 4] for i, x in enumerate(body)))
                    elif opcode == 1:
                        output.write(json.dumps(json.loads(body)) + '\n')
                        output.flush()
        except (OSError, EOFError, ValueError):
            time.sleep(.25)


def sampler_cleanup(job):
    name = 'cuteafd-card-memory-' + job['entry']['set']['INSTANCE']
    owner = hashlib.sha256(job['state'].encode()).hexdigest()
    program = '''import json,subprocess,sys
name,owner=sys.argv[1:]
ids=subprocess.check_output(['docker','ps','-aq','--filter','name=^'+name+'$'],text=True).split()
for ident in ids:
    info=json.loads(subprocess.check_output(['docker','inspect',ident],text=True))[0]
    if info['Config'].get('Labels',{}).get('cuteafd.card.owner')!=owner:
        raise RuntimeError('refusing foreign memory sampler '+name)
    subprocess.run(['docker','rm','-f',ident],check=True)
'''
    return [sys.executable, '-c', program, name, owner]


def publish_observer_context(job):
    """Publish a complete measured sample indexed by container CUDA ordinal."""
    dest = Path(job['state'])
    with (dest / 'memory.jsonl').open() as samples:
        line = samples.readline()
    if not line.endswith('\n'):
        return False
    sample = json.loads(line)
    physical = job['entry']['gpus']
    measured = {row['gpu']: row['sampler_bytes'] for row in sample['devices']}
    if set(measured) != set(physical) or any(type(n) is not int or n <= 0 for n in measured.values()):
        raise ValueError('invalid measured observer context bytes')
    path = Path(job['entry']['set']['PROFILE_DIR']) / 'observer-context.json'
    temporary = path.with_suffix('.tmp')
    save(temporary, {str(i): measured[gpu] for i, gpu in enumerate(physical)})
    temporary.replace(path)
    return True


def observer_gpu_uuids(devices):
    """Use the launcher's host-side identity resolver before CDI filtering."""
    script = 'source "$1"\nrelease_resolve_coordinator_gpus "$2" "$3"\nprintf "%s\\n" "${RELEASE_COORDINATOR_GPU_UUIDS[@]}"'
    resolved = run(['bash', '-c', script, 'observer-gpus',
                    str(REPO / 'scripts/lib/release-common.sh'),
                    ','.join(map(str, devices)), str(len(devices))], timeout=30)
    uuids = resolved.stdout.splitlines()
    if len(uuids) != len(devices) or any(not re.fullmatch(r'GPU-[A-Za-z0-9-]+', uuid) for uuid in uuids):
        raise ValueError('launcher returned invalid observer GPU UUIDs')
    return ','.join(uuids)


def observe(job):
    dest = Path(job['state'])
    stop = Path(os.environ['CUTEAFD_SMOKE_STOP'])
    sampler = None
    spark_samplers, spark_errors = [], []
    memory_phase, phase_sample_at = 'loading', 0.
    name = 'cuteafd-card-memory-' + job['entry']['set']['INSTANCE']
    memory = (dest / 'memory.jsonl').open('w')
    console = (dest / 'console.jsonl').open('w')
    frames = (dest / 'console-frames.jsonl').open('w')
    policy = (dest / 'policy-stats.jsonl').open('w')
    policy_sample_at = 0.
    reader = None
    observer_published = False
    if 'console' in job['probes']:
        reader = threading.Thread(target=console_frames, args=(os.environ['CUTEAFD_SMOKE_URL'], stop, frames), daemon=True)
        reader.start()
    try:
        if 'memory' in job['probes']:
            e = job['entry']
            gpu_list = ','.join(map(str, e['gpus']))
            image = e['set'].get('COORDINATOR_DOCKER_DEV', 'cuteafd-coordinator-dev')
            owner = hashlib.sha256(job['state'].encode()).hexdigest()
            cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name, '--label', 'cuteafd.card.owner=' + owner, '--pid=host', '--network=none', *cdi_gpu_args(gpu_list.split(',')), '-e', 'CARD_GPUS=' + gpu_list, '-e', 'CARD_GPU_UUIDS=' + observer_gpu_uuids(e['gpus']), '--entrypoint', 'python3', image, '-u', '-c', CUDA_SAMPLER]
            sampler = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=memory, stderr=subprocess.PIPE, text=True)
            lifetime = min(float(e['observer']['timeout_s']), 7200)
            for rank, host in enumerate(e.get('sparks', [])):
                output = (dest / f'memory-spark-rank{rank}.jsonl').open('w')
                error = (dest / f'memory-spark-rank{rank}.stderr').open('w')
                try:
                    child = subprocess.Popen(spark_memory_command(rank, host, lifetime), stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=error, text=True)
                except Exception:
                    output.close()
                    error.close()
                    raise
                reader_thread = threading.Thread(target=spark_memory_read,
                    args=(child, output, job.get('memory_guard_bytes', 0), job, rank, host, spark_errors), daemon=True)
                spark_samplers.append((child, reader_thread, output, error))
                reader_thread.start()
        trace_path = Path(job['entry']['set']['SPECULATION_TRACE']) if job.get('trace') else None
        trace_due = None
        while not stop.exists():
            if sampler and sampler.poll() is not None:
                raise RuntimeError('memory sampler exited: ' + sampler.stderr.read())
            if sampler and not observer_published:
                observer_published = publish_observer_context(job)
            if spark_errors:
                raise RuntimeError('Spark memory sampler: ' + '; '.join(spark_errors))
            if spark_samplers:
                if time.monotonic() >= phase_sample_at:
                    diagnostics = []
                    memory_phase = spark_memory_phase(os.environ['CUTEAFD_SMOKE_URL'], diagnostics)
                    with (dest / 'memory-phase.jsonl').open('a') as output:
                        output.write(json.dumps(dict(time=time.time(), phase=memory_phase,
                                                     telemetry=diagnostics)) + '\n')
                    phase_sample_at = time.monotonic() + 1
                for child, _, _, _ in spark_samplers:
                    if child.poll() is not None:
                        raise RuntimeError('Spark memory sampler exited: ' + str(child.returncode))
                    child.stdin.write(json.dumps(dict(phase=memory_phase)) + '\n')
                    child.stdin.flush()
            if trace_path and not (dest / 'trace-check.json').exists():
                # After the baseline's warm-up (the first part of the run), the
                # trace must have records. Diagnostic only: the row decides.
                try:
                    active = (http(os.environ['CUTEAFD_SMOKE_URL'], '/v1/bench/status', timeout=.5).get('active') or {})
                    # Past the first warm-up: 5% into the run, or (a run that skips
                    # the baseline starts its first panel at once) 60 s into it.
                    if active and (active.get('fraction', 0) >= .05 or active.get('elapsed_s', 0) >= 60):
                        trace_due = trace_due or time.monotonic() + 5
                except (OSError, RuntimeError, ValueError):
                    pass
                if trace_due and time.monotonic() >= trace_due:
                    size = trace_path.stat().st_size if trace_path.is_file() else 0
                    save(dest / 'trace-check.json', {'after': 'warm-up', 'bytes': size, 'path': str(trace_path),
                                                     'ok': bool(size) or not speculating(job['entry']['set'])})
            if 'console' in job['probes']:
                try:
                    snapshot = http(os.environ['CUTEAFD_SMOKE_URL'], '/v1/console/snapshot', timeout=.5)
                    console.write(json.dumps({'time': time.time(), 'snapshot': snapshot}) + '\n')
                    console.flush()
                    if time.monotonic() >= policy_sample_at:
                        stats = http(os.environ['CUTEAFD_SMOKE_URL'], '/v1/stats', timeout=.5)
                        policy.write(json.dumps({'time': time.time(), 'stats': stats}) + '\n')
                        policy.flush()
                        policy_sample_at = time.monotonic() + 1.
                except (OSError, RuntimeError):
                    pass
            if not stop.exists():
                time.sleep(.25)
    finally:
        teardown_start = time.monotonic()
        finish_timeout_s = float(((job.get('entry') or {}).get('observer') or {}).get('finish_timeout_s') or OBSERVER_FINISH_TIMEOUT_S)
        budget_s = observer_teardown_budget(job)
        deadline = teardown_start + budget_s
        phases = []
        stop.touch()
        for child, _, _, _ in spark_samplers:
            with contextlib.suppress(OSError):
                child.stdin.close()
        if sampler:
            phase_start = time.monotonic()
            cleanup_timeout = min(budget_s * 0.6, max(0.0, deadline - phase_start))
            try:
                run(sampler_cleanup(job), timeout=cleanup_timeout)
                phases.append(dict(phase='sampler_cleanup', status='ok', elapsed_s=round(time.monotonic() - phase_start, 4)))
            except subprocess.TimeoutExpired:
                phases.append(dict(phase='sampler_cleanup', status='timeout', elapsed_s=round(time.monotonic() - phase_start, 4)))
                print(f'wip-cards: observer sampler_cleanup timed out after {cleanup_timeout:.2f}s (hook cleanup will retry)', file=sys.stderr, flush=True)
            phase_start = time.monotonic()
            wait_timeout = min(budget_s * 0.25, max(0.0, deadline - phase_start))
            try:
                sampler.wait(timeout=wait_timeout)
                phases.append(dict(phase='sampler_wait', status='ok', elapsed_s=round(time.monotonic() - phase_start, 4)))
            except subprocess.TimeoutExpired:
                phases.append(dict(phase='sampler_wait', status='timeout', elapsed_s=round(time.monotonic() - phase_start, 4)))
                with contextlib.suppress(OSError):
                    sampler.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    sampler.wait(timeout=min(0.05, max(0.0, deadline - time.monotonic())))
        # Give EOF a brief shared grace, then kill remaining SSH clients together
        # before reaping, all against the same overall deadline.
        eof_deadline = min(deadline, time.monotonic() + .15)
        for child, _, _, _ in spark_samplers:
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=max(0, eof_deadline - time.monotonic()))
        killed_sparks = set()
        for child, _, _, _ in spark_samplers:
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    child.kill()
                    killed_sparks.add(child.pid)
        for child, spark_reader, output, error in spark_samplers:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                spark_errors.append('Spark memory sampler teardown timed out')
            if child.returncode not in (None, 0) and child.pid not in killed_sparks:
                spark_errors.append(f'Spark memory sampler exit {child.returncode}; see {error.name}')
            spark_reader.join(timeout=max(0, deadline - time.monotonic()))
            if spark_reader.is_alive():
                spark_errors.append('Spark memory reader teardown timed out')
            else:
                output.close()
            error.close()
        if reader:
            phase_start = time.monotonic()
            join_timeout = max(0.0, deadline - phase_start)
            reader.join(timeout=join_timeout)
            phases.append(dict(phase='reader_join', status='timeout' if reader.is_alive() else 'ok',
                               elapsed_s=round(time.monotonic() - phase_start, 4)))
        frames.close()
        policy.close()
        memory.close()
        console.close()
        save(dest / 'observer-teardown.json', dict(
            finish_timeout_s=finish_timeout_s,
            budget_s=round(budget_s, 4),
            elapsed_s=round(time.monotonic() - teardown_start, 4),
            phases=phases,
        ))
    if 'memory' in job['probes'] and not (dest / 'memory.jsonl').stat().st_size:
        raise ValueError('memory probe produced no samples')
    if spark_errors:
        raise RuntimeError('Spark memory sampler: ' + '; '.join(spark_errors))
    for rank, host in enumerate(job['entry'].get('sparks', []) if 'memory' in job['probes'] else []):
        if not (dest / f'memory-spark-rank{rank}.jsonl').stat().st_size:
            raise ValueError(f'Spark memory probe produced no samples for rank {rank} ({host})')
    if 'console' in job['probes'] and not (dest / 'console.jsonl').stat().st_size:
        raise ValueError('console probe produced no authenticated snapshots')


def peaks(dest):
    result = {}
    path = dest / 'memory.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            for row in json.loads(line)['devices']:
                values = result.setdefault(str(row['gpu']), {})
                for key in ('raw_bytes', 'corrected_bytes', 'sampler_bytes'):
                    values[key] = max(values.get(key, 0), row[key])
    return result


def ledger(dest):
    lines, rings, device_peaks = [], {}, {}
    for path in (dest / 'smoke' / 'logs').glob('*.log'):
        if (dest / 'smoke').is_symlink() and not path.name.startswith(dest.name + '.'):
            continue
        text = ANSI.sub('', path.read_text(errors='replace'))
        lines.extend(line for line in text.splitlines() if 'memory ledger' in line or 'device_occupied_bytes' in line or 'Spark unified memory state' in line)
        for line in text.splitlines():
            if 'memory ledger' not in line or 'report=' not in line:
                continue
            try:
                report = json.loads(line.split('report=', 1)[1])
            except ValueError:
                continue
            for device in report.get('devices', []):
                key = path.name + ':' + str(device['device'])
                device_peaks[key] = max(device_peaks.get(key, 0), device.get('used', 0))
            ring = report.get('pinned', {}).get('scopes', {}).get('transport/rdma-rings', 0)
            if ring:
                rings[path.name] = max(rings.get(path.name, 0), ring)
        for match in re.finditer(r'\b(?:ring_budget_peak_bytes_point_in_time|budget_peak)=(\d+)', text):
            rings[path.name] = max(rings.get(path.name, 0), int(match[1]))
    return {'lines': lines, 'spark_ring_peak_bytes': rings, 'device_used_peak_bytes': device_peaks}


def spark_profile_ranks(values, hosts):
    """The Spark ranks PROFILE_SPARK wraps (PROFILE_SPARK_RANKS, default rank 0),
    checked against this card's Spark count; the launcher checks them again."""
    text = values.get('PROFILE_SPARK_RANKS') or '0'
    if not re.fullmatch(r'(0|[1-9][0-9]?)(,(0|[1-9][0-9]?))*', text):
        raise ValueError('PROFILE_SPARK_RANKS must be a comma list of Spark ranks (e.g. 0 or 0,3)')
    ranks = [int(r) for r in text.split(',')]
    if len(set(ranks)) != len(ranks):
        raise ValueError('PROFILE_SPARK_RANKS lists a rank twice')
    if not hosts:
        raise ValueError('PROFILE_SPARK needs a card with Spark expert workers')
    if max(ranks) >= len(hosts):
        raise ValueError(f'PROFILE_SPARK_RANKS names rank {max(ranks)}; this card has ranks 0..{len(hosts) - 1}')
    return ranks


def cold_purge_argv(hosts):
    """SparkNest's clean page-cache drop on these hosts (its installed setuid
    helper; other workloads on them lose cached pages too). The CLI is resolved
    here, so a hook running under a systemd unit's minimal PATH still finds it."""
    nest = shutil.which('nest')
    if not nest:
        raise ValueError('--cold-window needs the SparkNest `nest` CLI on PATH')
    return [nest, 'drop-caches', *[arg for host in hosts for arg in ('--host', host)]]


def precheck_argv(first, second):
    """Stop on failed readiness evidence; preserve the client's actual exit."""
    return ['sh', '-c', shlex.join(first) + ' && exec ' + shlex.join(second), 'card-precheck']


def window_argv(commands):
    """One hook argv for one or more window commands: a single command runs as
    is; several run in order, every one attempted, failing if any failed."""
    if len(commands) == 1:
        return commands[0]
    script = 'rc=0; ' + ' '.join(shlex.join(c) + ' || rc=1;' for c in commands) + ' exit $rc'
    return ['sh', '-c', script, 'profile-window']


def expected_spark_reports(values, hosts):
    """Report files PROFILE_SPARK writes, one per selected rank, named by host and rank."""
    tool = values.get('PROFILE_SPARK')
    if tool not in PROFILER_REPORTS:
        return []
    return [f'{tool}-{hosts[rank]}-rank{rank}{PROFILER_REPORTS[tool]}' for rank in spark_profile_ranks(values, hosts)]


def collect_profile(job):
    """Copies Spark-side PROFILE files back into the job's profile directory
    (the coordinator writes there directly). Missing hosts are recorded, not fatal.
    Profiler reports (nsys/ncu) are listed with their sizes, not read."""
    values = job['entry']['set']
    directory = values.get('PROFILE_DIR')
    if not directory:
        return None
    result = {'dir': directory, 'switches': [s for s in values.get('PROFILE', '').split(',') if s], 'hosts': {}}
    if values.get('PROFILE_SPARK'):
        result['spark'] = {'tool': values['PROFILE_SPARK'], 'expected': expected_spark_reports(values, job['entry']['sparks'])}
    for host in job['entry']['sparks']:
        try:
            subprocess.run(['rsync', '-a', '-e', 'ssh -o BatchMode=yes', f'{host}:{directory}/', directory + '/'],
                           check=True, capture_output=True, text=True, timeout=300)
            result['hosts'][host] = 'collected'
        except (subprocess.SubprocessError, OSError) as error:
            result['hosts'][host] = 'failed: ' + (getattr(error, 'stderr', '') or str(error)).strip()[:200]
    result['files'] = sorted(p.name for p in Path(directory).glob('*') if p.is_file())
    result['reports'] = [{'name': p.name, 'bytes': p.stat().st_size} for p in sorted(Path(directory).glob('*'))
                         if p.is_file() and p.suffix in PROFILER_REPORTS.values()]
    return result


def fail(row, message, kind=None):
    """Fails a row keeping the first real error: later derived checks are
    appended to `errors`, never replace it."""
    errors = row.setdefault('errors', [row['error']] if row.get('error') else [])
    if message not in errors:
        errors.append(message)
    row['status'] = 'failed'
    row.setdefault('error', message)
    if not row['error']:
        row['error'] = message
    if kind and not row.get('failure_kind'):
        row['failure_kind'] = kind


def first_log_error(dest, entry_name):
    """The first real error line in a job's smoke logs: the launcher/worker
    output before smoke's own wrapper line ("error: ./run.sh exited ...")."""
    logs = dest / 'smoke' / 'logs'
    wrapper = None
    for name in (entry_name + '.log', entry_name + '.coordinator.log'):
        path = logs / name
        if not path.is_file():
            continue
        for line in ANSI.sub('', path.read_text(errors='replace')).splitlines():
            line = line.strip()
            if not FAILURE.search(line) or line.startswith('Error response from daemon: No such container'):
                continue
            if line.startswith('error: ./run.sh exited') or line.startswith('error: not ready'):
                wrapper = wrapper or line
                continue
            return line[:400]
    return wrapper


def classify(row, launched):
    """launch: the server never served the card; quality: it served and a
    correctness check failed; measurement: it served and a measurement or
    evidence check failed; preflight: refused before any hardware."""
    if row['status'] == 'pass':
        return None
    if row.get('exit_code') == 82:
        return 'preflight'
    if not launched:
        return 'launch'
    if (row.get('quality') in ('fail', 'failed') and not row.get('opt_in_kv_quality')) or any(isinstance(row.get(k), dict) and row[k].get('status') in ('fail', 'failed', 'incomplete') for k in ('cache', 'spec', 'lossless_set')):
        return 'quality'
    return 'measurement'


def host_load_advisories(phases):
    """Coordinator host load during timed phases, reported as advisory only.

    A 2026-11-16 calibration over same-config repeats found these bars miss most
    real slowdowns and flag many unaffected runs, so they never force a rerun on
    their own; a paired arm must also show the slowdown."""
    advisories = []
    for phase in phases:
        if not phase.get('timed'):
            continue
        name = phase.get('name', '?')
        load = phase.get('host_load') or {}
        cpu = load.get('cpu_some_avg10')
        if cpu is not None and cpu > 10:
            advisories.append(f"{name}: host load (advisory): coordinator CPU pressure {cpu:.1f}% (>10%)")
        memory = load.get('memory_some_avg10')
        if memory is not None and memory > 5:
            advisories.append(f"{name}: host load (advisory): coordinator memory pressure {memory:.1f}% (>5%)")
        scan = load.get('pgscan_pages_per_s')
        if scan is not None and scan > 1000:
            advisories.append(f"{name}: host load (advisory): coordinator page reclaim {scan:.0f} pages/s (>1000 pages/s)")
    return advisories


def fabric_rerun_reasons(phases):
    """Reconcile wire bytes with both endpoints, including older RX meters."""
    reasons = []
    for phase in phases:
        if not phase.get('timed'):
            continue
        ports = phase.get('ports', [])
        for p in ports:
            label = f"{p.get('host')} {p.get('device')}/{p.get('port')}"
            if any((p.get(k) or 0) > 0 for k in ('engine_sent_bytes', 'engine_received_bytes')) and 'DOWN' in (p.get('state') or ''):
                reasons.append(f"{phase.get('name', '?')}: port down while used: {label}")
            seconds = p.get('seconds') or 0
            if seconds <= 0:
                continue
            # Coordinator GIDs identify each Spark; never borrow unrelated bytes.
            import ipaddress
            try:
                address = p['host'].rsplit(':', 1)[0]
                gid = '00000000000000000000ffff' + ipaddress.IPv4Address(address).packed.hex()
            except (ValueError, KeyError):
                gid = None
            local_gids = {peer['local_gid'].replace(':', '').lower() for peer in p.get('peers', []) if peer.get('local_gid')}
            unique_port = sum(bool(other.get('peers')) for other in ports if other.get('host') == p.get('host')) == 1
            peers = [peer for other in ports if other.get('host') == 'coordinator'
                     for peer in other.get('peers', [])
                     if p.get('peers') and ((peer.get('peer', '').replace(':', '').lower() in local_gids) if local_gids
                         else unique_port and gid and peer.get('peer', '').replace(':', '').lower() == gid)]
            nic = sum(p.get(k) or 0 for k in ('sent_bytes', 'received_bytes'))
            storage_bytes = sum(p.get(k) or 0 for k in ('sparknest_sent_bytes', 'sparknest_received_bytes'))
            if storage_bytes * 8 / seconds / 1e9 > 1 and storage_bytes > nic * 0.05:
                reasons.append(f"{phase.get('name', '?')}: SparkNest traffic: {label} {storage_bytes * 8 / seconds / 1e9:.2f} Gb/s (>5% and >1 Gb/s)")
            for side, opposite in [('sent', 'received'), ('received', 'sent')]:
                physical, local = p.get(side + '_bytes'), p.get('engine_' + side + '_bytes')
                if physical is None or local is None:
                    continue
                storage = p.get('sparknest_' + side + '_bytes')
                if p.get('sparknest_status') not in (None, '', 'unregistered') and storage is None:
                    continue
                own = max(local, sum(peer.get(opposite + '_bytes', 0) for peer in peers))
                residual = max(0, physical - own - int(own * 0.65) - (p.get('estimated_header_' + side + '_bytes') or 0) - (storage or 0))
                if residual * 8 / seconds / 1e9 > 1 and residual > nic * 0.05:
                    reasons.append(f"{phase.get('name', '?')}: foreign traffic: {label} {residual * 8 / seconds / 1e9:.2f} Gb/s {side} (>5% and >1 Gb/s)")
    return list(dict.fromkeys(reasons))


def fabric_assessment(phases):
    """Fabric recovery is informational; raw counters, not old labels, decide."""
    caveats = fabric_rerun_reasons(phases) + host_load_advisories(phases)
    for phase in phases:
        if not phase.get('timed'):
            continue
        for p in phase.get('ports', []):
            h = p.get('health') or {}
            share = h.get('retransmit_pct')
            if h.get('retransmit_judged') and share is not None and share > (h.get('retransmit_warn_pct') or 0.5):
                caveats.append(f"{phase.get('name', '?')}: retransmits {share:.2g}% of packets; results remain valid, throughput may be lower")
        caveats.extend(f"{phase.get('name', '?')}: {a}; informational" for a in phase.get('assessments', [])
                       if a.startswith('storage attribution unavailable:'))
    return list(dict.fromkeys(caveats))


FALLBACK_BACKEND = 'mmap-fallback'


def table_backend_phases(report):
    """Every measured phase's mapped tables in run order: each panel pass and
    the sub-phases it recorded. A pass's own mapped_tables are added after the
    panel ran, so they read last."""
    phases = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, child in node.items():
                if key != 'mapped_tables' and isinstance(child, (dict, list)):
                    walk(child, f'{path}/{key}')
            tables = node.get('mapped_tables')
            if isinstance(tables, list):
                fabric = node.get('fabric')
                name = fabric.get('name') if isinstance(fabric, dict) else None
                phases.append((name or path, tables))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, f'{path}/{index}')

    for panel in report.get('panels') or []:
        for index, pass_value in enumerate(panel.get('passes') or []):
            walk(pass_value, f"{panel.get('id', '?')}/pass{index + 1}")
    return phases


def table_backend_findings(phases):
    """(caveats, contaminated) from raw per-phase stats: a backend change after
    the table's first phase is contamination, while mmap from startup is one
    configuration note (io_uring was never available)."""
    first, caveats, contaminated = {}, [], False
    for phase, tables in phases:
        for table in tables or []:
            name, backend = table.get('name'), table.get('backend')
            if not name or not backend:
                continue
            if name not in first:
                first[name] = backend
                if backend == FALLBACK_BACKEND:
                    caveats.append(f'{name}: read backend {FALLBACK_BACKEND} from startup '
                                   '(io_uring unavailable); mapped gathers run slower, configuration only')
                continue
            if backend != first[name]:
                contaminated = True
                caveats.append(f'{phase}: {name} read backend changed from {first[name]} to {backend}; '
                               'mapped gathers are slower, compare in a quiet window')
    return caveats, contaminated


def timing_instrumentation(job):
    values = {**config(job['entry']['config']), **job['entry'].get('set', {})} if job['entry'].get('config') else job['entry'].get('set', {})
    profiles = set(filter(None, values.get('PROFILE', '').split(',')))
    layer = bool(profiles & {'draft-timing', 'transport-timing'})
    return {'per_layer_timing': 'on (perturbing)' if layer else 'off',
            'profiling': bool(profiles), 'source': 'launch configuration'}


def verify_rows(verify):
    """One summary row per verify shape: R, B, medians and graph state."""
    rows = []
    for sample in (verify.get('record') or {}).get('samples', []):
        timed = sorted(sample.get('verify_ms') or [])
        select = sorted(sample.get('select_ms') or [])
        rows.append(dict(shape=sample['shape'], R=sample['real_rows'], B=sample['bucket'], natural_B=sample['natural_bucket'],
                         verify_ms=statistics.median(timed) if timed else None, select_ms=statistics.median(select) if select else None,
                         verify_min_ms=timed[0] if timed else None, repeats=len(timed), graphed=sample.get('graphed'),
                         graph=sample.get('graph'), contexts=sorted(set(sample.get('contexts') or []))))
    return rows


# Known shipping defaults from docs/options.md (Attention and KV). Unknown
# family/key combinations retain the strict gate; deployment admission still
# checks which explicit formats are supported by the sealed build.
KV_DEFAULTS = {
    'GQA_KV_CACHE': {
        'i8': {'mimo_v2', 'muse_spark', 'qwen3_5', 'qwen3_8', 'inkling2', 'inkling2_mini'},
        'fp8': {'qwen4', 'qwen4_moe', 'step5', 'minimax_m3', 'ergo', 'lfm3', 'nemochonk'},
    },
    'MLA_KV_CACHE': {
        'fp8': {'glm5', 'glm5_flash', 'glm54', 'mistral_large4', 'kimi_k3', 'hy4', 'ling33'},
        'i8': {'hy4_flash', 'ernie55_flash'},
    },
    'SWA_KV_CACHE': {
        'i8': {'mimo_v2', 'muse_spark', 'inkling2', 'inkling2_mini', 'hy4_flash'},
        'fp8': {'step5', 'ergo', 'lfm3'},
    },
    'DRAFT_KV_CACHE': {
        'fp8': {'glm5', 'glm5_flash', 'mistral_large4', 'kimi_k3', 'muse_spark', 'inkling2', 'inkling2_mini'},
        'i8': {'mimo_v2'},
        'bf16': {'minimax_m3', 'nemochonk'},
    },
}
KV_FORMATS = {
    'GQA_KV_CACHE': {'bf16', 'fp8', 'i8', 'i4', 'i8:i4', 'i4m', 'i8:i4m', 'i4mr', 'i8:i4mr'},
    'MLA_KV_CACHE': {'bf16', 'fp8', 'i8', 'i8:i8', 'i4', 'i4:i8', 'i4m', 'i4m:i8'},
    'SWA_KV_CACHE': {'bf16', 'fp8', 'i8'},
    'DRAFT_KV_CACHE': {'bf16', 'fp8', 'i8'},
}


def opt_in_kv_format(family, key, value, speculator):
    # Normalize aliases of the default too: an explicit spelling isn't an opt-in.
    if isinstance(value, str):
        if key == 'MLA_KV_CACHE':
            value = value.removesuffix(':bf16')
        elif key == 'GQA_KV_CACHE':
            for same in ('bf16', 'fp8', 'i8', 'i4'):
                if value == f'{same}:{same}':
                    value = same
    if key == 'DRAFT_KV_CACHE' and speculator in (None, 'off'):
        return False  # An ignored setting is not a KV experiment.
    defaults = KV_DEFAULTS.get(key, {})
    known_default = next((default for default, families in defaults.items() if family in families), None)
    if key == 'DRAFT_KV_CACHE' and family in ('qwen3_5', 'qwen3_8'):
        known_default = {'dspark': 'i8', 'mtp': 'bf16'}.get(speculator)
    return known_default is not None and value in KV_FORMATS[key] and value != known_default


def mark_opt_in_kv_arms(jobs, variants, arm_names):
    """Only a candidate compared with its same-card control on the same sealed
    artifacts may treat a fidelity bar miss as measurement. Use resolved values
    before generated instance/path differences. No model, core view, binary,
    launcher, or other arm settings may change."""
    by_arm = {(j['card'], j['repeat'], j['arm']): j for j in jobs}
    controls = dict(arm_pairs(arm_names))
    for job in jobs:
        control = by_arm.get((job['card'], job['repeat'], controls.get(job['arm'])))
        if not control or not job.get('artifacts') or job['artifacts'] != control.get('artifacts'):
            continue
        if any(job.get(k) != control.get(k) for k in ('launcher', 'binary', 'probes', 'arm_env', 'planned_speculator')):
            continue
        candidate = variants[job['card'], job['arm']]
        baseline = variants[control['card'], control['arm']]
        a, b = baseline['resolved_values'], candidate['resolved_values']
        delta = {k: b.get(k) for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
        if delta and all(opt_in_kv_format(candidate.get('family'), k, v, job.get('planned_speculator'))
                         for k, v in delta.items()):
            job['opt_in_kv_quality'] = {'control': control['arm'], 'formats': delta}


def measured_fidelity_miss(check):
    """A complete generated-row score which missed a numeric quality bar,
    never an errored, missing, nonfinite or unqualified fidelity measurement."""
    if check.get('id') != 'fidelity' or check.get('status') not in ('fail', 'failed'):
        return False
    metrics = check.get('metrics') or {}
    verdict = metrics.get('verdict') or {}
    score = (metrics.get('run') or {}).get('score') or {}
    kl, top1, positions = (metrics.get(k) for k in ('kl', 'top1', 'positions'))
    reasons = verdict.get('reasons')
    generated = verdict.get('generated') or {}
    return (generated.get('positions') == positions and generated.get('kl') == kl
            and generated.get('top1') == top1 and generated.get('missing') == 0
            and generated.get('non_finite') == 0
            and type(positions) is int and positions > 0 and metrics.get('missing') == 0
            and score.get('missing') == 0 and score.get('non_finite') == 0
            and type(kl) in (int, float) and math.isfinite(kl)
            and type(top1) in (int, float) and 0 <= top1 <= 1
            and verdict.get('pass') is False and isinstance(reasons, list) and bool(reasons)
            and all(isinstance(r, str) and (
                # Match Tier::name() and the .2 formatter in fidelity::verdict.
                re.fullmatch(r'generated (top-1 below|KL above) (strict|4 to <6 bpw|3 to <4 bpw|<3 bpw) tier bar [0-9]+\.[0-9]{2}', r)
                or r in ('confident top-1 below calibrated tripwire', 'top-3 below calibrated tripwire',
                         'generated window top-1 below 80% floor')
            ) for r in reasons))


def shared_refusal(job, row):
    """Whether the launcher refused this host's shared stores (run-family.sh exit 78,
    which smoke reports in its outcome): every other arm would be refused too."""
    outcome = (row.get('smoke') or {}).get(job['entry']['name']) or {}
    return './run.sh exited exit status: 78 ' in (outcome.get('error') or '')


def summarize_job(job, exit_code):
    dest = Path(job['state'])
    row = {k: job[k] for k in ('card', 'arm', 'repeat', 'simulated')}
    row.update(exit_code=exit_code, status='failed' if exit_code else 'pass', instrumentation=timing_instrumentation(job))
    if 'census' in job['entry'].get('set', {}).get('PROFILE', '').split(',') and (
            job['entry'].get('levels') or job['entry'].get('prefill_lengths')):
        try:
            merge_census_marker(job)
        except (OSError, ValueError, KeyError, TypeError) as error:
            fail(row, f'final census evidence: {error}', 'measurement')
    if 'artifacts' in job: row['artifacts'] = job['artifacts']
    if 'launcher' in job: row['launcher'] = job['launcher']
    report = None
    context_records, sweep = [], None
    reports = list((dest / 'reports').glob('**/report.json'))
    if job.get('grouped'):
        reports = [path for path in reports if path.parent.name.endswith('-' + job['entry']['name'])]
    state = dest / 'smoke' / 'state.json'
    if state.exists():
        row['smoke'] = json.loads(state.read_text())
    outcome = (row.get('smoke') or {}).get(job['entry']['name']) or {}
    row['fabric'] = list(outcome.get('fabric') or [])
    # Where this server's history was, the file it was given (this run's copy, not smoke's), and what it says it started from.
    row.update({key: outcome[key] for key in ('usage_dir', 'expert_start') if key in outcome})
    if job['entry'].get('expert_use'):
        row['expert_use'] = job['entry']['expert_use']
    if job['entry'].get('expert_use') and outcome.get('launch_s') is not None and (outcome.get('expert_start') or {}).get('from') != 'saved_use':
        fail(row, 'the server did not start from the named expert use (an older smoke binary does not ask)', 'measurement')
    # The first real error wins: the launcher's own words, then smoke's outcome
    # (its wrapper "./run.sh exited ..." last), then checks derived below.
    found = [e for e in (first_log_error(dest, job['entry']['name']), outcome.get('error')) if e]
    found.sort(key=lambda e: e.startswith(('error: ./run.sh exited', './run.sh exited', 'error: not ready', 'not ready')))
    if exit_code or outcome.get('status') not in (None, 'done'):
        for message in found:
            fail(row, message)
    launched = outcome.get('launch_s') is not None or bool(reports)
    sweep_only = job['entry'].get('profile') == 'panels:' and sweeping(job['entry'])
    readiness_only = job['entry'].get('profile') == 'panels:' and job['entry'].get('baseline') is False and not sweep_only
    if (sweep_only or readiness_only) and not reports:
        pass  # No server-side profile ran; the sweep or the probes carry the results.
    elif len(reports) != 1:
        fail(row, f'expected one report, found {len(reports)}')
    else:
        report = json.loads(reports[0].read_text())
        server = report.get('server', {})
        row['drafter'] = server.get('drafter')
        settings = server.get('configuration', {}).get('settings', [])
        requested = requested_panels(job['entry'].get('profile', 'smoke'), binary=job.get('binary'))
        try:
            row['served_speculator'] = attest_served_speculator(job, settings)
            requirement = job['entry'].get('require_c64')
            if requirement and 'concurrency' in requested:
                panel = next((p for p in report.get('panels', []) if p.get('id') == 'concurrency'), {})
                attest_c64(panel, settings, requirement['decode_rows'])
        except ValueError as error:
            fail(row, str(error), 'measurement')
        for setting in settings:
            if setting.get('name') == 'per-layer-timing':
                row['instrumentation'].update(per_layer_timing=setting['value'], source='server resolved')
        row['table_caveats'], row['table_contaminated'] = table_backend_findings(table_backend_phases(report))
        if not row['fabric']:
            row['fabric'].extend(report.get('fabric') or [])
        present = {p['id'] for p in report.get('panels', [])} | ({'baseline'} if report.get('baseline') else set())
        missing = set(requested) - present
        if missing:
            fail(row, 'requested panels absent from report: ' + ', '.join(sorted(missing)))
        baseline = report.get('baseline') or {}
        card = baseline.get('card') or {}
        quality = baseline.get('quality') or {}
        checks = quality.get('checks', [])
        fidelity = next((c for c in checks if c['id'] == 'fidelity'), {})
        code = next((d for d in card.get('decode', []) if d['content'] == 'code'), {})
        c8 = next((c for c in card.get('concurrency', []) if c['width'] == 8), {})
        record_prompt_identity(row, 'C1', code.get('prompt_sha256'), card.get('decode_prompts'))
        record_prompt_identity(row, 'C8', c8.get('prompt_sha256'), card.get('decode_prompts'))
        record_throttle(row, 'C1', code.get('throttle'))
        record_throttle(row, 'C8', c8.get('throttle'))
        row.update(C1=next((d['tok_s'] for d in card.get('decode', []) if d['content'] == 'code'), None), C8=next((c['aggregate_tok_s'] for c in card.get('concurrency', []) if c['width'] == 8), None), **{'8K': (card.get('prefill') or {}).get('tok_s'), '8K w/tail': (card.get('prefill_tail') or {}).get('tok_s')}, kl=fidelity.get('metrics', {}).get('kl'), top1=fidelity.get('metrics', {}).get('top1'), cache=next((c for c in checks if c['id'] in ('cache_exact', 'cache')), None), spec=next((c for c in checks if 'spec' in c['id']), None), pool=(card.get('capacity') or {}).get('kv_tokens'), readiness_s=report.get('server', {}).get('readiness_s'), report=str(reports[0]), quality=quality.get('status'))
        # Report/panel statuses serialize as 'failed'; Rust CheckStatus as 'fail'.
        failed = {'fail', 'failed'}
        measured = (job.get('opt_in_kv_quality') and not exit_code
                    and outcome.get('status') == 'done' and not outcome.get('error')
                    and report.get('status') == 'done' and not report.get('error')
                    and quality.get('status') in failed and measured_fidelity_miss(fidelity))
        if measured:
            # Keep the original failed-bar status and numeric data visible.
            row['opt_in_kv_quality'] = {**job['opt_in_kv_quality'], 'summary': fidelity.get('summary', '')}
        bad = [c['id'] + (': ' + c['summary'] if c.get('summary') else '') for c in checks
               if c.get('status') in failed and not (measured and c is fidelity)]
        if bad:
            fail(row, 'quality: ' + '; '.join(bad)[:400], 'quality')
        elif report.get('status') in failed or (quality.get('status') in failed and not measured):
            fail(row, 'report ' + str(report.get('status')) + ': ' + str(report.get('error') or '')[:300])
        for panel in report.get('panels', []):
            if panel.get('status') in failed:
                fail(row, f"panel {panel['id']}: {panel.get('error') or panel['status']}", 'measurement')
        context_panel = next((p for p in report.get('panels', []) if p.get('id') == 'context_load'), None)
        if context_panel:
            records = context_panel.get('passes', [])
            context_records = records
            latest = records[-1] if records else {}
            if any(p.get('status') == 'failed' for record in records for p in record.get('points', [])):
                fail(row, 'context_load: request or prefix-reuse failure', 'measurement')
            row['context_graph_bands'] = latest.get('graph_bands', [])
        lossless = lossless_set_result(report)
        if lossless:
            row['lossless_set'] = lossless
            if lossless['status'] not in ('pass', 'skipped'):
                # An incomplete set (cases whose arms never got the same prefill) is no pass either.
                fail(row, 'quality: spec_lossless_set: ' + lossless['summary'][:400], 'quality')
            if job['entry'].get('lossless_dump') and lossless['status'] != 'skipped' and not lossless.get('row_dump'):
                # A server image without the option ignores it; the requested rows must exist.
                fail(row, 'spec_lossless_set: lossless_dump requested but the server wrote no row dump '
                     '(build the serving arm with row-dump support)', 'measurement')
    if job.get('correctness_parallel'):
        for metric in ('C1', 'C8', '8K'):
            row[metric] = None
    profile = collect_profile(job)
    if profile:
        row['profile'] = profile
        for switch, suffix in PROFILER_REPORTS.items():
            # The coordinator's report is named by its host alone; Spark reports add the rank.
            if switch in profile['switches'] and not any(r['name'].endswith(suffix) and r['bytes'] and '-rank' not in r['name']
                                                         for r in profile['reports']):
                fail(row, f'PROFILE={switch} produced no {suffix} report in {profile["dir"]}', 'measurement')
        if profile.get('spark'):
            sizes = {r['name']: r['bytes'] for r in profile['reports']}
            missing = [name for name in profile['spark']['expected'] if not sizes.get(name)]
            if missing:
                fail(row, f"PROFILE_SPARK={profile['spark']['tool']} produced no {', '.join(missing)} in {profile['dir']}", 'measurement')
        if 'expert-routes' in profile['switches']:
            logs = sorted(Path(profile['dir']).glob('expert-routes-*.jsonl'))
            profile['expert_routes'] = [{'name': p.name, 'bytes': p.stat().st_size} for p in logs]
            profile['expert_inputs'] = len(list(Path(profile['dir']).glob('expert-input-*.safetensors')))
            if not any(p.stat().st_size for p in logs):
                fail(row, f'PROFILE=expert-routes wrote no route log in {profile["dir"]}', 'measurement')
    trace_path = job['entry']['set'].get('SPECULATION_TRACE')
    if trace_path and job.get('trace'):
        path = Path(trace_path)
        records, proposed, cycles = 0, 0, 0
        cycle_draft_ms, cycle_verify_ms, cycle_total_ms = [], [], []
        round_draft_ms, round_verify_ms, round_total_ms = [], [], []
        if path.is_file():
            for line in path.open(errors='replace'):
                if not line.strip():
                    continue
                records += 1
                try:
                    observation = json.loads(line)
                except ValueError:
                    continue
                if 'depths' in observation and 'cycle_ms' in observation:
                    cycles += 1
                    proposed += sum(max(0, n) for n in observation['depths'])
                    for key, bucket in (('draft_ms', cycle_draft_ms), ('verify_ms', cycle_verify_ms), ('cycle_ms', cycle_total_ms)):
                        val = observation.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                            bucket.append(float(val))
                elif observation.get('type') == 'draft_round':
                    proposed += sum(r.get('proposed', 0) for r in observation.get('requests', []))
                    for key, bucket in (('draft_us', round_draft_ms), ('verify_us', round_verify_ms), ('round_us', round_total_ms)):
                        val = observation.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                            bucket.append(float(val) / 1000.0)
        expected = speculating(job['entry']['set']) or job.get('planned_speculator', 'off') != 'off'
        draft_samples = cycle_draft_ms or round_draft_ms
        verify_samples = cycle_verify_ms or round_verify_ms
        cycle_samples = cycle_total_ms or round_total_ms
        trace_info = {'path': trace_path, 'bytes': path.stat().st_size if path.is_file() else 0, 'records': records,
                      'expected': expected, 'proposal_evidence_rows': proposed, 'cycles': cycles}
        if draft_samples:
            trace_info['draft_ms_median'] = statistics.median(draft_samples)
            if trace_info['draft_ms_median'] > 0:
                row[DRAFTER_MS_METRIC] = trace_info['draft_ms_median']
        if verify_samples:
            trace_info['verify_ms_median'] = statistics.median(verify_samples)
        if cycle_samples:
            trace_info['cycle_ms_median'] = statistics.median(cycle_samples)
        row['trace'] = trace_info
        if expected and not records:
            fail(row, 'speculation trace is empty after the run (' + trace_path + ')', 'measurement')
        elif expected and cycles >= 8 and not proposed:
            fail(row, 'speculation requested but nonempty trace contains zero proposed tokens', 'measurement')
        if expected:
            for log in (dest / 'smoke' / 'logs').glob('*coordinator.log'):
                if re.search(r'DRAFT_LENGTH=.*ignored: no speculator|DRAFT_LENGTH.*no speculator', log.read_text(errors='replace')):
                    fail(row, 'DRAFT_LENGTH ignored: launch has no speculator', 'measurement')
    sweeps = [p for p in (dest / 'reports').glob('**/sweep.json')
              if not job.get('grouped') or p.parent.name.endswith('-' + job['entry']['name']) or p.parent.name == job['entry']['name']]
    if sweeping(job['entry']):
        if len(sweeps) != 1:
            fail(row, f'expected one sweep.json, found {len(sweeps)}')
        else:
            sweep = json.loads(sweeps[0].read_text())
            if not outcome.get('fabric'):
                row['fabric'].extend(p['fabric'] for one in (sweep.get('passes') or [sweep])
                                     for p in [*one.get('points', []), *one.get('prefill', [])] if p.get('fabric'))
            row['sweep'] = sweep.get('points', [])
            for point in row['sweep']:
                key = _sweep_metric(point)
                row[key] = point['aggregate_tok_s']
                if point['phase'] != 'sustained':
                    record_prompt_identity(row, key, point.get('prompt_sha256'), sweep.get('decode_prompts'))
                    record_output_identity(row, key, point.get('output_sha256'))
                if point['phase'] == 'sustained':
                    # The sustained pool is fixed per seed; its digest is the prompt identity.
                    record_prompt_identity(row, key, (point.get('sustained') or {}).get('pool_sha256'), None)
                record_throttle(row, key, point.get('throttle'))
                record_window_health(row, key, point)
            verify = sweep.get('verify')
            if verify:
                row['verify_shapes'] = verify_rows(verify)
                if not (verify.get('isolation') or {}).get('passed'):
                    fail(row, f"verify timing isolation failed: {verify.get('isolation')}", 'measurement')
            for point in sweep.get('prefill', []):
                row[f"prefill {point['length']}"] = point['tok_s']
                row[f"prefill {point['length']} TTFT s"] = point['ttft_s']
                record_window_health(row, f"prefill {point['length']}", point)
                if point.get('label') == '8K w/tail':
                    row['8K w/tail'] = point['tok_s']
                    record_window_health(row, '8K w/tail', point)
            row['mapped_tables'] = {**{f"prefill {p['length']}": p['mapped_tables'] for p in sweep.get('prefill', [])
                                       if p.get('mapped_tables')},
                                    **{f"{p['phase']} C{p['c']}": p['mapped_tables'] for p in sweep.get('points', [])
                                       if p.get('mapped_tables')}}
            row['graph_bands'] = sweep.get('graph_bands', [])
            windows_audit = sweep_window_rows(sweep)
            if windows_audit:
                row['sweep_windows'] = windows_audit
            try:
                extra_retries = sweep_retry_extra_requests(sweep)
            except ValueError as error:
                fail(row, str(error), 'measurement')
                extra_retries = 0
            if extra_retries:
                row['retry_prompt_admissions'] = extra_retries
            expected_repeats = int((job['entry'].get('sweep_window') or {}).get('level_repeats') or 1)
            if expected_repeats > 1 and job['entry'].get('levels'):
                for one in (sweep.get('passes') or [sweep]):
                    for point in one.get('points', []):
                        if point.get('phase') == 'levels' and point.get('level_repeats') != expected_repeats:
                            fail(row, f"level_repeats={expected_repeats} but sweep C{point.get('c')} recorded "
                                 f"{point.get('level_repeats') or 1} repeat(s) (build the smoke binary from a checkout with --level-repeats)",
                                 'measurement')
    if job['entry'].get('family') == 'glm5_flash':
        try:
            log = dest / 'smoke' / 'logs' / (job['entry']['name'] + '.coordinator.log')
            timing = prefill_timing.correlate(report, sweep, log, coordinator_host=job.get('coordinator_host'))
            if timing:
                row['prefill_timing'] = timing
        except Exception as exc:
            # Optional diagnostics must never change the card verdict or leak raw log data.
            row['prefill_timing_error'] = type(exc).__name__
    # context_load's timed points join the sweep's bands in one per-band table.
    row['graph_bands'] = [*row.get('graph_bands', []), *row.pop('context_graph_bands', [])]
    # Same-server passes: every pass's snapshot, and every pass's bands in the
    # table; the headline metrics above are the final pass's.
    snapshots = pass_snapshots(sweep, context_records)
    if snapshots:
        row['passes'] = snapshots
        row['headline_pass'] = len(snapshots)
        row['graph_bands'] = [band for snapshot in snapshots for part in ('sweep', 'context_load')
                              for band in (snapshot.get(part) or {}).get('graph_bands', [])]
    expected = entry_passes(job['entry'])
    recorded = [(name, n) for name, n in (('sweep', len(sweep.get('passes') or [sweep]) if sweep else 0),
                                          ('context_load', len(context_records))) if n]
    for name, count in recorded:
        if expected > 1 and count != expected:
            fail(row, f'sweep_passes={expected} but {name} recorded {count} pass(es) on the server '
                 '(build the smoke binary from a checkout with --sweep-passes)', 'measurement')
    row['peaks'] = peaks(dest)
    row['spark_memory'] = spark_memory_report(dest)
    row['memory_probe'] = dict(cadence_s=.05, spark_phase_refresh_s=1,
                               spark_guard_bytes=job.get('memory_guard_bytes', 0),
                               spark_context='none; host /proc/meminfo, bytes',
                               spark_phase_note='sampled labels; 1 s polling and up to 2 s console snapshot age; explicit ready/post-sweep samples')
    row['ledger'] = ledger(dest)
    coordinator = {k: v for k, v in row['ledger']['device_used_peak_bytes'].items() if '.coordinator.log:' in k}
    row['memory_crosscheck'] = {'ledger_device_used_peak_bytes': coordinator, 'cuda_corrected_peak_bytes': {k: v['corrected_bytes'] for k, v in row['peaks'].items()}, 'note': 'ledger point-in-time samples vs CUDA 50ms high-water; differences are retained, not treated as identical samples'}
    row['spark_ring_peaks'] = row['ledger']['spark_ring_peak_bytes']
    frames = dest / 'console-frames.jsonl'
    timings = {}
    if frames.exists():
        for line in frames.read_text().splitlines():
            message = json.loads(line)
            for event in message.get('ev', []):
                for stage, micros in (event.get('s') or {}).items():
                    timings.setdefault(stage, []).append(micros)
    row['stage_timings_us'] = {k: {'samples': len(v), 'median': statistics.median(v), 'max': max(v)} for k, v in timings.items()}
    for key in ('precheck',):
        path = dest / (key + '.json')
        if path.exists():
            row[key] = json.loads(path.read_text())
    if row.get('drafter') is None and (row.get('precheck') or {}).get('drafter') is not None:
        row['drafter'] = row['precheck']['drafter']
    if job.get('planned_speculator') is not None and not row.get('served_speculator'):
        evidence = row.get('precheck', {})
        if evidence.get('speculator') != job['planned_speculator']:
            fail(row, evidence.get('error') or 'missing served speculator attestation', 'measurement')
        else:
            row['served_speculator'] = evidence['speculator']
    if job.get('nonce_seed'):
        text = '\n'.join(ANSI.sub('', p.read_text(errors='replace')) for p in (dest / 'smoke' / 'logs').glob('*.coordinator.log'))
        hashes = prompt_token_hashes(text)
        all_hashes = hashes
        window = outcome.get('matched_panel_window')
        if job['entry'].get('matched_panel_window'):
            try:
                measured, untimed = measured_prompt_hashes(
                    text, window, report, require_receipts=c64_receipts(job['entry']))
                hashes = [h for wave in measured for h in wave]
                row['measured_prompt_waves'] = measured
                row['matched_panel_window'] = window
                row['untimed_prompt_token_hashes'] = untimed
            except (ValueError, KeyError, TypeError) as error:
                hashes = []
                fail(row, f'matched timed prompt attestation: {error}', 'measurement')
        row['all_prompt_token_hashes'] = all_hashes
        if report and not exit_code and outcome.get('status') == 'done' and not outcome.get('error'):
            record_quick_quality_prompt_evidence(row, job, report, text)
        # Concurrent admission reorders requests, so pairs match on the whole
        # set of shared input-determined prompts; follow-up and arm-local
        # diagnostic prompts are reported but not compared.
        row.update(nonce_seed=job['nonce_seed'], first_prompt_token_hash=hashes[0] if hashes else None,
                   prompt_token_hashes=sorted(hashes), follow_up_prompts=follow_up_prompts(text),
                   arm_local_prompts=arm_local_prompts(text),
                   requests=matched_requests(dest), state=str(dest))
        if not hashes:
            fail(row, 'matched prompts produced no prompt token hashes')
    row['fabric_caveats'] = fabric_assessment(row['fabric'])
    row.setdefault('table_caveats', [])
    row.setdefault('table_contaminated', False)
    row['ab_verdict'] = 'rerun' if fabric_rerun_reasons(row['fabric']) or row['table_contaminated'] else 'eligible'
    row['failure_kind'] = row.get('failure_kind') or classify(row, launched)
    save(dest / 'result.json', row)
    return row


def lossless_set_result(report):
    """The spec_lossless_set panel's verdict: its gate over every case (`pass`,
    `fail` or `incomplete`), or a failure when the panel errored or produced no pass. Case evidence stays in
    report.json."""
    panel = next((p for p in report.get('panels', []) if p.get('id') == 'spec_lossless_set'), None)
    if panel is None:
        return None
    passes = panel.get('passes') or []
    if panel.get('status') == 'unsupported':
        return {'status': 'skipped', 'summary': panel.get('error') or 'unsupported'}
    if not passes:
        return {'status': 'fail', 'summary': panel.get('error') or 'no pass recorded'}
    last = passes[-1]
    result = {'status': last['gate'] if last.get('gate') in ('pass', 'incomplete') else 'fail', 'summary': last.get('summary', ''),
              'passed': last.get('passed'), 'total': last.get('total'), 'set': last.get('set'),
              'failing': [r['id'] for r in last.get('rows', []) if not r.get('pass')]}
    if last.get('row_dump'):
        result['row_dump'] = last['row_dump']
    return result


# A matched pair compares the prompts its inputs decide. A prompt that
# re-renders model output (a follow-up turn, or ids taken from a response)
# logs as an output-dependent prompt with no hash, because two engines
# legitimately tokenize model text differently.
# Panel-local diagnostics also log without hashes: not every arm runs them.
MATCHED_PROMPT = re.compile(r'matched benchmark prompt.*?prompt_token_hash\s*=\s*"?([0-9a-f]{16})')
FOLLOW_UP_PROMPT = re.compile(r'benchmark output-dependent prompt')
ARM_LOCAL_PROMPT = re.compile(r'benchmark arm-local prompt')


def prompt_token_hashes(text):
    """The input-determined prompt hashes of a coordinator log, in log order."""
    return MATCHED_PROMPT.findall(text)


# The bench-v1 baseline attempts these eight windows sequentially. The
# coordinator logs each admission, then the scorer prints its named progress
# line. Only that completed sequence can attest which hashes were fidelity
# probes (not timed admissions). Do not infer them from a set difference.
QUICK_WINDOWS = ('legacy', 'a00', 'a04', 'a08', 'a20', 'c00', 'd00', 'e00')
QUICK_PROGRESS = re.compile(r'^(' + '|'.join(QUICK_WINDOWS) + r'): (?:gen|ctx) [0-9]+ rows(?:,| \()')
MINIMAX_BMS_SCORING_REFUSAL = 'stream error: {"message":"scoring: MiniMax BMS diagnostic scoring runs without a drafter","type":"native_v41_error"}'


def record_quick_quality_prompt_evidence(row, job, report, text):
    """Record only a complete scored panel or the specific unsupported MiniMax
    BMS+drafter diagnostic. A refusal is still a quality failure, not a score."""
    if report.get('status') != 'done' or report.get('error'):
        return
    quality = (report.get('baseline') or {}).get('quality') or {}
    checks = quality.get('checks') or []
    fidelities = [c for c in checks if c.get('id') == 'fidelity']
    if len(fidelities) != 1:
        return
    fidelity = fidelities[0]
    server = report.get('server') or {}
    identity = {k: server.get(k) for k in ('family', 'model', 'revision')}
    if identity['family'] != 'minimax_m3' or not all(identity.values()):
        return
    progress, admissions = [], []
    for line in text.splitlines():
        if match := MATCHED_PROMPT.search(line):
            admissions.append(match[1])
        if match := QUICK_PROGRESS.match(line):
            progress.append((match[1], len(admissions) - 1))

    opt_in = job.get('opt_in_kv_quality') or {}
    formats = opt_in.get('formats') or {}
    if (fidelity.get('status') == 'fail' and quality.get('status') == 'fail'
            and fidelity.get('summary') == MINIMAX_BMS_SCORING_REFUSAL
            and fidelity.get('metrics') == {}
            and opt_in.get('control') and len(formats) == 1
            and formats.get('GQA_KV_CACHE') in ('i4m', 'i8:i4m')
            and row.get('served_speculator') == job.get('planned_speculator') == 'dspark'
            and not progress
            and all(c.get('status') not in ('fail', 'failed') for c in checks if c is not fidelity)):
        row['quick_quality_refusal'] = {**opt_in, 'server': identity, 'reason': fidelity['summary']}
        return
    if fidelity.get('status') != 'pass' or quality.get('status') != 'pass':
        return
    metrics = fidelity.get('metrics') or {}
    subset = (metrics.get('dataset') or {}).get('quick_subset')
    score = (metrics.get('run') or {}).get('score') or {}
    generated = (metrics.get('verdict') or {}).get('generated') or {}
    windows = metrics.get('per_window') or {}
    if (subset != {'version': 'bench-v1', 'windows': list(QUICK_WINDOWS)}
            or metrics.get('quick_subset') != 'bench-v1:' + ','.join(QUICK_WINDOWS)
            or (metrics.get('verdict') or {}).get('pass') is not True
            or not isinstance(windows, dict) or set(windows) != set(QUICK_WINDOWS)
            or not isinstance(score, dict) or score.get('positions') != 4096
            or not isinstance(generated, dict)
            or not all(isinstance(w, dict) and w.get('positions') == 512 for w in windows.values())
            or not all(w.get('missing') == w.get('non_finite') == 0
                       and type(w.get('kl')) in (int, float) and math.isfinite(w['kl'])
                       and type(w.get('top1')) in (int, float) and 0 <= w['top1'] <= 1
                       for w in (score, generated, *windows.values()))
            or type(generated.get('positions')) is not int or generated['positions'] <= 0
            or tuple(name for name, _ in progress) != QUICK_WINDOWS):
        return
    indices = [i for _, i in progress]
    start, end = indices[0], indices[-1] + 1
    if start <= 0 or end >= len(admissions) or indices != list(range(start, end)):
        return
    hashes = admissions[start:end]
    if len(set(hashes)) != len(hashes) or any(admissions.count(h) != 1 for h in hashes):
        return
    row['quick_quality_trace'] = {'server': identity, 'windows': dict(zip(QUICK_WINDOWS, hashes)),
                                  'before': admissions[start - 1], 'after': admissions[end]}


def matched_quick_quality_skip(control, candidate):
    """Known refusal skips only the unattempted suffix of the scorer's exact
    named window sequence. Compare the entire remaining admission multiset.
    Legacy is the failed attempt logged in both arms, not a scored candidate."""
    trace, refusal = control.get('quick_quality_trace'), candidate.get('quick_quality_refusal')
    if (not isinstance(trace, dict) or not isinstance(refusal, dict)
            or refusal.get('control') != control['arm']
            or refusal.get('reason') != MINIMAX_BMS_SCORING_REFUSAL
            or refusal.get('formats') not in ({'GQA_KV_CACHE': 'i4m'}, {'GQA_KV_CACHE': 'i8:i4m'})
            or control['status'] != 'pass' or candidate.get('failure_kind') != 'quality'
            or candidate.get('error') != 'quality: fidelity: ' + MINIMAX_BMS_SCORING_REFUSAL
            or not trace.get('server') or refusal.get('server') != trace.get('server')
            or any(not control.get(k) or control[k] != candidate.get(k)
                   for k in ('artifacts', 'launcher', 'nonce_seed', 'prompt_identity'))
            or control.get('served_speculator') != 'dspark' or candidate.get('served_speculator') != 'dspark'
            or any(r.get('retry_prompt_admissions') or 'measured_prompt_waves' in r for r in (control, candidate))):
        return None
    windows = trace.get('windows')
    if not isinstance(windows, dict) or set(windows) != set(QUICK_WINDOWS):
        return None
    hashes = [windows[window] for window in QUICK_WINDOWS]
    a, b = (r.get('all_prompt_token_hashes') or [] for r in (control, candidate))
    if (any(not isinstance(h, str) or not re.fullmatch(r'[0-9a-f]{16}', h) for h in hashes)
            or len(set(hashes)) != len(hashes)
            or any(not isinstance(h, list) or not all(isinstance(x, str) for x in h)
                   or sorted(h) != r.get('prompt_token_hashes') for h, r in ((a, control), (b, candidate)))):
        return None
    first = hashes[0]
    if a.count(first) != 1 or b.count(first) != 1:
        return None
    i, j = a.index(first), b.index(first)
    before, after = trace.get('before'), trace.get('after')
    if (i == 0 or j == 0 or a[i - 1:i + len(hashes) + 1] != [before, *hashes, after]
            or b[j - 1:j + 2] != [before, first, after]):
        return None
    common = sorted(a[:i + 1] + a[i + len(hashes):])
    if not common or common != sorted(b):
        return None
    return {'control': control['arm'], 'reason': refusal['reason'], 'formats': refusal['formats'],
            'attempted_unscored': {'window': QUICK_WINDOWS[0], 'prompt_token_hash': first},
            'skipped': [{'window': window, 'prompt_token_hash': h}
                        for window, h in zip(QUICK_WINDOWS[1:], hashes[1:])],
            'common_prompt_token_hashes': common}


def c64_receipts(card):
    return 'c64_receipts' in card.get('panel_config', {}).get('concurrency', {})


def check_c64_receipts(point, warm, timed):
    receipts = point['receipts']
    if not isinstance(receipts, dict):
        raise ValueError('missing C64 admission receipts')
    rejects = receipts['http_queue_rejects']
    if (not isinstance(rejects, list) or len(rejects) != 3
            or any(type(v) is not int or v < 0 for v in rejects) or len(set(rejects)) != 1):
        raise ValueError('C64 HTTP queue counter changed')
    if (point['graph'].get('available') is not True or point['graph'].get('zero_captures') is not True
            or point['warmup_graph'].get('available') is not True):
        raise ValueError('C64 graph intervals missing or timed captures observed')
    if len(set(warm + timed)) != 128:
        raise ValueError('duplicate C64 admissions')
    for phase, logged in [('warmup', warm), ('timed', timed)]:
        rows = receipts[phase]
        if (not isinstance(rows, list) or len(rows) != 64
                or any(not isinstance(row, dict) or type(row.get('stream')) is not int or row['stream'] != i
                       or type(row.get('status')) is not int or row['status'] != 200 for i, row in enumerate(rows))):
            raise ValueError(f'incomplete C64 {phase} receipts')
        ordered = [row['prompt_token_hash'] for row in rows]
        if sorted(ordered) != sorted(logged):
            raise ValueError(f'C64 {phase} admissions disagree with coordinator')
    return ordered


def measured_prompt_hashes(text, window, report, *, require_receipts=False):
    """Legacy servers lack per-request phase tags. The host brackets the run;
    the two measured panel protocols provide exact counts and order within it.
    Fail closed if a panel, an admission, or its timestamp is missing."""
    if not window or not report:
        raise ValueError('missing host measurement window or report')
    if window['prelude_path'] not in {'server-v1', 'client-v1'}:
        raise ValueError('unknown warm prelude path')
    lo, hi = window['start_unix_s'], window['end_unix_s']
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
        raise ValueError('invalid host measurement window')
    inside, untimed = [], []
    for line in text.splitlines():
        match = MATCHED_PROMPT.search(line)
        if not match:
            continue
        stamp = datetime.datetime.fromisoformat(line.split()[0].replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            raise ValueError('missing coordinator timestamp time zone')
        (inside if lo <= stamp.timestamp() <= hi else untimed).append(match[1])
    phases = []
    receipts = {}
    for panel in report['panels']:
        name = panel['id']
        if name not in SCOPED_PANELS:
            raise ValueError(f'cannot attest measurement panel {name!r}')
        if name not in {'decode_content', 'concurrency'}:
            continue
        if panel['status'] != 'done' or not panel['passes']:
            raise ValueError(f'incomplete measurement panel {name!r}')
        for result in panel['passes']:
            if name == 'decode_content':
                phases.extend((0, 1) for _ in result['rows'])
            else:
                for point in result['points']:
                    c = point['c']
                    # C64 has a new prompt-set version; older levels retain
                    # their byte-identical distinct-v1 sets.
                    version = 'distinct-v2' if c == 64 else 'distinct-v1'
                    if (type(c) is not int or c not in (1, 2, 4, 8, 16, 32, 64)
                            or type(point.get('errors')) is not int or point['errors'] != 0
                            or point.get('prompts') != version or point.get('phase')):
                        raise ValueError('concurrency point is not a successful versioned distinct closed batch')
                    if require_receipts or 'receipts' in point:
                        if c != 64 or 'receipts' not in point:
                            raise ValueError('expected only C64 points with receipts')
                        receipts[len(phases)] = point
                    phases.append((c, c))
    if not phases or any(n <= 0 for _, n in phases) or sum(a + b for a, b in phases) != len(inside):
        raise ValueError(f'expected {sum(a + b for a, b in phases)} panel admissions, got {len(inside)}')
    measured, start = [], 0
    if require_receipts and not receipts:
        raise ValueError('missing requested C64 panel')
    for i, (warm, timed) in enumerate(phases):
        prime = inside[start:start + warm]
        untimed.extend(prime)
        start += warm
        wave = inside[start:start + timed]
        measured.append(check_c64_receipts(receipts[i], prime, wave) if i in receipts else sorted(wave))
        start += timed
    return measured, untimed


def scoped_panel_window(card):
    profile = card.get('profile', '')
    panels = set(profile[7:].split(',')) if profile.startswith('panels:') else set()
    return (card.get('baseline') is False and panels <= SCOPED_PANELS
            and bool(panels & {'decode_content', 'concurrency'})
            and not sweeping(card)
            and not card.get('panel_config', {}).get('concurrency', {}).get('sustained'))


def follow_up_prompts(text):
    """Output-dependent prompts reported, which pairs do not compare."""
    return len(FOLLOW_UP_PROMPT.findall(text))


def arm_local_prompts(text):
    """Panel-local diagnostic prompts reported, which pairs do not compare."""
    return len(ARM_LOCAL_PROMPT.findall(text))


def matched_requests(dest):
    requests = {}
    path = dest / 'console-frames.jsonl'
    if not path.exists():
        return []
    for line in path.read_text().splitlines():
        for event in json.loads(line).get('ev', []):
            if event.get('e') == 'admit':
                requests.setdefault(str(event['id']), {}).update(prompt_tokens=event['prompt'], max_tokens=event['max'])
            if event.get('e') == 'first':
                requests.setdefault(str(event['id']), {})['first_ms'] = event['t']
            if event.get('e') == 'retire':
                requests.setdefault(str(event['id']), {}).update(retire_ms=event['t'], generated=event.get('gen'))
            if event.get('e') != 'round':
                continue
            for member in event.get('req', []):
                row = requests.setdefault(str(member[0]), {})
                row['steps'] = row.get('steps', 0) + 1
                row['emitted_tokens'] = row.get('emitted_tokens', 0) + member[4]
                row['step_ms'] = row.get('step_ms', 0) + event['t1'] - event['t0']
    output = []
    for id, row in requests.items():
        if not row.get('steps'):
            continue
        decode_ms = row.get('retire_ms', 0) - row.get('first_ms', 0) if 'first_ms' in row and 'retire_ms' in row else 0
        output.append(dict(request=id, **row, emitted_tok_s=1000 * max(0, (row.get('generated') or row['emitted_tokens']) - 1) / decode_ms if decode_ms > 0 else None, round_service_tok_s=1000 * row['emitted_tokens'] / row['step_ms'] if row['step_ms'] > 0 else None, tokens_per_step=row['emitted_tokens'] / row['steps'], ms_per_step=row['step_ms'] / row['steps']))
    return output


def validate_matched_pairs(rows, arm_names):
    """Fails every row of a pair whose arms' prompt token hashes differ. An arm that
    produced no hashes (it crashed, or failed preflight) has already failed on its
    own; the pair is then unverifiable, not a mismatch, so the arms that did produce
    hashes keep their own results and are marked `matched_pair: unverifiable`.
    When an arm retried a dirty sweep window using the exact same deterministic prompts,
    those verified duplicate admissions (`retry_prompt_admissions`) are accounted for
    without weakening distinct-hash or count equality."""
    for card, repeat in {(r['card'], r['repeat']) for r in rows if r.get('nonce_seed')}:
        pair = [r for r in rows if r['card'] == card and r['repeat'] == repeat]
        if {r['arm'] for r in pair} != set(arm_names):
            continue  # Not all arms have completed yet.
        hashes = [r.get('measured_prompt_waves', r.get('prompt_token_hashes')) for r in pair]
        missing = sorted(r['arm'] for r, h in zip(pair, hashes) if not h)
        present = [(row, h) for row, h in zip(pair, hashes) if h]
        use_waves = any('measured_prompt_waves' in row for row, _h in present)
        mismatch = False
        skipped_quality = {}
        if present:
            # The opt-in marker binds the original control, independent of completion order.
            row0, h0 = next(((r, h) for r, h in present if r['arm'] == arm_names[0]), present[0])
            extra0 = 0 if use_waves else int(row0.get('retry_prompt_admissions') or 0)
            id0 = row0.get('prompt_identity') or {}
            for row, h in present:
                if row is row0:
                    continue
                if use_waves:
                    if h != h0:
                        mismatch = True
                        break
                    continue
                extra = int(row.get('retry_prompt_admissions') or 0)
                if not _matched_hashes_equal(h0, extra0, h, extra):
                    if receipt := matched_quick_quality_skip(row0, row):
                        skipped_quality[row['arm']] = receipt
                        continue
                    mismatch = True
                    break
                if extra0 or extra:
                    id_other = row.get('prompt_identity') or {}
                    shared = set(id0) & set(id_other)
                    if any(id0[k] != id_other[k] for k in shared):
                        mismatch = True
                        break
        if mismatch:
            for row, _h in present:
                row.pop('quick_quality_pairing', None)
                fail(row, 'matched pair mismatched prompt token hashes', 'measurement')
                row['exit_code'] = row.get('exit_code') or 81
                (Path(row['state']) / 'exit').write_text('81\n')
                save(Path(row['state']) / 'result.json', row)
        else:
            for row, _h in present:
                # A resumed arm that now has hashes clears the mark.
                marked = dict(status='unverifiable', reason=f"{', '.join(missing)} produced no prompt token hashes") if missing else None
                receipt = skipped_quality.get(row['arm'])
                if row.get('matched_pair') != marked or row.get('quick_quality_pairing') != receipt:
                    row.pop('quick_quality_pairing', None)
                    if receipt:
                        row['quick_quality_pairing'] = receipt
                    row.pop('matched_pair', None)
                    if marked:
                        row['matched_pair'] = marked
                    save(Path(row['state']) / 'result.json', row)


def arm_pairs(arm_names):
    """(candidate, baseline) for every arm after the first.

    Arms named `<role><tag>` in exactly two roles, the first arm's role being
    the baseline and each tag having one arm of each role (base1/cand1,
    base2/cand2), pair within their tag: a four-arm lane study compares each
    lane mode against its own baseline, never cand2 against base1. Any other
    naming compares every arm against the first."""
    split = [re.fullmatch(r'(.*?)(\d+)', name) for name in arm_names]
    if len(arm_names) > 2 and all(split):
        roles = list(dict.fromkeys(m.group(1) for m in split))
        by_tag = {}
        for name, m in zip(arm_names, split):
            by_tag.setdefault(m.group(2), {})[m.group(1)] = name
        if len(roles) == 2 and all(set(arms) == set(roles) for arms in by_tag.values()):
            base, cand = roles
            return [(arms[cand], arms[base]) for arms in by_tag.values()]
    return [(candidate, arm_names[0]) for candidate in arm_names[1:]]


def median_identities(rows, card, arm, metric):
    """Prompt identities of every row behind one arm's median of `metric`
    (paired or not): one hash for a fixed set, None for a row without one."""
    return {prompt_identity(r, metric) for r in rows if r['card'] == card and r['arm'] == arm and r['status'] == 'pass'
            and not r['simulated'] and metric_value(r, metric) is not None}


def eligible(rows, card, arm, metric):
    """{repeat: value} of one arm's passing, non-throttled cells of `metric`."""
    return {r['repeat']: v for r in rows if r['card'] == card and r['arm'] == arm and r['status'] == 'pass'
            and not r['simulated'] and (v := metric_value(r, metric)) is not None}


def summary_math(rows, arm_names, metrics=METRICS):
    medians, paired = [], []
    for card in sorted({r['card'] for r in rows}):
        for arm in arm_names:
            group = [r for r in rows if r['card'] == card and r['arm'] == arm and r['status'] == 'pass' and not r['simulated']]
            # A cell measured throttled (or unknown) is left out of its arm's median and its pairs.
            values = {m: [v for v in (metric_value(r, m) for r in group) if v is not None] for m in metrics}
            excluded = {m: n for m in metrics if (n := sum(1 for r in group if _metric_raw_value(r, m) is not None and throttled(r, m)))}
            medians.append(dict(card=card, arm=arm, **{m: statistics.median(values[m]) if values[m] else None for m in metrics},
                                **({'throttled': excluded} if excluded else {})))
        for candidate, baseline in arm_pairs(arm_names):
            for m in metrics:
                decode = decode_metric(m)
                deltas, percentages, repeat_percents, unmatched, unverifiable, throttled_pairs = [], [], {}, [], [], []
                output_differs, output_excluded, contaminated_pairs, asymmetric, rematched = [], [], [], [], {}
                clean_subset_repeats, empty_clean_repeats, count_mismatch_repeats, clean_subsets = [], [], [], {}
                power_mismatches = []
                clean_ratios, window_subset_adjusted = [], False
                for repeat in sorted({r['repeat'] for r in rows}):
                    pair = {r['arm']: r for r in rows if r['card'] == card and r['repeat'] == repeat and r['status'] == 'pass' and not r['simulated']}
                    a, b = _metric_raw_value(pair.get(baseline), m), _metric_raw_value(pair.get(candidate), m)
                    if a is not None and b is not None:
                        wp = matched_window_pair(pair[baseline], pair[candidate], m)
                        if decode and _power_limit_mismatch(pair[baseline], pair[candidate], m, wp):
                            power_mismatches.append(repeat)
                        # Output differences remain evidence even when throttling rules out timing.
                        if decode:
                            ia, ib = prompt_identity(pair[baseline], m), prompt_identity(pair[candidate], m)
                            oa, ob = output_identity(pair[baseline], m), output_identity(pair[candidate], m)
                            if ia is not None and ia == ib and (
                                (oa is not None and ob is not None and oa != ob) or (wp and wp['output_differs_in_clean'])
                            ):
                                output_differs.append(repeat)
                        # Either arm's cell ran throttled: the pair compares power caps, not builds.
                        if throttled(pair[baseline], m) or throttled(pair[candidate], m):
                            throttled_pairs.append(repeat)
                            continue
                        # A decode rate follows its prompt's greedy text and draft
                        # acceptance: pair only arms that recorded the same fixed
                        # prompts. Old against new is unmatched; two rows without an
                        # identity (builds with random per-launch nonces) are
                        # unverifiable, as they need not have sent the same text.
                        # Under --matched-prompts a mixed old/new pair never gets
                        # here: its prompt token hashes differ, so
                        # validate_matched_pairs fails both whole rows (exit 81).
                        if decode:
                            if ia is None and ib is None:
                                unverifiable.append(repeat)
                                continue
                            if ia != ib:
                                unmatched.append(repeat)
                                continue
                        band_contaminated = (
                            ((pair[baseline].get('window_health') or {}).get(m) or {}).get('contaminated')
                            or ((pair[candidate].get('window_health') or {}).get(m) or {}).get('contaminated')
                        )
                        if wp is None:
                            if band_contaminated:
                                contaminated_pairs.append(repeat)
                            if repeat in output_differs:
                                output_excluded.append(repeat)
                                continue
                            deltas.append(b - a)
                            if a:
                                pct = 100 * (b - a) / a
                                percentages.append(pct)
                                repeat_percents[repeat] = pct
                                clean_ratios.append(b / a)
                            continue
                        if wp['window_count_mismatch']:
                            if band_contaminated:
                                contaminated_pairs.append(repeat)
                            window_subset_adjusted = True
                            count_mismatch_repeats.append(repeat)
                            continue
                        # The level digest spans even discarded windows. Keep a rematched
                        # subset only when every contributing window proves equal output.
                        exclude_text = repeat in output_differs
                        if exclude_text and wp['total_windows'] > 1:
                            compared = [w for w in wp['windows'] if w['in_clean_intersection'] and w['attempt_matched']]
                            if len(compared) < wp['total_windows'] and all(w['output_matched'] for w in compared):
                                exclude_text = False
                        if band_contaminated or wp['empty_clean_intersection']:
                            contaminated_pairs.append(repeat)
                        if wp['subset_mismatch'] or wp['empty_clean_intersection']:
                            window_subset_adjusted = True
                            clean_subset_repeats.append(repeat)
                            clean_subsets[repeat] = dict(
                                total_windows=wp['total_windows'],
                                baseline_clean_windows=wp['baseline_clean_windows'],
                                candidate_clean_windows=wp['candidate_clean_windows'],
                                clean_intersection=wp['clean_intersection'],
                                clean_intersection_count=len(wp['clean_intersection']),
                                clean_ratio=None if exclude_text else wp['clean_ratio'],
                                paired_output_matched=wp['paired_output_matched'],
                                **({'output_differs_windows': wp['output_differs_in_clean']} if wp['output_differs_in_clean'] else {}),
                            )
                        if wp['empty_clean_intersection']:
                            empty_clean_repeats.append(repeat)
                            continue
                        # A warm retry never pairs with a cold first attempt.
                        if not wp['all_attempts_matched']:
                            rematched[repeat] = wp['attempt_windows']
                        if wp['matched_delta'] is None:
                            asymmetric.append(repeat)
                            continue
                        if exclude_text:
                            output_excluded.append(repeat)
                            continue
                        if (not wp['subset_mismatch'] and wp['all_attempts_matched']
                                and len(wp['clean_intersection']) == wp['total_windows']):
                            deltas.append(b - a)
                            if a:
                                pct = 100 * (b - a) / a
                                percentages.append(pct)
                                repeat_percents[repeat] = pct
                                clean_ratios.append(b / a)
                            continue
                        if wp['clean_ratio'] is not None:
                            clean_ratios.append(wp['clean_ratio'])
                        deltas.append(wp['matched_delta'])
                        if wp['matched_percent'] is not None:
                            percentages.append(wp['matched_percent'])
                            repeat_percents[repeat] = wp['matched_percent']
                extra = {}
                if decode:
                    # The arms' medians also include unpaired repeats: their ratio
                    # compares like prompts only if each arm's rows share one fixed
                    # prompt identity and it is the same for both arms.
                    before, after = median_identities(rows, card, baseline, m), median_identities(rows, card, candidate, m)
                    if before and after and (len(before) > 1 or len(after) > 1 or before != after):
                        extra['unmatched_medians'] = True
                    elif None in before or None in after:
                        extra['unverifiable_medians'] = True
                # Only cells that could have entered a median count: a failed or
                # simulated row's throttle record never switches the Ratio.
                if power_mismatches:
                    extra['power_limit_mismatch_repeats'] = power_mismatches
                if window_subset_adjusted or (output_differs and rematched):
                    # When exclusions and retries change the windows behind the
                    # comparison, use the same matched subset as the paired deltas.
                    extra['matched_ratio'] = statistics.median(clean_ratios) if clean_ratios else None
                elif output_excluded or throttled_pairs or any(throttled(r, m) for r in rows if r['card'] == card and r['arm'] in (baseline, candidate)
                                          and r['status'] == 'pass' and not r['simulated'] and _metric_raw_value(r, m) is not None):
                    # Exclusions left the arms' medians on different repeats: the
                    # Ratio uses only repeats eligible in both arms (None: none are).
                    base_values, cand_values = eligible(rows, card, baseline, m), eligible(rows, card, candidate, m)
                    common = sorted((set(base_values) & set(cand_values)) - set(output_excluded))
                    base_median = statistics.median([base_values[r] for r in common]) if common else None
                    extra['matched_ratio'] = (statistics.median([cand_values[r] for r in common]) / base_median
                                              if base_median else None)
                paired.append(dict(card=card, baseline=baseline, candidate=candidate, metric=m, pairs=len(deltas), median_delta=statistics.median(deltas) if deltas else None, median_percent=statistics.median(percentages) if percentages else None,
                                   **({'repeat_percents': {str(r): v for r, v in repeat_percents.items()}} if repeat_percents else {}),
                                   **({'unmatched_prompt_repeats': unmatched} if unmatched else {}),
                                   **({'unverifiable_prompt_repeats': unverifiable} if unverifiable else {}),
                                   **({'output_differs_repeats': output_differs} if output_differs else {}),
                                   **({'output_excluded_repeats': output_excluded} if output_excluded else {}),
                                   **({'contaminated_repeats': contaminated_pairs} if contaminated_pairs else {}),
                                   **({'asymmetric_retry_repeats': asymmetric} if asymmetric else {}),
                                   **({'retry_attempt_windows': {str(r): w for r, w in rematched.items()}} if rematched else {}),
                                   **({'clean_window_subset_repeats': clean_subset_repeats} if clean_subset_repeats else {}),
                                   **({'empty_clean_window_repeats': empty_clean_repeats} if empty_clean_repeats else {}),
                                   **({'window_count_mismatch_repeats': count_mismatch_repeats} if count_mismatch_repeats else {}),
                                   **({'clean_window_subsets': {str(r): s for r, s in clean_subsets.items()}} if clean_subsets else {}),
                                   **({'throttle_excluded_repeats': throttled_pairs} if throttled_pairs else {}), **extra))
    return medians, paired


def status_cell(check):
    if not isinstance(check, dict):
        return ''
    return str(check.get('status', '')) + (' (' + check['summary'][:60] + ')' if check.get('summary') and check.get('status') != 'pass' else '')


def spec_cell(row):
    """The baseline's single spec check, then the lossless set's k/N when it ran."""
    text = status_cell(row.get('spec'))
    lossless = row.get('lossless_set')
    if isinstance(lossless, dict):
        text = (text + '; ' if text else '') + f"set {lossless.get('passed', '?')}/{lossless.get('total', '?')} {lossless['status']}"
        if lossless.get('failing'):
            text += ' (' + ', '.join(lossless['failing'])[:80] + ')'
    return text


def drafter_differences(rows, arms):
    """Compare resolved records, not the launch options that requested them."""
    pairs = {}
    for row in rows:
        if row['status'] == 'pass':
            pairs.setdefault((row['card'], row['repeat']), {})[row['arm']] = row.get('drafter')
    differences = []
    for (card, repeat), layouts in sorted(pairs.items()):
        if len(layouts) < 2 or any(arm not in layouts for arm in arms):
            continue
        if any(layout != layouts[arms[0]] for layout in layouts.values()):
            differences.append(dict(card=card, repeat=repeat, arms=layouts))
    return differences


def parse_primary_metrics(items):
    """Parse repeatable --primary-metric values (supports comma-separated or repeated flags)."""
    metrics = []
    for item in items or ():
        parts = [part.strip() for part in str(item).split(',')]
        if not any(parts):
            raise ValueError('--primary-metric must be non-empty')
        for name in parts:
            if not name:
                raise ValueError('--primary-metric must not contain empty entries')
            if name not in metrics:
                metrics.append(name)
    return metrics


def _arm_fingerprints(jobs):
    """Per-arm configuration/artifact fingerprints for detecting opt-in A/A replicate arms."""
    ignore_keys = {'WIP_INSTANCE', 'SPECULATION_TRACE', 'PROFILE_DIR', 'ADDR', 'EXPERT_PORT'}
    by_arm = {}
    for job in jobs:
        if job.get('repeat', 1) != 1:
            continue
        card_set = {k: v for k, v in (job.get('entry', {}).get('set') or {}).items() if k not in ignore_keys}
        sig = (
            job.get('card'),
            json.dumps(job.get('artifacts') or {}, sort_keys=True),
            json.dumps((job.get('launcher') or {}).get('commit'), sort_keys=True),
            json.dumps(card_set, sort_keys=True),
            json.dumps(job.get('arm_env') or {}, sort_keys=True),
            tuple(sorted(job.get('probes') or ())),
        )
        by_arm.setdefault(job['arm'], []).append(sig)
    return {arm: tuple(sorted(sigs)) for arm, sigs in by_arm.items()}


def _is_aa_arm(candidate, baseline, arm_names, arm_fingerprints=None):
    """Whether `candidate` is an opt-in A/A replicate of `baseline`."""
    c, b = candidate.lower(), baseline.lower()
    if c in ('aa', 'a_a', 'a-a') or c.startswith(('aa_', 'aa-')) or c.endswith(('_aa', '-aa')):
        return True
    if len(arm_names) >= 3:
        if c in (f'{b}2', f'{b}_2', f'{b}-2', f'{b}_copy', f'{b}-copy', f'{b}_ctrl', f'{b}-ctrl'):
            if arm_fingerprints is None or arm_fingerprints.get(candidate) == arm_fingerprints.get(baseline):
                return True
        if (arm_fingerprints is not None and candidate in arm_fingerprints and baseline in arm_fingerprints
                and arm_fingerprints[candidate] == arm_fingerprints[baseline]):
            return True
    return False


def split_ab_and_aa_pairs(arm_names, arm_fingerprints=None):
    """Partition `arm_pairs(arm_names)` into `(treatment_pairs, aa_pairs)`."""
    treatment, aa = [], []
    for candidate, baseline in arm_pairs(arm_names):
        if _is_aa_arm(candidate, baseline, arm_names, arm_fingerprints):
            aa.append((candidate, baseline))
        else:
            treatment.append((candidate, baseline))
    return treatment, aa


def discover_ab_metrics(rows, extra_requested=()):
    """Discover all numeric metrics present across `rows` in deterministic order."""
    found = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key, value in row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                if key in SUMMARY_METRICS or is_tok_s_metric(key) or key.startswith('prefill '):
                    found.add(key)
        if _metric_raw_value(row, DRAFTER_MS_METRIC) is not None:
            found.add(DRAFTER_MS_METRIC)
        for req in extra_requested or ():
            if _metric_raw_value(row, req) is not None:
                found.add(req)

    def _c_num(prefix, name):
        tail = name[len(prefix):]
        return (int(tail), name) if tail.isdigit() else (10**9, name)

    def _prefill_key(name):
        parts = name.split()
        num = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 10**9
        return (num, name)

    ordered = []
    def _add(items):
        for m in items:
            if m in found and m not in ordered:
                ordered.append(m)

    _add(['C1', 'C8'])
    _add(sorted((m for m in found if m.startswith('sweep C')), key=lambda m: _c_num('sweep C', m)))
    _add(sorted((m for m in found if m.startswith('sustained C')), key=lambda m: _c_num('sustained C', m)))
    _add(['post-load C1', '8K', '8K w/tail'])
    _add(sorted((m for m in found if m.startswith('prefill ') and not m.endswith(' TTFT s')), key=_prefill_key))
    _add([DRAFTER_MS_METRIC])
    _add(sorted((m for m in found if m.startswith('prefill ') and m.endswith(' TTFT s')), key=_prefill_key))
    _add([m for m in SUMMARY_METRICS if m not in ordered])
    _add(sorted(m for m in found if m not in ordered))
    return ordered


def resolve_primary_metrics(available_metrics, requested_primary=None, *, base_rows=None, cand_rows=None):
    """Resolve `(primary, secondary_tok_s, missing_requested)` metrics for an A/B pair."""
    available_set = set(available_metrics)
    if not requested_primary:
        primary = [m for m in available_metrics if is_tok_s_metric(m)]
        if DRAFTER_MS_METRIC in available_set:
            if base_rows is None or cand_rows is None:
                include_drafter = True
            else:
                include_drafter = (
                    any(_metric_raw_value(r, DRAFTER_MS_METRIC) is not None for r in base_rows)
                    and any(_metric_raw_value(r, DRAFTER_MS_METRIC) is not None for r in cand_rows)
                )
            if include_drafter and DRAFTER_MS_METRIC not in primary:
                primary.append(DRAFTER_MS_METRIC)
        return primary, [], []

    primary, missing = [], []
    for req in requested_primary:
        resolved = None
        if req in available_set:
            resolved = req
        elif re.fullmatch(r'C\d+', req) and f'sweep {req}' in available_set:
            resolved = f'sweep {req}'
        elif req.lower() in ('draft_ms', 'drafter_ms', 'drafter ms/cycle', 'draft ms/cycle') and DRAFTER_MS_METRIC in available_set:
            resolved = DRAFTER_MS_METRIC
        if resolved is None:
            missing.append(req)
        elif resolved not in primary:
            primary.append(resolved)
    secondary = [m for m in available_metrics if is_tok_s_metric(m) and m not in primary]
    return primary, secondary, missing


def _extract_trace_and_kernel_timers(rows, card, baseline, candidate, completed_repeat):
    """Collect per-repeat paired trace & kernel timer medians across repeats `1..completed_repeat`."""
    timers = []
    by_rep = {}
    for row in rows:
        rep = row.get('repeat')
        if (row.get('card') == card and row.get('arm') in (baseline, candidate)
                and isinstance(rep, int) and 1 <= rep <= completed_repeat
                and row.get('status') == 'pass' and not row.get('simulated')):
            by_rep.setdefault(rep, {})[row['arm']] = row

    def _add_timer(label, unit, getter):
        base_vals, cand_vals, pcts = [], [], []
        for rep in range(1, completed_repeat + 1):
            pair = by_rep.get(rep) or {}
            a = getter(pair.get(baseline))
            b = getter(pair.get(candidate))
            if isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a):
                base_vals.append(float(a))
            if isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b):
                cand_vals.append(float(b))
            if (isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a)
                    and isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b) and a != 0):
                pcts.append(100.0 * (b - a) / a)
        if base_vals or cand_vals:
            timers.append(dict(
                card=card, baseline=baseline, candidate=candidate, name=label, unit=unit,
                baseline_median=statistics.median(base_vals) if base_vals else None,
                candidate_median=statistics.median(cand_vals) if cand_vals else None,
                median_percent=statistics.median(pcts) if pcts else None,
                pairs=len(pcts),
            ))

    for key, label in (('draft_ms_median', 'trace draft_ms'), ('verify_ms_median', 'trace verify_ms'),
                       ('cycle_ms_median', 'trace cycle_ms')):
        _add_timer(label, 'ms', lambda r, k=key: ((r or {}).get('trace') or {}).get(k))

    stages = sorted({
        stage
        for pair in by_rep.values()
        for r in pair.values()
        for stage in ((r.get('stage_timings_us') or {}).keys())
    })
    for stage in stages:
        _add_timer(f'stage {stage}', 'us', lambda r, s=stage: (((r or {}).get('stage_timings_us') or {}).get(s) or {}).get('median'))

    shapes = sorted({
        entry.get('shape')
        for pair in by_rep.values()
        for r in pair.values()
        for entry in (r.get('verify_shapes') or [])
        if isinstance(entry, dict) and entry.get('shape')
    })
    for shape in shapes:
        def _shape_ms(r, sh=shape):
            for entry in ((r or {}).get('verify_shapes') or []):
                if isinstance(entry, dict) and entry.get('shape') == sh:
                    return entry.get('verify_ms')
            return None
        _add_timer(f'verify {shape}', 'ms', _shape_ms)

    return timers


def build_repeat_summary(
    rows,
    arm_names,
    completed_repeat,
    planned_repeats,
    *,
    cards=None,
    primary_metrics=None,
    elapsed_s=None,
    eta_s=None,
    arm_fingerprints=None,
    aa_spread_override=None,
):
    """Build running paired summary across completed repeats `1..completed_repeat`."""
    arm_names = list(arm_names)
    rows_so_far = [r for r in rows if isinstance(r.get('repeat'), int) and 1 <= r['repeat'] <= completed_repeat]
    card_list = list(cards) if cards is not None else sorted({r['card'] for r in rows_so_far})
    requested_primary = list(primary_metrics or ())
    all_metrics = discover_ab_metrics(rows_so_far, extra_requested=requested_primary)
    medians, paired = summary_math(rows_so_far, arm_names, all_metrics or list(METRICS))
    paired_by_key = {(p['card'], p['candidate'], p['baseline'], p['metric']): p for p in paired}
    treatment_pairs, aa_pairs = split_ab_and_aa_pairs(arm_names, arm_fingerprints)

    text_diff = []
    seen_text_diff = set()
    confounded = []

    def _add_text_diff(card, cand, base, metric, repeats):
        key = (card, cand, base, metric, tuple(repeats))
        if key not in seen_text_diff:
            seen_text_diff.add(key)
            text_diff.append(dict(card=card, candidate=cand, baseline=base, metric=metric, repeats=list(repeats)))

    # Row completeness and health across 1..completed_repeat.
    row_index = {}
    for row in rows_so_far:
        row_index.setdefault((row['card'], row['arm'], row['repeat']), []).append(row)
    for card in card_list:
        for rep in range(1, completed_repeat + 1):
            for arm in arm_names:
                matches = row_index.get((card, arm, rep), [])
                if len(matches) != 1:
                    confounded.append(dict(
                        kind='incomplete_arm' if not matches else 'duplicate_arm',
                        card=card, arm=arm, repeat=rep,
                        detail=f"{card}/{arm}/r{rep}: expected 1 row, found {len(matches)}",
                    ))
                    continue
                r = matches[0]
                if r.get('status') != 'pass':
                    confounded.append(dict(
                        kind='failed_arm', card=card, arm=arm, repeat=rep,
                        detail=f"{card}/{arm}/r{rep}: status={r.get('status')} ({r.get('error') or 'failed'})",
                    ))
                if r.get('simulated'):
                    confounded.append(dict(
                        kind='simulated', card=card, arm=arm, repeat=rep,
                        detail=f"{card}/{arm}/r{rep}: simulated run",
                    ))
                if (r.get('ab_verdict') == 'rerun' or fabric_rerun_reasons(r.get('fabric', []))
                        or r.get('table_contaminated')):
                    confounded.append(dict(
                        kind='ab_verdict_rerun', card=card, arm=arm, repeat=rep,
                        detail=f"{card}/{arm}/r{rep}: ab_verdict=rerun (fabric/table contamination)",
                    ))
                if (r.get('matched_pair') or {}).get('status') == 'unverifiable':
                    confounded.append(dict(
                        kind='matched_pair_unverifiable', card=card, arm=arm, repeat=rep,
                        detail=f"{card}/{arm}/r{rep}: matched_pair unverifiable ({r['matched_pair'].get('reason', '')})",
                    ))

    # Pair-level confounding and TEXT-DIFF flags across ALL paired metrics (treatment + A/A).
    for p in paired:
        if p.get('output_differs_repeats'):
            _add_text_diff(p['card'], p['candidate'], p['baseline'], p['metric'], p['output_differs_repeats'])
        for field in CONFOUNDING_PAIR_FIELDS:
            if p.get(field):
                confounded.append(dict(
                    kind=field, card=p['card'], candidate=p['candidate'], baseline=p['baseline'],
                    metric=p['metric'], repeats=list(p[field]),
                    detail=f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']}: {field}=r{'/r'.join(map(str, p[field]))}",
                ))

    # Direct output_identity check so TEXT-DIFF is still flagged even when a repeat was excluded for another reason.
    for card in card_list:
        for cand, base in arm_pairs(arm_names):
            diff_by_metric = {}
            for rep in range(1, completed_repeat + 1):
                b_rows = row_index.get((card, base, rep), [])
                c_rows = row_index.get((card, cand, rep), [])
                if len(b_rows) != 1 or len(c_rows) != 1:
                    continue
                b_out = b_rows[0].get('output_identity') or {}
                c_out = c_rows[0].get('output_identity') or {}
                for metric in sorted(set(b_out) & set(c_out)):
                    if b_out[metric] is not None and c_out[metric] is not None and b_out[metric] != c_out[metric]:
                        diff_by_metric.setdefault(metric, []).append(rep)
            for metric, reps in diff_by_metric.items():
                already = any(
                    td['card'] == card and td['candidate'] == cand and td['baseline'] == base
                    and td['metric'] == metric and set(reps).issubset(set(td['repeats']))
                    for td in text_diff
                )
                if not already:
                    _add_text_diff(card, cand, base, metric, reps)

    # Compute observed A/A spread per (card, metric).
    aa_spread = {}
    aa_entries = []
    for card in card_list:
        for aa_cand, aa_base in aa_pairs:
            for metric in all_metrics:
                p = paired_by_key.get((card, aa_cand, aa_base, metric))
                if not p:
                    continue
                rp = p.get('repeat_percents') or {}
                vals = [rp[str(rep)] for rep in range(1, completed_repeat + 1) if str(rep) in rp]
                if not vals:
                    continue
                spread = max(max(abs(v) for v in vals), max(vals) - min(vals))
                prev = aa_spread.get((card, metric))
                aa_spread[(card, metric)] = spread if prev is None else max(prev, spread)
                aa_entries.append(dict(
                    card=card, baseline=aa_base, candidate=aa_cand, metric=metric,
                    repeat_deltas=vals,
                    repeat_r_percent=rp.get(str(completed_repeat)),
                    median_percent=p.get('median_percent'),
                    spread_percent=spread,
                ))
    if aa_spread_override:
        for key, value in aa_spread_override.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                continue
            val = abs(float(value))
            if isinstance(key, tuple) and len(key) == 2:
                prev = aa_spread.get(key)
                aa_spread[key] = val if prev is None else max(prev, val)
            else:
                for card in card_list:
                    prev = aa_spread.get((card, key))
                    aa_spread[(card, key)] = val if prev is None else max(prev, val)

    # Assemble per-pair metric breakdown and trace/kernel timers.
    pair_summaries = []
    timers = []
    report_pairs = treatment_pairs if treatment_pairs else aa_pairs
    for card in card_list:
        for cand, base in report_pairs:
            base_rows = [r for r in rows_so_far if r['card'] == card and r['arm'] == base]
            cand_rows = [r for r in rows_so_far if r['card'] == card and r['arm'] == cand]
            pair_available = discover_ab_metrics(base_rows + cand_rows, extra_requested=requested_primary)
            primaries, secondaries, missing_requested = resolve_primary_metrics(
                pair_available, requested_primary, base_rows=base_rows, cand_rows=cand_rows
            )
            metrics_out = []
            for role, metric_list in (('primary', primaries), ('secondary', secondaries)):
                for m in metric_list:
                    p = paired_by_key.get((card, cand, base, m)) or {}
                    rp = p.get('repeat_percents') or {}
                    deltas = [rp[str(rep)] for rep in range(1, completed_repeat + 1) if str(rep) in rp]
                    r_pct = rp.get(str(completed_repeat))
                    med_pct = statistics.median(deltas) if deltas else None
                    mean_pct = statistics.mean(deltas) if deltas else None
                    pairwise_spread = (max(deltas) - min(deltas)) if len(deltas) >= 2 else 0.0
                    aa_sp = aa_spread.get((card, m))
                    noise_floor = max(aa_sp or 0.0, pairwise_spread, EARLY_STOP_NOISE_FLOOR_MIN_PCT)
                    metrics_out.append(dict(
                        card=card, baseline=base, candidate=cand, metric=m, role=role,
                        lower_is_better=is_lower_is_better(m),
                        repeat_percents={str(rep): rp[str(rep)] for rep in range(1, completed_repeat + 1) if str(rep) in rp},
                        deltas_percent=deltas,
                        repeat_r_percent=r_pct,
                        median_percent=med_pct,
                        mean_percent=mean_pct,
                        pairwise_spread_percent=pairwise_spread,
                        aa_spread_percent=aa_sp,
                        noise_floor_percent=noise_floor,
                        pairs=len(deltas),
                    ))
            pair_summaries.append(dict(
                card=card, baseline=base, candidate=cand,
                is_aa=(cand, base) in aa_pairs,
                primary_metrics=primaries,
                secondary_metrics=secondaries,
                missing_primary_metrics=missing_requested,
                metrics=metrics_out,
            ))
            timers.extend(_extract_trace_and_kernel_timers(rows_so_far, card, base, cand, completed_repeat))

    return dict(
        completed_repeat=completed_repeat,
        planned_repeats=planned_repeats,
        cards=card_list,
        arms=arm_names,
        treatment_pairs=treatment_pairs,
        aa_pairs=aa_pairs,
        pair_summaries=pair_summaries,
        aa_spread=aa_spread,
        aa_entries=aa_entries,
        timers=timers,
        text_diff=text_diff,
        confounded=confounded,
        elapsed_s=elapsed_s,
        eta_s=eta_s,
        medians=medians,
        paired_deltas=paired,
    )


def evaluate_early_stop(
    rows,
    arm_names,
    completed_repeat,
    planned_repeats,
    *,
    cards=None,
    primary_metrics=None,
    arm_fingerprints=None,
    aa_spread_override=None,
    repeat_summary=None,
):
    """Guarded repeat-2+ early-stop decision (`DECIDED-EARLY`).

    Never auto-stops on repeat 1 (`completed_repeat < 2`) or once all planned
    repeats are done (`completed_repeat >= planned_repeats`). Fires only when:
      1. Zero TEXT-DIFF or CONFOUNDED flags across ALL paired metrics in repeats 1..r,
      2. Every treatment pair has >= 1 declared primary metric (none missing) and EVERY
         primary metric agrees in strict improvement-aligned sign across all repeats 1..r,
      3. Every primary metric satisfies
         `min(|delta_1|, ..., |delta_r|) > max(3.0 * noise_floor, 2.0)` (in %),
         where `noise_floor = max(aa_spread_if_present, max_pairwise_spread, 0.5%)`,
      4. No secondary tok/s metric regresses worse than -1.0% (or symmetrically contradicts
         an unambiguous regression by > +1.0%) in median or mean.
    """
    summary = repeat_summary or build_repeat_summary(
        rows, arm_names, completed_repeat, planned_repeats,
        cards=cards, primary_metrics=primary_metrics,
        arm_fingerprints=arm_fingerprints, aa_spread_override=aa_spread_override,
    )
    blocking = []
    if completed_repeat < EARLY_STOP_MIN_REPEATS:
        blocking.append(f'repeat {completed_repeat} cannot auto-stop (requires >= {EARLY_STOP_MIN_REPEATS} completed repeats)')
    if completed_repeat >= planned_repeats:
        blocking.append(f'all {planned_repeats} planned repeats already completed')
    if not summary['cards'] or not summary['treatment_pairs']:
        blocking.append('no treatment A/B pair to decide')
    if summary['text_diff']:
        blocking.append('TEXT-DIFF: ' + '; '.join(
            f"{td['card']} {td['metric']} {td['candidate']}/{td['baseline']} r{'/r'.join(map(str, td['repeats']))}"
            for td in summary['text_diff']
        ))
    if summary['confounded']:
        blocking.append('CONFOUNDED: ' + '; '.join(c['detail'] for c in summary['confounded'][:6]))

    evaluated_primary = []
    evaluated_secondary = []
    directions = set()
    aa_pairs = summary['aa_pairs']
    paired_by_key = {(p['card'], p['candidate'], p['baseline'], p['metric']): p for p in summary['paired_deltas']}

    for ps in summary['pair_summaries']:
        if ps['is_aa']:
            continue
        card, cand, base = ps['card'], ps['candidate'], ps['baseline']
        if ps['missing_primary_metrics']:
            blocking.append(
                f"{card} {cand}/{base}: missing declared primary metric(s): {', '.join(ps['missing_primary_metrics'])}"
            )
        prim_items = [m for m in ps['metrics'] if m['role'] == 'primary']
        sec_items = [m for m in ps['metrics'] if m['role'] == 'secondary']
        if not prim_items:
            blocking.append(f"{card} {cand}/{base}: no primary metrics present")
            continue

        pair_directions = set()
        for item in prim_items:
            m = item['metric']
            deltas = item['deltas_percent']
            aa_sp = item['aa_spread_percent']
            # When an A/A arm is present in the run, require complete A/A coverage for primary metrics.
            if aa_pairs and aa_sp is None:
                blocking.append(f"{card} {m}: missing A/A baseline coverage")
            elif aa_pairs:
                for aa_cand, aa_base in aa_pairs:
                    aa_p = paired_by_key.get((card, aa_cand, aa_base, m)) or {}
                    aa_rp = aa_p.get('repeat_percents') or {}
                    if sum(1 for rep in range(1, completed_repeat + 1) if str(rep) in aa_rp) < completed_repeat:
                        blocking.append(f"{card} {m}: incomplete A/A repeats for {aa_cand}/{aa_base}")
            if len(deltas) < completed_repeat or any(not math.isfinite(d) for d in deltas):
                blocking.append(f"{card} {m} {cand}/{base}: incomplete repeats ({len(deltas)}/{completed_repeat})")
                continue
            oriented = [-d if item['lower_is_better'] else d for d in deltas]
            if all(v > 0 for v in oriented):
                metric_dir = 1
            elif all(v < 0 for v in oriented):
                metric_dir = -1
            else:
                metric_dir = 0
                blocking.append(
                    f"{card} {m} {cand}/{base}: repeat signs disagree ({', '.join(f'{d:+.2f}%' for d in deltas)})"
                )
            if metric_dir:
                pair_directions.add(metric_dir)
            min_abs = min(abs(d) for d in deltas)
            noise_floor = item['noise_floor_percent']
            threshold = max(EARLY_STOP_NOISE_MULTIPLIER * noise_floor, EARLY_STOP_EFFECT_FLOOR_PCT)
            if not (min_abs > threshold):
                blocking.append(
                    f"{card} {m} {cand}/{base}: min|delta| {min_abs:.2f}% <= threshold {threshold:.2f}% "
                    f"(noise_floor {noise_floor:.2f}%, spread {item['pairwise_spread_percent']:.2f}%"
                    + (f", aa_spread {aa_sp:.2f}%" if aa_sp is not None else '') + ')'
                )
            evaluated_primary.append(dict(
                card=card, baseline=base, candidate=cand, metric=m,
                lower_is_better=item['lower_is_better'],
                deltas_percent=deltas,
                median_percent=item['median_percent'],
                min_abs_percent=min_abs,
                pairwise_spread_percent=item['pairwise_spread_percent'],
                aa_spread_percent=aa_sp,
                noise_floor_percent=noise_floor,
                threshold_percent=threshold,
                direction='win' if metric_dir == 1 else ('regression' if metric_dir == -1 else 'mixed'),
            ))

        if len(pair_directions) > 1:
            blocking.append(f"{card} {cand}/{base}: primary metrics disagree in direction (mixed win/regression)")
        pair_dir = next(iter(pair_directions)) if len(pair_directions) == 1 else 0
        if pair_dir:
            directions.add(pair_dir)

        for item in sec_items:
            m = item['metric']
            deltas = item['deltas_percent']
            if len(deltas) < completed_repeat or any(not math.isfinite(d) for d in deltas):
                blocking.append(f"{card} {m} {cand}/{base}: incomplete secondary repeats ({len(deltas)}/{completed_repeat})")
                continue
            med = item['median_percent']
            mean = item['mean_percent']
            evaluated_secondary.append(dict(
                card=card, baseline=base, candidate=cand, metric=m,
                deltas_percent=deltas, median_percent=med, mean_percent=mean,
            ))
            if pair_dir and (pair_dir * med < -EARLY_STOP_SECONDARY_REGRESSION_PCT
                             or pair_dir * mean < -EARLY_STOP_SECONDARY_REGRESSION_PCT):
                if pair_dir == 1:
                    blocking.append(
                        f"{card} {m} {cand}/{base}: secondary regression {med:+.2f}% median / {mean:+.2f}% mean "
                        f"(worse than -{EARLY_STOP_SECONDARY_REGRESSION_PCT:.1f}%)"
                    )
                else:
                    blocking.append(
                        f"{card} {m} {cand}/{base}: secondary improvement {med:+.2f}% median / {mean:+.2f}% mean "
                        f"contradicts regression (> +{EARLY_STOP_SECONDARY_REGRESSION_PCT:.1f}%)"
                    )

    decided = not blocking
    if not directions:
        overall_direction = 'undecided'
    elif directions == {1}:
        overall_direction = 'win'
    elif directions == {-1}:
        overall_direction = 'regression'
    else:
        overall_direction = 'mixed'

    if decided:
        highlights = ', '.join(
            f"{p['metric']} {p['median_percent']:+.2f}% (min|d|={p['min_abs_percent']:.2f}% > {p['threshold_percent']:.2f}%, nf={p['noise_floor_percent']:.2f}%)"
            for p in evaluated_primary[:4]
        )
        reason = (
            f"DECIDED-EARLY ({overall_direction}) after repeat {completed_repeat}/{planned_repeats}: "
            f"unconfounded, strict same-sign primary metrics clear threshold ({highlights})"
        )
    else:
        reason = '; '.join(blocking)

    return dict(
        decided_early=decided,
        status='DECIDED-EARLY' if decided else ('final' if completed_repeat >= planned_repeats else 'continue'),
        completed_repeats=completed_repeat,
        planned_repeats=planned_repeats,
        skipped_repeats=(planned_repeats - completed_repeat) if decided else 0,
        direction=overall_direction,
        reason=reason,
        blocking_reasons=blocking,
        primary_metrics=evaluated_primary,
        secondary_metrics=evaluated_secondary,
        text_diff=summary['text_diff'],
        confounding=summary['confounded'],
    )


def format_duration(seconds):
    """Compact human-readable duration like `12m 30s` or `1h 05m`."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return 'unknown'
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f'{hours}h {mins:02d}m'
    if mins:
        return f'{mins}m {secs:02d}s'
    return f'{secs}s'


def format_repeat_notification(task, repeat_summary, early_stop_result=None):
    """Format `(subject, body, priority)` for a per-repeat owner notification."""
    r = repeat_summary['completed_repeat']
    planned = repeat_summary['planned_repeats']
    has_text_diff = bool(repeat_summary.get('text_diff'))
    has_confounded = bool(repeat_summary.get('confounded'))
    decided_early = bool(early_stop_result and early_stop_result.get('decided_early'))

    tags = []
    if decided_early:
        tags.append('[DECIDED-EARLY]')
    if has_text_diff:
        tags.append('[TEXT-DIFF]')
    if has_confounded:
        tags.append('[CONFOUNDED]')

    headline_parts = []
    for ps in repeat_summary.get('pair_summaries', []):
        for item in ps.get('metrics', []):
            if item['role'] != 'primary':
                continue
            r_pct = item.get('repeat_r_percent')
            med_pct = item.get('median_percent')
            if r_pct is not None:
                part = f"{item['metric']} {r_pct:+.1f}%"
                if r >= 2 and med_pct is not None:
                    part += f" (med {med_pct:+.1f}%)"
                headline_parts.append(part)
            if len(headline_parts) >= 3:
                break
        if len(headline_parts) >= 3:
            break

    clean_task = str(task).replace('`', '').replace('$', '')
    tag_str = (' ' + ' '.join(tags)) if tags else ''
    headline = (' ' + ', '.join(headline_parts)) if headline_parts else ''
    subject = f"wip-cards {clean_task}: r{r}/{planned}{tag_str}{headline}"
    subject = subject.replace('`', '').replace('$', '')[:140]
    priority = 'high' if (has_text_diff or has_confounded) else None

    lines = [f"# wip-cards {clean_task}: repeat {r}/{planned}", '']
    if decided_early:
        lines.append(
            f"**DECIDED-EARLY** ({early_stop_result['direction']}): stopped after repeat {r}/{planned} "
            f"({early_stop_result['skipped_repeats']} repeat(s) skipped)."
        )
        lines.append(f"Reason: {early_stop_result['reason']}")
        lines.append('')
    if has_text_diff:
        lines.append('**TEXT-DIFF**: Output text differed between matched arms (decode speed is NOT like for like):')
        for td in repeat_summary['text_diff']:
            lines.append(
                f"- {td['card']} {td['metric']} ({td['candidate']}/{td['baseline']}): "
                f"r{'/r'.join(map(str, td['repeats']))}"
            )
        lines.append('')
    if has_confounded:
        lines.append(f"**CONFOUNDED**: Confounding flags detected across repeats 1..{r}:")
        for c in repeat_summary['confounded']:
            lines.append(f"- {c['detail']}")
        lines.append('')

    elapsed_str = format_duration(repeat_summary.get('elapsed_s'))
    eta_str = '0s (early-stopped)' if decided_early else format_duration(repeat_summary.get('eta_s'))
    lines.append(f"Elapsed: {elapsed_str} | Remaining ETA: {eta_str}")
    lines.append('')

    metric_rows = [item for ps in repeat_summary.get('pair_summaries', []) for item in ps.get('metrics', [])]
    if metric_rows:
        lines.append(f"## Running Paired Deltas (repeats 1..{r})")
        lines.append('')
        lines.append(f"| Card | Pair | Metric | Role | r{r} % | Median 1..{r} % | Deltas | A/A Spread | Noise Floor |")
        lines.append('| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |')
        for item in metric_rows:
            r_str = f"{item['repeat_r_percent']:+.2f}%" if item.get('repeat_r_percent') is not None else 'n/a'
            med_str = f"{item['median_percent']:+.2f}%" if item.get('median_percent') is not None else 'n/a'
            d_str = ', '.join(f"{d:+.2f}%" for d in item.get('deltas_percent', [])) or 'n/a'
            aa_str = f"{item['aa_spread_percent']:.2f}%" if item.get('aa_spread_percent') is not None else '-'
            nf_str = f"{item['noise_floor_percent']:.2f}%" if item.get('noise_floor_percent') is not None else '-'
            lines.append(
                f"| {item['card']} | {item['candidate']}/{item['baseline']} | {item['metric']} | {item['role']} | "
                f"{r_str} | {med_str} | {d_str} | {aa_str} | {nf_str} |"
            )
        lines.append('')

    if repeat_summary.get('aa_entries'):
        lines.append('## Observed A/A Spread')
        lines.append('')
        lines.append(f"| Card | A/A Pair | Metric | r{r} % | Median % | Spread % |")
        lines.append('| --- | --- | --- | ---: | ---: | ---: |')
        for entry in repeat_summary['aa_entries']:
            r_str = f"{entry['repeat_r_percent']:+.2f}%" if entry.get('repeat_r_percent') is not None else 'n/a'
            med_str = f"{entry['median_percent']:+.2f}%" if entry.get('median_percent') is not None else 'n/a'
            lines.append(
                f"| {entry['card']} | {entry['candidate']}/{entry['baseline']} | {entry['metric']} | "
                f"{r_str} | {med_str} | {entry['spread_percent']:.2f}% |"
            )
        lines.append('')

    if repeat_summary.get('timers'):
        lines.append('## Trace / Kernel Timer Medians')
        lines.append('')
        lines.append('| Card | Pair | Timer | Baseline | Candidate | Paired % | Pairs |')
        lines.append('| --- | --- | --- | ---: | ---: | ---: | ---: |')
        for t in repeat_summary['timers']:
            b_str = f"{t['baseline_median']:.4g} {t['unit']}" if t.get('baseline_median') is not None else 'n/a'
            c_str = f"{t['candidate_median']:.4g} {t['unit']}" if t.get('candidate_median') is not None else 'n/a'
            p_str = f"{t['median_percent']:+.2f}%" if t.get('median_percent') is not None else 'n/a'
            lines.append(
                f"| {t['card']} | {t['candidate']}/{t['baseline']} | {t['name']} | {b_str} | {c_str} | {p_str} | {t['pairs']} |"
            )
        lines.append('')

    if early_stop_result and not decided_early:
        lines.append(f"Early-stop status: continuing ({early_stop_result['reason']}).")
        lines.append('')
    if r < planned and not decided_early:
        lines.append(f'To stop manually: cancel the job and log "stopped after repeat {r}: <reason>" on the item.')
        lines.append('')

    return subject, '\n'.join(lines), priority


def send_repeat_notification(
    notify_peer,
    subject,
    body,
    *,
    notify_item=None,
    priority=None,
    state=None,
    repeat=None,
    run_fn=None,
):
    """Send a per-repeat status notification via `peerswarm mail send` (strictly non-fatal)."""
    if not notify_peer:
        return False
    runner = run_fn or subprocess.run
    tmp_dir = None
    try:
        if state is not None:
            body_path = Path(state) / f"repeat-{repeat if repeat is not None else 'final'}-notify.md"
            body_path.parent.mkdir(parents=True, exist_ok=True)
            body_path.write_text(body)
        else:
            import tempfile
            tmp_dir = tempfile.TemporaryDirectory(prefix='wip-cards-notify-')
            body_path = Path(tmp_dir.name) / 'notify.md'
            body_path.write_text(body)
        cmd = [
            'peerswarm', 'mail', 'send',
            '--from', str(notify_peer),
            '--to', str(notify_peer),
        ]
        if notify_item is not None and str(notify_item).strip():
            cmd.extend(['--item', str(notify_item).strip()])
        cmd.extend(['--kind', 'status'])
        if priority:
            cmd.extend(['--priority', str(priority)])
        cmd.extend(['--subject', subject, '--body-file', str(body_path)])
        proc = runner(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or '').strip()[:200]
            print(
                f"wip-cards: warning: repeat notification mail failed (rc={proc.returncode}): {detail}",
                file=sys.stderr,
            )
            return False
        return True
    except (OSError, subprocess.SubprocessError) as error:
        print(f"wip-cards: warning: repeat notification mail failed: {error}", file=sys.stderr)
        return False
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def write_summary(state, rows, arms, early_stop=None, *, qualification=None):
    validate_matched_pairs(rows, list(arms))
    names = list(arms)
    drafter_changes = drafter_differences(rows, names)
    extra_sweeps = sorted(
        {k for r in rows for k in r if k.startswith(('sweep C', 'sustained C')) and k not in SUMMARY_METRICS
         and isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)},
        key=lambda k: (0 if k.startswith('sweep C') else 1, int(k.split('C', 1)[1]) if k.split('C', 1)[1].isdigit() else 10**9, k),
    )
    extra = sorted({k for r in rows for k in r if k.startswith('prefill ') and isinstance(r.get(k), (int, float))},
                   key=lambda k: (int(k.split()[1]), k))
    present = [m for m in (*SUMMARY_METRICS, *extra_sweeps, *extra) if any(_metric_raw_value(r, m) is not None for r in rows)]
    for row in rows:
        row['fabric_caveats'] = fabric_assessment(row.get('fabric', []))
        row.setdefault('table_caveats', [])
        row.setdefault('table_contaminated', False)
        row['ab_verdict'] = 'rerun' if fabric_rerun_reasons(row.get('fabric', [])) or row['table_contaminated'] else 'eligible'
    verdict = None
    if qualification:
        round_size = 2 * len(qualification['cards'])
        if rows and len(rows) % round_size == 0:
            verdict = card_qualification.evaluate(rows, completed_pairs=len(rows) // round_size, **qualification)
    withheld = qualification and (not verdict or any(r['median'] is None for r in verdict['levels']))
    medians, paired = ([], []) if withheld else summary_math(rows, names, present or METRICS)
    rerun = any(row['ab_verdict'] == 'rerun' for row in rows)
    caveats = [dict(card=r['card'], arm=r['arm'], repeat=r['repeat'], caveat=c)
               for r in rows for c in [*r.get('fabric_caveats', []), *r.get('table_caveats', [])]]
    passes = [dict(card=r['card'], arm=r['arm'], repeat=r['repeat'], **{'pass': p['pass']}, passes=p['passes'],
                   headline=p['pass'] == r.get('headline_pass'),
                   graph_bands=[b for part in ('sweep', 'context_load') for b in (p.get(part) or {}).get('graph_bands', [])])
              for r in rows for p in r.get('passes', [])]
    unverifiable = [dict(card=r['card'], arm=r['arm'], repeat=r['repeat'], reason=r['matched_pair']['reason'])
                    for r in rows if (r.get('matched_pair') or {}).get('status') == 'unverifiable']
    all_windows = [(r, w) for r in rows for w in r.get('sweep_windows', [])]
    window_health_summary = None
    if all_windows:
        contaminated_entries = [dict(
            card=r['card'], arm=r['arm'], repeat=r['repeat'], **{'pass': w.get('pass', 1)},
            band=w.get('band'), metric=w.get('metric'),
            effective_cpu_psi_pct=w.get('effective_cpu_psi_pct'),
            graph_captures_delta=w.get('graph_captures_delta'),
            dirty_reasons=w.get('dirty_reasons') or [],
            attempts_total=w.get('attempts_total', 1),
            selected_attempt=w.get('selected_attempt', 0),
        ) for r, w in all_windows if w.get('contaminated')]
        window_health_summary = dict(
            total_windows=sum(w.get('total_windows', 1) for _r, w in all_windows),
            clean_windows=sum(w.get('clean_windows', 0) for _r, w in all_windows),
            dirty_windows=sum(w.get('dirty_windows', 0) for _r, w in all_windows),
            contaminated_bands=len(contaminated_entries),
            retries_used=sum(w.get('retries_used', 0) for _r, w in all_windows),
            contaminated=contaminated_entries,
        )
    early_stop_meta = {}
    if isinstance(early_stop, dict) and early_stop.get('decided_early'):
        early_stop_meta = dict(
            decided_early=True,
            completed_repeats=early_stop['completed_repeats'],
            planned_repeats=early_stop['planned_repeats'],
            early_stop=early_stop,
        )
    save(state / 'summary.json', dict(rows=rows, medians=medians, paired_deltas=paired,
                                    ab_verdict='rerun' if rerun else 'eligible', caveats=caveats, drafter_differences=drafter_changes,
                                    **early_stop_meta,
                                    **({'passes': passes} if passes else {}),
                                    **({'window_health_summary': window_health_summary} if window_health_summary else {}),
                                    **({'unverifiable_pairs': unverifiable} if unverifiable else {})))
    def cell(value):
        if isinstance(value, float):
            return f'{value:.4g}'
        if isinstance(value, (dict, list)):
            value = json.dumps(value, separators=(',', ':'))
        return str(value if value is not None else '').replace('|', '\\|').replace('\n', ' ')
    text = f'# wip-cards summary: {state.name}\n\n'
    failed = [r for r in rows if r['status'] != 'pass']
    text += f'{len(rows) - len(failed)} of {len(rows)} jobs passed.\n\n'
    if early_stop_meta:
        es = early_stop
        text += (
            f"## DECIDED-EARLY\n\n"
            f"Stopped after repeat {es['completed_repeats']}/{es['planned_repeats']} "
            f"({es['skipped_repeats']} repeat(s) skipped): {es['reason']}.\n\n"
        )
        if es.get('primary_metrics'):
            text += (
                '| Card | Pair | Primary Metric | Repeat Deltas | Median % | Min abs delta % | Noise Floor % | Threshold % |\n'
                '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |\n'
            )
            for pm in es['primary_metrics']:
                d_str = ', '.join(f"{d:+.2f}%" for d in pm.get('deltas_percent', []))
                pair_label = f"{pm['candidate']}/{pm['baseline']}"
                text += (
                    f"| {cell(pm['card'])} | {cell(pair_label)} | {cell(pm['metric'])} | {cell(d_str)} | "
                    f"{pm['median_percent']:+.2f}% | {pm['min_abs_percent']:.2f}% | "
                    f"{pm['noise_floor_percent']:.2f}% | {pm['threshold_percent']:.2f}% |\n"
                )
            text += '\n'
    if unverifiable:
        text += ('Matched pairs unverifiable (the other arm produced no prompt token hashes; these arms\' own results stand, '
                 'unpaired): ' + ', '.join(f"{u['card']}/{u['arm']}/r{u['repeat']} ({u['reason']})" for u in unverifiable) + '.\n\n')
    warm_paths = [f"{r['card']}/{r['arm']}/r{r['repeat']}: {r['matched_panel_window']['prelude_path']}"
                  for r in rows if r.get('matched_panel_window')]
    if warm_paths:
        text += 'Matched prelude paths: ' + ', '.join(warm_paths) + '.\n\n'
    prompt_sets = sorted({r['decode_prompts'] for r in rows if r.get('decode_prompts')})
    if prompt_sets:
        text += ('Decode prompts: fixed set ' + ', '.join(prompt_sets) + ' (the same C1 text in every launch; '
                 'per-metric prompt hashes are in summary.json `rows[].prompt_identity`).\n\n')
    unmatched = [p for p in paired if p.get('unmatched_prompt_repeats')]
    mixed = [p for p in paired if p.get('unmatched_medians') and not p.get('unmatched_prompt_repeats')]
    if mixed:
        text += ('Unmatched decode prompts behind the medians (no Ratio): ' + ', '.join(
            f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']}" for p in mixed)
            + '. An arm\'s passing repeats used other prompts than the other arm\'s, or mixed prompt sets.\n\n')
    if unmatched:
        text += ('Unmatched decode prompts, left out of Paired %: ' + ', '.join(
            f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']} r{'/r'.join(map(str, p['unmatched_prompt_repeats']))}"
            for p in unmatched) + '. The arms sent different prompts (one build predates fixed decode prompts, '
            'or the prompt set changed), so their greedy text and draft acceptance differ; their Ratio shows '
            '"unmatched". (Under --matched-prompts such a pair fails whole, on its prompt token hashes.)\n\n')
    unverifiable_decode = [p for p in paired if p.get('unverifiable_prompt_repeats') or p.get('unverifiable_medians')]
    if unverifiable_decode:
        text += ('Unverifiable decode prompts, left out of Paired % and Ratio: ' + ', '.join(
            f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']}" for p in unverifiable_decode)
            + '. Neither arm records a fixed prompt identity (builds that drew a random nonce per launch), '
            'so even two such rows need not have decoded the same text; their Ratio shows "unverifiable".\n\n')
    asymmetric = [p for p in paired if p.get('retry_attempt_windows')]
    if asymmetric:
        text += ('Asymmetric dirty-window retries (the two arms selected different attempt indices'
                 '): only windows with the same attempt index in both arms are paired, and a '
                 'repeat with none is left out of Paired %: ' + ', '.join(
                     f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']} r{'/r'.join(sorted(p['retry_attempt_windows']))}"
                     + (f" (excluded r{'/r'.join(map(str, p['asymmetric_retry_repeats']))})" if p.get('asymmetric_retry_repeats') else '')
                     for p in asymmetric) + ' (per-window attempt indices are in summary.json '
                 '`paired_deltas[].retry_attempt_windows`).\n\n')
    subset_mismatches = [p for p in paired if p.get('clean_window_subsets')]
    if subset_mismatches:
        def _fmt_subset(p):
            parts = []
            for rep in sorted(p['clean_window_subsets'], key=int):
                info = p['clean_window_subsets'][rep]
                inter = info['clean_intersection']
                inter_label = ('w' + '/w'.join(map(str, inter))) if inter else 'none'
                out_note = (f", output differs on w{'/w'.join(map(str, info['output_differs_windows']))}"
                            if info.get('output_differs_windows') else '')
                parts.append(f"r{rep} ({info['clean_intersection_count']}/{info['total_windows']} clean: {inter_label}{out_note})")
            excluded = p.get('empty_clean_window_repeats') or []
            excl_note = f" (inconclusive/excluded r{'/r'.join(map(str, excluded))})" if excluded else ''
            return f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']} " + ', '.join(parts) + excl_note
        text += ('Asymmetric clean-window prompt subsets (arms retained different clean prompt windows): '
                 'Ratio and Paired % compare only the intersection of clean prompt-matched windows, and '
                 'repeats with 0 common clean windows fail closed as contaminated/inconclusive: '
                 + '; '.join(_fmt_subset(p) for p in subset_mismatches)
                 + ' (per-repeat subsets are in summary.json `paired_deltas[].clean_window_subsets`).\n\n')
    count_mismatches = [p for p in paired if p.get('window_count_mismatch_repeats')]
    if count_mismatches:
        text += ('Window count mismatch (arms recorded different sweep window counts; not paired): '
                 + ', '.join(
                     f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']} r{'/r'.join(map(str, p['window_count_mismatch_repeats']))}"
                     for p in count_mismatches)
                 + ' (listed in summary.json `paired_deltas[].window_count_mismatch_repeats`).\n\n')
    output_diff = [p for p in paired if p.get('output_differs_repeats')]
    if output_diff:
        text += ('Output text differs across matched arms (decode speed and drafter acceptance are not like for like): '
                 + ', '.join(f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']} r{'/r'.join(map(str, p['output_differs_repeats']))}"
                             for p in output_diff)
                 + ' (per-metric output digests are in summary.json `rows[].output_identity`).\n\n')
    throttled_cells = [(r, m, (r.get('throttle') or {}).get(m) or {}) for r in rows for m in sorted(r.get('throttle') or {})
                       if throttled(r, m) and r['status'] == 'pass' and not r['simulated']]
    if throttled_cells:
        excluded = [p for p in paired if p.get('throttle_excluded_repeats')]
        text += ('## Throttled Decode Cells\n\nMeasured with a GPU throttle reason active for at least '
                 'a tenth of their own request interval (throttled), or with part of it unread (unknown); '
                 'left out of medians and Paired %, and the Ratio uses only repeats eligible in both arms'
                 + (' (' + ', '.join(f"{p['card']} {p['metric']} {p['candidate']}/{p['baseline']}: "
                                    f"{len(p['throttle_excluded_repeats'])} pair(s)" for p in excluded) + ')' if excluded else '')
                 + '.\n\n| Card | Arm | Repeat | Metric | Value | Verdict | Throttled s | Share | Reasons | SM MHz | Power limit W |\n'
                 '| --- | --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: |\n')
        for r, m, t in throttled_cells:
            text += (f"| {r['card']} | {r['arm']} | {r['repeat']} | {m} | {cell(r.get(m))} | {t.get('verdict')} | {cell(t.get('throttle_s'))} | "
                     f"{cell(t.get('fraction'))} | {', '.join(t.get('reasons') or [])} | {cell(t.get('sm_clock_mean_mhz'))} | "
                     f"{cell(t.get('power_limit_mean_w'))} |\n")
        text += '\n'
    multipass = sorted({r['headline_pass'] for r in rows if r.get('headline_pass')})
    if multipass:
        text += ('Headline speed is the final same-server pass (pass ' + '/'.join(map(str, multipass)) + ' of each '
                 'launch); every pass is in summary.json `passes` / `rows[].passes` and sweep.json `passes`.\n\n')
    # Before -> after per card and metric: medians of passing real-hardware rows,
    # each candidate's ratio to its own baseline (arm_pairs), and the paired
    # median where pairs exist. Two arms keep the single Ratio column.
    if withheld:
        text += 'Adaptive comparisons withheld pending complete matched evidence.\n\n'
    elif len(names) > 1:
        pairs = arm_pairs(names)
        labels = ['Ratio'] if len(pairs) == 1 else [f'{cand}/{base}' for cand, base in pairs]
        text += ('## Before -> after\n\n| Card | Metric | ' + ' | '.join(names) + ' | '
                 + ' | '.join(f'{label} | Paired % | Pairs' for label in labels) + ' |\n')
        text += '| --- | --- |' + ' ---: |' * (len(names) + 3 * len(pairs)) + '\n'
        for card in sorted({r['card'] for r in rows}):
            by_arm = {m['arm']: m for m in medians if m['card'] == card}
            for metric in present:
                values = [by_arm.get(arm, {}).get(metric) for arm in names]
                if all(v is None for v in values):
                    continue
                cells = []
                for cand, base in pairs:
                    before, after = by_arm.get(base, {}).get(metric), by_arm.get(cand, {}).get(metric)
                    ratio = after / before if isinstance(before, (int, float)) and isinstance(after, (int, float)) and before else None
                    pair = next((p for p in paired if p['card'] == card and p['candidate'] == cand
                                 and p['baseline'] == base and p['metric'] == metric), {})
                    # The medians span repeats whose arms sent different decode
                    # prompts: their ratio is not a speed change, so it is not shown.
                    if pair.get('unmatched_prompt_repeats') or pair.get('unmatched_medians'):
                        shown = 'unmatched'
                    elif pair.get('unverifiable_prompt_repeats') or pair.get('unverifiable_medians'):
                        shown = 'unverifiable'
                    elif 'matched_ratio' in pair:
                        shown = cell(pair['matched_ratio']) if pair['matched_ratio'] is not None else 'n/a'
                    else:
                        shown = cell(ratio)
                    skipped = len(pair.get('throttle_excluded_repeats') or [])
                    empty_clean = len(pair.get('empty_clean_window_repeats') or [])
                    count_mis = len(pair.get('window_count_mismatch_repeats') or [])
                    notes = []
                    if pair.get('power_limit_mismatch_repeats'):
                        notes.append("CONFOUNDED power limits r" + "/r".join(map(str, pair['power_limit_mismatch_repeats'])))
                    if pair.get('output_excluded_repeats'):
                        notes.append(f"+{len(pair['output_excluded_repeats'])} text-excluded")
                    if skipped:
                        notes.append(f'+{skipped} throttle-excluded')
                    if empty_clean:
                        notes.append(f'+{empty_clean} no-clean-intersection')
                    if count_mis:
                        notes.append(f'+{count_mis} window-count-mismatch')
                    count = f"{pair.get('pairs', 0)}" + (f" ({', '.join(notes)})" if notes else '')
                    cells.append(f"{shown} | {cell(pair.get('median_percent'))} | {count}")
                note = ' (lower is better)' if is_lower_is_better(metric) else ''
                text += f"| {card} | {metric}{note} | " + ' | '.join(cell(v) for v in values) + ' | ' + ' | '.join(cells) + ' |\n'
        text += '\n'
    else:
        text += '## Results\n\n| Card | ' + ' | '.join(present) + ' |\n| --- |' + ' ---: |' * len(present) + '\n'
        for m in medians:
            text += f"| {m['card']} | " + ' | '.join(cell(m.get(k)) for k in present) + ' |\n'
        text += '\n'
    if drafter_changes:
        text += '## Resolved Drafter Differences\n\n'
        for change in drafter_changes:
            layouts = '; '.join(f"{arm}: {cell(layout) if layout is not None else 'not reported'}"
                                for arm, layout in change['arms'].items())
            text += f"- {change['card']} / r{change['repeat']}: {layouts}\n"
        text += '\n'
    if caveats:
        text += ('## A/B Verdict: Rerun\n\nTimed foreign traffic, a used port down, or a mapped-table backend change: compare in a quiet window.\n\n' if rerun
                 else '## Measurement Notes\n\nResults remain valid; retransmits may reduce throughput, and mmap from startup is configuration.\n\n')
        for c in caveats:
            text += f"- {c['card']} / {c['arm']} / r{c['repeat']}: {c['caveat']}\n"
        text += '\n'
    if any(r.get('fabric') for r in rows):
        text += '## Fabric By Arm And Phase\n\nPer-port tx+rx bytes; not unique-byte fabric totals. Engine headers are ceil(bytes/MTU)*62 lower bounds; SparkNest uses per-op packets*62. Residual includes ACK/retry and sample skew. Unknown is not zero.\n\n'
        text += '| Card | Arm | Repeat | Phase | Host / port | NIC | Engine | SparkNest | Headers est. | Residual |\n| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n'
        for r in rows:
            for phase in r.get('fabric', []):
                for p in phase.get('ports', []):
                    def pair(tx, rx):
                        a, b = p.get(tx), p.get(rx)
                        return a + b if isinstance(a, int) and isinstance(b, int) else 'unknown'
                    values = [pair(a,b) for a,b in [('sent_bytes','received_bytes'), ('engine_sent_bytes','engine_received_bytes'),
                              ('sparknest_sent_bytes','sparknest_received_bytes'), ('estimated_header_sent_bytes','estimated_header_received_bytes'),
                              ('foreign_sent_bytes','foreign_received_bytes')]]
                    text += f"| {r['card']} | {r['arm']} | {r['repeat']} | {cell(phase.get('name'))} | {cell(p.get('host'))} {cell(p.get('device'))}/{p.get('port')} | " + ' | '.join(map(cell, values)) + ' |\n'
        text += '\n### Fabric Health By Arm And Phase\n\n| Card | Arm | Phase | Host / port | Verdict | Retransmits (% of packets) | Judged | Reason |\n| --- | --- | --- | --- | --- | ---: | --- | --- |\n'
        for r in rows:
            for phase in r.get('fabric', []):
                for p in phase.get('ports', []):
                    h = p.get('health') or {}
                    values = [r['card'], r['arm'], phase.get('name'), f"{p.get('host')} {p.get('device')}/{p.get('port')}",
                              ('warn' if h.get('retransmit_judged') and (h.get('retransmit_pct') or 0) > (h.get('retransmit_warn_pct') or 0.5) else 'ok' if h.get('retransmit_judged') and h.get('retransmit_pct') is not None else 'idle / unavailable'), h.get('retransmit_pct', 'unknown'),
                              'yes' if h.get('retransmit_judged') else 'no (under 2 GB)',
                              'results remain valid']
                    text += '| ' + ' | '.join(map(cell, values)) + ' |\n'
        pauses = [p.get('health', {}).get('pause_counters', {}) for r in rows for phase in r.get('fabric', []) for p in phase.get('ports', []) if p.get('health')]
        text += '\nPFC pause: ' + ('per-priority deltas retained in JSON' if any(pauses) else 'unavailable in this report') + '. Retransmits cost goodput; no data is lost and results remain valid.\n\n'
    if any(r.get('graph_bands') for r in rows):
        # Steady state captures no graphs (AGENTS.md): every timed band should be capture-free.
        text += ('## Graph Captures Per Timed Band\n\n/v1/stats and /v1/thermal read just before and after each timed band '
                 '(sweep bands and context_load points). Throttle columns are the worst GPU: power-cap = software cap + power brake '
                 'seconds, thermal = software + hardware slowdown seconds. Eager sites: eager runs per site, spanning sites marked *.\n\n')
        text += ('Pass: same-server pass (`--sweep-passes`); the first captures shapes for the first time, '
                 'later passes should be capture-free.\n\n')
        text += ('| Card | Arm | Repeat | Pass | Band | Process captures | Device-cache captures | Misses | Eager runs | Capture-free '
                 '| Power-cap s | Thermal s | Busy SM MHz | Max C | Min headroom C | Eager sites |\n'
                 '| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |\n')
        for r in rows:
            for band in r.get('graph_bands', []):
                free = {True: 'yes', False: 'NO'}.get(band.get('zero_captures'), 'unavailable: ' + str(band.get('reason')))
                thermal = band.get('thermal') or {}
                sites = ', '.join(f"{s['site']}{'*' if s.get('spans_devices') else ''} {s.get('eager_runs', 0)}"
                                  for s in band.get('sites') or [] if s.get('eager_runs'))
                text += '| ' + ' | '.join(map(cell, [r['card'], r['arm'], r['repeat'], band.get('pass', 1), band.get('band'), band.get('captures'),
                                                   band.get('device_captures'), band.get('misses'), band.get('eager_runs'), free,
                                                   thermal.get('power_cap_s'), thermal.get('thermal_slowdown_s'),
                                                   thermal.get('busy_sm_clock_mhz'), thermal.get('max_temperature_c'),
                                                   thermal.get('min_tlimit_headroom_c'), sites])) + ' |\n'
        text += '\n'
    if all_windows:
        text += ('## Timed Sweep Window Health\n\nPer-window coordinator CPU PSI (`/proc/pressure/cpu` `some total` delta over wall duration, '
                 'plus `avg10` context) and graph-capture deltas. Dirty windows re-measure automatically up to `--dirty-window-retries` '
                 'with the identical deterministic prompts (no quiet-window sleeps); `--level-repeats K` aggregates via median across clean '
                 'windows (all raw attempts and windows remain in `sweep.json` and `summary.json`).\n\n')
        text += (f"Summary: {window_health_summary['clean_windows']}/{window_health_summary['total_windows']} clean windows, "
                 f"{window_health_summary['dirty_windows']} contaminated windows, {window_health_summary['retries_used']} retry attempt(s).\n\n")
        if window_health_summary['contaminated']:
            text += ('**Contaminated bands (all attempts dirty; least-contaminated attempt retained, never hidden):** '
                     + ', '.join(f"{c['card']}/{c['arm']}/r{c['repeat']} p{c['pass']} {c['band']} "
                                 f"({', '.join(c['dirty_reasons']) or 'dirty'})"
                                 for c in window_health_summary['contaminated']) + '.\n\n')
        text += ('| Card | Arm | Repeat | Pass | Band | Value | Clean/Total | Attempts | Selected | Window PSI % | avg10 % | Graph captures | Status | Reasons |\n'
                 '| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |\n')
        for r, w in all_windows:
            if w.get('contaminated'):
                status = 'CONTAMINATED'
            elif w.get('dirty_windows', 0) > 0:
                status = f"mixed ({w['clean_windows']}/{w['total_windows']} clean)"
            elif w.get('retries_used', 0) > 0:
                status = f"clean (retried x{w['retries_used']})"
            else:
                status = 'clean'
            reasons = ', '.join(w.get('dirty_reasons') or [])
            clean_total = f"{w.get('clean_windows', 0)}/{w.get('total_windows', 1)}"
            text += '| ' + ' | '.join(map(cell, [
                r['card'], r['arm'], r['repeat'], w.get('pass', 1), w.get('band'), w.get('value'),
                clean_total, w.get('attempts_total', 1), w.get('selected_attempt', 0),
                w.get('window_cpu_psi_pct'), w.get('cpu_psi_avg10'), w.get('graph_captures_delta'),
                status, reasons,
            ])) + ' |\n'
        text += '\n'
    if any(r.get('spark_memory') for r in rows):
        text += '## Spark Host Memory\n\nHost /proc/meminfo; no Spark CUDA context. Sampled phase labels, not exact wave boundaries. Minima are bytes.\n\n'
        text += '| Card | Arm | Repeat | Rank | Host | Phase | Samples | Minimum MemAvailable bytes |\n| --- | --- | ---: | ---: | --- | --- | ---: | ---: |\n'
        for r in rows:
            for rank, memory in r.get('spark_memory', {}).items():
                for phase, values in [('all', memory), *memory['phases'].items()]:
                    text += '| ' + ' | '.join(map(cell, [r['card'], r['arm'], r['repeat'], rank, memory['host'], phase,
                                                       values['samples'], values['min_mem_available_bytes']])) + ' |\n'
        text += '\n'
    if any(r.get('opt_in_kv_quality') for r in rows):
        text += '## Opt-in KV Quality (measured, not gated)\n\n'
        text += '| Card | Arm | Repeat | Control | KV format | Quick fidelity |\n| --- | --- | ---: | --- | --- | --- |\n'
        for r in rows:
            if (measurement := r.get('opt_in_kv_quality')):
                text += '| ' + ' | '.join(map(cell, [r['card'], r['arm'], r['repeat'],
                    measurement['control'], measurement['formats'], measurement['summary']])) + ' |\n'
        text += '\n'
    if any(r.get('quick_quality_pairing') for r in rows):
        text += '## Matched prompt coverage (quick fidelity refused, not measured)\n\n'
        text += 'Quality failures remain; only common admission hashes were paired. Full hashes are in result.json.\n\n'
        text += '| Card | Arm | Repeat | Control | Common admissions | Unscored attempt | Skipped windows | Reason |\n| --- | --- | ---: | --- | ---: | --- | --- | --- |\n'
        for r in rows:
            if (receipt := r.get('quick_quality_pairing')):
                text += '| ' + ' | '.join(map(cell, [r['card'], r['arm'], r['repeat'], receipt['control'],
                    len(receipt['common_prompt_token_hashes']), receipt['attempted_unscored']['window'],
                    ', '.join(w['window'] for w in receipt['skipped']), receipt['reason']])) + ' |\n'
        text += '\n'
    text += '## Jobs\n\n| Card | Arm | Repeat | Status | Failure | Spec | Cache | Trace | Per-layer timing | Profile | Error |\n| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    for r in rows:
        trace = r.get('trace') or {}
        trace_cell = (f"{trace.get('records', 0)} records" if trace.get('expected') else 'not expected') if trace else ''
        profile = r.get('profile') or {}
        profile_cell = f"{len(profile.get('files', []))} files" if profile else ''
        if profile.get('reports'):
            profile_cell += ': ' + ', '.join(f"{r['name']} ({r['bytes'] / 2**20:.1f} MiB)" for r in profile['reports'])
        text += f"| {r['card']} | {r['arm']} | {r['repeat']} | {r['status']}{' (simulated)' if r.get('simulated') else ''} | {r.get('failure_kind') or ''} | {cell(spec_cell(r))} | {cell(status_cell(r.get('cache')))} | {trace_cell} | {cell((r.get('instrumentation') or {}).get('per_layer_timing', 'unknown'))} | {profile_cell} | {cell((r.get('error') or '')[:240])} |\n"
    if failed:
        text += '\n## Failures\n\nlaunch = the server never served the card; quality = it served and a correctness check failed; measurement = it served and a measurement or evidence check failed; preflight = refused before hardware.\n\n'
        for r in failed:
            text += f"- **{r['card']} / {r['arm']} / r{r['repeat']}** ({r.get('failure_kind') or 'unknown'}): {r.get('error') or 'exit ' + str(r.get('exit_code'))}\n"
            for extra in (r.get('errors') or [])[1:]:
                text += f'  - then: {extra}\n'
    (state / 'summary.md').write_text(text)
    return verdict


def bound_ports(stdout):
    """Local TCP listen ports from `ss -Hltn` output."""
    ports = set()
    for line in stdout.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[3].rpartition(':')[2].isdigit():
            ports.add(int(fields[3].rpartition(':')[2]))
    return ports


def assert_absent(job):
    for host, name in container_targets(job):
        cmd = ['docker', 'ps', '-a', '--format', '{{.Names}}']
        if host != 'raptor':
            cmd = ['ssh', '-o', 'BatchMode=yes', host, shlex.join(cmd)]
        if name in run(cmd).stdout.splitlines():
            raise ValueError('refusing existing (possibly foreign) container: ' + name)


def listening_ports():
    """This host's TCP listen ports."""
    return bound_ports(run(['ss', '-Hltn']).stdout)


def assert_port_free(job):
    """Two separate jobs on disjoint GPUs can share a kit entry's fixed ADDR port;
    the second would then measure the first job's server. Refuse a bound port."""
    port = int(resolve_container_keys(job['entry'])['addr'].rpartition(':')[2])
    if port in listening_ports():
        raise ValueError(f'refusing card: ADDR port {port} is already bound on raptor (another server is listening)')


def slot_check(arm, host):
    if 'release' in arm:
        image = 'ghcr.io/tpurtell/cuteafd-' + ('coordinator' if host == 'raptor' else 'spark-expert') + ':' + arm['release']
        cmd = ['docker', 'image', 'inspect', image]
        info = json.loads(run(cmd if host == 'raptor' else ['ssh', '-o', 'BatchMode=yes', host, shlex.join(cmd)]).stdout)[0]
        return json.dumps({'image': image, 'image_id': info['Id'], 'repo_digests': info.get('RepoDigests', [])})
    instance = arm.get('wip_instance', arm['instance'])
    container = ('cuteafd-coordinator-wip-' if host == 'raptor' else 'cuteafd-spark-expert-wip-') + instance
    role = 'coordinator' if host == 'raptor' else 'spark-expert'
    # Reads the sealed slot from the host side of the /wip bind mount: builds stop
    # their WIP containers, and a check must never start one. The root is the
    # task's own build root, else the (possibly stopped) container's /wip mount
    # source, else the default WIP_ROOT layout: raptor's own builds root, or on a
    # Spark the canonical one under that host's home. Only a legacy root slot the
    # host user cannot read falls back to exec in an already running container.
    root = arm.get('root') or '-'
    if host != 'raptor' and root != '-':
        root = cuteafd_paths.remote_wip_root(root)  # the same root under the Spark's own home
    default = str(cuteafd_paths.builds_root(REPO) / ('wip-' + instance)) if host == 'raptor' else '-'
    cmd = ['python3', '-c', SLOT_SEAL_CHECK, arm['slot'], role, instance, container, root, default]
    try:
        return run(cmd if host == 'raptor' else ['ssh', '-o', 'BatchMode=yes', host, shlex.join(cmd)]).stdout
    except subprocess.SubprocessError as error:
        detail = (getattr(error, 'stderr', None) or str(error)).strip().splitlines()
        raise ValueError(f'{host}: missing or unsealed WIP slot {arm["instance"]}:{arm["slot"]}: {detail[-1] if detail else error}') from None


SLOT_SEAL_CHECK = '''import hashlib,json,pathlib,subprocess,sys
slot,role,instance,container,root,default=sys.argv[1:7]
def check(p,read):
    meta=read(p/'META.json')
    assert hashlib.sha256(meta).hexdigest()==read(p/'FINGERPRINT').decode().strip(), 'META seal mismatch'
    m=json.loads(meta)
    assert m['slot']==slot and m['role']==role and m['wip_instance']==instance, 'slot identity mismatch'
    src_sums=read(p/'SOURCE_SHA256SUMS')
    assert hashlib.sha256(src_sums).hexdigest()==m['source_manifest_sha256'], 'SOURCE_SHA256SUMS seal mismatch'
    art_sums=read(p/'workspace/.cuteafd-wip/ARTIFACT_SHA256SUMS')
    assert hashlib.sha256(art_sums).hexdigest()==m['artifact_manifest_sha256'], 'workspace/.cuteafd-wip/ARTIFACT_SHA256SUMS seal mismatch'
    try:
        rev_bytes=read(p/'workspace/.cuteafd-source-revision')
    except (OSError,subprocess.SubprocessError):
        rev_bytes=None
    if rev_bytes is not None:
        rev_digest=hashlib.sha256(rev_bytes).hexdigest()
        src_lines=src_sums.decode('utf-8','replace').splitlines()
        if (rev_digest+'  ./.cuteafd-source-revision') in src_lines or (rev_digest+'  .cuteafd-source-revision') in src_lines:
            m['sealed_source_revision']=rev_bytes.decode('utf-8','replace').strip()
        else:
            m['sealed_source_revision_unsealed']=True
    m['seal_sha256']=hashlib.sha256(meta).hexdigest()
    return m
if root=='-':
    found=subprocess.run(['docker','inspect','-f','{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}',container],capture_output=True,text=True)
    root=found.stdout.strip() if found.returncode==0 and found.stdout.strip() else \
        default if default!='-' else str(pathlib.Path.home()/CANONICAL_BUILDS/('wip-'+instance))
host=pathlib.Path(root).expanduser()/'slots'/slot/role
def contents(p):
    art=p/'workspace/.cuteafd-wip'
    packages=sorted(str(d.relative_to(art)) for kind in ('exl3','fp8') if (art/kind).is_dir() for d in (art/kind).iterdir() if d.is_dir())
    audio=pcm_audio=None
    try:
        out=subprocess.run(['nm','-D','--defined-only',str(art/'libcuteafd_native.so')],capture_output=True,text=True,timeout=60)
        if out.returncode==0:
            symbols={line.split()[-1] for line in out.stdout.splitlines() if line.split()}
            audio='cuteafd_audio_required' in symbols
            pcm_audio='cuteafd_pcm_required' in symbols
    except (OSError,subprocess.SubprocessError):
        pass
    variants=sorted(str(lib.parent.relative_to(art)) for pattern in
        ('exl3/*/tp*-rank*/m*/libcuteafd_exl3.so','fp8/*/tp*/libcuteafd_fp8moe.so')
        for lib in art.glob(pattern) if lib.is_file())
    return dict(packages=packages,spark_variants=variants,audio=audio,pcm_audio=pcm_audio,tp_roles=tp_roles(p,art))
def tp_roles(p,art):
    # The V4.1 Spark TP roles this slot attests, verified as run-family.sh's
    # launch_deepseek_v41 verifies them; None when the slot carries no manifest.
    try:
        meta=json.loads((p/'META.json').read_bytes())
        data=(art/'V41_EXPERT_TP_AOT.json').read_bytes()
    except (OSError,ValueError):
        return None
    try:
        assert hashlib.sha256(data).hexdigest()==meta.get('v41_expert_tp_manifest_sha256'),'TP manifest hash mismatch'
        manifest=json.loads(data)
        roles=manifest.get('spark_tp_roles')
        assert manifest.get('schema')==1 and isinstance(roles,list) and all(r in ('tp2','tp3','tp5','tp6','tp7','tp8') for r in roles),'invalid TP roles'
        assert roles==meta.get('spark_tp_roles'),'slot and artifact roles differ'
        lib=hashlib.sha256((art/'libcuteafd_native.so').read_bytes()).hexdigest()
        assert lib==manifest.get('native_library_sha256'),'native library hash mismatch'
        return dict(roles=roles,verified=manifest.get('symbols_verified') is True,nvfp4=manifest.get('nvfp4_spark_tp_roles',[]),error=None)
    except (OSError,ValueError,AssertionError) as error:
        return dict(roles=[],verified=False,nvfp4=[],error=str(error))
try:
    m=check(host,lambda path: path.read_bytes())
    m['seal_source']='host:'+str(host)
    m['contents']=contents(host)
except PermissionError:
    state=subprocess.run(['docker','inspect','-f','{{.State.Running}}',container],capture_output=True,text=True).stdout.strip()
    if state!='true':
        raise
    m=check(pathlib.Path('/wip/slots')/slot/role,lambda path: subprocess.run(['docker','exec',container,'cat',str(path)],check=True,capture_output=True).stdout)
    m['seal_source']='exec:'+container
print(json.dumps(m))
'''.replace('CANONICAL_BUILDS', repr(f'{cuteafd_paths.REMOTE_CACHE_ROOT}/builds'))


def host_root_sources(root, local):
    """Python source for a WIP root as the host running a cleanup or owner-marker
    script sees it, plus the anchor it must lie under with no symlinked component:
    on raptor its configured builds tree (cuteafd_paths.builds_anchor: builds_root,
    or the pre-PeerSwarm legacy builds tree until Phase F), never a directory derived
    from ROOT itself, so a root outside it is refused here; on a Spark or seed the
    same builds-relative path under that host's canonical
    <home>/REMOTE_CACHE_ROOT/builds (where wip.sh puts it, cuteafd_paths.remote_wip_root),
    anchored at its home. The third value is the pre-PeerSwarm legacy root of the
    same name (cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT), read only to recognise and
    retire roots and markers made before the move; some WIP roots' only owner
    markers still sit there on raptor and the Sparks until Council #36 Phase E."""
    if local:
        found = cuteafd_paths.builds_anchor(root)
        if found is None:
            raise ValueError(f'WIP root {root} is not under the configured builds tree {cuteafd_paths.builds_root()}')
        here, base = f'pathlib.Path({str(root)!r})', f'pathlib.Path({str(found[0])!r})'
    else:
        here = f'pathlib.Path({cuteafd_paths.remote_wip_root(root)!r}).expanduser()'
        base = 'pathlib.Path.home()'
    return here, base, f'pathlib.Path.home()/{cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT + "/builds"!r}/{Path(root).name!r}'


def host_cache_source(local):
    """Python source for the cache root on the host running a cleanup script: raptor's
    configured cache_root, else that host's canonical <home>/REMOTE_CACHE_ROOT."""
    if local:
        return f'pathlib.Path({str(cuteafd_paths.cache_root(REPO))!r})'
    return f'pathlib.Path.home()/{cuteafd_paths.REMOTE_CACHE_ROOT!r}'


# Shared by the cleanup and owner-marker scripts (no uppercase template tokens).
ROOT_GUARDS = """
import os,stat
def inside(path,base):
    # PATH lies lexically under BASE and no component below BASE is a symlink.
    try: rel=path.relative_to(base)
    except ValueError: return False
    if not rel.parts or '..' in rel.parts: return False
    cur=base
    for part in rel.parts:
        cur=cur/part
        if cur.is_symlink(): return False
    return True
def require_inside(path,base):
    if not inside(path,base): raise RuntimeError('refusing a path outside '+str(base)+' or through a symlink: '+str(path))
def require_anchor(anchor):
    # A configured builds anchor itself: under the home with no symlinked component
    # below it, else absolute and fully resolved (no symlink anywhere in it).
    if inside(anchor,pathlib.Path.home()) or (anchor.is_absolute() and anchor.resolve()==anchor): return
    raise RuntimeError('refusing builds anchor '+str(anchor)+': it is relative or reached through a symlink')
def proof(path,base):
    # A seal proof file: a regular file (lstat, never a symlink) under BASE, reached
    # through no symlink.
    require_inside(path,base)
    if not stat.S_ISREG(os.lstat(path).st_mode): raise RuntimeError('refusing a seal proof that is not a regular file: '+str(path))
    return path.read_bytes()
def marker(path):
    path=path/'.wip-card-owner.json'
    if path.is_symlink(): raise RuntimeError('refusing marker symlink '+str(path))
    return json.loads(path.read_text()) if path.is_file() else None
def meta_marker(path):
    path=path/'.wip-card-meta.json'
    if path.is_symlink(): raise RuntimeError('refusing meta symlink '+str(path))
    return json.loads(path.read_text()) if path.is_file() else None
def sealed_payload(root,instance):
    # A root whose own marker is missing is ours only if all it holds are slots
    # wip.sh sealed for this instance: every role's META matches its FINGERPRINT
    # and names the instance, slot and role; at least one exists.
    slots_dir=root/'slots'
    if slots_dir.is_symlink() or not slots_dir.is_dir(): return False
    found=False
    for slot_dir in slots_dir.iterdir():
        if slot_dir.is_symlink() or not slot_dir.is_dir(): return False
        for role_dir in slot_dir.iterdir():
            if role_dir.is_symlink(): return False
            if not role_dir.is_dir(): continue  # per-slot records such as seed-host
            if role_dir.name not in ('coordinator','spark-expert'): return False
            try:
                raw=proof(role_dir/'META.json',role_dir)
                if hashlib.sha256(raw).hexdigest()!=proof(role_dir/'FINGERPRINT',role_dir).decode().strip(): return False
                meta=json.loads(raw)
            except (OSError,ValueError,RuntimeError): return False
            if (meta.get('wip_instance'),meta.get('slot'),meta.get('role'))!=(instance,slot_dir.name,role_dir.name): return False
            found=True
    return found
"""


def cleanup_script(arm, task, local=False):
    # Ownership is durable and explicit. Existing WIP arms are never adopted by
    # running cards; only roots created by this task's build helper can be erased.
    # An instance may hold several slots (e.g. gate/pre891/at891/devclone), so a
    # cleanup removes one slot's build root, overlay and registrations, and only
    # tears down the instance once no slot remains on that host. Every path and
    # every ownership proof is checked before any container or file is removed.
    instance, slot = arm['instance'], arm['slot']
    root = arm.get('root', str(cuteafd_paths.builds_root(REPO) / ('wip-' + instance)))
    owner = json.dumps({'task': task, 'instance': instance}, sort_keys=True)
    script = '''import hashlib, json, pathlib, shutil, subprocess, sys
''' + ROOT_GUARDS + '''
home=pathlib.Path.home()
root=ROOT_HERE
root_base=ROOT_BASE
# Cleanup only: a root or owner marker made before the PeerSwarm move.
legacy_root=ROOT_LEGACY
roots=list(dict.fromkeys([root,legacy_root]))
owner=OWNER
instance=INSTANCE
slot=SLOT
names=NAMES
caches=CACHE_HERE
runs=caches/'wip-run'/instance
# Serve overlays staged before the PeerSwarm move (Council #36 Phase E retires them).
legacy_runs=home/LEGACY_HOME_ROOT/'wip-run'/instance
slots=caches/'wip-slots'/instance
overlay=runs/slot
legacy_overlay=legacy_runs/slot
registration=slots/(slot+'.json')
legacy=caches/'wip-slots'/(slot+'.json')
def remaining_slots():
    # Any build slot, runtime overlay or per-instance registration still on
    # this host means the instance root must survive.
    remaining=set()
    for r in existing:
        if (r/'slots').is_dir(): remaining.update(p.name for p in (r/'slots').iterdir())
    for r in (runs,legacy_runs):
        if r.is_dir(): remaining.update(p.name for p in r.iterdir())
    if slots.is_dir(): remaining.update(p.stem for p in slots.glob('*.json'))
    remaining.discard(slot)
    return remaining
# Paths first: raptor's configured builds anchor itself, each root under its base and
# every removable path under the home it belongs to, with no symlinked component
# anywhere below those bases.
if root_base!=home: require_anchor(root_base)
require_inside(root,root_base)
require_inside(legacy_root,home)
require_anchor(caches)
for path in (overlay,registration,legacy): require_inside(path,caches)
require_inside(legacy_overlay,home)
present=subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
residual=[overlay,legacy_overlay,registration]
if legacy.is_file() and json.loads(legacy.read_text()).get('wip_instance')==instance: residual.append(legacy)
existing=[r for r in roots if r.exists()]
if not existing:
    if any(name in present for name in names) or any(p.exists() or p.is_symlink() for p in residual):
        raise RuntimeError('unowned cleanup residue without WIP root '+str(root))
    print('verified absent', root); sys.exit(0)
build_slots=[r/'slots'/slot for r in existing]
for r,build_slot in zip(existing,build_slots): require_inside(build_slot,r)
# Then ownership: every existing root carries this task's marker, except that a
# root wip.sh built before the move may carry it only in the legacy tree, and is
# then ours only if all it holds are slots sealed for this instance.
for r in existing:
    got=marker(r)
    if got is not None and got!=owner: raise RuntimeError('refusing foreign WIP root '+str(r))
    if got is None:
        if not (r==root and r!=legacy_root and marker(legacy_root)==owner):
            raise RuntimeError('refusing unowned WIP root '+str(r))
        if not sealed_payload(r,instance):
            raise RuntimeError('refusing unowned WIP root '+str(r)+': a pre-PeerSwarm marker vouches only for slots sealed for '+instance)
targets=[]
for name in names:
    for ident in subprocess.check_output(['docker','ps','-aq','--filter','name=^'+name+'$'],text=True).split():
        info=json.loads(subprocess.check_output(['docker','inspect',ident],text=True))[0]
        env=info['Config'].get('Env',[])
        mounts=info.get('Mounts',[])
        if 'WIP_INSTANCE='+instance not in env or not any(m['Source'] in {str(r) for r in roots} for m in mounts):
            raise RuntimeError('refusing foreign container '+name)
        targets.append(ident)
ours=[]
for registration_path, shared in [(registration, False),(legacy, True)]:
    if registration_path.exists():
        data=json.loads(registration_path.read_text())
        if data.get('wip_instance')==instance and data.get('slot')==slot: ours.append(registration_path)
        # The legacy slot-name file is shared by every instance using that slot
        # name; another instance's entry there is not ours to remove or refuse.
        elif not shared: raise RuntimeError('refusing foreign registration '+str(registration_path))
# Everything is verified: remove.
for ident in targets:
    subprocess.run(['docker','rm','-f',ident],check=True)
remaining=subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
for name in names:
    if name in remaining: raise RuntimeError('container still present '+name)
for path in (overlay,legacy_overlay):
    if path.exists(): shutil.rmtree(path)
for registration_path in ours: registration_path.unlink()
for build_slot in build_slots:
    if build_slot.exists(): shutil.rmtree(build_slot)
if not remaining_slots():
    # The last slot on this host also releases the instance root.
    for r in existing: shutil.rmtree(r)
for path in [overlay,legacy_overlay,registration,*ours,*build_slots]:
    if path.exists() or path.is_symlink(): raise RuntimeError('cleanup failed '+str(path))
print('verified absent', *existing, overlay)
'''
    here, base, legacy_root = host_root_sources(root, local)
    replacements = {'ROOT_HERE': here, 'ROOT_BASE': base, 'ROOT_LEGACY': legacy_root, 'CACHE_HERE': host_cache_source(local),
                    'LEGACY_HOME_ROOT': repr(cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT), 'OWNER': repr(json.loads(owner)),
                    'NAMES': repr(['cuteafd-coordinator-wip-' + instance, 'cuteafd-spark-expert-wip-' + instance]), 'INSTANCE': repr(instance), 'SLOT': repr(slot)}
    return re.sub(r'\b(ROOT_HERE|ROOT_BASE|ROOT_LEGACY|CACHE_HERE|LEGACY_HOME_ROOT|OWNER|NAMES|INSTANCE|SLOT)\b', lambda m: replacements[m[0]], script)


def recorded_seed(arm):
    """The host wip.sh built ARM's Spark leg on: the seed-host record it writes in the
    WIP root once that leg is sealed, or None (no record, or an invalid one)."""
    if not arm.get('root') or not arm.get('slot'):
        return None
    try:
        host = (Path(arm['root']) / 'slots' / arm['slot'] / 'seed-host').read_text().strip()
    except OSError:
        return None
    return host if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', host) else None


def cleanup_command(arm, task, host):
    """The command that removes this task's slot (and an emptied instance root) on `host`."""
    script = cleanup_script(arm, task, local=host == 'raptor')
    return ['python3', '-c', script] if host == 'raptor' else ['ssh', '-o', 'BatchMode=yes', host, shlex.join(['python3', '-c', script])]


def release_unused_claims(arm, task):
    """After a sealed build, remove the task-owned roots claim_root left on seed
    candidates wip.sh did not build on (#692). Returns the claims still held (a
    host that did not answer), which cleanup then requires."""
    held = []
    for host in arm.get('seed_claims', []):
        if host == arm.get('seed_used'):
            continue
        try:
            print(run(cleanup_command(arm, task, host)).stdout.strip())
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(f'# unused seed claim on {host} kept for cleanup: {error}')
            held.append(host)
    return held


def cleanup(arms, task, dry, seed=None):
    for arm in arms.values():
        if 'wip_instance' in arm or 'release' in arm:
            continue  # External sealed builds and release images are never owned by this task.
        used, claims = arm.get('seed_used'), arm.get('seed_claims')
        hosts = dict.fromkeys(('raptor', *HOSTS, *SEED_HOSTS, *arm.get('seed_candidates', []), *arm.get('cleanup_hosts', []), *([used] if used else []), *([seed] if seed and seed != 'auto' else [])))
        # Every host is swept, but only raptor, the hosts the slot was staged to
        # and the seeds that may hold a root of this task must answer: a Spark the
        # build never staged to (or claimed) holds none of it, so while it is
        # unreachable it is skipped with a note (#682). Those seeds (#692) are the
        # one that compiled it (seed_used) and every candidate claim_root may have
        # marked whose release was not confirmed (seed_claims). A plan from
        # before seed_claims keeps every candidate of a Spark build strict, and
        # one from before staged_hosts keeps every host strict.
        staged = arm.get('staged_hosts')
        if claims is None:
            seeds = [used] if used else arm.get('seed_candidates', []) if arm.get('build_role', 'both') == 'both' else []
        else:
            seeds = [*claims, *([used] if used else [])]
        required = set(hosts) if staged is None else {'raptor', *staged, *seeds, *([seed] if seed and seed != 'auto' else [])}
        for host in hosts:
            cmd = cleanup_command(arm, task, host)
            print(shlex.join(cmd))
            if not dry:
                try:
                    print(run(cmd).stdout.strip())
                except subprocess.CalledProcessError as error:
                    if host in required or error.returncode != 255:
                        raise
                    print(f'# cleanup skips unreachable {host}: this build did not stage to it')
        # Remove this slot's sparknest build area (and prune the emptied
        # instance folder) so multi-slot instances keep sibling archives.
        inst_area = NEST_BUILD_AREA / arm['instance']
        slot_area = inst_area / arm['slot']
        cmd = [
            'bash', '-ec',
            'if [ -e "$1" ] || [ -L "$1" ]; then nest rm -r "$1"; else echo "verified absent $1"; fi\n'
            'if [ -d "$2" ] && [ -z "$(ls -A "$2" 2>/dev/null)" ]; then rmdir "$2" 2>/dev/null || true; fi',
            'nest-area', str(slot_area), str(inst_area),
        ]
        print(shlex.join(cmd))
        if not dry and NEST_BUILD_AREA.parent.is_dir():
            print(run(cmd).stdout.strip())


NEST_BUILD_AREA = Path('/mnt/sparknest/build-cache/wip')


def resolved_card(card, overrides, unsets=()):
    """One effective configuration for scope derivation and package preflight."""
    values = {**config(card['config']), **card['set'], **overrides}
    for key in unsets:
        values.pop(key, None)
    count = int(values.get('SPARK_COUNT', len(card.get('sparks', []))))
    if not 0 <= count <= len(HOSTS):
        raise ValueError('invalid Spark count')
    sparks = [values.get(f'SPARK_{i}_HOST', card['sparks'][i] if i < len(card['sparks']) else HOSTS[i]) for i in range(count)]
    return {**card, 'set': values, 'resolved_values': values, 'sparks': sparks}


def build_scopes(cards):
    env = family_scopes(cards, config)
    kache = cuteafd_paths.cache_root(REPO) / 'tools/x86_64/kache'
    if not kache.is_file():
        print(f'warning: {kache} is missing, so builds run plain; install it with '
              'scripts/build/install-host-kache.sh', file=sys.stderr)
    env.update(CUTEAFD_KACHE_SPARK='1', CUTEAFD_KACHE=str(kache), CARGO_BUILD_JOBS=os.environ.get('CARGO_BUILD_JOBS', '16'), RUST_TEST_THREADS=os.environ.get('RUST_TEST_THREADS', '16'))
    return env


def package_dir(scope):
    """The slot directory (under .cuteafd-wip/) a FAMILY:FORMAT scope ships as
    (scripts/build/build-wip-artifacts.sh), or None for scopes with no package."""
    family, fmt = scope.split(':', 1)
    if fmt == 'fp8' or scope in ('nemochonk_nano:mxfp4', 'nemochonk_flash:mxfp4'):
        return 'fp8/fp8-' + family
    if fmt in ('nvfp4', 'nvfp4a4'):
        return f'fp8/fp8-{family}-nvfp4a4'
    if fmt == 'mxfp8':
        return f'fp8/fp8-{family}-mxfp8'
    if fmt.startswith('exl3-k'):
        return f'exl3/exl3-{family}-{fmt[5:]}'
    return None


def slot_needs(card):
    """What a sealed slot must contain to launch `card`, per role: the expert
    packages its scopes ship (the same derivation --build uses) and, when the
    card places the audio tower, the native audio entry point."""
    scopes = build_scopes([card])
    coordinator = {package_dir(s) for s in scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'].split(';') if s} - {None}
    spark = {package_dir(s) for s in scopes['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';') if s} - {None}
    values = card['resolved_values'] if 'resolved_values' in card else {**config(card['config']), **card.get('set', {})}
    if int(values.get('SPARK_COUNT', len(card.get('sparks', [])))) == 0:
        spark = set()
    return dict(coordinator=sorted(coordinator), spark=sorted(spark),
                audio=scopes.get('CUTEAFD_WIP_AUDIO_AOT') == 'ON', **v41_tp_role(card, values))


def v41_tp_role(card, values):
    """The SM121 expert role a DeepSeek V4.1 card's Spark TP requires, as the
    planner names it (`artifact_requirements.spark_tp_role`): a native non-EXL3
    count other than 0 and 4 (TP = count). TP4 is the built-in default role.
    NVFP4 checkpoints need the role's NVFP4 exports too."""
    if card.get('family') != 'deepseek_v41':
        return dict(tp_role=None, nvfp4=False)
    count = int(values.get('SPARK_COUNT', len(card.get('sparks', []))))
    role = f'tp{count}' if 2 <= count <= 8 and count != 4 else None
    return dict(tp_role=role, nvfp4=checkpoint_is_nvfp4(values))


def checkpoint_is_nvfp4(values):
    """Whether the card's checkpoint ships NVFP4 routed experts (its own
    config.json's moe_quant_algo, as the launcher reads it)."""
    model = values.get('MODEL_ID', 'deepseek-ai/DeepSeek-V4.1-Flash-1017')
    hub = Path(os.environ.get('HF_HOME', Path.home() / '.cache/huggingface')) / 'hub' / ('models--' + model.replace('/', '--'))
    revision = values.get('MODEL_REVISION') or ((hub / 'refs/main').read_text().strip() if (hub / 'refs/main').is_file() else '')
    try:
        quant = json.loads((hub / 'snapshots' / revision / 'config.json').read_text()).get('quantization_config') or {}
        return quant.get('moe_quant_algo') == 'NVFP4'
    except (OSError, ValueError):
        return 'nvfp4' in model.lower()


def toolchain_hash(revision):
    """The dev toolchain identity of `revision` (scripts/build/dev-toolchain.py
    over that revision's own files), so a build runs in its pinned dev image."""
    def read_blob(name):
        shown = subprocess.run(['git', '-C', str(REPO), 'show', f'{revision}:{name}'], capture_output=True, timeout=120)
        if shown.returncode:
            raise ValueError(f'cannot read {name} at {revision}: ' + shown.stderr.decode(errors='replace').strip())
        return shown.stdout

    script = 'scripts/build/dev-toolchain.py'
    source = read_blob(script)
    # Older revisions predate the shared INPUTS declaration. Never execute a
    # historical toolchain script just to discover its inputs.
    inputs = ('docker/Dockerfile.dev', 'docker/entrypoint.sh', 'scripts/build/install-dev-cache-tools.sh', script)
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'INPUTS' for target in node.targets):
            inputs = ast.literal_eval(node.value)
            break
    if not isinstance(inputs, tuple) or not inputs or not all(isinstance(name, str) for name in inputs):
        raise ValueError(f'invalid toolchain INPUTS at {revision}')
    digest = hashlib.sha256()
    for name in inputs:
        blob = source if name == script else read_blob(name)
        digest.update(name.encode() + b'\0' + blob + b'\0')
    return digest.hexdigest()[:16]


# Omit serving-only keys and let --seed control placement for each build arm.
BUILD_DROP = {'SPARK_HOSTS', 'WIP_BUILD_SEED', 'BENCH_SIMULATED', 'BENCH_HARDWARE_CLASS', 'BENCH_EXPECT_GLM_RING',
              'API_KEY_FILE', 'INSTANCE',
              'WIP_INSTANCE', 'WIP_ROOT', 'ADDR', 'EXPERT_PORT', 'PROFILE', 'PROFILE_DIR', 'SPECULATION_TRACE',
              'PROFILE_NCU_KERNEL', 'PROFILE_NCU_COUNT', 'PROFILE_NCU_SET', 'PROFILE_NSYS_GPU_METRICS', 'PROFILE_NSYS_ROOT',
              'PROFILE_NCU_SKIP', 'PROFILE_SPARK', 'PROFILE_SPARK_RANKS', 'PROFILE_SPARK_NCU_KERNEL', 'PROFILE_SPARK_NCU_COUNT',
              'PROFILE_SPARK_NCU_SET', 'PROFILE_SPARK_NCU_SKIP', 'PROFILE_SPARK_NSYS_GPU_METRICS',
              'PROFILE_EXPERT_INPUT_SAMPLE', 'PROFILE_EXPERT_ROUTE_WEIGHTS', 'COORDINATOR_DOCKER_INFERENCE', 'SPARK_EXPERT_DOCKER_INFERENCE'}


def build_lock_mode(revision):
    text = run(['git', '-C', str(REPO), 'show', revision + ':wip.sh']).stdout
    native = run(['git', '-C', str(REPO), 'show', revision + ':scripts/build/build-wip-artifacts.sh']).stdout
    # CPU-export sources run all AOT exports on CPU without GPU export locks.
    if 'CUTEAFD_WIP_EXPORT_LOCKS' not in text and 'CUDA_VISIBLE_DEVICES=' in text:
        return 'cpu-export'
    # Historical native-phase sources lock only their GPU export phase.
    if 'CUTEAFD_WIP_EXPORT_LOCKS' in text and ('wip_capped_export()' in text or 'CUTEAFD_WIP_HOST_EXPORT_TURN' in text or 'CUTEAFD_WIP_EXPORT_LOCK_FILES' in native):
        return 'native-phase'
    return 'legacy-full-build'


def build_slot_capable(revision):
    """Whether `revision`'s wip.sh takes a build slot around Cargo itself (CUTEAFD_WIP_BUILD_SLOT)."""
    shown = subprocess.run(['git', '-C', str(REPO), 'show', revision + ':wip.sh'], capture_output=True, text=True, timeout=120)
    return shown.returncode == 0 and 'CUTEAFD_WIP_BUILD_SLOT' in shown.stdout


def seed_option_capable(revision):
    """Whether `revision`'s wip.sh takes its build seed from WIP_SEED_HOST. An older
    one builds on SPARK_0_HOST, so its staging config must lead with the seed."""
    shown = subprocess.run(['git', '-C', str(REPO), 'show', revision + ':wip.sh'], capture_output=True, text=True, timeout=120)
    return shown.returncode == 0 and 'WIP_SEED_HOST' in shown.stdout


def auto_name_capable(revision, source=None):
    """Whether `revision`'s wip.sh accepts --auto-name and --result-json."""
    if source is not None:
        wip_path = Path(source) / 'wip.sh'
        if wip_path.is_file():
            text = wip_path.read_text(encoding='utf-8', errors='replace')
            return '--auto-name' in text and '--result-json' in text
    shown = subprocess.run(['git', '-C', str(REPO), 'show', revision + ':wip.sh'], capture_output=True, text=True, timeout=120)
    return shown.returncode == 0 and '--auto-name' in shown.stdout and '--result-json' in shown.stdout


def staging_hosts(union, seed, separate):
    """The Spark hosts a staging config lists. With a separate seed (WIP_SEED_HOST)
    they are only the serving union (release-common.sh admits every SPARK_COUNT in
    0..8 since 20ea95c919); a seed outside the pool (kakapo) is never named. A
    legacy wip.sh builds on SPARK_0_HOST, so there the seed leads and unsupported
    rank counts are filled to six for pre-20ea95c919 config validation (2/3/4/6)."""
    if separate:
        return [h for h in HOSTS if h in union]
    hosts = [seed, *[h for h in HOSTS if h in union and h != seed]]
    spare = [h for h in HOSTS if h not in hosts]
    # Legacy config validation admitted 2/3/4/6 ranks, not arbitrary staging unions.
    return hosts if len(hosts) in (2, 3, 4, 6) else hosts + spare[:6 - len(hosts)]


def lan_seeds_known(revision):
    """The LAN-only seeds `revision`'s tooling knows: its release_lan_seed_hosts, or
    kakapo alone before that set existed (such a wip.sh neither balances nor
    detects cassowary's down RoCE ports)."""
    shown = subprocess.run(['git', '-C', str(REPO), 'show', revision + ':scripts/lib/release-common.sh'],
                           capture_output=True, text=True, timeout=120)
    found = re.search(r'^release_lan_seed_hosts=\(([^)]*)\)', shown.stdout, re.M) if shown.returncode == 0 else None
    return tuple(found[1].split()) if found else ('kakapo',)


def counted_seed_capable(revision):
    """Build arms can target older commits whose auto pool was LAN-only."""
    shown = subprocess.run(['git', '-C', str(REPO), 'show', revision + ':wip.sh'],
                           capture_output=True, text=True, timeout=120)
    return shown.returncode == 0 and '--locks sparks:1' in shown.stdout


def resolve_seed(seed, revision, separate):
    """(seed wip.sh starts from, whether it is a placement request, hosts it may build
    on). None leaves placement to wip.sh's counted fabric grant. Older arms
    still need the LAN preference and a different cleanup inventory."""
    if seed == 'auto' and separate and counted_seed_capable(revision):
        return None, False, HOSTS
    known = lan_seeds_known(revision)
    if seed == 'auto':
        return 'kakapo', False, (*known, 'rhea', 'moa') if separate else ('kakapo',)
    if seed in SEED_HOSTS and seed not in known:
        raise ValueError(f'{revision} predates the LAN-only seed {seed}; use --seed auto, '
                         f'{", ".join(known)}, rhea or moa for this arm')
    return seed, True, (seed,)


def seed_env(arm, seed, dry):
    """wip.sh's seed parameters for a Spark build: WIP_SEED_HOST, plus the bulk
    transfer address of a named seed off the RoCE fabric (an automatic one is
    resolved by wip.sh after it balances). Legacy wip.sh reads neither."""
    if seed is None or not arm.get('seed_separate') or arm.get('build_role') != 'both':
        return {}
    if seed in HOSTS or not arm.get('seed_explicit', True):
        return dict(WIP_SEED_HOST=seed)
    return dict(WIP_SEED_HOST=seed, WIP_SEED_ADDR=seed_lanes(seed, dry)[0])


def seed_lanes(seed, dry):
    """LANE_A/LANE_B of a build seed. A pool Spark has its RoCE rails; an
    out-of-pool seed without RoCE uses its directly attached LAN address
    (scripts/build/seed-transfer.py), which wip.sh uses for every bulk transfer
    (WIP_SEED_ADDR; never a SPARK_* key)."""
    if seed in HOSTS:
        idx = HOSTS.index(seed) + 1
        return f'10.55.0.{idx}', f'10.55.1.{idx}'
    if dry:
        return '0.0.0.0', '0.0.0.0'
    addr = run([sys.executable, str(REPO / 'scripts/build/seed-transfer.py'), 'lan-addr', seed]).stdout.strip()
    return addr, addr


def resolve_builds(items):
    """Pins every --build ARM=REV to a commit once, before any build runs: a symbolic
    ref that moves during hours of builds must not disagree with the revision that was
    built or with the launcher checkout the launcher phase checks it against (#315)."""
    builds = {}
    for item in items:
        name, revision = item.split('=', 1)
        if name in builds:
            raise ValueError('duplicate --build arm ' + name)
        builds[name] = run(['git', '-C', str(REPO), 'rev-parse', revision + '^{commit}']).stdout.strip()
    return builds


class _SameOwnerForeignRoot(ValueError):
    """Remote host holds a prior task/commit WIP root belonging to the same `(owner, item_id)` or task."""

    def __init__(self, host, foreign_task, message, claimed_hosts=(), reason=None):
        super().__init__(message)
        self.host = host
        self.foreign_task = foreign_task
        self.claimed_hosts = tuple(claimed_hosts)
        self.reason = reason or f'prior task {foreign_task} (same owner/item)'


def verify_built_slot_revision(arm, revision, hosts):
    """Verify `.cuteafd-source-revision == revision` on coordinator and every staged Spark host."""
    problems = []
    for host in hosts:
        meta = json.loads(slot_check(arm, host))
        sealed_rev = meta.get('sealed_source_revision')
        if meta.get('sealed_source_revision_unsealed') or sealed_rev != revision:
            problems.append(
                f"{host}: built slot {arm['instance']}:{arm['slot']} sealed source revision "
                f"{sealed_rev!r} does not match expected {revision!r}"
            )
    if problems:
        raise ValueError('; '.join(problems))


def owner_marker_script(
    root,
    task,
    instance,
    slot,
    revision,
    local=False,
    *,
    owner=None,
    item_id=None,
    requested_instance=None,
    requested_slot=None,
):
    # A direct WIP retry may predate the cards owner marker. Adopt only a single
    # slot whose seals, identity and frozen source all match this build task.
    # The marker goes in the root wip.sh builds on this host (host_root_sources).
    # A claim made before the PeerSwarm move, whose marker went to the legacy
    # tree, still proves this task's ownership of a root that is empty or holds
    # only slots sealed for this instance; the legacy tree is never written.
    here, base, legacy_root = host_root_sources(root, local)
    meta = {'schema': 1, 'task': task, 'instance': instance, 'slot': slot, 'revision': revision}
    if owner:
        meta['owner'] = owner
    if item_id is not None:
        meta['item_id'] = int(item_id)
    if requested_instance:
        meta['requested_instance'] = requested_instance
    if requested_slot:
        meta['requested_slot'] = requested_slot
    return """import hashlib,json,pathlib,tempfile
""" + ROOT_GUARDS + """
p=ROOT_HERE
legacy=ROOT_LEGACY
anchor=ROOT_BASE
if anchor!=pathlib.Path.home(): require_anchor(anchor)
require_inside(p,anchor)
require_inside(legacy,pathlib.Path.home())
p.mkdir(parents=True,exist_ok=True)
m=p/'.wip-card-owner.json'
owner=OWNER
meta_new=META_NEW
def foreign_hint(base_dir):
    try:
        em=meta_marker(base_dir)
    except Exception:
        return ''
    if not isinstance(em,dict): return ''
    parts=[]
    if isinstance(em.get('owner'),str) and em['owner'].strip(): parts.append('owner='+em['owner'].strip())
    if isinstance(em.get('item_id'),int) and not isinstance(em.get('item_id'),bool) and em['item_id']>0: parts.append('item_id='+str(em['item_id']))
    return (' '+' '.join(parts)) if parts else ''
got=marker(p)
if got is not None:
    assert got==owner, 'foreign WIP owner task='+str(got.get('task') if isinstance(got,dict) else got)+foreign_hint(p)
    em=meta_marker(p)
    if isinstance(em,dict):
        if meta_new.get('owner') and em.get('owner') and em.get('owner')!=meta_new.get('owner'):
            assert False, 'foreign WIP owner task='+str(got.get('task'))+foreign_hint(p)
        if meta_new.get('item_id') is not None and em.get('item_id') is not None and em.get('item_id')!=meta_new.get('item_id'):
            assert False, 'foreign WIP owner task='+str(got.get('task'))+foreign_hint(p)
    sd=p/'slots'/SLOT
    if sd.is_symlink(): raise RuntimeError('refusing slot symlink '+str(sd))
    if sd.is_dir():
        for role_name in ('coordinator','spark-expert'):
            rd=sd/role_name
            if not (rd/'META.json').exists(): continue
            rev_path=rd/'workspace'/'.cuteafd-source-revision'
            existing_rev=proof(rev_path,p).decode().strip() if rev_path.exists() else '<missing>'
            assert existing_rev==REVISION, 'sealed WIP slot revision mismatch existing='+existing_rev+' requested='+REVISION+foreign_hint(p)
elif legacy!=p and marker(legacy) is not None:
    old=marker(legacy)
    assert old==owner, 'foreign WIP owner (pre-PeerSwarm marker) task='+str(old.get('task') if isinstance(old,dict) else old)+foreign_hint(legacy)
    assert not any(p.iterdir()) or sealed_payload(p,INSTANCE), 'a pre-PeerSwarm marker vouches only for slots sealed for this instance'
elif any(p.iterdir()):
    slots=p/'slots'
    assert slots.is_dir() and {d.name for d in slots.iterdir()}=={SLOT}, 'unowned slot set'
    roles=list((slots/SLOT).iterdir())
    assert roles, 'no sealed roles'
    for d in roles:
        assert d.name in ('coordinator','spark-expert') and inside(d,p), 'invalid role'
        raw=proof(d/'META.json',d)
        assert hashlib.sha256(raw).hexdigest()==proof(d/'FINGERPRINT',d).decode().strip(), 'META seal mismatch'
        meta=json.loads(raw)
        assert (meta['slot'],meta['role'],meta['wip_instance'])==(SLOT,d.name,INSTANCE), 'slot identity mismatch'
        for relative,key in [('SOURCE_SHA256SUMS','source_manifest_sha256'),('workspace/.cuteafd-wip/ARTIFACT_SHA256SUMS','artifact_manifest_sha256')]:
            assert hashlib.sha256(proof(d/relative,d)).hexdigest()==meta[key], 'manifest seal mismatch'
        revision_bytes=proof(d/'workspace/.cuteafd-source-revision',d)
        assert revision_bytes.decode().strip()==REVISION, 'source revision mismatch'
        assert hashlib.sha256(revision_bytes).hexdigest()+'  ./.cuteafd-source-revision' in proof(d/'SOURCE_SHA256SUMS',d).decode().splitlines(), 'unsealed source revision'
m.write_text(json.dumps(owner))
mp=p/'.wip-card-meta.json'
if mp.is_symlink(): raise RuntimeError('refusing meta symlink '+str(mp))
fd,tmp_name=tempfile.mkstemp(prefix='.wip-card-meta.',dir=p)
try:
    with os.fdopen(fd,'w') as fh:
        json.dump(meta_new,fh,sort_keys=True)
    os.replace(tmp_name,mp)
except BaseException:
    pathlib.Path(tmp_name).unlink(missing_ok=True)
    raise
""".replace('ROOT_HERE', here).replace('ROOT_BASE', base).replace('ROOT_LEGACY', legacy_root).replace('OWNER', repr(dict(task=task, instance=instance))).replace('META_NEW', repr(meta)).replace('SLOT', repr(slot)).replace('INSTANCE', repr(instance)).replace('REVISION', repr(revision))


def inline_check_error(error, host, what, instance=None):
    """A failed inline python check as a short error: the child's last stderr
    lines, never the whole script. A foreign owner marker names the instance, the
    owning task and the remedy."""
    stderr = (error.stderr or '').strip()
    foreign = re.search(r'^AssertionError: foreign WIP owner[^\n]*?task=(\S+)', stderr, re.M)
    if foreign:
        return ValueError(f'{host}: WIP root wip-{instance} is owned by task {foreign.group(1)}; use a fresh instance name '
                          '(--instance or the kit\'s instance setting); do not edit or remove another task\'s marker')
    tail = ' | '.join(stderr.splitlines()[-3:]) or f'exit status {error.returncode}'
    return ValueError(f'{host}: {what} check failed: {tail}')


def _parse_foreign_owner_hint(stderr):
    """Extract `(task, owner, item_id)` from an `owner_marker_script` foreign WIP owner stderr line."""
    match = re.search(r'^AssertionError: foreign WIP owner[^\n]*?task=(\S+)(.*)$', stderr or '', re.M)
    if not match:
        return None
    foreign_task = match.group(1)
    rest = match.group(2)
    owner_m = re.search(r'\bowner=(\S+)', rest)
    item_m = re.search(r'\bitem_id=(\d+)\b', rest)
    return (
        foreign_task,
        owner_m.group(1) if owner_m else None,
        int(item_m.group(1)) if item_m else None,
    )


def _parse_sealed_revision_mismatch_hint(stderr):
    """Extract `(existing_rev, requested_rev, owner, item_id)` from a sealed-revision mismatch stderr line."""
    match = re.search(
        r'^AssertionError: sealed WIP slot revision mismatch existing=(\S+) requested=(\S+)(.*)$',
        stderr or '',
        re.M,
    )
    if not match:
        return None
    existing_rev, requested_rev, rest = match.group(1), match.group(2), match.group(3)
    owner_m = re.search(r'\bowner=(\S+)', rest)
    item_m = re.search(r'\bitem_id=(\d+)\b', rest)
    return (
        existing_rev,
        requested_rev,
        owner_m.group(1) if owner_m else None,
        int(item_m.group(1)) if item_m else None,
    )


def claim_root(
    root,
    task,
    arm,
    revision,
    seed_candidates,
    staged,
    dry=False,
    *,
    owner=None,
    item_id=None,
):
    """Write this task's owner marker before any build work touches the root: on
    raptor and, for a both-role build, every host the slot is staged to
    (`staged`, the staging config's Spark ranks) plus any seed that may compile
    it. A coordinator-only export claims raptor alone. An unreachable automatic
    seed outside the staging union is optional here. Return only confirmed
    claims so wip.sh can reject an unclaimed winner before setup. Any other
    failure, including an unreachable staged host, stops the build. Claiming
    first keeps a root that a failed or interrupted run
    leaves behind owned by this task, so a later --resume never has to adopt an
    unowned root."""
    seed_hosts = [h for h in seed_candidates if h not in staged]
    hosts = tuple(dict.fromkeys(('raptor', *staged, *seed_hosts))) if arm['build_role'] == 'both' else ('raptor',)
    unused = [h for h in HOSTS if h not in hosts]
    if arm['build_role'] == 'both' and unused:
        print(f"# owner marker skips Sparks this build does not stage to: {','.join(unused)}")
    claimed_hosts = []
    for host in hosts:
        if dry:
            continue
        marker = owner_marker_script(
            root, task, arm['instance'], arm['slot'], revision, local=host == 'raptor',
            owner=owner, item_id=item_id,
            requested_instance=arm.get('requested_instance'),
            requested_slot=arm.get('requested_slot'),
        )
        command = ['python3', '-c', marker]
        try:
            run(command if host == 'raptor' else ['ssh', '-o', 'BatchMode=yes', host, shlex.join(command)])
            claimed_hosts.append(host)
        except subprocess.CalledProcessError as error:
            # An unreachable non-staged candidate does not block other grants.
            if arm['seed_explicit'] or host not in seed_hosts or error.returncode != 255:
                if host != 'raptor':
                    if owner and item_id is not None:
                        hint = _parse_foreign_owner_hint(error.stderr or '')
                        if hint and hint[1] == owner and hint[2] == item_id:
                            err = inline_check_error(error, host, 'owner marker', arm['instance'])
                            raise _SameOwnerForeignRoot(host, hint[0], str(err), claimed_hosts=claimed_hosts) from None
                    rev_hint = _parse_sealed_revision_mismatch_hint(error.stderr or '')
                    if rev_hint and rev_hint[0] != '<missing>':
                        err = inline_check_error(error, host, 'owner marker', arm['instance'])
                        raise _SameOwnerForeignRoot(
                            host,
                            task,
                            str(err),
                            claimed_hosts=claimed_hosts,
                            reason=f'sealed at {rev_hint[0][:12]}, not {revision[:12]}',
                        ) from None
                raise inline_check_error(error, host, 'owner marker', arm['instance']) from None
            print(f'# build seed {host} unreachable; ownership unconfirmed')
    return claimed_hosts


def resolve_build_source(task, name, revision, *, dry=False):
    """Resolve the source checkout directory for `--build name=revision` under `task`.

    Uses commit-derived `<builds>/<task>/source-<name>-<rev12>` so a new commit
    under the same `--task` never collides with an earlier commit's checkout.
    Reuses a pre-existing legacy `<builds>/<task>/source-<name>` when it is
    already a clean checkout of the exact target `revision`.
    """
    task_dir = cuteafd_paths.builds_root(REPO) / task
    legacy = task_dir / ('source-' + name)
    if not legacy.is_symlink() and (legacy / '.git').exists():
        try:
            head = run(['git', '-C', str(legacy), 'rev-parse', 'HEAD']).stdout.strip()
            dirty = run(['git', '-C', str(legacy), 'status', '--porcelain', '--untracked-files=no']).stdout.strip()
        except (subprocess.SubprocessError, OSError):
            head, dirty = None, 'error'
        if head == revision and not dirty and not submodule_problems(legacy):
            return legacy, 'reuse-legacy'
    source = task_dir / wip_slot_lifecycle.source_checkout_name(name, revision)
    if source.is_symlink():
        raise ValueError(f'refusing symlink source checkout: {source}')
    if (source / '.git').exists():
        head = run(['git', '-C', str(source), 'rev-parse', 'HEAD']).stdout.strip()
        dirty = run(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no']).stdout.strip()
        if head != revision or dirty:
            raise ValueError(f'{source} holds {head[:12]}{" (dirty)" if dirty else ""}, not {revision}; remove it or use a new --task')
        sub_problems = submodule_problems(source)
        if sub_problems:
            raise ValueError(
                f'{source} is an incomplete checkout at {revision[:12]} '
                f'({"; ".join(sub_problems)}); remove it or use a new --task'
            )
        return source, 'reuse-commit'
    if source.exists():
        raise ValueError(f'{source} exists but is not a git checkout; remove it or use a new --task')
    return source, 'checkout-commit'


def _build_cache_root(builds_dir):
    return builds_dir.parent if builds_dir.name == 'builds' else cuteafd_paths.cache_root(REPO)


def _matrix_entry_wip_slot(entry):
    run_args = entry.get('run_args') or []
    for idx, tok in enumerate(run_args):
        if tok == '--wip' and idx + 1 < len(run_args):
            return run_args[idx + 1]
    return None


STATE_LOCK_NAME = '.wip-cards.lock'


def default_state_dir(task, builds, *, auto_name=False, builds_dir=None):
    """Default `<state>` directory: `builds/<task>/<sha8>` when `--auto-name` is set with `--build`."""
    root = builds_dir if builds_dir is not None else cuteafd_paths.builds_root(REPO)
    base = root / task
    if not auto_name or not builds:
        return base
    revs = sorted(set(builds.values()))
    if len(revs) == 1:
        tag = wip_slot_lifecycle.commit_tag(revs[0])
    else:
        spec = '\n'.join(f'{name}={builds[name]}' for name in sorted(builds))
        tag = hashlib.sha256(spec.encode('utf-8')).hexdigest()[:wip_slot_lifecycle.COMMIT_SUFFIX_LEN]
    return base / tag


@contextlib.contextmanager
def state_folder_lock(state, *, task=None, arms=None, argv=None):
    """Hold a non-blocking exclusive `fcntl.flock` on `<state>/.wip-cards.lock` for a live run."""
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    lock_path = state / STATE_LOCK_NAME
    if lock_path.is_symlink():
        raise ValueError(f'refusing symlink state lock: {lock_path}')
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder_info = ''
            try:
                raw = lock_path.read_text(encoding='utf-8', errors='replace').strip()
                if raw:
                    try:
                        meta = json.loads(raw)
                        if isinstance(meta, dict):
                            parts = []
                            if meta.get('pid'):
                                parts.append(f"pid={meta['pid']}")
                            if meta.get('task'):
                                parts.append(f"task={meta['task']}")
                            if isinstance(meta.get('arms'), dict) and meta['arms']:
                                arm_desc = ', '.join(
                                    f"{k}={v.get('wip_instance', v.get('instance'))}:{v.get('slot') or v.get('release')}"
                                    for k, v in sorted(meta['arms'].items())
                                    if isinstance(v, dict)
                                )
                                if arm_desc:
                                    parts.append(f'arms=[{arm_desc}]')
                            if meta.get('command'):
                                parts.append(f"cmd={meta['command']}")
                            holder_info = '; '.join(parts)
                    except ValueError:
                        holder_info = raw[:200]
            except OSError:
                pass
            detail = f' ({holder_info})' if holder_info else ''
            raise ValueError(
                f'{state} is already locked by another live wip-cards run{detail}; '
                'use a fresh --state or --task, or wait for the active run to finish'
            ) from None
        holder = {
            'pid': os.getpid(),
            'host': socket.gethostname(),
            'task': task,
            'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'arms': {
                k: {
                    kk: vv for kk, vv in v.items()
                    if kk in ('instance', 'wip_instance', 'slot', 'release', 'requested_instance', 'requested_slot')
                }
                for k, v in (arms or {}).items()
                if isinstance(v, dict)
            },
            'command': shlex.join(argv if argv is not None else sys.argv),
        }
        payload = (json.dumps(holder, indent=2, sort_keys=True) + '\n').encode('utf-8')
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload)
        os.fsync(fd)
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def _arm_target_id(arm):
    if not isinstance(arm, dict):
        return None
    if arm.get('release') is not None:
        return ('release', arm.get('instance'), arm.get('release'))
    return ('wip', arm.get('wip_instance', arm.get('instance')), arm.get('slot'))


def _arm_display_target(arm):
    if not isinstance(arm, dict):
        return '<unknown>'
    if arm.get('release') is not None:
        return f"{arm.get('instance')}:{arm.get('release')} (release)"
    return f"{arm.get('wip_instance', arm.get('instance'))}:{arm.get('slot')}"


def _save_build_plan(state, task, arms, *, resume=False):
    jobs_list = []
    if resume and (state / 'plan.json').is_file():
        try:
            prev = json.loads((state / 'plan.json').read_text(encoding='utf-8'))
            if isinstance(prev, dict) and isinstance(prev.get('jobs'), list):
                jobs_list = prev['jobs']
        except (OSError, ValueError):
            pass
    save(state / 'plan.json', {'task': task, 'arms': arms, 'jobs': jobs_list})


def check_state_folder_conflicts(
    state,
    builds,
    arms,
    *,
    resume=False,
    build_only=False,
    builds_dir=None,
):
    """Refuse to overwrite a state folder holding another revision's or slot's plan/job/matrix/build files."""
    if not state.is_dir():
        return
    resolved_builds_dir = builds_dir if builds_dir is not None else cuteafd_paths.builds_root(REPO)
    cache_root = _build_cache_root(resolved_builds_dir)

    allowed_per_arm = {}
    allowed_wip_pairs = set()
    for arm_name, arm in arms.items():
        if not isinstance(arm, dict) or 'release' in arm:
            continue
        cur_pair = (arm.get('wip_instance', arm.get('instance')), arm.get('slot'))
        req_pair = (
            arm.get('wip_instance', arm.get('requested_instance', arm.get('instance'))),
            arm.get('requested_slot', arm.get('slot')),
        )
        pairs = {cur_pair}
        if resume and arm_name in builds:
            pairs.add(req_pair)
            target_rev = builds[arm_name]
            try:
                derived_inst = wip_slot_lifecycle.commit_scoped_instance(req_pair[0], target_rev)
                derived_slot = wip_slot_lifecycle.commit_scoped_slot(req_pair[1], target_rev)
                pairs.add((derived_inst, derived_slot))
            except ValueError:
                pass
        allowed_per_arm[arm_name] = pairs
        allowed_wip_pairs.update(pairs)

    plan_path = state / 'plan.json'
    if plan_path.is_file():
        try:
            recorded = json.loads(plan_path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError(f'{plan_path} is unreadable or malformed: {error}') from None
        if isinstance(recorded, dict):
            has_jobs = bool(recorded.get('jobs'))
            if build_only and has_jobs:
                raise ValueError(
                    f'{state} already holds a serving plan.json with {len(recorded["jobs"])} job(s); '
                    'refusing --build-only in the same state folder (pass a fresh --state or --task)'
                )
            # A build-only plan.json (no serving jobs) can be replaced cleanly.
            if has_jobs:
                rec_arms = recorded.get('arms') or {}
                if isinstance(rec_arms, dict) and rec_arms:
                    extra_rec = sorted(set(rec_arms) - set(arms))
                    if extra_rec:
                        raise ValueError(
                            f'{state} already holds plan.json jobs for arm(s) {", ".join(extra_rec)} '
                            'not in this run; pass a fresh --state or --task'
                        )
                    for arm_name, cur in arms.items():
                        rec_arm = rec_arms.get(arm_name)
                        if not isinstance(rec_arm, dict):
                            continue
                        rec_rev = rec_arm.get('build_revision') or rec_arm.get('repo_commit')
                        if arm_name in builds:
                            target_rev = builds[arm_name]
                            if rec_rev and rec_rev != target_rev:
                                raise ValueError(
                                    f'{state} already holds plan.json for arm {arm_name} at revision {rec_rev[:12]}, '
                                    f'not {target_rev[:12]}; refusing to overwrite an earlier run (pass a fresh --state or --task)'
                                )
                        rec_id = _arm_target_id(rec_arm)
                        cur_id = _arm_target_id(cur)
                        cur_pair = (cur.get('instance'), cur.get('slot'))
                        rec_req_pair = (rec_arm.get('requested_instance'), rec_arm.get('requested_slot'))
                        same_rev_resume = bool(
                            resume and arm_name in builds and rec_rev == builds[arm_name]
                            and cur_pair == rec_req_pair
                        )
                        if same_rev_resume and 'release' not in rec_arm:
                            pair = (rec_arm.get('wip_instance', rec_arm.get('instance')), rec_arm.get('slot'))
                            allowed_per_arm.setdefault(arm_name, set()).add(pair)
                            allowed_wip_pairs.add(pair)
                        if rec_id != cur_id and not same_rev_resume:
                            raise ValueError(
                                f'{state} already holds plan.json jobs for arm {arm_name} on '
                                f'{_arm_display_target(rec_arm)}, not {_arm_display_target(cur)}; '
                                'pass a fresh --state or --task'
                            )
                for rec_job in recorded.get('jobs') or ():
                    if not isinstance(rec_job, dict):
                        continue
                    j_arm = rec_job.get('arm')
                    j_commit = (rec_job.get('launcher') or {}).get('commit')
                    if j_arm in builds and j_commit and j_commit != builds[j_arm]:
                        raise ValueError(
                            f'{state} already holds plan.json job for arm {j_arm} at revision {j_commit[:12]}, '
                            f'not {builds[j_arm][:12]}; pass a fresh --state or --task'
                        )

    for bpath in sorted(state.glob('build-*.json')):
        if bpath.is_symlink() or not bpath.is_file():
            continue
        arm_name = bpath.stem.removeprefix('build-')
        if arm_name not in builds:
            continue
        try:
            rec = json.loads(bpath.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError(f'{bpath} is unreadable or malformed: {error}') from None
        rec_rev = rec.get('revision') if isinstance(rec, dict) else None
        if rec_rev and rec_rev != builds[arm_name]:
            raise ValueError(
                f'{state} already holds {bpath.name} at revision {rec_rev[:12]}, '
                f'not {builds[arm_name][:12]}; refusing to overwrite an earlier build (pass a fresh --state or --task)'
            )

    for jpath in sorted(state.glob('*/job.json')):
        if jpath.is_symlink() or not jpath.is_file():
            continue
        try:
            rec = json.loads(jpath.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError(f'{jpath} is unreadable or malformed: {error}') from None
        if not isinstance(rec, dict):
            continue
        j_arm = rec.get('arm')
        j_commit = (rec.get('launcher') or {}).get('commit')
        if j_arm in builds and j_commit and j_commit != builds[j_arm]:
            raise ValueError(
                f'{state} already holds {jpath.parent.name}/job.json for arm {j_arm} at revision {j_commit[:12]}, '
                f'not {builds[j_arm][:12]}; refusing to overwrite an earlier run (pass a fresh --state or --task)'
            )
        if j_arm is not None and j_arm not in arms and not resume:
            raise ValueError(
                f'{state} already holds {jpath.parent.name}/job.json for arm {j_arm}, which is not in this run; '
                'pass a fresh --state or --task'
            )
        entry = rec.get('entry')
        if isinstance(entry, dict) and j_arm in arms:
            cur = arms[j_arm]
            entry_set = entry.get('set') or {}
            entry_inst = entry_set.get('WIP_INSTANCE')
            entry_slot = _matrix_entry_wip_slot(entry)
            if (entry_inst or entry_slot) and 'release' not in cur:
                if (entry_inst, entry_slot) not in allowed_per_arm.get(j_arm, set()):
                    raise ValueError(
                        f'{state} already holds {jpath.parent.name}/job.json for arm {j_arm} targeting '
                        f'{entry_inst}:{entry_slot}, not {_arm_display_target(cur)}; '
                        'pass a fresh --state or --task'
                    )

    for mpath in sorted(state.glob('*/matrix.json')):
        if mpath.is_symlink() or not mpath.is_file():
            continue
        try:
            rec = json.loads(mpath.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError(f'{mpath} is unreadable or malformed: {error}') from None
        if not isinstance(rec, dict):
            continue
        for entry in rec.get('entries') or ():
            if not isinstance(entry, dict):
                continue
            entry_set = entry.get('set') or {}
            entry_inst = entry_set.get('WIP_INSTANCE')
            entry_slot = _matrix_entry_wip_slot(entry)
            if not entry_inst and not entry_slot:
                continue
            if builds:
                entry_root = Path(entry_set['WIP_ROOT']) if entry_set.get('WIP_ROOT') else (
                    resolved_builds_dir / f'wip-{entry_inst}' if entry_inst else None
                )
                for arm_name, target_rev in builds.items():
                    if arm_name not in arms:
                        continue
                    arm = arms[arm_name]
                    req_inst = arm.get('requested_instance', arm.get('instance'))
                    req_slot = arm.get('requested_slot', arm.get('slot'))
                    matches_requested = (entry_inst == req_inst and (entry_slot is None or entry_slot == req_slot))
                    matches_resolved = (entry_inst == arm.get('instance') and (entry_slot is None or entry_slot == arm.get('slot')))
                    if matches_requested and not matches_resolved and (entry_inst, entry_slot) not in allowed_per_arm.get(arm_name, set()):
                        raise ValueError(
                            f'{state} already holds {mpath.parent.name}/matrix.json targeting '
                            f'{entry_inst}:{entry_slot}, which conflicts with {arm_name} -> '
                            f"{arm.get('instance')}:{arm.get('slot')}; pass a fresh --state or --task"
                        )
                    if (matches_requested or matches_resolved) and entry_root is not None and entry_root.is_dir():
                        try:
                            own = wip_slot_lifecycle.read_ownership(
                                entry_root, cache_root, entry_inst or '', entry_slot or '', slot_only=False,
                            )
                        except wip_slot_lifecycle.WipLifecycleError:
                            own = {}
                        old_rev = own.get('sealed_revision') or own.get('meta_revision')
                        if old_rev and old_rev != target_rev:
                            raise ValueError(
                                f'{state} already holds {mpath.parent.name}/matrix.json for {entry_inst}:{entry_slot} '
                                f'at revision {old_rev[:12]}, not {target_rev[:12]}; pass a fresh --state or --task'
                            )
            elif (entry_inst, entry_slot) not in allowed_wip_pairs:
                raise ValueError(
                    f'{state} already holds {mpath.parent.name}/matrix.json targeting '
                    f'{entry_inst}:{entry_slot}, which conflicts with this run\'s arm slots; '
                    'pass a fresh --state or --task'
                )


def build_arms(
    builds,
    arms,
    cards,
    state,
    task,
    dry,
    seed=DEFAULT_SEED,
    *,
    owner=None,
    item_id=None,
    auto_name=False,
    display_state=None,
    resume=False,
    build_only=False,
):
    scopes = build_scopes(cards)
    builds_dir = cuteafd_paths.builds_root(REPO)
    cache_root = _build_cache_root(builds_dir)
    shown_state = display_state if display_state is not None else state
    resolved_owner, resolved_item_id = wip_slot_lifecycle.resolve_owner_and_item(
        owner=owner, item_id=item_id,
    )
    if not dry:
        check_state_folder_conflicts(
            state, builds, arms, resume=resume, build_only=build_only, builds_dir=builds_dir,
        )
    requested_seed_arg = seed
    for name, revision in builds.items():
        if name not in arms:
            raise ValueError('unknown build arm ' + name)
        arm = arms[name]
        if 'release' in arm:
            raise ValueError('--build refuses release arm ' + name)
        requested_instance = arm.get('requested_instance', arm['instance'])
        requested_slot = arm.get('requested_slot', arm['slot'])
        other_instances = {a['instance'] for n, a in arms.items() if n != name}
        target = wip_slot_lifecycle.resolve_build_target(
            builds_dir,
            cache_root,
            task,
            requested_instance,
            requested_slot,
            revision,
            owner=resolved_owner,
            item_id=resolved_item_id,
            auto_name=auto_name,
            existing_arm_instances=other_instances,
        )
        arm['requested_instance'] = requested_instance
        arm['requested_slot'] = requested_slot
        arm['instance'] = target['instance']
        arm['slot'] = target['slot']
        root = target['root']
        arm['root'] = str(root)
        arm['build_resolution'] = {
            'action': target['action'],
            'redirected': target['redirected'],
            'auto_named': bool(target.get('auto_named')),
            'reason': target.get('reason'),
        }
        if target.get('superseded'):
            arm['superseded_from'] = target['superseded']
        if not dry:
            check_state_folder_conflicts(
                state, builds, arms, resume=resume, build_only=build_only, builds_dir=builds_dir,
            )
        source, source_mode = resolve_build_source(task, name, revision, dry=dry)
        arm['source'] = str(source)
        arm['source_mode'] = source_mode
        if not dry:
            source.parent.mkdir(parents=True, exist_ok=True)
        redirect_note = (
            f" (from {requested_instance}:{requested_slot}; {target['reason']})"
            if target['redirected'] else ''
        )
        print(
            f"# build target {name}: revision={revision[:12]} action={target['action']} "
            f"instance={arm['instance']} slot={arm['slot']} root={arm['root']} "
            f"source={source} ({source_mode}) auto_named={int(bool(target.get('auto_named')))}{redirect_note}"
        )
        if target.get('superseded'):
            sup = target['superseded']
            print(
                f"# build supersede {name}: {sup['instance']}:{sup['slot']} "
                f"(task={sup.get('task')}, existing preserved)"
            )
        arm['build_revision'] = revision
        arm['build_lock_mode'] = build_lock_mode(revision)
        # 0-Spark cards only (#90): a coordinator-only slot, no Spark stage or seed turn.
        spark_cards = [card for card in cards if int((card['resolved_values'] if 'resolved_values' in card else {**config(card['config']), **card.get('set', {})}).get('SPARK_COUNT', len(card.get('sparks', [])))) > 0]
        build_role = 'both' if spark_cards else 'coordinator'
        arm['build_role'] = build_role
        if dry and build_role == 'both':
            print('# dry-run note: remote Spark WIP roots are not probed over SSH during --dry-run')

        result_json_path = (shown_state if dry else state) / ('build-' + name + '-slot-result.json')
        arm['auto_name_capable'] = bool(auto_name and auto_name_capable(revision, source=source))

        def _make_build_cmd(slot_name, seed_host_val, include_seed):
            cfg_path = (shown_state if dry else state) / ('build-' + name + '.config')
            build_cmd = [str(CLOCK_RESUME), 'nice', '-n', '19', str(source / 'wip.sh'), '--slot', slot_name, '--role', build_role, '--config', str(cfg_path)]
            if auto_name and arm['auto_name_capable']:
                build_cmd += ['--auto-name', '--result-json', str(result_json_path)]
            if include_seed:
                build_cmd += ['--seed', seed_host_val]
            if arm['build_lock_mode'] == 'legacy-full-build' and 'gpu1' not in held_by_ancestor():
                build_cmd = hwlock.exec_argv(['gpu1'], build_cmd, wait=BUILD_LEASE_WAIT_S, owner='wip-cards-legacy-build')
            return build_cmd

        # A wip.sh that takes a build slot around Cargo itself needs no outer build.lock:
        # staging, reuse, GPU export turns and distribution then never block other builds.
        arm['build_slot'] = build_slot_capable(revision)
        if arm['build_lock_mode'] == 'legacy-full-build':
            print('# legacy arm: GPU lock held for the full build')
        print('# build locking ' + name + ': ' + arm['build_lock_mode'])
        # Stage the sealed slot to the whole serving union, regardless of seed.
        # The seed is wip.sh's own parameter (WIP_SEED_HOST), never a SPARK_* rank,
        # unless this revision's wip.sh predates it.
        union = {h for card in cards for h in card.get('sparks', [])}
        arm['seed_separate'] = seed_option_capable(revision)
        requested = requested_seed_arg
        seed, arm['seed_explicit'], seed_candidates = resolve_seed(requested, revision, arm['seed_separate'])
        arm['seed_candidates'] = list(seed_candidates)
        arm['cleanup_hosts'] = list(dict.fromkeys(('raptor', *HOSTS, *seed_candidates)))
        # A coordinator-only slot stages to no Spark: SPARK_COUNT=0, no ranks named.
        hosts = staging_hosts(union, seed, arm['seed_separate']) if build_role == 'both' else []
        # Cleanup must reach these; another Spark it may skip while unreachable (#682).
        arm['staged_hosts'] = list(hosts)
        if not dry:
            # Preserve ownership inventory even if compiling/sealing later fails.
            _save_build_plan(state, task, arms, resume=resume)
        include_seed_flag = build_role == 'both' and arm['seed_separate'] and arm['seed_explicit']
        build_cmd = _make_build_cmd(arm['slot'], seed, include_seed_flag)
        if build_role == 'both' and len(hosts) > 6:
            raise ValueError(f'{name}: {revision} predates WIP_SEED_HOST, so its wip.sh builds on SPARK_0_HOST and '
                             f'{seed} plus the {len(union)}-Spark union makes {len(hosts)} ranks; use --seed rhea|moa '
                             'for this arm or build a revision with the separate seed (#117)')
        if build_role == 'both':
            via = ('--seed' if arm['seed_explicit'] else 'WIP_SEED_HOST') if arm['seed_separate'] else 'legacy SPARK_0_HOST'
            shown = f"auto: {seed} or least loaded of {','.join(seed_candidates)}" if requested == 'auto' and arm['seed_separate'] else seed
            if seed is None:
                via, shown = 'wip.sh', 'sparks:1'
            print(f"# build seed {name}: {shown} ({via}); Spark targets ({len(hosts)}): {','.join(hosts)}")
        build_config = state / ('build-' + name + '.config')
        # A staging config: a matching Spark card's model and --set/--arm-set
        # overrides when staging Sparks (else the first card's), the union of
        # Spark hosts, and no serving topology. Export scopes (TP counts,
        # families, audio) come from every card through build_scopes, never
        # from how many hosts receive the slot.
        first_values = dict(cards[0]['resolved_values']) if 'resolved_values' in cards[0] else {**config(cards[0]['config']), **cards[0].get('set', {})}
        staging_card = next((c for c in spark_cards if len(c.get('sparks', [])) == len(hosts)), spark_cards[0]) if build_role == 'both' else cards[0]
        values = dict(staging_card['resolved_values']) if 'resolved_values' in staging_card else {**config(staging_card['config']), **staging_card.get('set', {})}
        for key in list(values):
            if key in BUILD_DROP or re.fullmatch(r'SPARK_[0-7]_(HOST|LANE_A|LANE_B)', key):
                del values[key]
        # The staging container binds to the first card's primary coordinator GPU
        # (default 1), so a build can stay off a GPU another session holds.
        gpu = first_values.get('COORDINATOR_GPUS', '1').split(',')[0]
        if gpu not in ('0', '1'):
            raise ValueError(f'staging COORDINATOR_GPUS must start with GPU 0 or 1, got {gpu}')
        values.update(SPARK_COUNT=str(len(hosts)), COORDINATOR_GPUS=gpu, RTX_GPUS='1')
        tag = 'tc-' + toolchain_hash(revision)
        values.update(COORDINATOR_DOCKER_DEV='cuteafd-coordinator-dev:' + tag, SPARK_EXPERT_DOCKER_DEV='cuteafd-spark-expert-dev:' + tag)
        arm['dev_image_tag'] = tag
        for i, host in enumerate(hosts):
            lane_a, lane_b = seed_lanes(host, dry)
            values.update({f'SPARK_{i}_HOST': host, f'SPARK_{i}_LANE_A': lane_a, f'SPARK_{i}_LANE_B': lane_b})
        if not dry:
            build_config.write_text(''.join(f'{k}={v}\n' for k, v in sorted(values.items())))
        # Every seed candidate claim_root may mark, recorded before it contacts any:
        # an unreachable answer does not prove no marker was written (#692). Only a
        # confirmed release (release_unused_claims) clears one.
        arm['seed_claims'] = [h for h in seed_candidates if h not in hosts] if build_role == 'both' else []
        if not dry:
            _save_build_plan(state, task, arms, resume=resume)
        try:
            claimed_hosts = claim_root(
                root, task, arm, revision, seed_candidates, hosts, dry,
                owner=resolved_owner, item_id=resolved_item_id,
            )
        except _SameOwnerForeignRoot as foreign:
            if target['redirected']:
                raise ValueError(str(foreign)) from None
            new_inst, new_slot = wip_slot_lifecycle._derive_build_names(
                builds_dir, cache_root, task, requested_instance, requested_slot, revision,
                resolved_owner, resolved_item_id,
            )
            old_inst, old_slot, old_root = arm['instance'], arm['slot'], root
            if target['action'] == 'fresh':
                old_arm_snapshot = dict(arm)
                for prev_host in foreign.claimed_hosts:
                    try:
                        run(cleanup_command(old_arm_snapshot, task, prev_host))
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        pass
            if not auto_name:
                raise wip_slot_lifecycle.SlotCollisionError(
                    f'{foreign.host}: WIP root wip-{old_inst} ({old_slot}) already exists '
                    f'({foreign.reason}); target revision is {revision[:12]}. '
                    f'Pass --auto-name to derive {new_inst}:{new_slot}, or select that instance:slot explicitly'
                ) from None
            if new_inst == old_inst:
                raise wip_slot_lifecycle.SlotCollisionError(
                    f'{foreign.host}: WIP root wip-{old_inst} already exists ({foreign.reason}); '
                    'cannot derive a distinct instance name'
                ) from None
            new_root, derived_action = wip_slot_lifecycle.validate_derived_build_target(
                builds_dir, cache_root, task, new_inst, new_slot, revision,
                resolved_owner, resolved_item_id, other_instances,
            )
            arm['instance'], arm['slot'], root = new_inst, new_slot, new_root
            arm['root'] = str(root)
            arm['build_resolution'] = {
                'action': derived_action,
                'redirected': True,
                'auto_named': True,
                'reason': f'{foreign.host}: {foreign.reason}',
            }
            arm['superseded_from'] = {
                'instance': old_inst,
                'slot': old_slot,
                'root': str(old_root),
                'task': foreign.foreign_task,
            }
            if not dry:
                check_state_folder_conflicts(
                    state, builds, arms, resume=resume, build_only=build_only, builds_dir=builds_dir,
                )
            build_cmd = _make_build_cmd(arm['slot'], seed, include_seed_flag)
            print(
                f"# build target {name}: revision={revision[:12]} action={derived_action} "
                f"instance={arm['instance']} slot={arm['slot']} root={arm['root']} "
                f"source={source} ({source_mode}) auto_named=1 (from {old_inst}:{old_slot}; "
                f"{foreign.host}: {foreign.reason})"
            )
            if not dry:
                _save_build_plan(state, task, arms, resume=resume)
            claimed_hosts = claim_root(
                root, task, arm, revision, seed_candidates, hosts, dry,
                owner=resolved_owner, item_id=resolved_item_id,
            )
        # Only the submodules a WIP build reads, from the local module stores
        # (scripts/build/wip-source-checkout.sh, verified against the tree locks).
        if source_mode in ('reuse-legacy', 'reuse-commit'):
            prepare = []
        else:
            checkout = REPO / 'scripts/build/wip-source-checkout.sh'
            if checkout.is_file():
                prepare = [['bash', str(checkout), str(REPO), revision, str(source)]]
            else:
                prepare = [['git', '-C', str(REPO), 'worktree', 'add', '--detach', str(source), revision],
                           ['git', '-C', str(source), 'submodule', 'update', '--init', '--recursive']]
        commands = [
            *prepare,
            [sys.executable, str(REPO / 'scripts/build/assert-build-filesystem.py'), str(root), str(source)],
            build_cmd if arm['build_slot'] else hwlock.exec_argv(['build'], build_cmd, wait=BUILD_LEASE_WAIT_S, owner='wip-cards-build'),
        ]
        for cmd in commands:
            print(shlex.join(cmd))
            if not dry:
                if cmd is commands[-1]:
                    env = {
                        **os.environ,
                        **scopes,
                        'WIP_INSTANCE': arm['instance'],
                        'WIP_ROOT': str(root),
                        'CUTEAFD_WIP_TASK': task,
                        'CUTEAFD_WIP_REQUESTED_INSTANCE': requested_instance,
                        'CUTEAFD_WIP_REQUESTED_SLOT': requested_slot,
                    }
                    if resolved_owner:
                        env['PEERSWARM_PEER'] = resolved_owner
                    if resolved_item_id is not None:
                        env['PEERSWARM_ITEM_ID'] = str(resolved_item_id)
                    # Cleanup tracks every possible write, including SSH 255.
                    # Only positive acknowledgements authorize the build.
                    env['CUTEAFD_WIP_CARD_CLAIMED_HOSTS'] = ','.join(claimed_hosts or ())
                    env.pop('WIP_BUILD_SEED', None)
                    env.pop('WIP_SEED_HOST', None)
                    env.pop('WIP_SEED_ADDR', None)
                    env.update(seed_env(arm, seed, dry))
                    if arm['build_slot']:
                        env['CUTEAFD_WIP_BUILD_SLOT'] = 'on'
                    if arm['build_lock_mode'] == 'native-phase':
                        env['CUTEAFD_WIP_EXPORT_LOCKS'] = 'on'
                    else:
                        env.pop('CUTEAFD_WIP_EXPORT_LOCKS', None)
                    build_record = dict(
                        revision=revision,
                        lock_mode=arm['build_lock_mode'],
                        scopes=scopes,
                        command=cmd,
                        instance=arm['instance'],
                        slot=arm['slot'],
                        root=str(root),
                        source=str(source),
                        source_dir=str(source),
                        requested_instance=requested_instance,
                        requested_slot=requested_slot,
                        auto_named=bool(arm['build_resolution'].get('auto_named')),
                        action=arm['build_resolution'].get('action'),
                        sealed=False,
                    )
                    save(state / ('build-' + name + '.json'), build_record)
                    # Lease wrappers here (build, legacy gpu1) queue with the timer paused;
                    # clock-resume ends the pause at the grant, wip.sh pauses its own waits.
                    failed = None
                    try:
                        if auto_name and arm.get('auto_name_capable'):
                            result_json_path.unlink(missing_ok=True)
                        failed = run_build(cmd, env=env, cwd=source, timeout=BUILD_RUN_TIMEOUT_S)
                        if failed == 0 and auto_name and arm.get('auto_name_capable') and result_json_path.is_file():
                            try:
                                slot_res = json.loads(result_json_path.read_text(encoding='utf-8'))
                            except (OSError, ValueError) as error:
                                raise ValueError(f'{name}: unreadable wip.sh --result-json {result_json_path}: {error}') from None
                            resolved_slot = slot_res.get('slot') if isinstance(slot_res, dict) else None
                            if isinstance(resolved_slot, str) and resolved_slot != arm['slot']:
                                if not wip_slot_lifecycle.SLOT_RE.fullmatch(resolved_slot):
                                    raise ValueError(f'{name}: invalid resolved slot from wip.sh: {resolved_slot!r}')
                                prev_slot = arm['slot']
                                arm['slot'] = resolved_slot
                                arm['build_resolution'] = {
                                    **arm.get('build_resolution', {}),
                                    'action': slot_res.get('action') or arm.get('build_resolution', {}).get('action'),
                                    'redirected': True,
                                    'auto_named': bool(slot_res.get('auto_named', True)),
                                    'reason': f'wip.sh derived {resolved_slot} from {prev_slot}',
                                }
                                arm.setdefault('superseded_from', {
                                    'instance': arm['instance'],
                                    'slot': prev_slot,
                                    'root': str(root),
                                    'task': task,
                                })
                                build_record['slot'] = resolved_slot
                                build_record['auto_named'] = bool(arm['build_resolution']['auto_named'])
                                build_record['action'] = arm['build_resolution']['action']
                                print(
                                    f"# build target {name} resolved by wip.sh: instance={arm['instance']} "
                                    f"slot={resolved_slot} (from {prev_slot}; action={arm['build_resolution']['action']})"
                                )
                    finally:
                        # The seed wip.sh built on, for cleanup (#692). Only a sealed
                        # build's record names it: then the other claimed candidates'
                        # roots are released now. After a failure any claimed candidate
                        # may hold the build, so cleanup keeps every claim strict.
                        arm['seed_used'] = recorded_seed(arm) if failed == 0 else None
                        if arm['seed_used']:
                            arm['seed_claims'] = release_unused_claims(arm, task)
                        _save_build_plan(state, task, arms, resume=resume)
                    if failed:
                        raise ValueError('build failed: ' + name)
                    verify_built_slot_revision(arm, revision, ('raptor', *hosts))
                    wip_slot_lifecycle.enrich_slot_registration(
                        cache_root,
                        instance=arm['instance'],
                        slot=arm['slot'],
                        owner=resolved_owner,
                        item_id=resolved_item_id,
                        task=task,
                        revision=revision,
                        requested_instance=requested_instance,
                        requested_slot=requested_slot,
                    )
                    superseded = wip_slot_lifecycle.mark_superseded_slots(
                        builds_dir,
                        cache_root,
                        active_instance=arm['instance'],
                        active_slot=arm['slot'],
                        requested_instance=requested_instance,
                        requested_slot=requested_slot,
                        owner=resolved_owner,
                        item_id=resolved_item_id,
                        active_revision=revision,
                        explicit_superseded=arm.get('superseded_from'),
                    )
                    if superseded:
                        arm['superseded_slots'] = superseded
                        for item in superseded:
                            reason_txt = f" ({item['reason']})" if item.get('reason') else ''
                            print(f"# superseded slot {item['instance']}:{item['slot']}: {item['status']}{reason_txt}")
                    build_record['sealed'] = True
                    save(state / ('build-' + name + '.json'), build_record)
                    _save_build_plan(state, task, arms, resume=resume)
                else:
                    # Recursive submodule checkout of a fresh worktree outlasts run()'s 120 s.
                    status = run_build(cmd, timeout=1800)
                    if status:
                        raise subprocess.CalledProcessError(status, cmd)
        if dry:
            print('# identical build scopes ' + json.dumps(scopes, sort_keys=True))


BUILD_RUN_TIMEOUT_S = 14400  # build time, excluding lease queues
BUILD_LEASE_WAIT_S = 1800  # this script's own build lease requests
CLOCK_RESUME = REPO / 'scripts/build/clock-resume'


def run_build(cmd, *, env=None, cwd=None, timeout):
    """Forward cancellation during build (including historical arm checkouts).

    timeout bounds the command's run time: build-process.py stops the clock while
    CUTEAFD_BUILD_PAUSE_FILE exists. wip.sh creates it around its own lease requests.
    A cmd that is not itself led by clock-resume sits inside lease wrappers from
    this script, so it starts paused and clock-resume (innermost) ends the pause.
    """
    if stopped_code():
        raise hwlock.Cancelled()
    supervisor = REPO / 'scripts/build/build-process.py'
    with tempfile.TemporaryDirectory(prefix='build-clock-') as clock_dir:
        pause_file = Path(clock_dir) / 'paused'
        if cmd[0] != str(CLOCK_RESUME) and str(CLOCK_RESUME) in cmd:
            pause_file.touch()
        child_env = {**(os.environ if env is None else env), 'CUTEAFD_BUILD_PAUSE_FILE': str(pause_file)}
        return _run_build_process(
            [sys.executable, str(supervisor), '--grace', '85', '--timeout', str(timeout),
             '--pause-file', str(pause_file), '--', *cmd], child_env, cwd)


def _run_build_process(argv, env, cwd):
    process = subprocess.Popen(argv, env=env, cwd=cwd, start_new_session=True)
    with _LIVE_LOCK:
        _LIVE[id(process)] = process
    try:
        if STOP['signal'] is not None:
            _signal_live(STOP['signal'])
        status = process.wait()
        if stopped_code():
            raise hwlock.Cancelled()
        return status
    finally:
        with _LIVE_LOCK:
            _LIVE.pop(id(process), None)


def parse_panel_config(text):
    """Keep arbitrary panel objects intact; the bench binary owns their schema."""
    panel, sep, body = text.partition('=')
    if not sep or not panel:
        raise ValueError('--panel-config needs PANEL=JSON')
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError('--panel-config JSON must be an object')
    return panel, value


def record_outcomes(
    state,
    rows,
    arms,
    outcomes,
    qualification=None,
    *,
    task=None,
    cards=None,
    planned_repeats=1,
    early_stop=False,
    primary_metrics=None,
    notify_peer=None,
    notify_item=None,
    arm_fingerprints=None,
    kept_jobs=None,
    notify_fn=None,
    clock_fn=None,
):
    """Persist rows as they finish; an adaptive or guarded early-stop decision is
    made only after every card and arm of the current round have finished and torn down."""
    verdict = None
    arm_names = list(arms)
    expected_cards = list(cards) if cards is not None else None
    multi_repeat_ab = (not qualification) and planned_repeats >= 2 and len(arm_names) >= 2
    clock = clock_fn or time.monotonic
    started_s = clock()
    fresh_repeats = 0
    handled_repeats = set()
    kept_job_ids = set(kept_jobs or ())
    notifier = notify_fn or send_repeat_notification

    for row in outcomes:
        rows.append(row)
        verdict = write_summary(state, rows, arms, qualification=qualification)
        if verdict:
            save(state / 'qualification.json', verdict)
            print(f"card qualification: {verdict['decision']} after {verdict['completed_pairs']} pair(s)")
            for level in verdict['levels']:
                label = 'withheld' if level['median'] is None else f"median={level['median']}"
                print(f"  {level['card']} C{level['level']}: {label} (n={level['n']})")
            if verdict['early_pass'] and STOP['signal'] is None:
                break  # sequential map: no later arm has started
        elif multi_repeat_ab and STOP['signal'] is None:
            rep = row.get('repeat')
            if not isinstance(rep, int) or rep < 1 or rep in handled_repeats:
                continue
            card_names = expected_cards if expected_cards is not None else sorted({r['card'] for r in rows})
            rep_rows = [r for r in rows if r.get('repeat') == rep]
            present_pairs = {(r['card'], r['arm']) for r in rep_rows}
            expected_pairs = {(c, a) for c in card_names for a in arm_names}
            if not expected_pairs or not expected_pairs.issubset(present_pairs):
                continue
            handled_repeats.add(rep)
            was_kept = bool(kept_job_ids) and all(
                (r.get('card'), r.get('arm'), r.get('repeat')) in kept_job_ids
                for r in rep_rows
            )
            if not was_kept:
                fresh_repeats += 1
            elapsed_s = max(0.0, clock() - started_s)
            remaining = max(0, planned_repeats - rep)
            eta_s = (elapsed_s / fresh_repeats) * remaining if (fresh_repeats > 0 and remaining > 0) else 0.0
            repeat_summary = build_repeat_summary(
                rows, arm_names, rep, planned_repeats,
                cards=card_names, primary_metrics=primary_metrics,
                elapsed_s=elapsed_s, eta_s=eta_s,
                arm_fingerprints=arm_fingerprints,
            )
            es_result = None
            if early_stop:
                es_result = evaluate_early_stop(
                    rows, arm_names, rep, planned_repeats,
                    cards=card_names, primary_metrics=primary_metrics,
                    arm_fingerprints=arm_fingerprints,
                    repeat_summary=repeat_summary,
                )
                save(state / 'early-stop.json', es_result)
                if es_result['decided_early']:
                    write_summary(state, rows, arms, es_result)
                    print(f"wip-cards: {es_result['reason']}")
                    if notify_peer:
                        subj, body, prio = format_repeat_notification(
                            task or state.name, repeat_summary, es_result,
                        )
                        notifier(
                            notify_peer, subj, body,
                            notify_item=notify_item, priority=prio, state=state, repeat=rep,
                        )
                    break  # sequential map: remaining repeats are never started
            if rep < planned_repeats and not was_kept:
                flags = []
                if repeat_summary['text_diff']:
                    flags.append('TEXT-DIFF')
                if repeat_summary['confounded']:
                    flags.append('CONFOUNDED')
                flag_note = f" [{' '.join(flags)}]" if flags else ''
                print(
                    f"wip-cards: completed repeat {rep}/{planned_repeats}{flag_note} "
                    f"(elapsed {format_duration(elapsed_s)}, ETA {format_duration(eta_s)})"
                )
                if notify_peer:
                    subj, body, prio = format_repeat_notification(
                        task or state.name, repeat_summary, es_result,
                    )
                    notifier(
                        notify_peer, subj, body,
                        notify_item=notify_item, priority=prio, state=state, repeat=rep,
                    )
    if qualification:
        return stopped_code() or int(verdict is None or verdict['decision'] != 'pass')
    return stopped_code() or int(any(r['status'] != 'pass' for r in rows))


def main():
    with contextlib.ExitStack() as run_stack:
        return _main(run_stack)


def _main(run_stack):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', default='gate',
                        help='kit directory, or "gate" (default) for the shared in-repo gate kit (scripts/bench/kits/gate)')
    parser.add_argument('--cards', nargs='+', default=[])
    parser.add_argument('--arm', action='append', default=[], metavar='NAME=INSTANCE:SLOT')
    parser.add_argument('--arm-release', action='append', default=[], metavar='NAME=INSTANCE:TAG', help='use published image pair with the same launcher, without --wip')
    parser.add_argument('--arm-wip', action='append', default=[], metavar='NAME=WIP_INSTANCE', help='reuse an external sealed WIP build; serving instances stay distinct')
    parser.add_argument('--card-arm', action='append', default=[], metavar='CARD=ARM', help='matrix mode: bind a card to one arm (useful for disjoint correctness pairs)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--interleave', action='store_true')
    mode.add_argument('--matrix', action='store_true')
    parser.add_argument('--repeats', type=int, help='fixed interleaved repeat count (default 1; --adaptive-bar plans up to 3 pairs)')
    parser.add_argument('--early-stop', action='store_true',
                        help='opt-in guarded repeat-2+ early-stop (DECIDED-EARLY) on --interleave --repeats >= 2; '
                             'never stops on repeat 1 and forbidden on published/profile_published cards or '
                             'release-only (--arm-release) runs')
    parser.add_argument('--primary-metric', action='append', default=[], metavar='METRIC',
                        help='repeatable primary metric filter for per-repeat notifications and --early-stop '
                             '(default: all measured delivered tok/s metrics plus drafter ms/cycle if present in trace)')
    parser.add_argument('--notify-peer', metavar='PEER',
                        help='PeerSwarm peer to mail after each completed repeat on --repeats >= 2 '
                             '(default: PEERSWARM_PEER env var; empty disables)')
    parser.add_argument('--notify-item', metavar='ID',
                        help='PeerSwarm item ID to thread per-repeat notifications under '
                             '(default: PEERSWARM_ITEM_ID env var)')
    parser.add_argument('--no-notify', action='store_true',
                        help='disable per-repeat owner notifications even if PEERSWARM_PEER or --notify-peer is set')
    parser.add_argument('--adaptive-bar', type=float, help='qualify all requested decode levels; stop after one clean pair '
                        'if every candidate/baseline ratio clears bar plus margin, else require three paired ratios')
    parser.add_argument('--adaptive-margin', type=float, help='nonnegative one-pair margin (default 0.03)')
    parser.add_argument('--adaptive-baseline', help='baseline arm for adaptive qualification (default first arm)')
    parser.add_argument('--matched-prompts', action='store_true', help='interleave with one shared nonce sequence per pair and verified prompt token hashes')
    parser.add_argument('--nonce-seed', help='explicit shared nonce seed for every job, overriding matched-prompts auto-seeds')
    parser.add_argument('--parallel', type=int, default=1)
    parser.add_argument('--wait', type=float, default=float(os.environ.get('CUTEAFD_HW_LOCK_WAIT_S', 21600)),
                        help='maximum wait for the single serving turn, in seconds (default 21600)')
    parser.add_argument('--task', default='cards-' + time.strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--state', type=Path)
    parser.add_argument('--repo', type=Path, default=REPO, help='launcher checkout for --arm-release arms; a WIP slot arm serves '
                        'through a checkout of the commit its slot records, --build arms through their own source-ARM checkout')
    parser.add_argument('--arm-repo', action='append', default=[], metavar='ARM=PATH', help='launcher checkout serving this non-built arm, '
                        'overriding the slot\'s recorded source (required when the slot records none or a dirty one)')
    parser.add_argument('--allow-arm-repo-mismatch', action='store_true',
                        help='allow an --arm-repo launcher checkout whose revision differs from the WIP slot\'s sealed .cuteafd-source-revision')
    parser.add_argument('--binary', help='the cuteafd that runs smoke; default: cuteafd on PATH, else the arm\'s sealed '
                        'slot binary (<WIP_ROOT>/slots/<slot>/coordinator/workspace/.cuteafd-wip/cuteafd)')
    parser.add_argument('--set', action='append', default=[], metavar='CARD:KEY=VALUE')
    parser.add_argument('--arm-set', action='append', default=[], metavar='ARM:[CARD:]KEY=VALUE', help='arm config override; without CARD, applied after generation')
    parser.add_argument('--arm-unset', action='append', default=[], metavar='ARM:KEY', help='remove an arm config key after generation')
    parser.add_argument('--arm-env', action='append', default=[], metavar='ARM:CUTEAFD_DIAG_NAME=VALUE',
                        help='arm-specific private diagnostic in the launch environment (CUTEAFD_DIAG_* only; '
                        'the launcher forwards those to the coordinator unchanged)')
    parser.add_argument('--expert-use', action='append', default=[], metavar='ARM=FILE',
                        help='saved expert use (expert-use-*.json) that every start of the arm begins with, each from its own '
                        'copy; without it every start has an empty usage folder')
    parser.add_argument('--probe', action='append', default=[], metavar='[ARM:]CARD:PROBES',
                        help='image, image-prefix, image-prefix-partial, memory, console, fabric; '
                             'image-prefix-partial additionally requires a partial hit and scores fixed continuation KL/top-1 (NumPy)')
    parser.add_argument('--spark-memory-guard', action='store_true',
                        help='with --probe memory: stop only a verified card WIP worker if host MemAvailable falls below 512 MiB')
    parser.add_argument('--panels', metavar='LIST', help='run these server panels on every card instead of its profile '
                        '(comma list; "baseline" for the basic card + quick quality alone; "none" for no server profile)')
    parser.add_argument('--panel-config', action='append', default=[], metavar='PANEL=JSON',
                        help='explicit per-panel configuration; repeat for different panels (default greedy)')
    parser.add_argument('--lossless-set', type=Path, metavar='FILE', help='case file for the spec_lossless_set panel '
                        '(JSON [{id, prompt, nonce}]); default: the shipped scripts/bench/fixtures/spec-lossless-set-v1.json')
    parser.add_argument('--lossless-concurrency', type=int, metavar='N', help='spec_lossless_set cases in flight per arm (1..64)')
    parser.add_argument('--dump-lossless-rows', metavar='CASES:START-END', help='spec_lossless_set: dump full-vocabulary F32 '
                        'log-prob rows of both arms for these cases over generated tokens START..END (e.g. code-2,code-5:70-90) '
                        'to <job>/lossless-rows/spec-lossless-rows-*/ with a manifest.json; needs --panels with spec_lossless_set')
    parser.add_argument('--levels', metavar='C,C', help='client-side code-decode sweep at these concurrency levels after the profile, e.g. 1,16')
    parser.add_argument('--verify-shapes', metavar='SHAPES', help='warmed verify-only exact-shape timing instead of a decode sweep: '
                        '";"-separated per-request row shapes, e.g. "4x8;5,4x7;8x8;4x8@64" (C8 at R=32/33/64 and R=32 forced to '
                        'bucket 64); composes with PROFILE=nsys (the window frames the timed pass). See docs/wip-cards.md')
    parser.add_argument('--verify-context', type=int, metavar='N', help='--verify-shapes history tokens per request (default 1024)')
    parser.add_argument('--verify-repeats', type=int, metavar='N', help='--verify-shapes timed repeats per shape (default 20)')
    parser.add_argument('--post-load-c1', action='store_true', help='re-measure C1 after the widest --levels level')
    parser.add_argument('--sweep-passes', type=int, default=1, metavar='N',
                        help=f'run the client sweep (--levels/--prefill-lengths/--verify-shapes) and context_load N times '
                        f'against one server launch (1..{MAX_SWEEP_PASSES}, default 1); every pass is kept, the headline is the '
                        'final pass. For graph-cache convergence: pass 1 captures, later passes should not')
    parser.add_argument('--sweep-tokens', type=int, metavar='N', help='output tokens per --levels decode request '
                        '(default 192); longer runs give profiled waves more decode steps at every width, and 0 omits '
                        'max_tokens so the server output default bounds each request (KV-reservation admission probes)')
    parser.add_argument('--window-cpu-psi-max', metavar='PCT|none',
                        help=f'per-window coordinator CPU PSI threshold in percent (0..100, default {DEFAULT_WINDOW_CPU_PSI_MAX}, '
                        'or "none" to disable); timed windows above this are marked dirty and retried')
    parser.add_argument('--window-captures-max', metavar='N|none',
                        help=f'per-window graph-capture delta threshold (integer >= 0, default {DEFAULT_WINDOW_CAPTURES_MAX}, '
                        'or "none" to disable; decode windows count decode/verify-cycle captures only); '
                        'timed windows above this are marked dirty and retried')
    parser.add_argument('--dirty-window-retries', type=int, metavar='N',
                        help=f'bounded automatic re-measurements per dirty timed window (0..{MAX_DIRTY_WINDOW_RETRIES}, '
                        f'default {DEFAULT_DIRTY_WINDOW_RETRIES} for --levels/--prefill-lengths; 0 disables retries)')
    parser.add_argument('--level-repeats', type=int, metavar='K',
                        help=f'timed windows per concurrency level per pass aggregated by median (1..{MAX_LEVEL_REPEATS}, '
                        'default 1; needs --levels, not supported with sweep_c1)')
    parser.add_argument('--post-load-repeat', action='store_true', help='make that post-load C1 re-send the levels C1 prompts '
                        '(needs PREFIX_CACHE_ENTRIES=0; the sweep fails if a repeat hits the cache)')
    parser.add_argument('--context-lengths', metavar='N,N', help='shared base contexts for context_load (256..1048576; default 32768,131072)')
    parser.add_argument('--context-levels', metavar='C,C', help='context_load concurrency levels (distinct 1..256; default 1,8,16)')
    parser.add_argument('--context-suffix', type=int, metavar='N', help='additional fresh context_load suffix tokens per request (0..1048576; default 0)')
    parser.add_argument('--prefill-repeat', action='store_true', help='each prefill point\'s timed request re-sends its '
                        'warm-up\'s corpus behind a fresh nonce (nominal warm: the same mapped-table rows, no prefix-cache reuse)')
    parser.add_argument('--prefill-idle-seconds', type=float, help='idle after each ordinary prefill warm-up before the timed request (default 0)')
    parser.add_argument('--prefill-lengths', metavar='N,N', help='client-side cold prefill at these prompt lengths (one untimed warm '
                        'request each, then one measured), e.g. 8192')
    parser.add_argument('--trace', action='store_true', help='every job writes SPECULATION_TRACE to <job>/speculation-trace.jsonl; '
                        'checked after warm-up and recorded in result.json')
    parser.add_argument('--cold-window', metavar='HOSTS', help='drop the clean page cache on these comma-separated hosts '
                        '(nest drop-caches): with --prefill-lengths before every prefill point\'s warm-up and again before '
                        'its timed request (decode levels after them are post-prefill, not cold); otherwise once when the '
                        'timed sweep opens, after warm-up. Under the card\'s held locks, so only hosts the card owns; '
                        'composes with PROFILE=nsys')
    parser.add_argument('--exact-state', metavar='ARGV', help='run this exact prefix-state golden (shell-split argv; gets '
                        '--resume-url URL --output JOB/exact-state) against the live server at the end of the sweep; needs --levels')
    parser.add_argument('--client', metavar='ARGV', help='run this client workload (shell-split argv) against the live server once '
                        'the card is ready, inside its turn, in JOB/client with CUTEAFD_SMOKE_URL, CUTEAFD_API_KEY_FILE and '
                        'CUTEAFD_CLIENT_OUT exported; a failing client fails the card. Needs --panels none (no sweep); '
                        'excludes --exact-state and --cold-window')
    parser.add_argument('--client-timeout', type=int, default=CLIENT_TIMEOUT_S, metavar='SECONDS',
                        help=f'--client limit in seconds (1..7200, default {CLIENT_TIMEOUT_S})')
    parser.add_argument('--resume', action='store_true', help='reuse --state (or --task): keep passed jobs, rerun failed or missing '
                        'ones; a rerun job keeps its earlier attempt under attempt-N/')
    parser.add_argument('--preflight-only', action='store_true', help='run every CPU check (slots, packages, audio, containers, '
                        'binary, trace dirs), write the plan and exit; for hwlock --preflight')
    parser.add_argument('--expect-pool', action='append', default=[], metavar='CARD=N')
    parser.add_argument('--run-timeout', action='append', default=[], metavar='CARD=SECONDS',
                        help="override a card's kit run_timeout_s (the timed sweep's limit), e.g. for a long-context panel")
    parser.add_argument('--max-run', type=int, metavar='SECONDS',
                        help=f'override the whole serving turn deadline (default plan capped at {DEFAULT_TURN_CAP_S} seconds)')
    parser.add_argument('--expected-job', action='append', default=[], metavar='CARD=SECONDS',
                        help='estimated elapsed seconds per launch including all passes, retry allowance and hooks; '
                             'the driver adds headroom, capped at the old worst case')
    parser.add_argument('--build', action='append', default=[], metavar='ARM=REV')
    parser.add_argument('--build-only', action='store_true', help='build and seal selected arms without generating or launching smoke jobs')
    parser.add_argument('--auto-name', action='store_true',
                        help='opt in to deriving immutable <name>-<sha8> instance and slot names when a --build target '
                             'already holds another commit or prior task of the same (PEERSWARM_PEER, PEERSWARM_ITEM_ID); '
                             'foreign or unattributed roots still fail closed')
    parser.add_argument('--seed', '--seed-host', dest='seed_host', default=DEFAULT_SEED, choices=SEEDS,
                        help=f'Spark that compiles and seals --build arms (default {DEFAULT_SEED}: one RoCE Spark, '
                        'or the legacy seed pool on older revisions). The LAN-only seeds are 10 GbE '
                        'build-only hosts whose slots reach the serving Sparks through sparknest; a named seed is a placement request')
    parser.add_argument('--cleanup', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--print-locks', action='store_true',
                        help='print the serving turn lock set this run would take and exit, without building or running')
    parser.add_argument('--observe', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--precheck', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--preflight-job', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--census-final-sample', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--spark-memory-boundary', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_run is not None and not 1 <= args.max_run <= MAX_TURN_S:
        parser.error(f'--max-run must be an integer in 1..{MAX_TURN_S} seconds')
    if args.spark_memory_boundary:
        spark_memory_boundary(json.loads(args.spark_memory_boundary.read_text()), 'post-sweep')
        return 0
    if args.census_final_sample:
        census_final_sample(json.loads(args.census_final_sample.read_text()))
        return 0
    if not 0 < args.wait < float('inf'):
        parser.error('--wait must be finite and positive')
    if args.observe or args.precheck:
        job = json.loads((args.observe or args.precheck).read_text())
        (observe if args.observe else precheck)(job)
        return 0
    if args.preflight_job:
        # Smoke's prelaunch hook: the same checks again, now that smoke holds the locks.
        job = json.loads(args.preflight_job.read_text())
        plan = json.loads((args.preflight_job.resolve().parent.parent / 'plan.json').read_text())
        artifacts = preflight_at_grant(job, plan['arms'][job['arm']])
        if job.get('artifacts') and artifacts != job['artifacts']:
            raise ValueError('sealed artifacts changed since enqueue: ' + json.dumps(artifacts, sort_keys=True))
        print('preflight at grant: pass')
        return 0
    if args.adaptive_bar is not None and args.repeats is not None:
        parser.error('--adaptive-bar and fixed --repeats are mutually exclusive')
    if args.adaptive_bar is None and (args.adaptive_margin is not None or args.adaptive_baseline is not None):
        parser.error('--adaptive-margin and --adaptive-baseline require --adaptive-bar')
    if args.early_stop and args.adaptive_bar is not None:
        parser.error('--early-stop and --adaptive-bar are mutually exclusive')
    args.repeats = args.repeats if args.repeats is not None else (3 if args.adaptive_bar is not None else 1)
    try:
        primary_metrics = parse_primary_metrics(args.primary_metric)
    except ValueError as error:
        parser.error(str(error))
    if args.no_notify:
        notify_peer = None
    elif args.notify_peer is not None:
        notify_peer = args.notify_peer.strip() or None
    else:
        notify_peer = os.environ.get('PEERSWARM_PEER', '').strip() or None
    if args.notify_item is not None:
        raw_item = str(args.notify_item).strip().lstrip('#')
        if not raw_item.isdigit() or int(raw_item) < 1:
            parser.error('--notify-item must be a positive integer item ID')
        notify_item = raw_item
    else:
        raw_env_item = os.environ.get('PEERSWARM_ITEM_ID', '').strip().lstrip('#')
        notify_item = raw_env_item if (raw_env_item.isdigit() and int(raw_env_item) >= 1) else None
    if not NAME.fullmatch(args.task) or args.parallel < 1 or args.repeats < 1:
        parser.error('invalid task, repeats or parallelism')
    if args.build_only and (not args.build or args.cleanup):
        parser.error('--build-only requires --build and refuses --cleanup')
    if args.auto_name and not args.build:
        parser.error('--auto-name requires --build')
    if args.allow_arm_repo_mismatch and not args.arm_repo:
        parser.error('--allow-arm-repo-mismatch requires --arm-repo')
    arms = arms_from(args.arm, args.arm_release)
    # Pin each --build ref once, before any build or launcher check reads it again.
    builds = resolve_builds(args.build)
    shared_wip(arms, args.arm_wip, builds, args.parallel)
    if args.nonce_seed is not None and (not args.nonce_seed or '\n' in args.nonce_seed or '\r' in args.nonce_seed):
        parser.error('--nonce-seed must be non-empty and single-line')
    if not arms:
        parser.error('at least one --arm or --arm-release is required')
    if args.matched_prompts and not args.interleave:
        parser.error('--matched-prompts requires --interleave')
    if args.early_stop:
        if not args.interleave:
            parser.error('--early-stop requires --interleave')
        if args.repeats < EARLY_STOP_MIN_REPEATS:
            parser.error(f'--early-stop requires --repeats >= {EARLY_STOP_MIN_REPEATS}')
        if arms and all('release' in arm for arm in arms.values()):
            parser.error('--early-stop is forbidden on release-only (--arm-release) runs')
    if args.interleave and (len(arms) < 2 or args.parallel != 1):
        parser.error('interleave needs two or more arms and --parallel 1')
    if args.adaptive_bar is not None:
        if not args.interleave or not args.matched_prompts or len(arms) != 2 or not args.levels or args.resume:
            parser.error('--adaptive-bar requires two interleaved --matched-prompts arms and --levels; no --resume')
        if args.nonce_seed is not None:
            parser.error('--adaptive-bar uses a fresh deterministic nonce seed for each pair')
        adaptive_baseline = args.adaptive_baseline or next(iter(arms))
        if adaptive_baseline not in arms:
            parser.error('--adaptive-baseline must be a selected arm')
        adaptive_candidate = next(arm for arm in arms if arm != adaptive_baseline)
        adaptive_margin = card_qualification.DEFAULT_MARGIN if args.adaptive_margin is None else args.adaptive_margin
    if len(arms) > 1 and not (args.interleave or args.matrix or args.cleanup or args.build_only):
        parser.error('several arms need --interleave (an A/B: alternating pairs) or --matrix (every card on every arm, once)')
    if args.resume and args.cleanup:
        parser.error('--resume refuses --cleanup')
    state = (
        args.state
        if args.state is not None
        else default_state_dir(args.task, builds, auto_name=args.auto_name)
    ).expanduser().resolve()
    if not (args.resume or args.cleanup or args.build_only) and (state / 'plan.json').exists() and \
            any(state.glob('*/exit')):
        if args.state is None and '--task' not in sys.argv:
            # The default task name is time-stamped; a same-second collision gets a suffix.
            for n in itertools.count(2):
                cand_task = f'{args.task}-{n}'
                candidate = default_state_dir(cand_task, builds, auto_name=args.auto_name).expanduser().resolve()
                if not candidate.exists():
                    state, args.task = candidate, cand_task
                    break
        else:
            raise ValueError(f'{state} already holds a run; pass --resume to rerun its failed or missing jobs, '
                             'or choose a fresh --task/--state')
    if args.cleanup:
        if not args.dry_run and state.is_dir():
            run_stack.enter_context(state_folder_lock(state, task=args.task, arms=arms))
        plan = state / 'plan.json'
        if plan.exists():
            recorded = json.loads(plan.read_text())

            def _cleanup_arm_matches(rec_arm, cli_arm):
                if rec_arm.get('release') != cli_arm.get('release'):
                    return False
                if rec_arm['instance'] == cli_arm['instance'] and rec_arm['slot'] == cli_arm['slot']:
                    return True
                return (
                    rec_arm.get('requested_instance') == cli_arm['instance']
                    and rec_arm.get('requested_slot') == cli_arm['slot']
                )

            if recorded['task'] != args.task or set(recorded['arms']) != set(arms) or any(
                not _cleanup_arm_matches(recorded['arms'][name], arm) for name, arm in arms.items()
            ):
                raise ValueError('cleanup does not match this task plan')
            arms = recorded['arms']
        cleanup(arms, args.task, args.dry_run, args.seed_host)
        return 0
    if not args.cards or not (args.matrix or args.interleave):
        parser.error('--cards and --matrix or --interleave required')
    kit = REPO / 'scripts/bench/kits' / args.kit if NAME.fullmatch(args.kit) and (REPO / 'scripts/bench/kits' / args.kit).is_dir() else Path(args.kit)
    cards = load_cards(kit.expanduser().resolve(), args.cards)
    if args.early_stop:
        published_cards = [
            card['name'] for card in cards
            if card.get('published') or card.get('profile_published')
        ]
        if published_cards:
            parser.error(
                '--early-stop is forbidden on published card runs '
                f"(published/profile_published metadata on: {', '.join(published_cards)})"
            )
    expected_duration = expected_job_seconds(args.expected_job, args.cards)
    overrides = overrides_from(args.set)
    arm_overrides = {}
    arm_config = {}
    arm_unsets = {}
    for item in args.arm_unset:
        name, key = item.split(':', 1)
        if name not in arms:
            raise ValueError('unknown override arm: ' + name)
        overrides_from(['config:' + key + '='])
        arm_unsets.setdefault(name, set()).add(key)
    for item in args.arm_set:
        name, setting = item.split(':', 1)
        if name not in arms:
            raise ValueError('unknown override arm: ' + name)
        if ':' not in setting.split('=', 1)[0]:
            arm_config.setdefault(name, {}).update(overrides_from(['config:' + setting])['config'])
            continue
        parsed = overrides_from([setting])
        if set(parsed) - set(args.cards):
            raise ValueError('arm override names must be selected cards')
        for card, values in parsed.items():
            arm_overrides.setdefault(name, {}).setdefault(card, {}).update(values)
    arm_env = arm_env_from(args.arm_env, arms)
    expert_use_from(args.expert_use, arms)
    if args.post_load_c1 and not args.levels:
        parser.error('--post-load-c1 needs --levels')
    if args.post_load_repeat and not args.post_load_c1:
        parser.error('--post-load-repeat needs --post-load-c1')
    if args.prefill_repeat and not args.prefill_lengths:
        parser.error('--prefill-repeat needs --prefill-lengths')
    if args.prefill_idle_seconds is not None and (not args.prefill_lengths or not math.isfinite(args.prefill_idle_seconds)
                                                or not 0 <= args.prefill_idle_seconds < 2**64):
        parser.error('--prefill-idle-seconds needs --prefill-lengths and finite nonnegative representable seconds')
    if args.sweep_tokens is not None and not (args.levels and 0 <= args.sweep_tokens <= 8192):
        parser.error('--sweep-tokens needs --levels and 0 (omit max_tokens) or 1..8192 tokens')
    if not 1 <= args.sweep_passes <= MAX_SWEEP_PASSES:
        parser.error(f'--sweep-passes takes 1..{MAX_SWEEP_PASSES} same-server passes')
    try:
        window_cpu_psi_max = parse_window_cpu_psi_max(args.window_cpu_psi_max) if args.window_cpu_psi_max is not None else DEFAULT_WINDOW_CPU_PSI_MAX
        window_captures_max = parse_window_captures_max(args.window_captures_max) if args.window_captures_max is not None else DEFAULT_WINDOW_CAPTURES_MAX
    except ValueError as error:
        parser.error(str(error))
    if args.dirty_window_retries is not None and not 0 <= args.dirty_window_retries <= MAX_DIRTY_WINDOW_RETRIES:
        parser.error(f'--dirty-window-retries must be 0..{MAX_DIRTY_WINDOW_RETRIES}')
    if args.level_repeats is not None and not 1 <= args.level_repeats <= MAX_LEVEL_REPEATS:
        parser.error(f'--level-repeats must be 1..{MAX_LEVEL_REPEATS}')
    if any(x is not None for x in (args.window_cpu_psi_max, args.window_captures_max, args.dirty_window_retries)) \
            and not (args.levels or args.prefill_lengths):
        parser.error('--window-cpu-psi-max, --window-captures-max and --dirty-window-retries need --levels or --prefill-lengths')
    if args.level_repeats is not None and not args.levels:
        parser.error('--level-repeats needs --levels')
    if args.adaptive_bar is not None:
        try:
            card_qualification.validate_policy(args.adaptive_bar, adaptive_margin, window_cpu_psi_max)
        except ValueError as error:
            parser.error(str(error))
    dirty_window_retries = args.dirty_window_retries if args.dirty_window_retries is not None else DEFAULT_DIRTY_WINDOW_RETRIES
    level_repeats = args.level_repeats if args.level_repeats is not None else 1
    levels = None
    if args.levels:
        levels = [int(x) for x in args.levels.split(',') if x.strip()]
        if not levels or len(set(levels)) != len(levels) or not all(1 <= x <= 256 for x in levels):
            parser.error('--levels takes distinct concurrency levels in 1..256, e.g. 1,16')
    prefill_lengths = None
    if args.prefill_lengths:
        prefill_lengths = [int(x) for x in args.prefill_lengths.split(',') if x.strip().isdigit()]
        if not prefill_lengths or len(prefill_lengths) != len([x for x in args.prefill_lengths.split(',') if x.strip()]) \
                or not all(256 <= x <= 1 << 20 for x in prefill_lengths):
            parser.error('--prefill-lengths takes prompt lengths in 256..1048576, e.g. 8192')
    context_lengths = None
    if args.context_lengths is not None:
        parts = [x.strip() for x in args.context_lengths.split(',') if x.strip()]
        if not parts or not all(x.isdigit() and 256 <= int(x) <= 1 << 20 for x in parts):
            parser.error('--context-lengths takes prompt lengths in 256..1048576, e.g. 32768,131072')
        context_lengths = [int(x) for x in parts]
    if args.context_suffix is not None and not 0 <= args.context_suffix <= 1 << 20:
        parser.error('--context-suffix takes tokens in 0..1048576')
    context_levels = None
    if args.context_levels is not None:
        parts = [x.strip() for x in args.context_levels.split(',') if x.strip()]
        if not parts or not all(x.isdigit() and 1 <= int(x) <= 256 for x in parts) or len(set(map(int, parts))) != len(parts):
            parser.error('--context-levels takes distinct concurrency levels in 1..256, e.g. 1,8,16')
        context_levels = [int(x) for x in parts]
    verify = None
    if (args.verify_context is not None or args.verify_repeats is not None) and not args.verify_shapes:
        parser.error('--verify-context and --verify-repeats need --verify-shapes')
    if args.verify_shapes:
        if args.levels or args.prefill_lengths:
            parser.error('--verify-shapes runs alone: drop --levels and --prefill-lengths')
        shapes = [shape.strip() for shape in args.verify_shapes.split(';') if shape.strip()]
        if not shapes or not all(VERIFY_SHAPE.fullmatch(shape) for shape in shapes):
            parser.error('--verify-shapes takes ";"-separated shapes like 4x8;5,4x7;4x8@64')
        verify = dict(shapes=shapes)
        if args.verify_context is not None:
            verify['context'] = args.verify_context
        if args.verify_repeats is not None:
            verify['repeats'] = args.verify_repeats
    if args.client and (args.panels is None or args.panels.strip() != 'none'):
        parser.error('--client needs --panels none')
    if args.panels is not None:
        selection = '' if args.panels.strip() == 'none' else args.panels.strip()
        if not selection and not (levels or prefill_lengths or verify or args.probe or args.client):
            parser.error('--panels none runs nothing without --levels, --prefill-lengths, --verify-shapes, --probe or --client')
        profile = 'panels:' + selection
        listed = requested_panels(profile, binary=panel_binary(args.binary, arms))
        for card in cards:
            card['profile'] = profile
            if (listed or not (levels or prefill_lengths or verify)) and 'baseline' not in listed:
                card['baseline'] = False  # Explicit panels alone, or a probe-only readiness run; list baseline to keep it.
    try:
        panel_config = dict(parse_panel_config(text) for text in args.panel_config)
    except ValueError as error:
        parser.error(str(error))
    lossless_set = None
    if args.lossless_concurrency is not None:
        if not 1 <= args.lossless_concurrency <= 64:
            parser.error('--lossless-concurrency must be 1-64')
        if not any('spec_lossless_set' in requested_panels(card.get('profile', 'smoke'), binary=panel_binary(args.binary, arms)) for card in cards):
            parser.error('--lossless-concurrency needs --panels with spec_lossless_set')
    if args.lossless_set is not None:
        lossless_set = load_lossless_set(args.lossless_set)
        if not any('spec_lossless_set' in requested_panels(card.get('profile', 'smoke'), binary=panel_binary(args.binary, arms)) for card in cards):
            parser.error('--lossless-set needs --panels with spec_lossless_set')
    lossless_dump = None
    if args.dump_lossless_rows is not None:
        try:
            lossless_dump = parse_lossless_dump(args.dump_lossless_rows, lossless_set)
        except ValueError as error:
            parser.error(f'--dump-lossless-rows: {error}')
        if not any('spec_lossless_set' in requested_panels(card.get('profile', 'smoke'), binary=panel_binary(args.binary, arms)) for card in cards):
            parser.error('--dump-lossless-rows needs --panels with spec_lossless_set')
    for card in cards:
        if panel_config:
            card['panel_config'] = {**card.get('panel_config', {}), **panel_config}
        if context_lengths is not None:
            card['context_lengths'] = context_lengths
        if context_levels is not None:
            card['context_levels'] = context_levels
        if args.context_suffix is not None:
            card['context_suffix'] = args.context_suffix
        if lossless_set:
            card['lossless_set'] = lossless_set
        if args.lossless_concurrency is not None:
            card['lossless_concurrency'] = args.lossless_concurrency
        if lossless_dump:
            card['lossless_dump'] = lossless_dump
        if prefill_lengths:
            card['prefill_lengths'] = prefill_lengths
            if args.prefill_idle_seconds is not None:
                card['prefill_idle_seconds'] = args.prefill_idle_seconds
            if args.prefill_repeat:
                card['prefill_repeat'] = True
        if verify:
            card['sweep_verify'] = verify
        if levels:
            card['levels'] = levels
            if args.sweep_tokens is not None:
                card['sweep_tokens'] = args.sweep_tokens
            if args.post_load_c1:
                card['post_load_c1'] = True
                if args.post_load_repeat:
                    card['post_load_repeat'] = True
        if levels or prefill_lengths:
            # Explicit --dirty-window-retries 0 with untouched thresholds and K=1 leaves
            # sweep_window omitted so older smoke binaries remain usable as an opt-out.
            explicit_thresholds = args.window_cpu_psi_max is not None or args.window_captures_max is not None
            if dirty_window_retries > 0 or level_repeats > 1 or explicit_thresholds or args.adaptive_bar is not None:
                card['sweep_window'] = dict(
                    cpu_psi_max_pct=window_cpu_psi_max,
                    captures_max=window_captures_max,
                    dirty_retries=dirty_window_retries,
                    level_repeats=level_repeats,
                )
        if card.get('sweep_c1') and int((card.get('sweep_window') or {}).get('level_repeats') or 1) > 1:
            parser.error(f"{card['name']}: --level-repeats > 1 is not supported with sweep_c1 "
                         '(applies to concurrency-level sweeps only)')
    if args.sweep_passes > 1:
        for card in cards:
            if not (sweeping(card) or runs_context_load(card.get('profile', 'smoke'))):
                parser.error('--sweep-passes repeats the client sweep and context_load: pass --levels, --prefill-lengths, '
                             '--verify-shapes or --panels with context_load')
            card['sweep_passes'] = args.sweep_passes
    probes, arm_probes = probe_selection(args.probe, cards, arms)
    expected = {card['name']: card.get('expected_pool') for card in cards}
    for item in args.expect_pool:
        name, value = item.split('=', 1)
        expected[name] = int(value)
    run_timeouts = {}
    for item in args.run_timeout:
        name, value = item.split('=', 1)
        if not value.isdigit() or int(value) < 1:
            raise ValueError('--run-timeout needs CARD=SECONDS with a positive integer')
        run_timeouts[name] = int(value)
    if (set(overrides) | set(probes) | set(expected) | set(run_timeouts)) - set(args.cards):
        raise ValueError('override/probe names must be selected cards')
    for card in cards:
        if args.matched_prompts or args.nonce_seed is not None:
            if not scoped_panel_window(card) and args.matched_prompts and any(
                    (probes[card['name']] | arm_probes.get(arm, {}).get(card['name'], set()))
                    & IMAGE_PROBES for arm in arms):
                raise ValueError('--matched-prompts cannot precede its first benchmark request with an image probe')
        requested_panels(card.get('profile', 'smoke'), binary=panel_binary(args.binary, arms))
        card['set'].update(overrides.get(card['name'], {}))
        if card['name'] in run_timeouts:
            card['run_timeout_s'] = run_timeouts[card['name']]
        values = {**config(card['config']), **card['set']}
        count = int(values.get('SPARK_COUNT', len(card.get('sparks', []))))
        if not 0 <= count <= len(HOSTS):
            raise ValueError('invalid Spark count')
        card['sparks'] = [values.get(f'SPARK_{i}_HOST', card.get('sparks', [])[i] if i < len(card.get('sparks', [])) else HOSTS[i]) for i in range(count)]
    bindings = dict(item.split('=', 1) for item in args.card_arm)
    if bindings and (args.interleave or set(bindings) - set(args.cards) or set(bindings.values()) - set(arms)):
        raise ValueError('--card-arm needs selected cards/arms in matrix mode')
    if args.print_locks:
        layouts = []
        for name in arms:
            for card in cards:
                if card['name'] in bindings and bindings[card['name']] != name:
                    continue
                layouts.append(card_layout(resolved_card(card, {**arm_overrides.get(name, {}).get(card['name'], {}),
                    **arm_config.get(name, {})}, arm_unsets.get(name, set()))))
        print(','.join(layout_locks(layouts)))
        return 0
    # Build and stage every arm's layout, even when only one arm requests it.
    build_cards = []
    for name in arms:
        for card in cards:
            variant = resolved_card(card, {**arm_overrides.get(name, {}).get(card['name'], {}),
                **arm_config.get(name, {})}, arm_unsets.get(name, set()))
            build_cards.append(variant)
    if not args.build_only:
        check_launcher_submodules(arms, args.arm_repo, builds, args.repo)
    install_stop_handlers()
    if args.dry_run:
        work_state = Path(run_stack.enter_context(tempfile.TemporaryDirectory(prefix='wip-cards-dry-')))
        check_state_folder_conflicts(state, builds, arms, resume=args.resume, build_only=args.build_only)
    else:
        locked = False
        if (state / STATE_LOCK_NAME).exists() or (state / STATE_LOCK_NAME).is_symlink():
            run_stack.enter_context(state_folder_lock(state, task=args.task, arms=arms))
            locked = True
        check_state_folder_conflicts(state, builds, arms, resume=args.resume, build_only=args.build_only)
        if not locked:
            state.mkdir(parents=True, exist_ok=True)
            run_stack.enter_context(state_folder_lock(state, task=args.task, arms=arms))
            check_state_folder_conflicts(state, builds, arms, resume=args.resume, build_only=args.build_only)
        work_state = state
    with contextlib.nullcontext():
        try:
            build_arms(
                builds, arms, build_cards, work_state, args.task, args.dry_run, args.seed_host,
                owner=os.environ.get('PEERSWARM_PEER', '').strip() or None,
                item_id=notify_item,
                auto_name=args.auto_name,
                display_state=state,
                resume=args.resume,
                build_only=args.build_only,
            )
        except hwlock.Cancelled:
            return stopped_code() or 1
        if stopped_code():
            return stopped_code()
        adopt_roots(arms)
        if args.build_only:
            if not args.dry_run:
                save(state / 'plan.json', {'task': args.task, 'arms': arms, 'jobs': []})
            return 0
        resolve_launchers(
            arms, args.arm_repo, builds, args.repo, work_state, args.task, args.dry_run,
            allow_arm_repo_mismatch=args.allow_arm_repo_mismatch,
        )
        if args.trace:
            for name, arm in arms.items():
                if args.dry_run and not Path(arm['repo']).exists():
                    continue  # a --build source or slot launcher checkout a dry run does not create
                for card in cards:
                    if card.get('family') == 'deepseek_v41' and not launcher_forwards_v41_trace(Path(arm['repo'])):
                        raise ValueError(f"{card['name']}: arm {name}'s launcher {arm['repo']} does not forward SPECULATION_TRACE on the V4.1 path")
        keep_expert_use(arms, work_state)
        key_file = work_state / 'api-key'
        if not key_file.exists():
            fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w') as key:
                key.write(secrets.token_hex(32) + '\n')
        if key_file.is_symlink() or key_file.stat().st_mode & 0o077:
            raise ValueError('API key file must be private (0600), not a symlink')
        jobs = [generate(resolved_card(card, {**arm_overrides.get(name, {}).get(card['name'], {}), **arm_config.get(name, {})}, arm_unsets.get(name, set())), name, arm, work_state, key_file, {}, probes[card['name']] | arm_probes.get(name, {}).get(card['name'], set()), expected[card['name']], repeat, args.trace, shlex.split(args.exact_state) if args.exact_state else None, [h for h in (args.cold_window or '').split(',') if h] or None, binary=panel_binary(args.binary, arms), client=shlex.split(args.client) if args.client else None, client_timeout=args.client_timeout) for card, name, arm, repeat in schedule(cards, arms, args.repeats if args.interleave else 1, args.interleave) if card['name'] not in bindings or bindings[card['name']] == name]
        variants = {(c['name'], n): resolved_card(c, {**arm_overrides.get(n, {}).get(c['name'], {}),
            **arm_config.get(n, {})}, arm_unsets.get(n, set())) for c in cards for n in arms}
        for job in jobs:
            apply_arm_config(job, arm_config.get(job['arm'], {}), arm_unsets.get(job['arm'], set()))
            if args.spark_memory_guard:
                if 'memory' not in job['probes'] or '--wip' not in job['entry']['run_args'] or not job['entry']['sparks']:
                    raise ValueError('--spark-memory-guard requires --probe memory on Spark-backed WIP cards')
                job['memory_guard_bytes'] = 512 * 1024 * 1024
            job['launcher'] = dict(repo=arms[job['arm']]['repo'], commit=arms[job['arm']]['repo_commit'])
            job['needs'] = slot_needs(variants[(job['card'], job['arm'])])
            if job['entry'].get('expert_use') and 'CUTEAFD_USAGE_DIR' not in (
                    Path(job['launcher']['repo']) / 'scripts/lib/release-common.sh').read_text():
                parser.error(f"--expert-use: the launcher of arm {job['arm']} doesn't know CUTEAFD_USAGE_DIR")
            # Per arm: an A/B of two builds runs each arm's own smoke runner.
            job['binary'] = resolve_binary(args.binary, arms[job['arm']], args.dry_run)
            if arm_env.get(job['arm']):
                job['arm_env'] = arm_env[job['arm']]
            if c64_receipts(job['entry']):
                options = job['entry']['panel_config']['concurrency']
                if (len(options) != 1 or options['c64_receipts'] is not True
                        or job['entry']['profile'] != 'panels:concurrency'
                        or not scoped_panel_window(job['entry']) or not (args.matched_prompts or args.nonce_seed)):
                    parser.error('C64 receipts require only --panels concurrency with '
                                 '--matched-prompts or --nonce-seed and no external sweeps')
            if (args.matched_prompts or args.nonce_seed is not None) and scoped_panel_window(job['entry']):
                job['entry']['matched_panel_window'] = True
                save(Path(job['state']) / 'matrix.json', dict(build='wip-cards', entries=[job['entry']]))
            save(Path(job['state']) / 'job.json', {**job, 'probes': sorted(job['probes'])})
        if args.adaptive_bar is not None and (len(set(args.cards)) != len(args.cards)
                or any(j['simulated'] or j['entry'].get('levels') != levels for j in jobs)):
            parser.error('--adaptive-bar requires real cards with identical requested levels on both arms')
        parallel_safe(jobs, args.parallel)
        for job in jobs:
            if args.nonce_seed is not None or args.matched_prompts:
                job['nonce_seed'] = args.nonce_seed if args.nonce_seed is not None else hashlib.sha256(f"{args.task}:{job['card']}:{job['repeat']}".encode()).hexdigest()[:16]
                save(Path(job['state']) / 'job.json', {**job, 'probes': sorted(job['probes'])})
            job['correctness_parallel'] = args.parallel > 1
            if args.parallel > 1:
                job['entry']['exclusive'] = False
                save(Path(job['state']) / 'matrix.json', dict(build='wip-cards', profile=job['entry'].get('profile', 'smoke'), entries=[job['entry']]))
        groups = smoke_groups(jobs, args.parallel)
        if groups and len(groups[0]) > 1:
            group_root = work_state / 'parallel-smoke'
            group_root.mkdir(exist_ok=True)
            for job in jobs:
                job['grouped'] = True
                dest = Path(job['state'])
                for name in ('smoke', 'reports'):
                    (dest / name).symlink_to(group_root / name, target_is_directory=True)
            save(group_root / 'matrix.json', dict(build='wip-cards', entries=[job['entry'] for job in jobs]))
        qualification = (dict(cards=args.cards, levels=levels, baseline=adaptive_baseline, candidate=adaptive_candidate,
                              bar=args.adaptive_bar, margin=adaptive_margin, psi_max=window_cpu_psi_max)
                         if args.adaptive_bar is not None else None)
        timing_reports = list(current_card_reports(models={job['entry']['set'].get('MODEL_ID')
                                                           for job in jobs}))
        budget = turn_budget(jobs, args.max_run, expected_duration, timing_reports)
        plan = {'task': args.task, 'arms': arms, 'jobs': [{**j, 'probes': sorted(j['probes'])} for j in jobs],
                'repeats': args.repeats if args.interleave else 1,
                'serving_budget': budget,
                **({'early_stop': True} if args.early_stop else {}),
                **({'primary_metrics': primary_metrics} if primary_metrics else {}),
                **({'notify_peer': notify_peer, **({'notify_item': notify_item} if notify_item else {})} if notify_peer else {}),
                **({'qualification': qualification, 'max_pairs': 3} if qualification else {})}
        save(work_state / 'plan.json', plan)
        if args.dry_run:
            if qualification:
                print('# adaptive qualification: run pair 1 first; all listed later pairs are conditional')
            if args.early_stop:
                print(f'# guarded early-stop enabled (DECIDED-EARLY eligible at repeat >= 2 of {args.repeats}; never stops on repeat 1)')
            warn_turn_cap(budget)
            dry_run_deployments(jobs, arms)
            print(
                f"# dry-run plan: repeats={plan['repeats']} jobs={len(jobs)} "
                f"uncapped_s={budget['uncapped_s']} max_run_s={budget['max_run_s']}"
                + (f" max_pairs={plan['max_pairs']}" if 'max_pairs' in plan else '')
            )
            turn_locks = serving_locks(jobs)
            excl_note = ' --exclusive' if any(seed in turn_locks for seed in SEED_HOSTS) else ''
            print('# single serving turn after all builds/seals: hwlock --locks ' +
                  ','.join(turn_locks) + excl_note + ' --wait ' + str(args.wait) +
                  ' --max-run ' + str(budget['max_run_s']) +
                  '; held through all arms/repeats and final teardown')
            def _shown_path(raw):
                return str(raw).replace(str(work_state), str(state))
            if groups and len(groups[0]) > 1:
                cmd = smoke_command(jobs[0]['binary'], arms[jobs[0]['arm']]['repo'], dict(state=str(state / 'parallel-smoke')))
                cmd[-1] = str(args.parallel)
                prefix = ('CUTEAFD_BENCH_NONCE_SEED=' + shlex.quote(args.nonce_seed) + ' ') if args.nonce_seed is not None else ''
                print(prefix + 'setsid ' + shlex.join(cmd) + ' # grouped smoke scheduler; numeric exits per card')
                return 0
            for job in jobs:
                shown_job = {**job, 'state': _shown_path(job['state'])}
                cmd = smoke_command(job['binary'], job['launcher']['repo'], shown_job)
                prefix = ('CUTEAFD_BENCH_NONCE_SEED=' + shlex.quote(job['nonce_seed']) + ' ') if job.get('nonce_seed') else ''
                print('# settings ' + job['arm'] + '/' + job['card'] + ': ' + json.dumps(job['entry']['set'], sort_keys=True))
                if args.context_suffix is not None:
                    print('# context_suffix=' + str(job['entry']['context_suffix']))
                if args.sweep_passes > 1:
                    print(f"# sweep_passes={args.sweep_passes}: one server launch, {args.sweep_passes} passes of the sweep and context_load")
                if job['entry'].get('sweep_window'):
                    print('# sweep_window=' + json.dumps(job['entry']['sweep_window'], sort_keys=True))
                print(prefix + 'setsid ' + shlex.join(cmd) + ' # numeric exit -> ' + shown_job['state'] + '/exit')
                if job.get('client'):
                    print('# smoke client (after readiness, in the card\'s turn): ' + shlex.join([_shown_path(t) for t in job['client']]))
                for kind in ('observer', 'precheck'):
                    if kind in job['entry']:
                        print('# smoke ' + kind + ': ' + shlex.join([_shown_path(t) for t in job['entry'][kind]['argv']]))
            return 0
    kept = {}
    if args.resume:
        for job in jobs:
            dest = Path(job['state'])
            result = dest / 'result.json'
            if result.exists():
                previous = json.loads(result.read_text())
                same_start = previous.get('expert_use') == job['entry'].get('expert_use')
                if same_start and previous.get('status') == 'pass' and (previous.get('precheck') or {}).get('speculator') is not None:
                    kept[job['state']] = previous
                    continue
            leftovers = [p for p in dest.iterdir() if p.name in ('exit', 'result.json', 'driver.log', 'smoke', 'reports',
                         'trace-check.json', 'speculation-trace.jsonl', 'precheck.json', 'console.jsonl',
                         'console-frames.jsonl', 'policy-stats.jsonl', 'memory.jsonl', 'ready.log', 'profile')]
            if leftovers and not job.get('grouped'):
                attempt = next(dest / f'attempt-{n}' for n in itertools.count(1) if not (dest / f'attempt-{n}').exists())
                attempt.mkdir()
                for path in leftovers:
                    path.rename(attempt / path.name)
                if job['entry']['set'].get('PROFILE_DIR'):
                    Path(job['entry']['set']['PROFILE_DIR']).mkdir(exist_ok=True)
                    if 'memory' in job['probes']:
                        save(Path(job['entry']['set']['PROFILE_DIR']) / 'observer-context.json', {'pending': True})
        if kept:
            print(f'wip-cards: resume keeps {len(kept)} passed job(s), reruns {len(jobs) - len(kept)}', file=sys.stderr)
    pending = [job for job in jobs if job['state'] not in kept]
    budget = turn_budget(pending, args.max_run, expected_duration, timing_reports)
    plan['serving_budget'] = budget
    save(state / 'plan.json', plan)
    fields = ['fabric', 'warm_prelude'] + (['levels', 'post_load_c1'] + (['post_load_repeat'] if args.post_load_repeat else []) if args.levels else []) + (['prefill_lengths'] if prefill_lengths else []) + \
        (['prefill_repeat'] if args.prefill_repeat else []) + \
        (['prefill_idle_seconds'] if args.prefill_idle_seconds is not None else []) + \
        (['prefill_purge'] if any(job['entry'].get('prefill_purge') for job in jobs) else []) + \
        (['sweep_tokens'] if args.sweep_tokens is not None else []) + \
        (['baseline'] if any(job['entry'].get('baseline') is False for job in jobs) else []) + \
        (['window'] if any(job['entry'].get('window') for job in jobs) else []) + \
        (['lossless_set'] if any(job['entry'].get('lossless_set') for job in jobs) else []) + \
        (['lossless_concurrency'] if args.lossless_concurrency is not None else []) + \
        (['lossless_dump'] if any(job['entry'].get('lossless_dump') for job in jobs) else []) + \
        (['context_lengths'] if context_lengths is not None else []) + (['context_levels'] if context_levels is not None else []) + \
        (['context_suffix'] if args.context_suffix is not None else []) + \
        (['panel_config'] if panel_config else []) + (['sweep_verify'] if verify else []) + \
        (['worker_stop'] if any(job['entry']['set'].get('PROFILE_SPARK') for job in jobs) else []) + \
        (['sweep_passes'] if args.sweep_passes > 1 else []) + \
        (['sweep_window'] if any(job['entry'].get('sweep_window') for job in jobs) else [])
    for job in {(j['launcher']['repo'], bool(j['entry'].get('matched_panel_window'))): j for j in reversed(jobs)}.values():
        requested_panels(job['entry'].get('profile', 'smoke'), binary=job['binary'])
        binary_supports(job['binary'], job['launcher']['repo'], job,
                        fields + (['matched_panel_window'] if job['entry'].get('matched_panel_window') else []))
    # Everything checkable without hardware, before any queue ticket.
    problems = []
    for job in jobs:
        if job['state'] in kept:
            continue
        try:
            job['artifacts'] = preflight_job(job, arms[job['arm']])
            save(Path(job['state']) / 'job.json', {**job, 'probes': sorted(job['probes'])})
        except (ValueError, subprocess.SubprocessError) as error:
            problems.append(f"{job['card']}/{job['arm']}/r{job['repeat']}: {error}")
    if problems:
        save(state / 'preflight.json', {'status': 'failed', 'problems': problems})
        raise ValueError('preflight failed before queuing:\n  ' + '\n  '.join(problems))
    if args.interleave:
        mark_opt_in_kv_arms(jobs, variants, list(arms))
        for job in jobs:
            if job.get('opt_in_kv_quality'):
                save(Path(job['state']) / 'job.json', {**job, 'probes': sorted(job['probes'])})
    save(state / 'preflight.json', {'status': 'pass', 'jobs': len(jobs) - len(kept)})
    if args.preflight_only:
        print(f'wip-cards: preflight pass for {len(jobs) - len(kept)} job(s); plan {state / "plan.json"}')
        return 0
    env = {**os.environ, 'CUTEAFD_API_KEY': key_file.read_text().strip()}
    env.pop('CUTEAFD_BENCH_NONCE_SEED', None)
    if args.nonce_seed is not None:
        env['CUTEAFD_BENCH_NONCE_SEED'] = args.nonce_seed
    refused = []  # the first launch refusal that applies to every remaining job

    def cancelled_row(job):
        row = {k: job[k] for k in ('card', 'arm', 'repeat', 'simulated')}
        row.update(status='failed', exit_code=stopped_code(), error=f"stopped by signal {STOP['signal']} before it started",
                   failure_kind='cancelled', state=job['state'])
        return row

    def execute(job):
        dest = Path(job['state'])
        if job['state'] in kept:
            row = dict(kept[job['state']])
            row['state'] = str(dest)
            return row
        if STOP['signal'] is not None:
            return cancelled_row(job)
        if refused:
            row = {k: job[k] for k in ('card', 'arm', 'repeat', 'simulated')}
            row.update(status='failed', exit_code=78, error='not started: ' + refused[0],
                       failure_kind='launch', state=job['state'])
            return row
        try:
            # Re-checked right before this job's turn: an earlier job may have
            # left a container, or a slot may have been rebuilt meanwhile.
            artifacts = preflight_job(job, arms[job['arm']])
            if artifacts != job.get('artifacts', artifacts):
                raise ValueError('sealed artifacts changed since preflight: ' + json.dumps(artifacts, sort_keys=True))
        except (ValueError, subprocess.SubprocessError) as error:
            row = {k: job[k] for k in ('card', 'arm', 'repeat', 'simulated')}
            row.update(status='failed', exit_code=82, error=str(error), failure_kind='preflight', state=str(dest))
            (dest / 'exit').write_text('82\n')
            save(dest / 'result.json', row)
            return row
        exit_file = dest / 'exit'
        if exit_file.exists():
            raise ValueError('run already exists; use --resume or a fresh task/state: ' + str(dest))
        job_env = dict(env)
        job_env.pop('CUTEAFD_BENCH_NONCE_SEED', None)
        if job.get('nonce_seed'):
            job_env['CUTEAFD_BENCH_NONCE_SEED'] = job['nonce_seed']
        for key in [k for k in job_env if k.startswith('CUTEAFD_DIAG_')]:
            del job_env[key]
        job_env.update(job.get('arm_env', {}))
        if STOP['signal'] is not None:
            return cancelled_row(job)
        process = detached(smoke_command(job['binary'], job['launcher']['repo'], job), dest / 'driver.log', exit_file, job_env)
        rc = wait_detached(process)
        # Cancellation already uses smoke's bounded teardown; remote probes and
        # profile collection must not extend the 60/75/80/90 s stop chain.
        if STOP['signal'] is not None:
            row = cancelled_row(job)
            row['error'] = f"stopped by signal {STOP['signal']}; smoke exited"
            exit_file.write_text(str(stopped_code()) + '\n')
            save(dest / 'result.json', row)
            return row
        assert_absent(job)
        code = int(exit_file.read_text()) if exit_file.exists() else (rc if rc >= 0 else 128 - rc)
        exit_file.write_text(str(code) + '\n')
        row = summarize_job(job, code)
        row['state'] = str(dest)
        if row['status'] != 'pass' and not code:
            exit_file.write_text('81\n')
            row['exit_code'] = 81
            save(dest / 'result.json', row)
        if shared_refusal(job, row):
            refused.append(str(row.get('error')))
        return row
    try:
        # build_arms (including legacy/export turns) completed before job creation;
        # sealed-slot preflight rejects missing artifacts instead of building lazily.
        print(f"wip-cards: serving turn --max-run {budget['max_run_s']} s "
              f"(plan {budget['uncapped_s']} s, default cap {budget['default_cap_s']} s, "
              f"override {budget['override']}, old worst case {budget['worst_case_s']} s, "
              "per-job sources in plan.json)", file=sys.stderr)
        warn_turn_cap(budget)
        with serving_turn(pending, env, args.wait, budget):
            if STOP['signal'] is not None:
                return stopped_code()
            if groups and len(groups[0]) > 1:
                group_root = state / 'parallel-smoke'
                try:
                    for job in jobs:
                        preflight_job(job, arms[job['arm']])
                except (ValueError, subprocess.SubprocessError) as error:
                    rows = []
                    for job in jobs:
                        row = {k: job[k] for k in ('card', 'arm', 'repeat', 'simulated')}
                        row.update(status='failed', exit_code=82, error=str(error))
                        (Path(job['state']) / 'exit').write_text('82\n')
                        save(Path(job['state']) / 'result.json', row)
                        rows.append(row)
                    write_summary(state, rows, arms)
                    return 1
                command = smoke_command(jobs[0]['binary'], arms[jobs[0]['arm']]['repo'], dict(state=str(group_root)))
                command[-1] = str(args.parallel)
                if STOP['signal'] is not None:
                    return stopped_code()
                process = detached(command, group_root / 'driver.log', group_root / 'exit', env)
                rc = wait_detached(process)
                if STOP['signal'] is not None:
                    for job in jobs:
                        (Path(job['state']) / 'exit').write_text(str(stopped_code()) + '\n')
                        save(Path(job['state']) / 'result.json', cancelled_row(job))
                    return stopped_code()
                for job in jobs:
                    assert_absent(job)
                rows = []
                for job in jobs:
                    row = summarize_job(job, rc)
                    # A different entry's failure does not erase this entry's evidence.
                    outcomes = row.get('smoke', {})
                    if isinstance(outcomes, dict) and outcomes.get(job['entry']['name'], {}).get('status') == 'done':
                        row = summarize_job(job, 0)
                    code = 0 if row['status'] == 'pass' else (rc or 81)
                    (Path(job['state']) / 'exit').write_text(str(code) + '\n')
                    row['exit_code'] = code
                    rows.append(row)
                write_summary(state, rows, arms)
                return stopped_code() or int(any(row['status'] != 'pass' for row in rows))
            rows = []
            with contextlib.ExitStack() as stack:
                # Sequential comparisons stop immediately if teardown left containers.
                if args.parallel > 1:
                    executor = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel))
                    outcomes = executor.map(execute, jobs)
                else:
                    outcomes = map(execute, jobs)
                return record_outcomes(
                    state, rows, arms, outcomes, qualification,
                    task=args.task,
                    cards=[c['name'] for c in cards],
                    planned_repeats=args.repeats if args.interleave else 1,
                    early_stop=args.early_stop,
                    primary_metrics=primary_metrics,
                    notify_peer=notify_peer,
                    notify_item=notify_item,
                    arm_fingerprints=_arm_fingerprints(jobs),
                    kept_jobs={(j['card'], j['arm'], j['repeat']) for j in jobs if j['state'] in kept},
                )
    except hwlock.Cancelled:
        return stopped_code() or 1
    finally:
        if hwlock.OVERRAN[0]:
            warn_turn_cap(budget)


def cli():
    try:
        code = main()
    except (ValueError, RuntimeError, subprocess.SubprocessError, OSError) as error:
        print('wip-cards: ' + str(error), file=sys.stderr)
        code = 2
    if hwlock.OVERRAN[0]:
        print("wip-cards: the serving turn's --max-run bound was reached. Smokes stopped and torn down. "
              "Use --resume with a longer --max-run or split the turn.", file=sys.stderr)
        return 124
    return code


if __name__ == '__main__':
    raise SystemExit(cli())
