"""Join timed WIP requests to coordinator tracing and local kernel timestamps."""
from collections import defaultdict
from datetime import datetime
import os
import re
import socket
import subprocess


def timed_requests(report, sweep):
    card = ((report or {}).get('baseline') or {}).get('card') or {}
    for key in ('prefill', 'prefill_tail'):
        for index, run in enumerate((card.get(key) or {}).get('runs', [])):
            yield {'source': key, 'run': index}, run
    for index, one in enumerate((sweep or {}).get('passes') or [sweep or {}], 1):
        for point in one.get('prefill', []):
            for attempt in point.get('attempts') or [point]:
                number = attempt.get('attempt', point.get('selected_attempt', 0))
                yield {'source': 'sweep', 'pass': one.get('pass', index), 'length': point['length'],
                       'attempt': number, 'selected': number == point.get('selected_attempt', 0)}, attempt


# Permit wait is part of receipt_to_queue_us. Preserve the monotonic counters
# separately from the wall times printed by tracing (which include log latency).
EVENTS = {
    'request_received': (),
    'request_dequeued': ('permit_wait_us', 'receipt_to_queue_us', 'queue_us', 'receipt_to_dequeue_us'),
    'prefill_start': ('receipt_to_prefill_us',),
}


def coordinator_events(lines, ids):
    records = defaultdict(dict)
    for raw in lines:
        if 'cuteafd::prefill_timing:' not in raw:
            continue
        line = re.sub(r'\x1b\[[0-9;]*m', '', raw)
        event = re.search(r'cuteafd::prefill_timing:\s+(\w+)', line)
        if not event or event[1] not in EVENTS:
            continue
        fields = dict(re.findall(r'\b(\w+)=([^\s]+)', line))
        key = fields.get('request_id')
        if key not in ids:
            continue
        name = event[1]
        try:
            stamp = datetime.fromisoformat(line.split()[0].replace('Z', '+00:00'))
            values = {k: int(fields[k]) for k in EVENTS[name]}
            if stamp.tzinfo is None or name in records[key]:
                raise ValueError
            records[key][name] = {name + '_unix_us': round(stamp.timestamp() * 1e6), **values}
        except (KeyError, ValueError, OverflowError, OSError):
            records[key][name] = None
    return records


def gpu0_oom_times(start, end):
    """Keep only explicitly GPU0-tagged allocation errors, never raw host logs."""
    try:
        result = subprocess.run(
            ['journalctl', '_TRANSPORT=kernel', '--no-pager', '-o', 'short-unix',
             '--since', f'@{start // 1000000}', '--until', f'@{end // 1000000 + 1}',
             '--grep', r'NVRM: GPU0\b.*NV_ERR_NO_MEMORY'],
            capture_output=True, text=True, timeout=5, env={**os.environ, 'LC_ALL': 'C'})
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None
    # journalctl --grep returns 1 when the query succeeds with no matches.
    if result.returncode == 1 and not result.stderr and result.stdout.strip() == '-- No entries --':
        return []
    if result.returncode or result.stderr:
        return None
    return [round(float(t) * 1e6) for t in re.findall(r'(?m)^(\d+\.\d+) ', result.stdout)]


def correlate(report, sweep, log, *, coordinator_host=None):
    rows = []
    for source, run in timed_requests(report, sweep):
        window = run.get('request_window') or {}
        rows.append({**source, 'prompt_tokens': run.get('prompt_tokens'), 'ttft_s': run['ttft_s'],
                     'request_id': window.get('request_id'), 'sent_unix_us': window.get('sent_unix_us')})
    ids = {r['request_id'] for r in rows if r['request_id']}
    if not ids:
        return rows
    try:
        with log.open(errors='replace') as lines:
            records = coordinator_events(lines, ids)
    except OSError:
        records = {}
    matched = []
    for row in rows:
        events = records.get(row['request_id'], {})
        missing = [name for name in EVENTS if not events.get(name)]
        if missing:
            row['missing_or_ambiguous'] = missing
            continue
        for values in events.values():
            row.update(values)
        sent = row['sent_unix_us']
        received = row['request_received_unix_us']
        start = row['prefill_start_unix_us']
        if sent is None or not sent <= received <= row['request_dequeued_unix_us'] <= start:
            row['wall_clock_order_error'] = True
            continue
        row['send_to_receipt_wall_us'] = received - sent
        row['send_to_prefill_wall_us'] = start - sent
        matched.append(row)
    if matched:
        # Archived jobs may have no host record or be summarized on another machine.
        journal_host = socket.gethostname()
        times = None
        if coordinator_host and journal_host == coordinator_host:
            times = gpu0_oom_times(min(r['sent_unix_us'] for r in matched),
                                   max(r['prefill_start_unix_us'] for r in matched))
        for row in matched:
            row['coordinator_host'] = coordinator_host
            row['journal_host'] = journal_host if coordinator_host == journal_host else None
            row['gpu0_oom_unix_us'] = None if times is None else [
                t for t in times if row['sent_unix_us'] <= t <= row['prefill_start_unix_us']]
    return rows
