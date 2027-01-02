#!/usr/bin/env python3
"""Optional WIP smoke precheck for V4.1 dense prefill scoring.

Use ["python3", "/.../warm-scorer.py", "/.../windows.json"] as a required
precheck argv in a private wip-cards matrix. Send cold probes
for first-use shapes before the panels. The observer and normal admission stay
active. This reports submitted geometry, never proof of graph residency.
"""
import argparse
import json
import os
from pathlib import Path
import urllib.request

# V4.1 ScoringPlan::steps, decoder_replay_rows and index_selection::tile_width.
STEP, REPLAY, BUCKET, TILE = 48, 128, 512, 16384


def chunks(prefix, length):
    if not 1 <= prefix < length:
        raise ValueError('scoring requires a nonempty prefix and at least one scored token')
    # Prefix prefill supplies the first scored row.
    return [[start + 1, min(STEP, length - 1 - start)]
            for start in range(prefix, length - 1, STEP)]


def selector(length):
    width = min(TILE, ((max(1, length) + BUCKET - 1) // BUCKET) * BUCKET)
    return width, max(1, (length + width - 1) // width)


def shapes(prefix, length):
    yield 'replay', min(prefix, REPLAY), *selector(prefix)
    for first, rows in chunks(prefix, length):
        end = first - 1 + rows
        # Source layers before 20 compress pairs. Layer 20 scores every token.
        yield 'encoder', rows, *selector(end // 2)
        yield 'decoder', rows, *selector(end)


def plan(windows):
    seen = set()
    for window in windows:
        keys = set(shapes(window['score_from'], len(window['tokens'])))
        if keys - seen:
            yield window, sorted(keys - seen)
            seen.update(keys)


def snapshot(stats):
    devices = []
    for cache in stats['graph_cache']:
        site = cache['update_sites'].get('deepseek_v41.index_selection', {}).get('prefill', {})
        devices.append(dict(device=cache['device'], charged=cache['charged'], reserve=cache['reserve'],
                            hard_stopped=cache['hard_stopped'], selector_eager_runs=site.get('eager_runs', 0),
                            selector_evictions=site.get('evictions', 0)))
    if not devices or any(d['hard_stopped'] or d['charged'] > d['reserve'] or not d['reserve'] for d in devices):
        raise RuntimeError(f'graph admission unavailable: {devices}')
    return dict(native=stats['graph_captures'], devices=devices)


def warm(windows, request):
    model = request('/v1/models')['data'][0]['id']
    body = dict(model=model, messages=[dict(role='user', content='fidelity probe')], max_tokens=1, temperature=0)
    initial = before = snapshot(request('/v1/stats'))
    submitted = 0
    for window, new in plan(windows):
        ids, prefix = window['tokens'], window['score_from']
        spec = dict(prompt_ids=ids, score_from=prefix, top_k=1, cold=True, no_speculation=True, score_path='prefill')
        reply = request('/v1/bench/probe', dict(body=body, spec=spec))['probe']
        if (reply.get('error') or not reply['cold'] or not reply['no_speculation'] or reply['cached_tokens']
                or reply['prompt_ids'] != ids or reply['score_path'] != 'prefill' or reply['scored'] != len(ids) - prefix
                or reply.get('scored_prefill_chunks', []) != chunks(prefix, len(ids))):
            raise RuntimeError(f"unexpected scoring path or geometry for {window['id']}")
        after = snapshot(request('/v1/stats'))
        if after['native'] < before['native']:
            raise RuntimeError('graph counter reset during preparation')
        print(json.dumps(dict(window=window['id'], new_shapes=new, before=before, after=after,
                              captures=after['native'] - before['native'])), flush=True)
        submitted += len(new)
        before = after
    print(json.dumps(dict(submitted_shapes=submitted, captures=before['native'] - initial['native'],
                          selector_eager_runs=sum(d['selector_eager_runs'] for d in before['devices'])
                          - sum(d['selector_eager_runs'] for d in initial['devices']))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('windows', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    windows = json.loads(args.windows.read_bytes())['windows']
    if not windows:
        parser.error('empty workload')
    if args.plan_only:
        for window, new in plan(windows):
            print(json.dumps(dict(window=window['id'], new_shapes=new)))
        return
    base = os.environ['CUTEAFD_SMOKE_URL'].rstrip('/')
    headers = {'Authorization': 'Bearer ' + os.environ['CUTEAFD_API_KEY'], 'Content-Type': 'application/json'}

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers=headers), timeout=180) as response:
            return json.load(response)

    warm(windows, request)


if __name__ == '__main__':
    main()
