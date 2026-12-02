"""Supervise the immutable first-two-layer producer after MaxQ's dxg EMFILE."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys


STATE = Path('/home/tj/Developer/cuteafd/peerswarm.state')
RUN = STATE / 'caches/ergo-mc-192/run'
PRODUCTION = RUN / 'production-stream-v2'
CHECKOUT = STATE / 'peers/codex/tasks/ergo192-fresh-numerics'
REVISION = '92331c215d29d86d2af19b848e570117dd8aac3e'
IDENTITY = '1d0aaf4f8c52749f72e660bb11bd47bf06586b8f1806bfd28d4105ab1bb07122'
ATTESTATION = '6b2d33f8141145538e7a67f53304af24d5024eeb7ed9357251b05b473af89bd8'
FAILED_ID = 'd1827aab279649c394f2e67204aede35'
DIAGNOSIS = '62230efdeb91ca0f92cf5e10aa7c30fe9f8eabd03554a51b4d5cbe248e6eb5b5'
# Match quantization/core_launch.py and the mature Kimi container limit.
FD_LIMIT = 65536
# Leave the complete prior unit budget available for driver error handling.
FD_RESERVE = 1024


def descriptors(pid, production):
    root = Path('/proc') / str(pid) / 'fd'
    counts = Counter()
    try:
        fds = list(root.iterdir())
    except FileNotFoundError:
        return None
    for fd in fds:
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            counts['closed_during_sample'] += 1
            continue
        if 'dxg' in target or 'dmabuf' in target:
            kind = 'driver'
        elif target.startswith(str(production) + '/'):
            kind = 'production'
        elif target.startswith('/mnt/sparknest/'):
            kind = 'checkpoint'
        elif target.startswith('anon_inode:'):
            kind = 'anon_inode'
        elif target.startswith(('pipe:', 'socket:')):
            kind = target.split(':', 1)[0]
        elif target.startswith(('/memfd:', 'memfd:')):
            kind = 'memfd'
        elif target.startswith('/dev/'):
            kind = 'device'
        else:
            kind = 'other'
        counts[kind] += 1
    return dict(counts)


def supervise(command, production, evidence, *, limit=FD_LIMIT, reserve=FD_RESERVE, interval=2):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < limit:
        raise ValueError('hard descriptor limit below the established quant launcher budget')
    if not 0 < reserve < limit:
        raise ValueError('invalid descriptor emergency headroom')
    evidence.mkdir(mode=0o700, exist_ok=False)
    with (evidence/'events.jsonl').open('x', buffering=1) as log, (production/'events.jsonl').open() as phases:
        phases.seek(0, os.SEEK_END)

        def record(event, *, durable=False, **fields):
            row = dict(event=event, time=datetime.now(timezone.utc).isoformat(), **fields)
            log.write(json.dumps(row, sort_keys=True) + '\n')
            if durable:
                os.fsync(log.fileno())
                print(json.dumps(row, sort_keys=True), flush=True)

        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
        try:
            actual = resource.getrlimit(resource.RLIMIT_NOFILE)
            if actual != (limit, hard):
                raise ValueError('descriptor budget was not installed')
            record('admitted', durable=True, before=[soft,hard], effective=actual, stop_at=limit-reserve,
                   sample_interval_seconds=interval, producer=REVISION, identity=IDENTITY)
            child = subprocess.Popen(command)
        finally:
            # The supervisor retains its independent fd table and initial limits.
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

        maximum = 0
        reason = 'producer_exit'
        try:
            while child.poll() is None:
                counts = descriptors(child.pid, production)
                if counts is None:
                    break
                # An event written after the last sample binds this fd census to
                # the most recently observed allocator/module/group boundary.
                boundaries = []
                while True:
                    position = phases.tell()
                    line = phases.readline()
                    if not line.endswith('\n'):
                        phases.seek(position)
                        break
                    row = json.loads(line)
                    boundaries.append({k: row[k] for k in ('event','phase','layer','module','stop') if k in row})
                count = sum(counts.values())
                maximum = max(maximum, count)
                record('sample', durable=bool(boundaries), used=count, classes=counts,
                       observed_boundaries=boundaries, sampled_peak=maximum)
                if count >= limit-reserve:
                    reason = 'descriptor_stop'
                    child.terminate()
                    break
                try:
                    child.wait(timeout=interval)
                except subprocess.TimeoutExpired:
                    pass
            code = child.wait(timeout=30)
            record('terminal', durable=True, reason=reason, returncode=code, sampled_peak=maximum)
            return 75 if reason == 'descriptor_stop' else (code if code >= 0 else 128-code)
        except BaseException as exc:
            record('supervisor_failure', durable=True, error=type(exc).__name__, detail=str(exc),
                   sampled_peak=maximum)
            raise
        finally:
            if child.poll() is None:
                child.terminate()  # The owning systemd unit also uses KillMode=control-group.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', type=Path, required=True)
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'maxq':
        raise ValueError('the reviewed Ergo FD guard runs only on MaxQ')
    if CHECKOUT.resolve() != CHECKOUT or subprocess.check_output(
            ['git','-C',str(CHECKOUT),'rev-parse','HEAD'],text=True).strip()!=REVISION:
        raise ValueError('frozen producer checkout revision differs')
    if hashlib.sha256(args.diagnosis.read_bytes()).hexdigest() != DIAGNOSIS:
        raise ValueError('the exact #3277 diagnostic is required')
    prior = json.loads((PRODUCTION/'attempt.json').read_bytes())
    if (prior['id'], prior['identity_sha256'], prior['status']) != (FAILED_ID, IDENTITY, 'running'):
        raise ValueError('different prior producer attempt')
    subprocess.run([sys.executable,'-P','-s','-c',
                    'from ergo.provenance import verify; from pathlib import Path; import sys; '
                    'verify(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5])',
                    str(CHECKOUT),str(PRODUCTION),str(RUN/'fresh-producer-code-attestation.json'),ATTESTATION,IDENTITY],
                   env=dict(os.environ,PYTHONPATH=str(CHECKOUT/'quantization'),PYTHONDONTWRITEBYTECODE='1'),check=True)
    cmd = [str(CHECKOUT/'quantization/ergo/run-maxq.sh'), '--qualify-first-two-layers',
           '--diagnosis', str(args.diagnosis.resolve(strict=True))]
    return supervise(cmd,PRODUCTION,RUN/'fd-guard-3277')


if __name__ == '__main__':
    sys.exit(main())
