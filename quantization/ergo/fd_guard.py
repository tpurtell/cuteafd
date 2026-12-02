"""Supervise the immutable first-two-layer producer after MaxQ's dxg EMFILE."""
from __future__ import annotations

from contextlib import ExitStack
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import re
import socket
import shlex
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


def unit_teardown(slug='ergo192-fd-resume'):
    group = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                 if line.startswith('0::'))
    unit = Path(group).name
    if not re.fullmatch(r'peerswarm-cuteafd-' + re.escape(slug) + r'-[0-9]{8}-[0-9]{6}[.]service', unit):
        raise ValueError('FD guard requires its dedicated durable MaxQ unit')
    output = subprocess.check_output(['systemctl','--user','show',unit,'-p','KillMode','-p','SendSIGKILL',
                                      '-p','TimeoutStopUSec','-p','LoadState'],text=True)
    properties = dict(line.split('=',1) for line in output.splitlines())
    # Query the D-Bus integer. systemctl formats the same value as e.g.
    # "1min" for remote fenced units or "1min 30s" for direct CPU units.
    bus = ['busctl','--user']
    systemd = 'org.freedesktop.systemd1'
    path = shlex.split(subprocess.check_output(
        [*bus,'call',systemd,'/org/freedesktop/systemd1',systemd+'.Manager','GetUnit','s',unit],text=True))
    if len(path) != 2 or path[0] != 'o':
        raise ValueError('cannot resolve the running systemd unit')
    raw = subprocess.check_output([*bus,'get-property',systemd,path[1],systemd+'.Service','TimeoutStopUSec'],
                                  text=True).split()
    if len(raw) != 2 or raw[0] != 't':
        raise ValueError('missing native systemd stop timeout')
    timeout_us = int(raw[1])
    properties['stop_timeout_microseconds'] = timeout_us
    if (properties['LoadState'] != 'loaded' or properties['KillMode'] != 'control-group'
            or properties['SendSIGKILL'] != 'yes' or not 0 < timeout_us <= 90_000_000):
        raise ValueError(f'unsafe durable MaxQ teardown policy for {unit}: {properties}')
    return dict(unit=unit, **properties)


def supervise(command, production, evidence, *, limit=FD_LIMIT, reserve=FD_RESERVE, interval=2,
              termination_timeout=20, unit_policy=None, validate_success=None,
              new_root=False, producer_revision=REVISION, producer_identity=IDENTITY):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < limit:
        raise ValueError('service descriptor limit below the established quant launcher budget')
    if not 0 < reserve < limit:
        raise ValueError('invalid descriptor emergency headroom')
    evidence.mkdir(mode=0o700, exist_ok=False)
    phase_file = production / 'events.jsonl'
    with (evidence/'events.jsonl').open('x', buffering=1) as log, ExitStack() as files:
        phases = None
        if not new_root:
            phases = files.enter_context(phase_file.open())
            phases.seek(0, os.SEEK_END)

        def record(event, *, durable=False, **fields):
            row = dict(event=event, time=datetime.now(timezone.utc).isoformat(), **fields)
            log.write(json.dumps(row, sort_keys=True) + '\n')
            if durable:
                os.fsync(log.fileno())
                print(json.dumps(row, sort_keys=True), flush=True)

        # MaxQ's persistent user-manager policy establishes the limit. Verify
        # the inherited service budget before the immutable producer opens CUDA.
        record('admitted', durable=True, inherited=[soft,hard], budget=limit, stop_at=limit-reserve,
               sample_interval_seconds=interval, producer=producer_revision, identity=producer_identity, unit_policy=unit_policy)
        child = subprocess.Popen(command)
        maximum = 0
        reason = 'producer_exit'
        try:
            while child.poll() is None:
                try:
                    counts = descriptors(child.pid, production)
                except PermissionError:
                    counts = None
                if counts is None:
                    # /proc can disappear or deny access during process exit.
                    # Only waitpid on this Popen child establishes its status.
                    try:
                        # Driver teardown can exceed a sample interval after the
                        # producer has closed its validated numerical frontier.
                        child.wait(timeout=termination_timeout)
                    except subprocess.TimeoutExpired:
                        reason = 'observer_unavailable'
                        record(reason, durable=True, child_pid=child.pid)
                        child.terminate()
                    break
                # An event written after the last sample binds this fd census to
                # the most recently observed allocator/module/group boundary.
                boundaries = []
                if phases is None and phase_file.exists():
                    phases = files.enter_context(phase_file.open())
                while phases is not None:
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
                    record('descriptor_stop', durable=True, used=count, classes=counts, child_pid=child.pid)
                    child.terminate()
                    break
                try:
                    child.wait(timeout=interval)
                except subprocess.TimeoutExpired:
                    pass
            escalated = False
            if reason != 'producer_exit':
                try:
                    code = child.wait(timeout=termination_timeout)
                except subprocess.TimeoutExpired:
                    # Popen owns this exact unreaped child throughout. The
                    # previously verified systemd policy also covers descendants.
                    escalated = True
                    child.kill()
                    try:
                        code = child.wait(timeout=termination_timeout)
                    except subprocess.TimeoutExpired:
                        code = None  # An uninterruptible driver call awaits unit teardown.
            else:
                code = child.wait()
            if code == 0 and reason in ('producer_exit','observer_unavailable') and validate_success is not None:
                try:
                    validate_success()
                    if reason == 'observer_unavailable':
                        record('verified_exit_after_observer_stop', durable=True)
                        reason = 'producer_exit'
                except Exception as exc:
                    reason = 'invalid_completion'
                    record(reason, durable=True, detail=str(exc))
            record('terminal', durable=True, reason=reason, returncode=code, sampled_peak=maximum,
                   escalated=escalated, unit_cleanup_required=code is None)
            return 75 if reason != 'producer_exit' else (code if code >= 0 else 128-code)
        except BaseException as exc:
            record('supervisor_failure', durable=True, error=type(exc).__name__, detail=str(exc),
                   sampled_peak=maximum)
            raise
        finally:
            if child.poll() is None:
                child.terminate()  # The owning systemd unit also uses KillMode=control-group.


def qualified_frontier(production, receipt_hash=None):
    raw = (production/'initial-layers-complete.json').read_bytes()
    if receipt_hash is not None and hashlib.sha256(raw).hexdigest() != receipt_hash:
        raise ValueError('initial qualification receipt differs from the approved result')
    receipt = json.loads(raw)
    current = json.loads((production/'frontier.json').read_bytes())
    expected = dict(phase='layers', next_layer=2, stage='boundary-002', retire=[], identity_sha256=IDENTITY)
    attempt = json.loads((production/'attempt.json').read_bytes())
    if (current != expected or receipt.get('frontier') != current or receipt.get('measured_operations') != 528
            or (attempt.get('identity_sha256'),attempt.get('status')) != (IDENTITY, 'closed')
            or (receipt_hash is not None and attempt.get('id') != 'a77d8d88438b42599ae4d374fb5b09ee')):
        raise ValueError('continuation requires the closed qualified production frontier')


def full_completion():
    attempt = json.loads((PRODUCTION/'attempt.json').read_bytes())
    if (attempt.get('status'),attempt.get('identity_sha256')) != ('closed',IDENTITY):
        raise ValueError('missing closed full production attempt')
    subprocess.run([sys.executable,'-P','-s','-c',
                    'from ergo.finish import load,validate_completion; from pathlib import Path; import sys; '
                    'p=Path(sys.argv[1]); validate_completion(p,load(p/"identity.json"))',str(PRODUCTION)],
                   env=dict(os.environ,PYTHONPATH=str(CHECKOUT/'quantization'),PYTHONDONTWRITEBYTECODE='1'),check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--diagnosis', type=Path)
    mode.add_argument('--continue-qualified', metavar='RECEIPT_SHA256',
                      help='Continue the exact closed two-layer production qualification from layer 2')
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'maxq':
        raise ValueError('the reviewed Ergo FD guard runs only on MaxQ')
    if CHECKOUT.resolve() != CHECKOUT or subprocess.check_output(
            ['git','-C',str(CHECKOUT),'rev-parse','HEAD'],text=True).strip()!=REVISION:
        raise ValueError('frozen producer checkout revision differs')
    subprocess.run([sys.executable,'-P','-s','-c',
                    'from ergo.provenance import verify; from pathlib import Path; import sys; '
                    'verify(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5])',
                    str(CHECKOUT),str(PRODUCTION),str(RUN/'fresh-producer-code-attestation.json'),ATTESTATION,IDENTITY],
                   env=dict(os.environ,PYTHONPATH=str(CHECKOUT/'quantization'),PYTHONDONTWRITEBYTECODE='1'),check=True)
    launcher = str(CHECKOUT/'quantization/ergo/run-maxq.sh')
    if args.continue_qualified is not None:
        qualified_frontier(PRODUCTION, args.continue_qualified)
        return supervise([launcher], PRODUCTION, RUN/'fd-guard-full-002',
                         unit_policy=unit_teardown('ergo192-full-production'), validate_success=full_completion)
    if hashlib.sha256(args.diagnosis.read_bytes()).hexdigest() != DIAGNOSIS:
        raise ValueError('the exact #3277 diagnostic is required')
    prior = json.loads((PRODUCTION/'attempt.json').read_bytes())
    if (prior['id'], prior['identity_sha256'], prior['status']) != (FAILED_ID, IDENTITY, 'running'):
        raise ValueError('different prior producer attempt')
    cmd = [launcher, '--qualify-first-two-layers',
           '--diagnosis', str(args.diagnosis.resolve(strict=True))]
    return supervise(cmd,PRODUCTION,RUN/'fd-guard-3277',unit_policy=unit_teardown(),
                     validate_success=lambda: qualified_frontier(PRODUCTION))


if __name__ == '__main__':
    sys.exit(main())
